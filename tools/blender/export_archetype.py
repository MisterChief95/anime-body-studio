#!/usr/bin/env python3
"""
Standalone Blender 4.x+ exporter for Anime Body Studio `.arch.json` + `.arch.bin`.

Exports the active all-quad mesh and its associated Armature directly into the
versioned archetype format consumed by `src/core/archetypes/ArchetypeFormat.ts`:
  - Coordinate conversion: Blender Z-up (-Y forward) -> glTF Y-up (+Z forward)
  - Strictly all-quad polygon check (`len(poly.vertices) == 4`)
  - Seam-safe per-corner UVs (`cornerUvs`)
  - Top-4 normalized deform bone weights (`boneIndices`, `boneWeights`)
  - Unit-scale column-major inverse bind matrices (`joints[].inverseBindMatrix`)
  - Vertex & face semantic attributes (`vert_zone`, `vert_flags`, `face_zone`,
    `face_material`, `outline_width`, `face_normal_blend`, `crease_edge`)
  - Shape key morph deltas (`morphs`, excluding Basis)
  - 4-byte aligned little-endian binary packing + deterministic 64-bit FNV-1a
    `topologyHash` and `tagsHash`

CLI usage:
  blender --background character.blend --python tools/blender/export_archetype.py -- \
    --out assets/archetypes/my_char/1.0.0 \
    --id my_char \
    --version 1.0.0 \
    --bind-pose a_pose
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Constants matching src/core/types.ts
# ---------------------------------------------------------------------------

VERT_FLAG_NONE = 0
VERT_FLAG_CENTERLINE = 1 << 0
VERT_FLAG_BOUNDARY = 1 << 1
VERT_FLAG_FACE_LOCKED = 1 << 2
VERT_FLAG_JOINT_CLUSTER = 1 << 3

HE_FLAG_NONE = 0
HE_FLAG_UV_SEAM = 1 << 0
HE_FLAG_UNDERBUST_CREASE = 1 << 1
HE_FLAG_JOINT_CREASE = 1 << 2

FNV1A_64_OFFSET = 0xCBF29CE484222325
FNV1A_64_PRIME = 0x100000001B3
MASK_64 = 0xFFFFFFFFFFFFFFFF


# ---------------------------------------------------------------------------
# Pure Python Hashing & Binary Packing (matches ArchetypeFormat.ts byte-for-byte)
# ---------------------------------------------------------------------------

def _fnv_update_bytes(h: int, data: bytes) -> int:
    for b in data:
        h = ((h ^ b) * FNV1A_64_PRIME) & MASK_64
    return h


def _norm_f32(v: float) -> float:
    val = struct.unpack("<f", struct.pack("<f", float(v)))[0]
    return 0.0 if val == 0.0 else val


def hash_topology(quads: Sequence[int], vert_count: int) -> str:
    if vert_count < 0:
        raise ValueError(f"hash_topology: invalid vert_count {vert_count}")
    if len(quads) % 4 != 0:
        raise ValueError(f"hash_topology: quads length ({len(quads)}) must be divisible by 4")

    h = FNV1A_64_OFFSET
    h = _fnv_update_bytes(h, struct.pack("<II", vert_count & 0xFFFFFFFF, len(quads) & 0xFFFFFFFF))
    if quads:
        h = _fnv_update_bytes(h, struct.pack(f"<{len(quads)}I", *(int(q) & 0xFFFFFFFF for q in quads)))
    return f"{h:016x}"


def hash_tags(
    vert_zone: Sequence[int],
    vert_flags: Sequence[int],
    face_zone: Sequence[int],
    face_material: Sequence[int],
    he_crease: Sequence[float],
    he_flags: Sequence[int],
) -> str:
    h = FNV1A_64_OFFSET
    for tag, arr in (
        (1, vert_zone),
        (2, vert_flags),
        (3, face_zone),
        (4, face_material),
    ):
        h = _fnv_update_bytes(h, struct.pack("<BI", tag, len(arr) & 0xFFFFFFFF))
        h = _fnv_update_bytes(h, bytes(int(x) & 0xFF for x in arr))

    h = _fnv_update_bytes(h, struct.pack("<BI", 5, len(he_crease) & 0xFFFFFFFF))
    if he_crease:
        norm_creases = (_norm_f32(x) for x in he_crease)
        h = _fnv_update_bytes(h, struct.pack(f"<{len(he_crease)}f", *norm_creases))

    h = _fnv_update_bytes(h, struct.pack("<BI", 6, len(he_flags) & 0xFFFFFFFF))
    h = _fnv_update_bytes(h, bytes(int(x) & 0xFF for x in he_flags))
    return f"{h:016x}"


def _align4(n: int) -> int:
    return (n + 3) & ~3


def pack_archetype_bundle(
    *,
    archetype_id: str,
    version: str,
    bind_pose: str,
    eye_pivot_offset: Tuple[float, float, float],
    joints: List[Dict[str, Any]],
    positions: Sequence[float],
    quads: Sequence[int],
    corner_uvs: Sequence[float],
    bone_indices: Sequence[int],
    bone_weights: Sequence[float],
    vert_zone: Sequence[int],
    vert_flags: Sequence[int],
    face_zone: Sequence[int],
    face_material: Sequence[int],
    he_crease: Sequence[float],
    he_flags: Sequence[int],
    outline_width: Sequence[float],
    face_normal_blend: Sequence[float],
    morphs: Sequence[Tuple[str, Sequence[float]]],
) -> Tuple[Dict[str, Any], bytes]:
    vert_count = len(positions) // 3
    face_count = len(quads) // 4

    topology_hash = hash_topology(quads, vert_count)
    tags_hash = hash_tags(vert_zone, vert_flags, face_zone, face_material, he_crease, he_flags)

    chunks: List[Tuple[str, str, bytes]] = [
        ("positions", "f32", struct.pack(f"<{len(positions)}f", *(_norm_f32(x) for x in positions))),
        ("quads", "u32", struct.pack(f"<{len(quads)}I", *(int(x) & 0xFFFFFFFF for x in quads))),
        ("cornerUvs", "f32", struct.pack(f"<{len(corner_uvs)}f", *(_norm_f32(x) for x in corner_uvs))),
        ("boneIndices", "u16", struct.pack(f"<{len(bone_indices)}H", *(int(x) & 0xFFFF for x in bone_indices))),
        ("boneWeights", "f32", struct.pack(f"<{len(bone_weights)}f", *(_norm_f32(x) for x in bone_weights))),
        ("vertZone", "u8", bytes(int(x) & 0xFF for x in vert_zone)),
        ("vertFlags", "u8", bytes(int(x) & 0xFF for x in vert_flags)),
        ("faceZone", "u8", bytes(int(x) & 0xFF for x in face_zone)),
        ("faceMaterial", "u8", bytes(int(x) & 0xFF for x in face_material)),
        ("heCrease", "f32", struct.pack(f"<{len(he_crease)}f", *(_norm_f32(x) for x in he_crease))),
        ("heFlags", "u8", bytes(int(x) & 0xFF for x in he_flags)),
        ("outlineWidth", "f32", struct.pack(f"<{len(outline_width)}f", *(_norm_f32(x) for x in outline_width))),
        (
            "faceNormalBlend",
            "f32",
            struct.pack(f"<{len(face_normal_blend)}f", *(_norm_f32(x) for x in face_normal_blend)),
        ),
    ]

    if morphs:
        morph_bytes = bytearray()
        for _, deltas in morphs:
            morph_bytes.extend(struct.pack(f"<{len(deltas)}f", *(_norm_f32(x) for x in deltas)))
        chunks.append(("morphDeltas", "f32", bytes(morph_bytes)))

    binary = bytearray()
    buffers_manifest: Dict[str, Dict[str, Any]] = {}
    for name, dtype, payload in chunks:
        pad = _align4(len(binary)) - len(binary)
        if pad:
            binary.extend(b"\x00" * pad)
        offset = len(binary)
        binary.extend(payload)
        buffers_manifest[name] = {
            "byteOffset": offset,
            "byteLength": len(payload),
            "dtype": dtype,
        }

    end_pad = _align4(len(binary)) - len(binary)
    if end_pad:
        binary.extend(b"\x00" * end_pad)

    manifest: Dict[str, Any] = {
        "formatVersion": 1,
        "id": archetype_id,
        "version": version,
        "bindPose": bind_pose,
        "topologyHash": topology_hash,
        "tagsHash": tags_hash,
        "vertCount": vert_count,
        "faceCount": face_count,
        "eyePivotOffset": [_norm_f32(eye_pivot_offset[0]), _norm_f32(eye_pivot_offset[1]), _norm_f32(eye_pivot_offset[2])],
        "joints": joints,
        "morphNames": [name for name, _ in morphs],
        "buffers": buffers_manifest,
    }
    return manifest, bytes(binary)


# ---------------------------------------------------------------------------
# Blender Scene Extraction
# ---------------------------------------------------------------------------

def _bl_to_gltf_vec3(v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Blender Z-up (-Y forward) -> glTF Y-up (+Z forward): (x, y, z) -> (x, z, -y)."""
    return (_norm_f32(v[0]), _norm_f32(v[2]), _norm_f32(-v[1]))


def _find_armature(mesh_obj: Any) -> Optional[Any]:
    if mesh_obj.parent and mesh_obj.parent.type == "ARMATURE":
        return mesh_obj.parent
    for mod in mesh_obj.modifiers:
        if mod.type == "ARMATURE" and mod.object is not None:
            return mod.object
    return None


def _extract_joints(armature_obj: Optional[Any], mathutils_mod: Any) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    Matrix = mathutils_mod.Matrix

    # Basis conversion C: (x, y, z)_bl -> (x, z, -y)_gltf (det = +1)
    conv = Matrix((
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, -1.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
    ))
    conv_inv = conv.transposed()

    if armature_obj is None or len(armature_obj.data.bones) == 0:
        ident = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        return [
            {
                "name": "Hips",
                "parentIndex": -1,
                "restLocalPos": [0.0, 0.0, 0.0],
                "restLocalRot": [0.0, 0.0, 0.0, 1.0],
                "restWorldPos": [0.0, 0.0, 0.0],
                "inverseBindMatrix": ident,
            }
        ], {"Hips": 0}

    bones = list(armature_obj.data.bones)
    deform_bones = [b for b in bones if b.use_deform] or bones

    # Topological parent-first order (walk past non-deform intermediate bones like ORG_*/MCH_*)
    name_set = {b.name for b in deform_bones}
    ordered_bones: List[Any] = []
    visited = set()

    def find_deform_parent(b: Any) -> Any:
        p = b.parent
        while p is not None and p.name not in name_set:
            p = p.parent
        return p

    def visit(b: Any) -> None:
        if b.name in visited:
            return
        dp = find_deform_parent(b)
        if dp is not None:
            visit(dp)
        visited.add(b.name)
        ordered_bones.append(b)

    for b in deform_bones:
        visit(b)

    name_to_idx = {b.name: i for i, b in enumerate(ordered_bones)}
    unit_world_mats: List[Any] = []
    joints: List[Dict[str, Any]] = []

    arm_world = armature_obj.matrix_world
    for b in ordered_bones:
        dp = find_deform_parent(b)
        parent_idx = name_to_idx[dp.name] if dp is not None else -1
        bl_world = arm_world @ b.matrix_local
        gl_world_raw = conv @ bl_world @ conv_inv

        # Enforce strictly unit scale [1, 1, 1]
        t = gl_world_raw.to_translation()
        q = gl_world_raw.to_quaternion().normalized()
        unit_world = Matrix.Translation(t) @ q.to_matrix().to_4x4()
        unit_world_mats.append(unit_world)

        if parent_idx >= 0:
            local_mat = unit_world_mats[parent_idx].inverted() @ unit_world
        else:
            local_mat = unit_world

        lt = local_mat.to_translation()
        lq = local_mat.to_quaternion().normalized()
        ibm = unit_world.inverted()
        ibm_col_major = [_norm_f32(ibm[r][c]) for c in range(4) for r in range(4)]

        entry: Dict[str, Any] = {
            "name": b.name,
            "parentIndex": parent_idx,
            "restLocalPos": [_norm_f32(lt.x), _norm_f32(lt.y), _norm_f32(lt.z)],
            "restLocalRot": [_norm_f32(lq.x), _norm_f32(lq.y), _norm_f32(lq.z), _norm_f32(lq.w)],
            "restWorldPos": [_norm_f32(t.x), _norm_f32(t.y), _norm_f32(t.z)],
            "inverseBindMatrix": ibm_col_major,
        }
        if "aToTRot" in b:
            raw_rot = b["aToTRot"]
            if len(raw_rot) == 4:
                # Expect Blender quaternion [w, x, y, z] -> basis-convert Z-up to glTF Y-up [x, z, -y, w] and normalize
                bw, bx, by, bz = (float(raw_rot[0]), float(raw_rot[1]), float(raw_rot[2]), float(raw_rot[3]))
                gx, gy, gz, gw = bx, bz, -by, bw
                q_len = math.sqrt(gx * gx + gy * gy + gz * gz + gw * gw)
                if q_len > 1e-8:
                    gx /= q_len
                    gy /= q_len
                    gz /= q_len
                    gw /= q_len
                else:
                    gx, gy, gz, gw = 0.0, 0.0, 0.0, 1.0
                entry["aToTRot"] = [_norm_f32(gx), _norm_f32(gy), _norm_f32(gz), _norm_f32(gw)]
        joints.append(entry)

    return joints, name_to_idx


def export_active_mesh(
    out_dir: Path,
    archetype_id: str,
    version: str,
    bind_pose: str,
    eye_pivot_offset: Tuple[float, float, float],
    flip_uv_v: bool = True,
) -> Tuple[Path, Path]:
    import bpy  # type: ignore[import-not-found]
    import mathutils  # type: ignore[import-not-found]

    obj = bpy.context.active_object
    if obj is None or obj.type != "MESH":
        raise RuntimeError("Active object must be a MESH object.")

    mesh = obj.data

    # Validate strictly all-quad topology
    for poly in mesh.polygons:
        if len(poly.vertices) != 4:
            raise RuntimeError(
                f"Mesh '{obj.name}' has non-quad polygon {poly.index} with {len(poly.vertices)} vertices. "
                "Only strictly all-quad meshes are supported."
            )

    vert_count = len(mesh.vertices)
    face_count = len(mesh.polygons)
    if vert_count == 0 or face_count == 0:
        raise RuntimeError(f"Mesh '{obj.name}' is empty.")

    armature_obj = _find_armature(obj)
    joints, joint_name_to_idx = _extract_joints(armature_obj, mathutils)

    # Vertex positions (Blender world/object space -> glTF Y-up)
    obj_mat = obj.matrix_world
    positions: List[float] = []
    for v in mesh.vertices:
        wp = obj_mat @ v.co
        gx, gy, gz = _bl_to_gltf_vec3((wp.x, wp.y, wp.z))
        positions.extend((gx, gy, gz))

    # Vertex attributes with sensible defaults
    def _read_point_int(attr_name: str, default: int = 0) -> List[int]:
        attr = mesh.attributes.get(attr_name)
        if attr is not None and attr.domain == "POINT" and attr.data_type == "INT":
            return [int(attr.data[i].value) for i in range(vert_count)]
        return [default] * vert_count

    def _read_point_float(attr_name: str, default: float) -> List[float]:
        attr = mesh.attributes.get(attr_name)
        if attr is not None and attr.domain == "POINT" and attr.data_type == "FLOAT":
            return [float(attr.data[i].value) for i in range(vert_count)]
        return [default] * vert_count

    vert_zone = _read_point_int("vert_zone", 0)
    vert_flags = _read_point_int("vert_flags", VERT_FLAG_NONE)
    outline_width = _read_point_float("outline_width", 1.0)
    face_normal_blend = _read_point_float("face_normal_blend", 0.0)

    # Auto-tag centerline vertices (x == 0)
    for i in range(vert_count):
        if abs(positions[i * 3]) < 1e-5:
            positions[i * 3] = 0.0
            vert_flags[i] |= VERT_FLAG_CENTERLINE

    # Edge lookup for creases, seams, and boundary detection
    edge_lookup: Dict[Tuple[int, int], Any] = {}
    for e in mesh.edges:
        a, b = int(e.vertices[0]), int(e.vertices[1])
        key = (a, b) if a < b else (b, a)
        edge_lookup[key] = e

    crease_attr = mesh.attributes.get("crease_edge")

    # Face attributes
    face_zone_attr = mesh.attributes.get("face_zone")
    face_mat_attr = mesh.attributes.get("face_material")
    uv_layer = mesh.uv_layers.active.data if mesh.uv_layers.active is not None else None

    quads: List[int] = []
    corner_uvs: List[float] = []
    face_zone: List[int] = []
    face_material: List[int] = []
    he_crease: List[float] = []
    he_flags: List[int] = []

    directed_edge_counts: Dict[Tuple[int, int], int] = {}
    for poly in mesh.polygons:
        vs = [int(v) for v in poly.vertices]
        for k in range(4):
            u, w = vs[k], vs[(k + 1) % 4]
            directed_edge_counts[(u, w)] = directed_edge_counts.get((u, w), 0) + 1

    for f_idx, poly in enumerate(mesh.polygons):
        vs = [int(v) for v in poly.vertices]
        quads.extend(vs)

        fz = int(face_zone_attr.data[f_idx].value) if (face_zone_attr and face_zone_attr.domain == "FACE") else 0
        fm = (
            int(face_mat_attr.data[f_idx].value)
            if (face_mat_attr and face_mat_attr.domain == "FACE")
            else (int(poly.material_index) if len(mesh.materials) > 0 else 2)  # default Body (2), not Face (0)
        )
        face_zone.append(fz)
        face_material.append(fm)

        for k in range(4):
            loop_idx = poly.loop_indices[k]
            if uv_layer is not None:
                uv = uv_layer[loop_idx].uv
                u_val = float(uv.x)
                v_val = 1.0 - float(uv.y) if flip_uv_v else float(uv.y)
            else:
                u_val, v_val = 0.0, 0.0
            corner_uvs.extend((u_val, v_val))

            va, vb = vs[k], vs[(k + 1) % 4]
            ekey = (va, vb) if va < vb else (vb, va)
            edge = edge_lookup.get(ekey)
            crease_val = 0.0
            flag_val = HE_FLAG_NONE
            if edge is not None:
                if crease_attr is not None and crease_attr.domain == "EDGE":
                    crease_val = float(crease_attr.data[edge.index].value)
                elif hasattr(edge, "crease"):
                    crease_val = float(edge.crease)
                if edge.use_seam:
                    flag_val |= HE_FLAG_UV_SEAM
            if (vb, va) not in directed_edge_counts:
                vert_flags[va] |= VERT_FLAG_BOUNDARY
                vert_flags[vb] |= VERT_FLAG_BOUNDARY
            he_crease.append(crease_val)
            he_flags.append(flag_val)

    # Top-4 normalized skinning weights
    vgroup_to_joint: Dict[int, int] = {}
    for vg in obj.vertex_groups:
        if vg.name in joint_name_to_idx:
            vgroup_to_joint[vg.index] = joint_name_to_idx[vg.name]

    bone_indices: List[int] = []
    bone_weights: List[float] = []
    for v in mesh.vertices:
        pairs: List[Tuple[int, float]] = []
        for g in v.groups:
            j_idx = vgroup_to_joint.get(g.group)
            if j_idx is not None and g.weight > 0.0:
                pairs.append((j_idx, float(g.weight)))
        pairs.sort(key=lambda p: p[1], reverse=True)
        pairs = pairs[:4]
        if not pairs:
            bone_indices.extend((0, 0, 0, 0))
            bone_weights.extend((1.0, 0.0, 0.0, 0.0))
        else:
            total = sum(w for _, w in pairs)
            if total <= 0.0:
                bone_indices.extend((0, 0, 0, 0))
                bone_weights.extend((1.0, 0.0, 0.0, 0.0))
            else:
                idxs = [0, 0, 0, 0]
                ws = [0.0, 0.0, 0.0, 0.0]
                fsum = 0.0
                for k, (j_idx, w) in enumerate(pairs):
                    idxs[k] = j_idx
                    nw = _norm_f32(w / total)
                    ws[k] = nw
                    fsum += nw
                ws[0] = _norm_f32(ws[0] + (1.0 - fsum))
                bone_indices.extend(idxs)
                bone_weights.extend(ws)

    # Shape keys -> morph targets (excluding reference_key / Basis regardless of order)
    morphs: List[Tuple[str, List[float]]] = []
    if mesh.shape_keys and len(mesh.shape_keys.key_blocks) > 1:
        rot_only = obj_mat.to_3x3()
        ref_key = mesh.shape_keys.reference_key
        for kb in mesh.shape_keys.key_blocks:
            if kb == ref_key:
                continue
            # A key's offset is measured from the key it is relative to, falling back to reference_key.
            base = kb.relative_key or ref_key
            deltas: List[float] = []
            for vi in range(vert_count):
                d_bl = rot_only @ (kb.data[vi].co - base.data[vi].co)
                dx, dy, dz = _bl_to_gltf_vec3((d_bl.x, d_bl.y, d_bl.z))
                deltas.extend((dx, dy, dz))
            morphs.append((kb.name, deltas))

    manifest, binary = pack_archetype_bundle(
        archetype_id=archetype_id,
        version=version,
        bind_pose=bind_pose,
        eye_pivot_offset=eye_pivot_offset,
        joints=joints,
        positions=positions,
        quads=quads,
        corner_uvs=corner_uvs,
        bone_indices=bone_indices,
        bone_weights=bone_weights,
        vert_zone=vert_zone,
        vert_flags=vert_flags,
        face_zone=face_zone,
        face_material=face_material,
        he_crease=he_crease,
        he_flags=he_flags,
        outline_width=outline_width,
        face_normal_blend=face_normal_blend,
        morphs=morphs,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "archetype.arch.json"
    bin_path = out_dir / "archetype.arch.bin"
    json_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    bin_path.write_bytes(binary)
    return json_path, bin_path


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Export Blender quad mesh + armature to .arch bundle")
    parser.add_argument("--out", default="assets/archetypes/custom/1.0.0", help="Output directory")
    parser.add_argument("--id", default="custom_archetype", dest="archetype_id", help="Archetype ID")
    parser.add_argument("--version", default="1.0.0", help="Archetype version")
    parser.add_argument("--bind-pose", default="a_pose", choices=["a_pose", "t_pose"], help="Bind pose type")
    parser.add_argument("--eye-pivot", nargs=3, type=float, default=[0.0, 0.0, -0.014], help="Eye pivot offset [x y z]")
    parser.add_argument("--no-flip-uv", action="store_true", help="Keep Blender bottom-left UV V without 1-V flip")
    return parser.parse_args(list(argv))


def main() -> None:
    args = _parse_args(sys.argv)
    out_dir = Path(os.path.abspath(args.out))
    json_path, bin_path = export_active_mesh(
        out_dir=out_dir,
        archetype_id=args.archetype_id,
        version=args.version,
        bind_pose=args.bind_pose,
        eye_pivot_offset=(args.eye_pivot[0], args.eye_pivot[1], args.eye_pivot[2]),
        flip_uv_v=not args.no_flip_uv,
    )
    print(f"Exported archetype -> {json_path} & {bin_path}")


if __name__ == "__main__":
    main()
