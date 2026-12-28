"""Standalone Rigify-free Blender Control Rig builder for Anime Body Studio.

Reads `controlRigMeta` (embedded on the imported glTF/VRM Armature custom property
or provided via `--meta path/to/meta.json`) and generates a clean control rig layer
(CTRL_*, MCH_*) with IK chains, pole targets, foot-roll pivots, eye-aim tracking,
twist-bone roll constraints, and one custom property per morph on CTRL_Root (not yet
wired to shape keys with drivers) — leaving all DEF bones untouched at unit scale
[1, 1, 1].

Can be tested outside Blender via `build_control_rig_plan(meta)` using stdlib Python 3.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List


def build_control_rig_plan(meta: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministically builds a Rigify-free control rig specification from controlRigMeta."""
    limb_chains = meta.get("limbChains", {})
    pole_hints = meta.get("poleHints", {})
    foot_pivots = meta.get("footRollPivots", {})
    eye_offset = list(meta.get("eyePivotOffset", [0.0, 0.0, -0.014]))
    morph_names = list(meta.get("morphNames", []))

    ik_chains: List[Dict[str, Any]] = []
    chain_specs = [
        ("armL", "CTRL_IK_Hand_L", "CTRL_Pole_Elbow_L", pole_hints.get("elbowL", [0.35, 1.2, -0.4])),
        ("armR", "CTRL_IK_Hand_R", "CTRL_Pole_Elbow_R", pole_hints.get("elbowR", [-0.35, 1.2, -0.4])),
        ("legL", "CTRL_IK_Foot_L", "CTRL_Pole_Knee_L", pole_hints.get("kneeL", [0.09, 0.48, 0.4])),
        ("legR", "CTRL_IK_Foot_R", "CTRL_Pole_Knee_R", pole_hints.get("kneeR", [-0.09, 0.48, 0.4])),
    ]
    for key, target_name, pole_name, pole_pos in chain_specs:
        bones = list(limb_chains.get(key, []))
        if len(bones) >= 2:
            ik_chains.append(
                {
                    "id": key,
                    "deformBones": bones,
                    "mchBones": [f"MCH_{b}" for b in bones],
                    "targetBone": target_name,
                    "poleBone": pole_name,
                    "polePosition": list(pole_pos),
                    "chainCount": len(bones),
                    "ikFkProperty": f"IK_FK_{key}",
                }
            )

    foot_rolls = [
        {
            "side": "L",
            "controlBone": "CTRL_FootRoll_L",
            "heelPivotBone": "MCH_Heel_L",
            "toePivotBone": "MCH_Toe_L",
            "heelPosition": list(foot_pivots.get("heelL", [0.09, 0.0, -0.04])),
            "toePosition": list(foot_pivots.get("toeL", [0.09, 0.0, 0.14])),
        },
        {
            "side": "R",
            "controlBone": "CTRL_FootRoll_R",
            "heelPivotBone": "MCH_Heel_R",
            "toePivotBone": "MCH_Toe_R",
            "heelPosition": list(foot_pivots.get("heelR", [-0.09, 0.0, -0.04])),
            "toePosition": list(foot_pivots.get("toeR", [-0.09, 0.0, 0.14])),
        },
    ]

    eye_aim = {
        "masterControl": "CTRL_EyeAim",
        "leftTarget": "CTRL_EyeAim_L",
        "rightTarget": "CTRL_EyeAim_R",
        "pivotOffset": eye_offset,
        "constraintType": "DAMPED_TRACK",
    }

    twist_drivers = [
        {
            "targetBone": "ForearmTwist_L",
            "sourceBone": "Hand_L",
            "axis": "X",
            "influence": 0.5,
            "constraintType": "COPY_ROTATION",
        },
        {
            "targetBone": "ForearmTwist_R",
            "sourceBone": "Hand_R",
            "axis": "X",
            "influence": 0.5,
            "constraintType": "COPY_ROTATION",
        },
    ]

    morph_drivers = [
        {
            "morphName": name,
            "propertyName": f"expr_{name}",
            "min": 0.0,
            "max": 1.0,
        }
        for name in morph_names
    ]

    return {
        "schemaVersion": 1,
        "bindPose": meta.get("bindPose", "a_pose"),
        "collections": ["Deform", "Controls", "Mechanism"],
        "ikChains": ik_chains,
        "footRolls": foot_rolls,
        "eyeAim": eye_aim,
        "twistDrivers": twist_drivers,
        "morphDrivers": morph_drivers,
    }


def _gltf_to_blender_vec3(v: List[float]) -> List[float]:
    """Converts glTF Y-up (+Z forward) [x, y, z] to Blender Z-up (-Y forward) [x, -z, y]."""
    return [float(v[0]), -float(v[2]), float(v[1])]


def build_control_rig_in_blender(armature_obj: Any, meta: Dict[str, Any]) -> Dict[str, Any]:
    """Applies the control rig plan inside Blender (`bpy`)."""
    import bpy  # type: ignore

    plan = build_control_rig_plan(meta)
    bpy.context.view_layer.objects.active = armature_obj
    bpy.ops.object.mode_set(mode="EDIT")
    edit_bones = armature_obj.data.edit_bones

    def ensure_bone(name: str, head: List[float], tail: List[float], parent_name: str | None = None) -> Any:
        if name in edit_bones:
            eb = edit_bones[name]
        else:
            eb = edit_bones.new(name)
        eb.head = head
        eb.tail = tail
        eb.use_deform = False
        if parent_name and parent_name in edit_bones:
            eb.parent = edit_bones[parent_name]
        return eb

    # Master root & eye aim controls (converted from glTF Y-up to Blender Z-up)
    ensure_bone("CTRL_Root", [0.0, 0.0, 0.0], [0.0, 0.0, 0.2], None)
    eye_aim_pos = _gltf_to_blender_vec3([0.0, 1.56, 0.6])
    eye_aim_l = _gltf_to_blender_vec3([0.035, 1.56, 0.6])
    eye_aim_r = _gltf_to_blender_vec3([-0.035, 1.56, 0.6])
    ensure_bone("CTRL_EyeAim", eye_aim_pos, [eye_aim_pos[0], eye_aim_pos[1] - 0.12, eye_aim_pos[2]], "CTRL_Root")
    ensure_bone("CTRL_EyeAim_L", eye_aim_l, [eye_aim_l[0], eye_aim_l[1] - 0.08, eye_aim_l[2]], "CTRL_EyeAim")
    ensure_bone("CTRL_EyeAim_R", eye_aim_r, [eye_aim_r[0], eye_aim_r[1] - 0.08, eye_aim_r[2]], "CTRL_EyeAim")

    # IK targets & poles
    for chain in plan["ikChains"]:
        end_name = chain["deformBones"][-1]
        if end_name in edit_bones:
            end_head = list(edit_bones[end_name].head)
            ensure_bone(chain["targetBone"], end_head, [end_head[0], end_head[1], end_head[2] + 0.08], "CTRL_Root")
        pp = _gltf_to_blender_vec3(chain["polePosition"])
        ensure_bone(chain["poleBone"], pp, [pp[0], pp[1], pp[2] + 0.06], "CTRL_Root")

    # Foot roll helper pivots
    for fr in plan["footRolls"]:
        hp = _gltf_to_blender_vec3(fr["heelPosition"])
        tp = _gltf_to_blender_vec3(fr["toePosition"])
        ensure_bone(fr["controlBone"], [hp[0], hp[1] + 0.05, 0.05], [hp[0], hp[1] + 0.05, 0.12], "CTRL_Root")
        ensure_bone(fr["heelPivotBone"], hp, [hp[0], hp[1], hp[2] + 0.04], fr["controlBone"])
        ensure_bone(fr["toePivotBone"], tp, [tp[0], tp[1], tp[2] + 0.04], fr["heelPivotBone"])

    bpy.ops.object.mode_set(mode="POSE")
    pose_bones = armature_obj.pose.bones

    # Attach 2-bone IK constraints on the lower limb (not Hand/Shoulder)
    for chain in plan["ikChains"]:
        lower_bone = chain["deformBones"][-2] if len(chain["deformBones"]) >= 3 else chain["deformBones"][-1]
        if lower_bone in pose_bones and chain["targetBone"] in pose_bones:
            con = pose_bones[lower_bone].constraints.new(type="IK")
            con.name = f"IK_{chain['id']}"
            con.target = armature_obj
            con.subtarget = chain["targetBone"]
            con.chain_count = 2
            if chain["poleBone"] in pose_bones:
                con.pole_target = armature_obj
                con.pole_subtarget = chain["poleBone"]

    # Attach twist roll drivers along Blender bone Y axis
    for td in plan["twistDrivers"]:
        if td["targetBone"] in pose_bones and td["sourceBone"] in pose_bones:
            con = pose_bones[td["targetBone"]].constraints.new(type="COPY_ROTATION")
            con.name = f"Twist_{td['targetBone']}"
            con.target = armature_obj
            con.subtarget = td["sourceBone"]
            con.use_x = False
            con.use_y = True
            con.use_z = False
            con.target_space = "LOCAL"
            con.owner_space = "LOCAL"
            con.influence = td["influence"]

    # Attach eye aim constraints using Blender bone +Y track axis
    for eye_name, target_name in [("Eye_L", "CTRL_EyeAim_L"), ("Eye_R", "CTRL_EyeAim_R")]:
        if eye_name in pose_bones and target_name in pose_bones:
            con = pose_bones[eye_name].constraints.new(type="DAMPED_TRACK")
            con.name = f"Aim_{eye_name}"
            con.target = armature_obj
            con.subtarget = target_name
            con.track_axis = "TRACK_Y"

    # Expose expression custom properties on CTRL_Root
    if "CTRL_Root" in pose_bones:
        root_pb = pose_bones["CTRL_Root"]
        for md in plan["morphDrivers"]:
            root_pb[md["propertyName"]] = 0.0

    bpy.ops.object.mode_set(mode="OBJECT")
    return plan


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Rigify-free control rig for Anime Body Studio")
    parser.add_argument("--meta", type=str, required=False, help="Path to controlRigMeta JSON file")
    parser.add_argument("--armature", type=str, required=False, help="Blender Armature object name")
    parser.add_argument("--dry-run", action="store_true", help="Print control rig plan JSON without calling bpy")
    args = parser.parse_args(argv)

    if args.meta:
        meta = json.loads(Path(args.meta).read_text(encoding="utf-8"))
    else:
        meta = {}

    def print_plan() -> int:
        print(json.dumps(build_control_rig_plan(meta), indent=2))
        return 0

    if args.dry_run:
        return print_plan()

    try:
        import bpy  # type: ignore
    except ImportError:
        return print_plan()

    arm_obj = bpy.data.objects.get(args.armature) if args.armature else bpy.context.active_object
    if arm_obj is None or arm_obj.type != "ARMATURE":
        raise RuntimeError("No valid Armature object found for control rig generation")

    if not meta and "controlRigMeta" in arm_obj:
        raw_meta = arm_obj["controlRigMeta"]
        meta = json.loads(raw_meta) if isinstance(raw_meta, str) else dict(raw_meta)

    plan = build_control_rig_in_blender(arm_obj, meta)
    print(json.dumps({"status": "ok", "ikChains": len(plan["ikChains"]), "morphDrivers": len(plan["morphDrivers"])}))
    return 0


if __name__ == "__main__":
    # Strip Blender's '--' separator if present
    raw_args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    raise SystemExit(main(raw_args))
