import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  hashTags,
  hashTopology,
  packArchetype,
  unpackArchetype,
} from '../src/core/archetypes/ArchetypeFormat.ts';
import { buildPlaceholderArchetype } from '../src/core/archetypes/PlaceholderBuilder.ts';
import { VertFlag, ZoneId, type ArchetypeManifest } from '../src/core/types.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);
const repoRoot = resolve(__dirname, '..');

const nextHe = (he: number): number => (he & ~3) | ((he + 1) & 3);
const prevHe = (he: number): number => (he & ~3) | ((he + 3) & 3);

function loadCheckedInPlaceholder(): { manifest: ArchetypeManifest; binary: ArrayBuffer } {
  const dir = resolve(repoRoot, 'assets', 'archetypes', 'placeholder_v1', '1.0.0');
  const manifest = JSON.parse(readFileSync(resolve(dir, 'archetype.arch.json'), 'utf8')) as ArchetypeManifest;
  const buf = readFileSync(resolve(dir, 'archetype.arch.bin'));
  const binary = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  return { manifest, binary };
}

test('packArchetype -> unpackArchetype lossless round-trip and 4-byte alignment', () => {
  const { input, manifest, binary } = buildPlaceholderArchetype();

  for (const [name, slice] of Object.entries(manifest.buffers)) {
    if (!slice) continue;
    assert.equal(slice.byteOffset % 4, 0, `${name} byteOffset must be 4-byte aligned`);
  }
  assert.equal(binary.byteLength % 4, 0, 'binary total byteLength must be 4-byte aligned');

  const unpacked = unpackArchetype(manifest, binary);
  assert.equal(unpacked.manifest.id, 'placeholder_v1');
  assert.equal(unpacked.manifest.version, '1.0.0');
  assert.equal(unpacked.manifest.bindPose, 'a_pose');
  assert.deepEqual(unpacked.eyePivotOffset, [0, 0, -0.014]);
  assert.deepEqual(unpacked.positions, input.positions);
  assert.deepEqual(unpacked.quads, input.quads);
  assert.deepEqual(unpacked.cornerUvs, input.cornerUvs);
  assert.deepEqual(unpacked.boneIndices, input.boneIndices);
  assert.deepEqual(unpacked.boneWeights, input.boneWeights);
  assert.deepEqual(unpacked.vertZone, input.vertZone);
  assert.deepEqual(unpacked.vertFlags, input.vertFlags);
  assert.deepEqual(unpacked.faceZone, input.faceZone);
  assert.deepEqual(unpacked.faceMaterial, input.faceMaterial);
  assert.deepEqual(unpacked.heCrease, input.heCrease);
  assert.deepEqual(unpacked.heFlags, input.heFlags);
  assert.deepEqual(unpacked.outlineWidth, input.outlineWidth);
  assert.deepEqual(unpacked.faceNormalBlend, input.faceNormalBlend);
  assert.equal(unpacked.morphs.length, input.morphs.length);
  for (let i = 0; i < input.morphs.length; i++) {
    assert.equal(unpacked.morphs[i]!.name, input.morphs[i]!.name);
    assert.deepEqual(unpacked.morphs[i]!.deltas, input.morphs[i]!.deltas);
  }
});

test('unpackArchetype rejects bad formatVersion, truncated buffer, and hash tampering', () => {
  const { manifest, binary } = buildPlaceholderArchetype();

  assert.throws(
    () => unpackArchetype({ ...manifest, formatVersion: 2 as unknown as 1 }, binary),
    /formatVersion/,
  );

  assert.throws(
    () => unpackArchetype(manifest, binary.slice(0, binary.byteLength - 8)),
    /exceeds binary byteLength/,
  );

  assert.throws(
    () => unpackArchetype({ ...manifest, topologyHash: '0000000000000000' }, binary),
    /topologyHash mismatch/,
  );

  assert.throws(
    () => unpackArchetype({ ...manifest, tagsHash: 'ffffffffffffffff' }, binary),
    /tagsHash mismatch/,
  );
});

test('topologyHash and tagsHash are completely independent', () => {
  const { input, manifest } = buildPlaceholderArchetype();

  // Mutate tags only -> topologyHash stays identical, tagsHash changes
  const modifiedVertZone = input.vertZone.slice();
  modifiedVertZone[0] = (modifiedVertZone[0]! + 1) & 0xff;
  const { manifest: tagChanged } = packArchetype({
    ...input,
    vertZone: modifiedVertZone,
  });
  assert.equal(tagChanged.topologyHash, manifest.topologyHash);
  assert.notEqual(tagChanged.tagsHash, manifest.tagsHash);

  // Mutate creases only -> topologyHash stays identical, tagsHash changes
  const modifiedCrease = input.heCrease.slice();
  modifiedCrease[0] = 0.75;
  assert.equal(
    hashTopology(input.quads, manifest.vertCount),
    manifest.topologyHash,
  );
  assert.notEqual(
    hashTags(
      input.vertZone,
      input.vertFlags,
      input.faceZone,
      input.faceMaterial,
      modifiedCrease,
      input.heFlags,
    ),
    manifest.tagsHash,
  );

  // Mutate quad winding / connectivity -> topologyHash changes, tagsHash stays identical
  const modifiedQuads = input.quads.slice();
  const tmp = modifiedQuads[1]!;
  modifiedQuads[1] = modifiedQuads[3]!;
  modifiedQuads[3] = tmp;
  const { manifest: topoChanged } = packArchetype({
    ...input,
    quads: modifiedQuads,
  });
  assert.notEqual(topoChanged.topologyHash, manifest.topologyHash);
  assert.equal(topoChanged.tagsHash, manifest.tagsHash);

  // Mutate positions only -> neither topologyHash nor tagsHash changes
  const modifiedPos = input.positions.slice();
  modifiedPos[1] = modifiedPos[1]! + 0.05;
  const { manifest: posChanged } = packArchetype({
    ...input,
    positions: modifiedPos,
  });
  assert.equal(posChanged.topologyHash, manifest.topologyHash);
  assert.equal(posChanged.tagsHash, manifest.tagsHash);
});

test('checked-in placeholder_v1 is a closed all-quad manifold with winding-reversed X-symmetry', () => {
  const { manifest, binary } = loadCheckedInPlaceholder();
  const data = unpackArchetype(manifest, binary);

  assert.equal(manifest.id, 'placeholder_v1');
  assert.equal(manifest.version, '1.0.0');
  assert.equal(manifest.bindPose, 'a_pose');
  assert.deepEqual(data.eyePivotOffset, [0, 0, -0.014]);
  assert.ok(
    data.faceCount >= 200 && data.faceCount <= 450,
    `expected ~200-450 quads, got ${data.faceCount}`,
  );

  const heCount = data.faceCount * 4;
  const heVert = new Uint32Array(heCount);
  const heTwin = new Int32Array(heCount).fill(-1);
  const vertHe = new Int32Array(data.vertCount).fill(-1);
  const directedEdgeToHe = new Map<string, number>();

  for (let f = 0; f < data.faceCount; f++) {
    const base = f * 4;
    const v0 = data.quads[base]!;
    const v1 = data.quads[base + 1]!;
    const v2 = data.quads[base + 2]!;
    const v3 = data.quads[base + 3]!;
    assert.equal(new Set([v0, v1, v2, v3]).size, 4, `quad ${f} has duplicate vertices`);

    for (let c = 0; c < 4; c++) {
      const h = base + c;
      const u = data.quads[base + c]!;
      const v = data.quads[base + ((c + 1) & 3)]!;
      heVert[h] = u;
      if (vertHe[u] === -1) vertHe[u] = h;

      const key = `${u}->${v}`;
      assert.ok(!directedEdgeToHe.has(key), `duplicate directed edge ${key} (non-manifold)`);
      directedEdgeToHe.set(key, h);
    }
  }

  // Watertight twin check
  for (let h = 0; h < heCount; h++) {
    const u = heVert[h]!;
    const v = heVert[nextHe(h)]!;
    const twin = directedEdgeToHe.get(`${v}->${u}`);
    assert.notEqual(twin, undefined, `boundary/missing twin for edge ${u}->${v} at he ${h}`);
    heTwin[h] = twin!;
  }
  for (let h = 0; h < heCount; h++) {
    assert.equal(heTwin[heTwin[h]!]!, h, `heTwin involution failed at he ${h}`);
  }

  // Every vertex has a single connected 1-ring fan (manifold vertex check)
  const incidentCounts = new Int32Array(data.vertCount);
  for (let h = 0; h < heCount; h++) {
    incidentCounts[heVert[h]!]!++;
  }
  for (let v = 0; v < data.vertCount; v++) {
    const start = vertHe[v]!;
    assert.ok(start >= 0, `isolated vertex ${v}`);
    let cur = start;
    let steps = 0;
    do {
      assert.equal(heVert[cur], v);
      cur = heTwin[prevHe(cur)]!;
      steps++;
      assert.ok(steps <= heCount, `cycle broken at vertex ${v}`);
    } while (cur !== start);
    assert.equal(steps, incidentCounts[v], `vertex ${v} has pinched non-manifold 1-ring`);
  }

  // Euler characteristic V - E + F = 2 for closed genus-0 surface (E = 2 * F)
  const edgeCount = heCount / 2;
  assert.equal(data.vertCount - edgeCount + data.faceCount, 2, 'expected closed genus-0 Euler characteristic');

  // Signed volume > 0 confirms outward CCW winding
  let signedVol6 = 0;
  for (let f = 0; f < data.faceCount; f++) {
    const base = f * 4;
    const tris: readonly [number, number, number][] = [
      [data.quads[base]!, data.quads[base + 1]!, data.quads[base + 2]!],
      [data.quads[base]!, data.quads[base + 2]!, data.quads[base + 3]!],
    ];
    for (const [ia, ib, ic] of tris) {
      const ax = data.positions[ia * 3]!, ay = data.positions[ia * 3 + 1]!, az = data.positions[ia * 3 + 2]!;
      const bx = data.positions[ib * 3]!, by = data.positions[ib * 3 + 1]!, bz = data.positions[ib * 3 + 2]!;
      const cx = data.positions[ic * 3]!, cy = data.positions[ic * 3 + 1]!, cz = data.positions[ic * 3 + 2]!;
      signedVol6 +=
        ax * (by * cz - bz * cy) -
        ay * (bx * cz - bz * cx) +
        az * (bx * cy - by * cx);
    }
  }
  assert.ok(signedVol6 > 0, `expected positive outward volume, got ${signedVol6 / 6}`);

  // Exact X-symmetry on vertices
  const mirrorVert = new Int32Array(data.vertCount).fill(-1);
  for (let v = 0; v < data.vertCount; v++) {
    const x = data.positions[v * 3]!;
    const y = data.positions[v * 3 + 1]!;
    const z = data.positions[v * 3 + 2]!;
    if (x === 0) {
      mirrorVert[v] = v;
      assert.ok(
        (data.vertFlags[v]! & VertFlag.Centerline) !== 0,
        `centerline vertex ${v} missing VertFlag.Centerline`,
      );
      continue;
    }
    assert.equal(data.vertFlags[v]! & VertFlag.Centerline, 0, `off-center vertex ${v} has VertFlag.Centerline`);
    let found = -1;
    for (let u = 0; u < data.vertCount; u++) {
      if (
        data.positions[u * 3]! === -x &&
        data.positions[u * 3 + 1]! === y &&
        data.positions[u * 3 + 2]! === z
      ) {
        found = u;
        break;
      }
    }
    assert.ok(found >= 0, `no exact X-mirror vertex for v=${v} (${x}, ${y}, ${z})`);
    mirrorVert[v] = found;
  }
  for (let v = 0; v < data.vertCount; v++) {
    assert.equal(mirrorVert[mirrorVert[v]!]!, v);
  }

  // Winding-reversal half-edge symmetry invariant:
  //   heVert[mirrorBaseHe[h]] === mirrorVert[heVert[nextHe(h)]]
  const mirrorBaseHe = new Int32Array(heCount).fill(-1);
  for (let h = 0; h < heCount; h++) {
    const u = heVert[h]!;
    const v = heVert[nextHe(h)]!;
    const mu = mirrorVert[u]!;
    const mv = mirrorVert[v]!;
    const mh = directedEdgeToHe.get(`${mv}->${mu}`);
    assert.notEqual(mh, undefined, `missing mirror half-edge for ${u}->${v} (expected ${mv}->${mu})`);
    mirrorBaseHe[h] = mh!;
    assert.equal(heVert[mh!], mirrorVert[heVert[nextHe(h)]!]);
  }
  for (let h = 0; h < heCount; h++) {
    assert.equal(mirrorBaseHe[mirrorBaseHe[h]!]!, h);
  }
});

test('placeholder_v1 skeleton, skinning weights, UV seams, tags, and morphs', () => {
  const { manifest, binary } = loadCheckedInPlaceholder();
  const data = unpackArchetype(manifest, binary);

  // Skeleton completeness & unit-scale IBMs
  const jointNames = new Set(data.joints.map((j) => j.name));
  for (const required of [
    'Hips', 'Spine', 'Chest', 'Neck', 'Head',
    'Shoulder_L', 'UpperArm_L', 'LowerArm_L', 'Hand_L',
    'Shoulder_R', 'UpperArm_R', 'LowerArm_R', 'Hand_R',
    'UpperLeg_L', 'LowerLeg_L', 'Foot_L', 'Toe_L',
    'UpperLeg_R', 'LowerLeg_R', 'Foot_R', 'Toe_R',
  ]) {
    assert.ok(jointNames.has(required), `missing joint ${required}`);
  }

  for (const j of data.joints) {
    if (j.name === 'UpperArm_L' || j.name === 'UpperArm_R') {
      assert.ok(j.aToTRot, `${j.name} missing aToTRot`);
      const [qx, qy, qz, qw] = j.aToTRot;
      const qLen = Math.hypot(qx, qy, qz, qw);
      assert.ok(Math.abs(qLen - 1) < 1e-5, `${j.name} aToTRot not unit length: ${qLen}`);
    }
    const m = j.inverseBindMatrix;
    assert.equal(m.length, 16);
    for (const val of m) {
      assert.ok(Number.isFinite(val), `non-finite IBM value in ${j.name}`);
    }
    // Column norms of upper 3x3 must be strictly 1.0 (unit scale)
    const c0 = Math.hypot(m[0]!, m[1]!, m[2]!);
    const c1 = Math.hypot(m[4]!, m[5]!, m[6]!);
    const c2 = Math.hypot(m[8]!, m[9]!, m[10]!);
    assert.ok(Math.abs(c0 - 1) < 1e-5 && Math.abs(c1 - 1) < 1e-5 && Math.abs(c2 - 1) < 1e-5,
      `${j.name} IBM is not unit scale: [${c0}, ${c1}, ${c2}]`);
    // Applying IBM to restWorldPos must yield [0, 0, 0]
    const [wx, wy, wz] = j.restWorldPos;
    const rx = m[0]! * wx + m[4]! * wy + m[8]! * wz + m[12]!;
    const ry = m[1]! * wx + m[5]! * wy + m[9]! * wz + m[13]!;
    const rz = m[2]! * wx + m[6]! * wy + m[10]! * wz + m[14]!;
    assert.ok(Math.hypot(rx, ry, rz) < 1e-5, `${j.name} IBM * restWorldPos != 0`);
  }

  // Normalized 4-bone skinning weights
  for (let v = 0; v < data.vertCount; v++) {
    let sum = 0;
    for (let k = 0; k < 4; k++) {
      const idx = data.boneIndices[v * 4 + k]!;
      const w = data.boneWeights[v * 4 + k]!;
      assert.ok(idx < data.joints.length, `boneIndex out of range at v=${v}`);
      assert.ok(Number.isFinite(w) && w >= 0, `invalid boneWeight at v=${v}`);
      sum += w;
    }
    assert.ok(Math.abs(sum - 1) < 1e-5, `boneWeights sum=${sum} at v=${v}`);
  }

  // Non-empty UV seams (vertices with > 1 distinct corner UV)
  const uvsPerVert: Set<string>[] = Array.from({ length: data.vertCount }, () => new Set<string>());
  for (let f = 0; f < data.faceCount; f++) {
    for (let c = 0; c < 4; c++) {
      const v = data.quads[f * 4 + c]!;
      const u = data.cornerUvs[(f * 4 + c) * 2]!.toFixed(5);
      const vv = data.cornerUvs[(f * 4 + c) * 2 + 1]!.toFixed(5);
      uvsPerVert[v]!.add(`${u},${vv}`);
    }
  }
  const seamVertCount = uvsPerVert.filter((s) => s.size > 1).length;
  assert.ok(seamVertCount > 10, `expected genuine UV seams splitting vertices, got ${seamVertCount}`);

  // Zone tags & flags
  const faceMaskVerts: number[] = [];
  let jointClusterCount = 0;
  for (let v = 0; v < data.vertCount; v++) {
    if (data.vertZone[v] === ZoneId.FaceMask) {
      faceMaskVerts.push(v);
      assert.ok((data.vertFlags[v]! & VertFlag.FaceLocked) !== 0, `FaceMask vertex ${v} missing FaceLocked`);
    }
    if ((data.vertFlags[v]! & VertFlag.JointCluster) !== 0) {
      jointClusterCount++;
    }
  }
  assert.ok(faceMaskVerts.length > 0, 'expected FaceMask vertices');
  assert.ok(jointClusterCount > 0, 'expected JointCluster vertices');

  // Facial morph targets have non-zero deltas on FaceMask vertices
  assert.deepEqual(data.morphs.map((m) => m.name), ['blinkLeft', 'happy']);
  for (const morph of data.morphs) {
    let maxFaceDelta = 0;
    for (const v of faceMaskVerts) {
      const dx = morph.deltas[v * 3]!;
      const dy = morph.deltas[v * 3 + 1]!;
      const dz = morph.deltas[v * 3 + 2]!;
      maxFaceDelta = Math.max(maxFaceDelta, Math.hypot(dx, dy, dz));
    }
    assert.ok(maxFaceDelta > 1e-4, `morph ${morph.name} has zero delta on FaceMask`);
  }
});

test('tools/blender/export_archetype.py produces identical hashes and binary bytes as ArchetypeFormat.ts', () => {
  const { manifest, binary } = loadCheckedInPlaceholder();
  const jsonPath = resolve(repoRoot, 'assets', 'archetypes', 'placeholder_v1', '1.0.0', 'archetype.arch.json');
  const binPath = resolve(repoRoot, 'assets', 'archetypes', 'placeholder_v1', '1.0.0', 'archetype.arch.bin');
  const exporterDir = resolve(repoRoot, 'tools', 'blender');

  const pyScript = `
import json, struct, sys
sys.path.insert(0, ${JSON.stringify(exporterDir)})
import export_archetype as exp

m = json.loads(open(${JSON.stringify(jsonPath)}, 'r', encoding='utf-8').read())
b = open(${JSON.stringify(binPath)}, 'rb').read()

def read_arr(name, fmt):
    s = m['buffers'][name]
    cnt = s['byteLength'] // struct.calcsize('<' + fmt)
    return list(struct.unpack_from(f'<{cnt}{fmt}', b, s['byteOffset']))

quads = read_arr('quads', 'I')
positions = read_arr('positions', 'f')
corner_uvs = read_arr('cornerUvs', 'f')
bone_indices = read_arr('boneIndices', 'H')
bone_weights = read_arr('boneWeights', 'f')
vert_zone = read_arr('vertZone', 'B')
vert_flags = read_arr('vertFlags', 'B')
face_zone = read_arr('faceZone', 'B')
face_material = read_arr('faceMaterial', 'B')
he_crease = read_arr('heCrease', 'f')
he_flags = read_arr('heFlags', 'B')
outline_width = read_arr('outlineWidth', 'f')
face_normal_blend = read_arr('faceNormalBlend', 'f')
morph_flat = read_arr('morphDeltas', 'f')
stride = m['vertCount'] * 3
morphs = [(name, morph_flat[i*stride:(i+1)*stride]) for i, name in enumerate(m['morphNames'])]

py_manifest, py_bin = exp.pack_archetype_bundle(
    archetype_id=m['id'],
    version=m['version'],
    bind_pose=m['bindPose'],
    eye_pivot_offset=tuple(m['eyePivotOffset']),
    joints=m['joints'],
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
assert py_manifest['topologyHash'] == m['topologyHash'], (py_manifest['topologyHash'], m['topologyHash'])
assert py_manifest['tagsHash'] == m['tagsHash'], (py_manifest['tagsHash'], m['tagsHash'])
assert py_manifest['buffers'] == m['buffers']
assert py_bin == b
print('PYTHON_PARITY_OK')
`;

  let stdout = '';
  let lastErr: unknown;
  for (const pyBin of ['python', 'python3']) {
    try {
      stdout = execFileSync(pyBin, ['-c', pyScript], { encoding: 'utf8' });
      lastErr = undefined;
      break;
    } catch (err) {
      lastErr = err;
    }
  }
  if (lastErr !== undefined) throw lastErr;
  assert.equal(stdout.trim(), 'PYTHON_PARITY_OK');
  assert.equal(manifest.topologyHash.length, 16);
  assert.ok(binary.byteLength > 0);
});
