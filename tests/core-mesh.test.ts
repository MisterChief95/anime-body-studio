import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';

import {
  HeFlag,
  MaterialSlot,
  VertFlag,
  ZoneId,
  type JointDef,
} from '../src/core/types.ts';
import {
  vec2Add,
  vec2Cross,
  vec2Dot,
  vec2Length,
  vec2Lerp,
  vec2Normalize,
  vec2Scale,
  vec2Sub,
  vec3Add,
  vec3Cross,
  vec3Dot,
  vec3Length,
  vec3Lerp,
  vec3Normalize,
  vec3Scale,
  vec3Sub,
  vec4Add,
  vec4Dot,
  vec4Length,
  vec4Lerp,
  vec4Normalize,
  vec4Scale,
  vec4Sub,
} from '../src/core/math/vec.ts';
import {
  composeWorldMatrices,
  computeInverseBindMatrices,
  mat4FromTranslationRotationScale,
  mat4Identity,
  mat4Invert,
  mat4Multiply,
  mat4TransformDirection,
  mat4TransformPoint,
} from '../src/core/math/mat4.ts';
import {
  blendDqs4,
  dqFromRotTrans,
  quatFromAxisAngle,
  quatMultiply,
  quatNormalize,
  quatRotateVec3,
  quatSlerp,
  transformPointDqs,
} from '../src/core/math/dualquat.ts';
import {
  computeTagsHash,
  computeTopologyHash,
  sha256Hex,
} from '../src/core/mesh/TopologyTags.ts';
import {
  buildQuadMesh,
  faceOf,
  nextHe,
  oppHe,
  prevHe,
  slotOf,
  validateQuadMeshInvariants,
  walkEdgeRing,
  walkVertexOneRing,
} from '../src/core/mesh/QuadMesh.ts';
import { buildRenderVertexTable } from '../src/core/mesh/RenderVertexTable.ts';
import { triangulateQuadMesh } from '../src/core/mesh/Triangulate.ts';
import {
  computeRenderGeometryAttributes,
  computeVertexNormals,
  octDecode,
  octEncode,
} from '../src/core/mesh/Normals.ts';

function assertNear(actual: number, expected: number, eps = 1e-5, msg?: string): void {
  assert.ok(
    Math.abs(actual - expected) <= eps,
    `${msg ? msg + ': ' : ''}expected ${expected}, got ${actual} (diff=${Math.abs(actual - expected)})`,
  );
}

/**
 * Builds a symmetric closed quad box centered on X=0:
 * x in [-1, +1], y in [0, 2], z in [-1, +1].
 * Faces use per-face [0,1]^2 UVs (UV seams on every box edge).
 */
function makeSymmetricClosedBox(hardCrease = false) {
  const positions = new Float32Array([
    -1, 0, -1, // 0: L B Back
    1, 0, -1,  // 1: R B Back
    1, 0, 1,   // 2: R B Front
    -1, 0, 1,  // 3: L B Front
    -1, 2, -1, // 4: L T Back
    1, 2, -1,  // 5: R T Back
    1, 2, 1,   // 6: R T Front
    -1, 2, 1,  // 7: L T Front
  ]);

  // 6 outward CCW quads
  const quads = new Uint32Array([
    3, 2, 6, 7, // 0: Front (+Z)
    1, 0, 4, 5, // 1: Back (-Z)
    2, 1, 5, 6, // 2: Right (+X)
    0, 3, 7, 4, // 3: Left (-X)
    7, 6, 5, 4, // 4: Top (+Y)
    0, 1, 2, 3, // 5: Bottom (-Y)
  ]);

  const faceCount = 6;
  const vertCount = 8;
  const heCount = faceCount * 4;
  const cornerUvs = new Float32Array(heCount * 2);
  for (let f = 0; f < faceCount; f++) {
    const o = f * 8;
    // Different UVs across adjacent faces create UV seams along box edges
    const uShift = f * 0.25;
    cornerUvs[o + 0] = uShift; cornerUvs[o + 1] = 0;
    cornerUvs[o + 2] = uShift + 0.2; cornerUvs[o + 3] = 0;
    cornerUvs[o + 4] = uShift + 0.2; cornerUvs[o + 5] = 1;
    cornerUvs[o + 6] = uShift; cornerUvs[o + 7] = 1;
  }

  const boneIndices = new Uint16Array(vertCount * 4);
  const boneWeights = new Float32Array(vertCount * 4);
  for (let v = 0; v < vertCount; v++) {
    boneWeights[v * 4] = 1;
  }

  const vertZone = new Uint8Array(vertCount).fill(ZoneId.Torso);
  const vertFlags = new Uint8Array(vertCount).fill(VertFlag.None);
  const faceZone = new Uint8Array(faceCount).fill(ZoneId.Torso);
  const faceMaterial = new Uint8Array(faceCount).fill(MaterialSlot.Body);
  const heCrease = new Float32Array(heCount).fill(hardCrease ? 1.0 : 0.0);
  const heFlags = new Uint8Array(heCount).fill(HeFlag.UvSeam);
  const outlineWidth = new Float32Array(vertCount).fill(0.5);
  const faceNormalBlend = new Float32Array(vertCount).fill(0.0);

  return buildQuadMesh({
    positions,
    quads,
    cornerUvs,
    boneIndices,
    boneWeights,
    vertZone,
    vertFlags,
    faceZone,
    faceMaterial,
    heCrease,
    heFlags,
    outlineWidth,
    faceNormalBlend,
  });
}

/**
 * Builds an open symmetric 2x3 quad grid/strip across X=0:
 * Columns at x = [-1, 0, +1], Rows at y = [0, 1, 2, 3] (z = 0, slight curvature in Z for non-flat normals).
 * Left column (x in [-1, 0]) and Right column (x in [0, +1]) have a UV seam along the centerline x=0!
 */
function makeSymmetricOpenStripWithUvSeam() {
  // 3 columns x 4 rows = 12 vertices
  const positions = new Float32Array(12 * 3);
  for (let r = 0; r < 4; r++) {
    const y = r;
    const zCenter = 0.2;
    const zSide = 0.0;
    // Left (col 0): x = -1
    const vL = r * 3 + 0;
    positions[vL * 3] = -1; positions[vL * 3 + 1] = y; positions[vL * 3 + 2] = zSide;
    // Centerline (col 1): x = 0
    const vC = r * 3 + 1;
    positions[vC * 3] = 0; positions[vC * 3 + 1] = y; positions[vC * 3 + 2] = zCenter;
    // Right (col 2): x = +1
    const vR = r * 3 + 2;
    positions[vR * 3] = 1; positions[vR * 3 + 1] = y; positions[vR * 3 + 2] = zSide;
  }

  // 2 columns x 3 rows = 6 quads
  // Left column quads: 0, 2, 4
  // Right column quads: 1, 3, 5
  const quads = new Uint32Array([
    0, 1, 4, 3,   // 0: row 0 Left
    1, 2, 5, 4,   // 1: row 0 Right
    3, 4, 7, 6,   // 2: row 1 Left
    4, 5, 8, 7,   // 3: row 1 Right
    6, 7, 10, 9,  // 4: row 2 Left
    7, 8, 11, 10, // 5: row 2 Right
  ]);

  const vertCount = 12;
  const faceCount = 6;
  const heCount = faceCount * 4;
  const cornerUvs = new Float32Array(heCount * 2);

  for (let r = 0; r < 3; r++) {
    // Left quad (2*r): U in [0.0, 0.4], V in [r/3, (r+1)/3]
    const fL = r * 2;
    const oL = fL * 8;
    const v0 = r / 3;
    const v1 = (r + 1) / 3;
    cornerUvs[oL + 0] = 0.0; cornerUvs[oL + 1] = v0;
    cornerUvs[oL + 2] = 0.4; cornerUvs[oL + 3] = v0;
    cornerUvs[oL + 4] = 0.4; cornerUvs[oL + 5] = v1;
    cornerUvs[oL + 6] = 0.0; cornerUvs[oL + 7] = v1;

    // Right quad (2*r + 1): UV seam at centerline! U in [0.6, 1.0], V in [r/3, (r+1)/3]
    const fR = r * 2 + 1;
    const oR = fR * 8;
    cornerUvs[oR + 0] = 0.6; cornerUvs[oR + 1] = v0;
    cornerUvs[oR + 2] = 1.0; cornerUvs[oR + 3] = v0;
    cornerUvs[oR + 4] = 1.0; cornerUvs[oR + 5] = v1;
    cornerUvs[oR + 6] = 0.6; cornerUvs[oR + 7] = v1;
  }

  const boneIndices = new Uint16Array(vertCount * 4);
  const boneWeights = new Float32Array(vertCount * 4);
  for (let v = 0; v < vertCount; v++) boneWeights[v * 4] = 1;

  return buildQuadMesh({
    positions,
    quads,
    cornerUvs,
    boneIndices,
    boneWeights,
    vertZone: new Uint8Array(vertCount).fill(ZoneId.Torso),
    vertFlags: new Uint8Array(vertCount).fill(VertFlag.None),
    faceZone: new Uint8Array(faceCount).fill(ZoneId.Torso),
    faceMaterial: new Uint8Array(faceCount).fill(MaterialSlot.Body),
    heCrease: new Float32Array(heCount).fill(0),
    heFlags: new Uint8Array(heCount).fill(0),
    outlineWidth: new Float32Array(vertCount).fill(0.75),
    faceNormalBlend: new Float32Array(vertCount).fill(0),
  });
}

// ============================================================================
// 1. Math Tests (vec, mat4, dualquat)
// ============================================================================

test('vec.ts: Vec2/Vec3/Vec4 operations on Float32Array slices and tuples', () => {
  const a3 = new Float32Array([1, 2, 3]);
  const b3: [number, number, number] = [4, 5, 6];
  const out3 = new Float32Array(3);

  assert.deepEqual(vec3Add(a3, b3, out3), [5, 7, 9]);
  assert.deepEqual(Array.from(out3), [5, 7, 9]);
  assert.deepEqual(vec3Sub(b3, a3), [3, 3, 3]);
  assert.deepEqual(vec3Scale(a3, 2), [2, 4, 6]);
  assert.equal(vec3Dot(a3, b3), 32);
  assert.deepEqual(vec3Cross([1, 0, 0], [0, 1, 0]), [0, 0, 1]);
  assertNear(vec3Length([3, 4, 0]), 5);
  assert.deepEqual(vec3Normalize([0, 3, 4]), [0, 0.6, 0.8]);
  assert.deepEqual(vec3Normalize([0, 0, 0]), [0, 0, 0]);
  assert.deepEqual(vec3Lerp([0, 0, 0], [10, 20, 30], 0.5), [5, 10, 15]);

  assert.deepEqual(vec2Add([1, 2], [3, 4]), [4, 6]);
  assert.deepEqual(vec2Sub([5, 4], [1, 2]), [4, 2]);
  assert.deepEqual(vec2Scale([2, -3], 3), [6, -9]);
  assert.equal(vec2Dot([1, 2], [3, 4]), 11);
  assert.equal(vec2Cross([1, 0], [0, 1]), 1);
  assertNear(vec2Length([3, 4]), 5);
  assert.deepEqual(vec2Normalize([3, 4]), [0.6, 0.8]);
  assert.deepEqual(vec2Lerp([0, 0], [2, 4], 0.25), [0.5, 1]);

  assert.deepEqual(vec4Add([1, 2, 3, 4], [4, 3, 2, 1]), [5, 5, 5, 5]);
  assert.deepEqual(vec4Sub([4, 3, 2, 1], [1, 2, 3, 4]), [3, 1, -1, -3]);
  assert.deepEqual(vec4Scale([1, 2, 3, 4], 0.5), [0.5, 1, 1.5, 2]);
  assert.equal(vec4Dot([1, 2, 3, 4], [1, 0, -1, 2]), 6);
  assertNear(vec4Length([1, 2, 2, 4]), 5);
  assert.deepEqual(vec4Normalize([0, 0, 3, 4]), [0, 0, 0.6, 0.8]);
  assert.deepEqual(vec4Lerp([0, 0, 0, 0], [4, 8, 12, 16], 0.25), [1, 2, 3, 4]);
});

test('mat4.ts: invert, transformPoint/Direction, and scale-free IBMs', () => {
  const q = quatFromAxisAngle([0, 1, 0], Math.PI / 2);
  const m = mat4FromTranslationRotationScale([2, 3, 4], q, [1, 1, 1]);
  const inv = mat4Invert(m);
  assert.ok(inv !== null);

  const prod = mat4Multiply(m, inv);
  const id = mat4Identity();
  for (let i = 0; i < 16; i++) {
    assertNear(prod[i], id[i], 1e-5, `m*inv[${i}]`);
  }

  // Transform point [1, 0, 0] -> rotated 90deg around Y -> [0, 0, -1], + [2, 3, 4] = [2, 3, 3]
  const tp = mat4TransformPoint(m, [1, 0, 0]);
  assertNear(tp[0], 2, 1e-5);
  assertNear(tp[1], 3, 1e-5);
  assertNear(tp[2], 3, 1e-5);

  const td = mat4TransformDirection(m, [1, 0, 0]);
  assertNear(td[0], 0, 1e-5);
  assertNear(td[1], 0, 1e-5);
  assertNear(td[2], -1, 1e-5);

  // Round-trip point through inverse
  const back = mat4TransformPoint(inv, tp);
  assertNear(back[0], 1, 1e-5);
  assertNear(back[1], 0, 1e-5);
  assertNear(back[2], 0, 1e-5);

  // Singular matrix returns null
  const singular = new Float32Array(16);
  assert.equal(mat4Invert(singular), null);

  // Joint hierarchy with non-unit quaternion input -> unit-scale IBMs
  const qChild = quatFromAxisAngle([0, 0, 1], Math.PI / 4);
  const joints: JointDef[] = [
    {
      name: 'root',
      parentIndex: -1,
      restLocalPos: [0, 1, 0],
      restLocalRot: [0, 0, 0, 1],
      restWorldPos: [0, 1, 0],
      inverseBindMatrix: [],
    },
    {
      name: 'child',
      parentIndex: 0,
      restLocalPos: [0.5, 0, 0],
      restLocalRot: [qChild[0] * 3, qChild[1] * 3, qChild[2] * 3, qChild[3] * 3],
      restWorldPos: [0.5, 1, 0],
      inverseBindMatrix: [],
    },
  ];

  const worlds = composeWorldMatrices(joints);
  const ibms = computeInverseBindMatrices(joints);

  for (let j = 0; j < joints.length; j++) {
    const w = worlds.subarray(j * 16, j * 16 + 16);
    const ibm = ibms.subarray(j * 16, j * 16 + 16);
    // Verify strictly unit scale on all 3 basis columns of both world and IBM
    for (let col = 0; col < 3; col++) {
      const wColLen = Math.hypot(w[col * 4], w[col * 4 + 1], w[col * 4 + 2]);
      const ibmColLen = Math.hypot(ibm[col * 4], ibm[col * 4 + 1], ibm[col * 4 + 2]);
      assertNear(wColLen, 1, 1e-5, `world col ${col}`);
      assertNear(ibmColLen, 1, 1e-5, `ibm col ${col}`);
    }
    const checkId = mat4Multiply(w, ibm);
    for (let i = 0; i < 16; i++) {
      assertNear(checkId[i], id[i], 1e-5);
    }
  }
});

test('dualquat.ts: quaternion ops and rigid dual-quaternion accuracy vs mat4', () => {
  const q1 = quatFromAxisAngle([0, 1, 0], Math.PI / 2);
  const q2 = quatFromAxisAngle([1, 0, 0], Math.PI / 2);
  const q12 = quatMultiply(q1, q2);
  const qNorm = quatNormalize([0, 0, 0, 0]);
  assert.deepEqual(Array.from(qNorm), [0, 0, 0, 1]);

  const v = [1, 2, 3];
  const rv = quatRotateVec3(q12, v);
  const m12 = mat4FromTranslationRotationScale([0, 0, 0], q12, [1, 1, 1]);
  const mv = mat4TransformPoint(m12, v);
  assertNear(rv[0], mv[0], 1e-5);
  assertNear(rv[1], mv[1], 1e-5);
  assertNear(rv[2], mv[2], 1e-5);

  // Slerp midpoint between 0 and 90 deg around Z
  const qId = [0, 0, 0, 1];
  const qZ90 = quatFromAxisAngle([0, 0, 1], Math.PI / 2);
  const qMid = quatSlerp(qId, qZ90, 0.5);
  const rMid = quatRotateVec3(qMid, [1, 0, 0]);
  assertNear(rMid[0], Math.SQRT1_2, 1e-5);
  assertNear(rMid[1], Math.SQRT1_2, 1e-5);
  assertNear(rMid[2], 0, 1e-5);

  // Dual quaternion rigid transform matches mat4
  const trans = [1.5, -2.25, 3.75];
  const dq = dqFromRotTrans(q12, trans);
  const mat = mat4FromTranslationRotationScale(trans, q12, [1, 1, 1]);
  const pDq = transformPointDqs(dq, v);
  const pMat = mat4TransformPoint(mat, v);
  assertNear(pDq[0], pMat[0], 1e-5);
  assertNear(pDq[1], pMat[1], 1e-5);
  assertNear(pDq[2], pMat[2], 1e-5);

  // blendDqs4 with opposite-hemisphere quaternion signs still blends smoothly (ScLERP around pivot (1,1,0))
  const dq0 = dqFromRotTrans(qId, [0, 0, 0]);
  const dq1 = dqFromRotTrans([-qZ90[0], -qZ90[1], -qZ90[2], -qZ90[3]], [2, 0, 0]);
  const palette = new Float32Array(16);
  palette.set(dq0, 0);
  palette.set(dq1, 8);
  const blended = blendDqs4(palette, [0, 1, 0, 0], [0.5, 0.5, 0, 0], 0);
  const pBlend = transformPointDqs(blended, [1, 0, 0]);
  assert.ok(Number.isFinite(pBlend[0]) && Number.isFinite(pBlend[1]) && Number.isFinite(pBlend[2]));
  assertNear(pBlend[0], 1 + Math.SQRT1_2, 1e-4);
  assertNear(pBlend[1], 1 - Math.SQRT1_2, 1e-4);
  assertNear(pBlend[2], 0, 1e-4);

  // Pure rotation blend (0 and 90 deg around Z with opposite hemisphere signs)
  const dqRot1 = dqFromRotTrans([-qZ90[0], -qZ90[1], -qZ90[2], -qZ90[3]], [0, 0, 0]);
  palette.set(dqRot1, 8);
  const blendedRot = blendDqs4(palette, [0, 1, 0, 0], [0.5, 0.5, 0, 0], 0);
  const pBlendRot = transformPointDqs(blendedRot, [1, 0, 0]);
  assertNear(pBlendRot[0], Math.SQRT1_2, 1e-4);
  assertNear(pBlendRot[1], Math.SQRT1_2, 1e-4);
  assertNear(pBlendRot[2], 0, 1e-4);
});

// ============================================================================
// 2. TopologyTags Tests
// ============================================================================

test('TopologyTags.ts: pure-TS SHA-256 matches Node crypto and separates topologyHash vs tagsHash', () => {
  const sample = new Uint8Array([1, 2, 3, 4, 5, 42, 255]);
  const expectedSha = createHash('sha256').update(sample).digest('hex');
  assert.equal(sha256Hex(sample), expectedSha);

  const quads = new Uint32Array([0, 1, 2, 3, 1, 4, 5, 2]);
  const vertZone = new Uint8Array([ZoneId.Torso, ZoneId.Torso, ZoneId.Torso, ZoneId.Torso, ZoneId.BustL, ZoneId.BustL]);
  const vertFlags = new Uint8Array(6).fill(VertFlag.None);
  const faceZone = new Uint8Array([ZoneId.Torso, ZoneId.BustL]);
  const faceMaterial = new Uint8Array([MaterialSlot.Body, MaterialSlot.Body]);
  const heCrease = new Float32Array(8).fill(0);
  const heFlags = new Uint8Array(8).fill(0);

  const topo1 = computeTopologyHash(6, quads);
  const tags1 = computeTagsHash(vertZone, vertFlags, faceZone, faceMaterial, heCrease, heFlags);
  assert.ok(topo1.startsWith('sha256:') && topo1.length === 7 + 64);
  assert.ok(tags1.startsWith('sha256:') && tags1.length === 7 + 64);

  // Retagging a vertex zone changes tagsHash while keeping topologyHash identical
  const vertZone2 = new Uint8Array(vertZone);
  vertZone2[0] = ZoneId.Neck;
  const topo2 = computeTopologyHash(6, quads);
  const tags2 = computeTagsHash(vertZone2, vertFlags, faceZone, faceMaterial, heCrease, heFlags);
  assert.equal(topo2, topo1);
  assert.notEqual(tags2, tags1);

  // Changing a crease changes tagsHash while keeping topologyHash identical
  const heCrease2 = new Float32Array(heCrease);
  heCrease2[2] = 0.8;
  const tags3 = computeTagsHash(vertZone, vertFlags, faceZone, faceMaterial, heCrease2, heFlags);
  assert.notEqual(tags3, tags1);

  // Changing quad connectivity changes topologyHash while keeping tagsHash identical
  const quads2 = new Uint32Array([0, 1, 2, 3, 1, 4, 2, 5]);
  const topo3 = computeTopologyHash(6, quads2);
  assert.notEqual(topo3, topo1);
});

// ============================================================================
// 3. QuadMesh, Mirror Invariants, Ring Walks, One-Ring Walks
// ============================================================================

test('QuadMesh.ts: symmetric closed box passes all invariants & winding-reversal mirrorBaseHe', () => {
  const mesh = makeSymmetricClosedBox(false);
  const res = validateQuadMeshInvariants(mesh);
  assert.equal(res.ok, true, res.errors.join('; '));

  // All 24 half-edges in closed box must have valid twins and involution
  for (let h = 0; h < mesh.faceCount * 4; h++) {
    const t = mesh.heTwin[h];
    assert.ok(t >= 0, `expected interior twin for he ${h}`);
    assert.equal(mesh.heTwin[t], h);

    // Explicit winding-reversal invariant check:
    // heVert[mirrorBaseHe[h]] === mirrorVert[heVert[nextHe(h)]]
    const mh = mesh.mirrorBaseHe[h];
    assert.ok(mh >= 0, `expected valid mirrorBaseHe for he ${h}`);
    assert.equal(mesh.heVert[mh], mesh.mirrorVert[mesh.heVert[nextHe(h)]]);
  }

  // Closed edge ring walk on box visits 4 quads
  const ring = walkEdgeRing(mesh, 0);
  assert.equal(ring.length, 4);
  assert.equal(new Set(ring.map((h) => faceOf(h))).size, 4);

  // Vertex 1-ring walk around box corner visits 3 outgoing half-edges
  const oneRing = walkVertexOneRing(mesh, 0);
  assert.equal(oneRing.length, 3);
  for (const h of oneRing) {
    assert.equal(mesh.heVert[h], 0);
  }
});

test('QuadMesh.ts: open symmetric strip with UV seams, boundary vertHe preference, bidirectional ring walk', () => {
  const mesh = makeSymmetricOpenStripWithUvSeam();
  const res = validateQuadMeshInvariants(mesh);
  assert.equal(res.ok, true, res.errors.join('; '));

  // Centerline vertices (col 1: 1, 4, 7, 10) must strictly have mirrorVert[v] === v
  for (const v of [1, 4, 7, 10]) {
    assert.equal(mesh.mirrorVert[v], v);
  }
  // Left/Right pairs must mirror each other
  for (const [vL, vR] of [[0, 2], [3, 5], [6, 8], [9, 11]]) {
    assert.equal(mesh.mirrorVert[vL], vR);
    assert.equal(mesh.mirrorVert[vR], vL);
  }

  // Boundary vertices must prefer a boundary outgoing half-edge in vertHe
  for (const bv of [0, 1, 2, 3, 5, 6, 8, 9, 10, 11]) {
    const vh = mesh.vertHe[bv];
    assert.equal(mesh.heTwin[vh], -1, `boundary vertex ${bv} vertHe=${vh} should have heTwin=-1`);
  }

  // Interior centerline vertices (4 and 7) have full 4-quad 1-ring
  const ring4 = walkVertexOneRing(mesh, 4);
  assert.equal(ring4.length, 4);
  assert.equal(new Set(ring4.map((h) => faceOf(h))).size, 4);

  // Boundary centerline vertex 1 has 2-quad 1-ring (even if vertHe is manually shifted!)
  const ring1 = walkVertexOneRing(mesh, 1);
  assert.equal(ring1.length, 2);
  const savedVertHe = mesh.vertHe[1];
  // Force vertHe[1] to the non-boundary outgoing half-edge to verify backward 1-ring recovery
  const nonBoundaryOut = ring1.find((h) => mesh.heTwin[h] !== -1);
  assert.ok(nonBoundaryOut !== undefined);
  mesh.vertHe[1] = nonBoundaryOut;
  const ring1Recovered = walkVertexOneRing(mesh, 1);
  assert.equal(ring1Recovered.length, 2);
  assert.deepEqual(new Set(ring1Recovered), new Set(ring1));
  mesh.vertHe[1] = savedVertHe;

  // Open strip bidirectional walkEdgeRing:
  // Left column strip has 3 quads (faces 0, 2, 4).
  // Bottom edge of face 0 is he=0; bottom edge of face 2 is he=8 (interior!); bottom edge of face 4 is he=16 (interior!).
  const fromBottom = walkEdgeRing(mesh, 0);
  const fromMiddle = walkEdgeRing(mesh, 8);
  const fromTop = walkEdgeRing(mesh, 16);
  assert.deepEqual(fromBottom.map(faceOf), [0, 2, 4]);
  assert.deepEqual(fromMiddle.map(faceOf), [0, 2, 4]);
  assert.deepEqual(fromTop.map(faceOf), [0, 2, 4]);

  // Walking horizontally across row 1 (faces 2 and 3):
  // Left boundary edge of face 2 is he=11 (slot 3: 6->3), whose oppHe is slot 1 (4->7) shared with face 3!
  const horizFromMiddle = walkEdgeRing(mesh, 15); // slot 3 of face 3 (interior shared edge)
  assert.equal(horizFromMiddle.length, 2);
  assert.deepEqual(horizFromMiddle.map(faceOf), [2, 3]);

  // Verify baseFaceId, baseU, baseV for vertex 4 (lowest incident quad is face 0, at corner slot 2)
  assert.equal(mesh.baseFaceId[4], 0);
  assert.equal(mesh.baseU[4], 1);
  assert.equal(mesh.baseV[4], 1);
});

test('QuadMesh.ts: broken mirrorBaseHe corner-mapping, asymmetric verts, and broken invariants fail validation', () => {
  const mesh = makeSymmetricOpenStripWithUvSeam();

  // Break mirrorBaseHe winding-reversal rule by swapping two corners
  const brokenMirror = new Int32Array(mesh.mirrorBaseHe);
  const orig = brokenMirror[0];
  brokenMirror[0] = nextHe(orig);
  mesh.mirrorBaseHe = brokenMirror;

  const failMirror = validateQuadMeshInvariants(mesh);
  assert.equal(failMirror.ok, false);
  assert.ok(failMirror.errors.some((e) => e.includes('winding-reversal')));

  // Fix mirrorBaseHe back, then test asymmetric vertex sentinel (-1)
  const cleanMesh = makeSymmetricOpenStripWithUvSeam();
  assert.equal(validateQuadMeshInvariants(cleanMesh).ok, true);

  // Add an unmatched off-centerline quad on one side only
  const asymMesh = buildQuadMesh({
    positions: new Float32Array([
      0, 0, 0, // 0: centerline
      1, 0, 0, // 1: +X unmatched
      1, 1, 0, // 2: +X unmatched
      0, 1, 0, // 3: centerline
    ]),
    quads: new Uint32Array([0, 1, 2, 3]),
    cornerUvs: new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]),
    boneIndices: new Uint16Array(16),
    boneWeights: new Float32Array([
      1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
    ]),
    vertZone: new Uint8Array(4),
    vertFlags: new Uint8Array(4),
    faceZone: new Uint8Array(1),
    faceMaterial: new Uint8Array(1),
    heCrease: new Float32Array(4),
    heFlags: new Uint8Array(4),
    outlineWidth: new Float32Array(4),
    faceNormalBlend: new Float32Array(4),
  });
  assert.equal(asymMesh.mirrorVert[0], 0);
  assert.equal(asymMesh.mirrorVert[3], 3);
  assert.equal(asymMesh.mirrorVert[1], -1);
  assert.equal(asymMesh.mirrorVert[2], -1);
  assert.equal(validateQuadMeshInvariants(asymMesh).ok, true);

  // Break bone weight normalization
  asymMesh.boneWeights[0] = 0.2;
  const failWeight = validateQuadMeshInvariants(asymMesh);
  assert.equal(failWeight.ok, false);
  assert.ok(failWeight.errors.some((e) => e.includes('boneWeights')));
});

// ============================================================================
// 4. RenderVertexTable, Triangulate, Normals & Tangent-Space Outlines
// ============================================================================

test('RenderVertexTable.ts: splits UV-seam & hard-crease vertices while merging smooth shared interior vertices', () => {
  const strip = makeSymmetricOpenStripWithUvSeam();
  const table = buildRenderVertexTable(strip);

  // Original strip has 12 meshVerts:
  // - 4 left verts (0,3,6,9) -> 1 renderVert each = 4
  // - 4 right verts (2,5,8,11) -> 1 renderVert each = 4
  // - 4 centerline verts (1,4,7,10) sit on the UV seam (U=0.4 left vs U=0.6 right) -> split into 2 each = 8
  // Total = 16 renderVerts!
  assert.equal(table.renderVertCount, 16);

  // Also test merging interior vertex when UVs match on both sides
  const mergedStrip = makeSymmetricOpenStripWithUvSeam();
  // Make centerline UVs match (0.5) on both left & right quads
  for (let r = 0; r < 3; r++) {
    const fL = r * 2;
    const fR = r * 2 + 1;
    mergedStrip.heUv[fL * 8 + 2] = 0.5;
    mergedStrip.heUv[fL * 8 + 4] = 0.5;
    mergedStrip.heUv[fR * 8 + 0] = 0.5;
    mergedStrip.heUv[fR * 8 + 6] = 0.5;
  }
  const mergedTable = buildRenderVertexTable(mergedStrip);
  assert.equal(mergedTable.renderVertCount, 12);

  // Now add a hard crease (> 0.5) along the horizontal edge between row 0 and row 1 (faces 0/1 and 2/3)
  // Top edge of face 0 is slot 2 (he=2), twin is bottom edge of face 2 (he=8)
  mergedStrip.heCrease[2] = 0.9;
  mergedStrip.heCrease[mergedStrip.heTwin[2]] = 0.9;
  // Top edge of face 1 is slot 2 (he=6), twin is bottom edge of face 3 (he=12)
  mergedStrip.heCrease[6] = 0.9;
  mergedStrip.heCrease[mergedStrip.heTwin[6]] = 0.9;
  const creasedTable = buildRenderVertexTable(mergedStrip);
  // Vertices 3, 4, 5 along the creased row split into 2 each -> 12 + 3 = 15 renderVerts
  assert.equal(creasedTable.renderVertCount, 15);
});

test('Triangulate.ts: deterministic mirror-consistent triangulation across mirrorBaseHe', () => {
  const strip = makeSymmetricOpenStripWithUvSeam();
  const table = buildRenderVertexTable(strip);
  const indices = triangulateQuadMesh(strip, table);

  assert.equal(indices.length, strip.faceCount * 6);

  // Verify every quad's diagonal is symmetrically mirrored between left and right faces
  for (let r = 0; r < 3; r++) {
    const fL = r * 2;
    const fR = r * 2 + 1;

    // Collect the two triangles (as sets of mirrored meshVerts) for fL and fR
    const trisL = [
      [
        table.renderToMeshVert[indices[fL * 6 + 0]],
        table.renderToMeshVert[indices[fL * 6 + 1]],
        table.renderToMeshVert[indices[fL * 6 + 2]],
      ],
      [
        table.renderToMeshVert[indices[fL * 6 + 3]],
        table.renderToMeshVert[indices[fL * 6 + 4]],
        table.renderToMeshVert[indices[fL * 6 + 5]],
      ],
    ];
    const trisR = [
      [
        table.renderToMeshVert[indices[fR * 6 + 0]],
        table.renderToMeshVert[indices[fR * 6 + 1]],
        table.renderToMeshVert[indices[fR * 6 + 2]],
      ],
      [
        table.renderToMeshVert[indices[fR * 6 + 3]],
        table.renderToMeshVert[indices[fR * 6 + 4]],
        table.renderToMeshVert[indices[fR * 6 + 5]],
      ],
    ];

    const mirroredTrisL = trisL.map((tri) =>
      tri.map((v) => strip.mirrorVert[v]).sort((a, b) => a - b).join(','),
    ).sort();
    const sortedTrisR = trisR.map((tri) =>
      [...tri].sort((a, b) => a - b).join(','),
    ).sort();

    assert.deepEqual(mirroredTrisL, sortedTrisR, `Row ${r} left/right triangulation not mirrored`);
  }
});

test('Normals.ts: octEncode/octDecode accuracy (< 1e-4), UV-seam outline continuity, and flipOutlineV polarity', () => {
  const dirs: [number, number, number][] = [
    [0, 0, 1],
    [0, 0, -1],
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [1, 2, 3],
    [-1, 2, -3],
    [0.1, -0.9, -0.4],
    [-0.7, -0.3, -0.6],
    [0.0, 0.70710678, -0.70710678],
  ];

  for (const [x, y, z] of dirs) {
    const len = Math.hypot(x, y, z);
    const nx = x / len, ny = y / len, nz = z / len;
    const [ox, oy] = octEncode(nx, ny, nz);
    assert.ok(ox >= 0 && ox <= 1 && oy >= 0 && oy <= 1);
    const [dx, dy, dz] = octDecode(ox, oy, false);
    assertNear(dx, nx, 1e-4);
    assertNear(dy, ny, 1e-4);
    assertNear(dz, nz, 1e-4);

    // Verify flipOutlineV round-trip polarity
    const flippedOy = 1 - oy;
    const [fx, fy, fz] = octDecode(ox, flippedOy, true);
    assertNear(fx, nx, 1e-4);
    assertNear(fy, ny, 1e-4);
    assertNear(fz, nz, 1e-4);
  }

  // Test on a hard-creased closed box with UV seams on every edge:
  // Each box corner splits into 3 renderVerts (different shading normals + UVs),
  // yet reconstructing the outline normal from tangent-space outlineOct must yield
  // the EXACT same smoothed world-space outline normal across all 3 split renderVerts!
  const box = makeSymmetricClosedBox(true);
  computeVertexNormals(box);
  const boxTable = buildRenderVertexTable(box);
  assert.equal(boxTable.renderVertCount, 24);
  const boxIndices = triangulateQuadMesh(box, boxTable);

  const attrsNoFlip = computeRenderGeometryAttributes(box, boxTable, boxIndices, false);
  const attrsFlipped = computeRenderGeometryAttributes(box, boxTable, boxIndices, true);

  // Group renderVerts by meshVert and check world-space outline normal reconstruction
  for (let mv = 0; mv < box.vertCount; mv++) {
    const expectedWorldOutline = [
      box.normal[mv * 3],
      box.normal[mv * 3 + 1],
      box.normal[mv * 3 + 2],
    ];

    const rvs: number[] = [];
    for (let rv = 0; rv < boxTable.renderVertCount; rv++) {
      if (boxTable.renderToMeshVert[rv] === mv) rvs.push(rv);
    }
    assert.equal(rvs.length, 3);

    for (const rv of rvs) {
      const nx = attrsNoFlip.normals[rv * 3];
      const ny = attrsNoFlip.normals[rv * 3 + 1];
      const nz = attrsNoFlip.normals[rv * 3 + 2];

      const tx = attrsNoFlip.tangents[rv * 4];
      const ty = attrsNoFlip.tangents[rv * 4 + 1];
      const tz = attrsNoFlip.tangents[rv * 4 + 2];
      const tw = attrsNoFlip.tangents[rv * 4 + 3];

      const bx = (ny * tz - nz * ty) * tw;
      const by = (nz * tx - nx * tz) * tw;
      const bz = (nx * ty - ny * tx) * tw;

      const ox = attrsNoFlip.outlineOct[rv * 2];
      const oy = attrsNoFlip.outlineOct[rv * 2 + 1];
      const [tsX, tsY, tsZ] = octDecode(ox, oy, false);

      // Reconstruct world-space outline normal: T*tsX + B*tsY + N*tsZ
      const wx = tx * tsX + bx * tsY + nx * tsZ;
      const wy = ty * tsX + by * tsY + ny * tsZ;
      const wz = tz * tsX + bz * tsY + nz * tsZ;

      assertNear(wx, expectedWorldOutline[0], 1e-4, `mv=${mv} rv=${rv} wx`);
      assertNear(wy, expectedWorldOutline[1], 1e-4, `mv=${mv} rv=${rv} wy`);
      assertNear(wz, expectedWorldOutline[2], 1e-4, `mv=${mv} rv=${rv} wz`);

      // Verify flipOutlineV polarity round-trip
      const oxF = attrsFlipped.outlineOct[rv * 2];
      const oyF = attrsFlipped.outlineOct[rv * 2 + 1];
      assertNear(oxF, ox, 1e-6);
      assertNear(oyF, 1 - oy, 1e-6);

      const [tsXF, tsYF, tsZF] = octDecode(oxF, oyF, true);
      assertNear(tsXF, tsX, 1e-5);
      assertNear(tsYF, tsY, 1e-5);
      assertNear(tsZF, tsZ, 1e-5);
    }
  }

  // Verify UV-seam continuity on the open strip too (curved strip across centerline UV seam)
  const strip = makeSymmetricOpenStripWithUvSeam();
  const stripTable = buildRenderVertexTable(strip);
  const stripIndices = triangulateQuadMesh(strip, stripTable);
  const stripAttrs = computeRenderGeometryAttributes(strip, stripTable, stripIndices, false);

  for (const centerMv of [1, 4, 7, 10]) {
    const pair: number[] = [];
    for (let rv = 0; rv < stripTable.renderVertCount; rv++) {
      if (stripTable.renderToMeshVert[rv] === centerMv) pair.push(rv);
    }
    assert.equal(pair.length, 2);

    const reconstructed = pair.map((rv) => {
      const nx = stripAttrs.normals[rv * 3];
      const ny = stripAttrs.normals[rv * 3 + 1];
      const nz = stripAttrs.normals[rv * 3 + 2];
      const tx = stripAttrs.tangents[rv * 4];
      const ty = stripAttrs.tangents[rv * 4 + 1];
      const tz = stripAttrs.tangents[rv * 4 + 2];
      const tw = stripAttrs.tangents[rv * 4 + 3];
      const bx = (ny * tz - nz * ty) * tw;
      const by = (nz * tx - nx * tz) * tw;
      const bz = (nx * ty - ny * tx) * tw;
      const [tsX, tsY, tsZ] = octDecode(
        stripAttrs.outlineOct[rv * 2],
        stripAttrs.outlineOct[rv * 2 + 1],
        false,
      );
      return [
        tx * tsX + bx * tsY + nx * tsZ,
        ty * tsX + by * tsY + ny * tsZ,
        tz * tsX + bz * tsY + nz * tsZ,
      ];
    });

    assertNear(reconstructed[0][0], reconstructed[1][0], 1e-4);
    assertNear(reconstructed[0][1], reconstructed[1][1], 1e-4);
    assertNear(reconstructed[0][2], reconstructed[1][2], 1e-4);
    assertNear(stripAttrs.outlineParams[pair[0] * 2], 0.75, 1e-6);
    assertNear(stripAttrs.outlineParams[pair[1] * 2], 0.75, 1e-6);
  }
});

// Verify unused helper imports don't cause unused-import warnings
test('QuadMesh.ts: implicit slot helpers', () => {
  assert.equal(faceOf(9), 2);
  assert.equal(slotOf(9), 1);
  assert.equal(nextHe(7), 4);
  assert.equal(prevHe(4), 7);
  assert.equal(oppHe(5), 7);
});
