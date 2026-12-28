import test from 'node:test';
import assert from 'node:assert/strict';
import { loadTestArchetypeFixture } from './fixtures/TestArchetypeBuilder.ts';
import { MaterialSlot, VertFlag, ZoneId, type JointDef } from '../src/core/types.ts';
import { loadArchetype } from '../src/core/archetypes/ArchetypeLoader.ts';
import {
  adaptMorphsTangentSpace,
  ensureStandardExpressionMorphs,
} from '../src/core/face/FaceMorphs.ts';
import { buildQuadMesh } from '../src/core/mesh/QuadMesh.ts';
import { computeRenderGeometryAttributes, computeVertexNormals } from '../src/core/mesh/Normals.ts';
import { buildRenderVertexTable } from '../src/core/mesh/RenderVertexTable.ts';
import { triangulateQuadMesh } from '../src/core/mesh/Triangulate.ts';
import { applySculptBrushStroke } from '../src/core/mesh/SculptField.ts';
import { symmetrizePositions } from '../src/core/mesh/Symmetry.ts';
import {
  applyProportionsAndBake,
  bakeTPoseInPlace,
  regroundAndRecomputeIbms,
} from '../src/core/rig/Skeleton.ts';

const DEFAULT_PROPORTIONS = {
  height: 1.0,
  headScale: 1.0,
  legLength: 1.0,
  shoulderWidth: 1.0,
  hipWidth: 1.0,
};

function makeSimpleMesh(
  positions: Float32Array,
  quads: Uint32Array,
  opts?: { faceMaterial?: Uint8Array; heCrease?: Float32Array },
) {
  const vCount = positions.length / 3;
  const fCount = quads.length / 4;
  const heCount = fCount * 4;
  return buildQuadMesh({
    positions,
    quads,
    cornerUvs: new Float32Array(heCount * 2),
    boneIndices: new Uint16Array(vCount * 4),
    boneWeights: new Float32Array(vCount * 4),
    vertZone: new Uint8Array(vCount).fill(ZoneId.Torso),
    vertFlags: new Uint8Array(vCount).fill(VertFlag.None),
    faceZone: new Uint8Array(fCount).fill(ZoneId.Torso),
    faceMaterial: opts?.faceMaterial ?? new Uint8Array(fCount).fill(MaterialSlot.Body),
    heCrease: opts?.heCrease ?? new Float32Array(heCount),
    heFlags: new Uint8Array(heCount),
    outlineWidth: new Float32Array(vCount).fill(1),
    faceNormalBlend: new Float32Array(vCount),
    symmetryEps: 1e-4,
  });
}

test('FaceMorphs: synthesized blinkLeft/Right/relaxed do not translate ZoneId.Eyes vertices', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });

  // Tag a symmetric pair of FaceMask front vertices as Eyes
  let eyeL = -1;
  let eyeR = -1;
  for (let v = 0; v < bundle.mesh.vertCount; v++) {
    if (bundle.mesh.vertZone[v] === ZoneId.FaceMask && bundle.mesh.pos[v * 3] > 1e-4) {
      const mv = bundle.mesh.mirrorVert[v];
      if (mv >= 0 && mv !== v) {
        eyeL = v;
        eyeR = mv;
        break;
      }
    }
  }
  assert.ok(eyeL >= 0 && eyeR >= 0);
  bundle.mesh.vertZone[eyeL] = ZoneId.Eyes;
  bundle.mesh.vertZone[eyeR] = ZoneId.Eyes;

  const morphs = ensureStandardExpressionMorphs(bundle.mesh, bundle.joints, []);
  for (const name of ['blinkLeft', 'blinkRight', 'relaxed'] as const) {
    const m = morphs.find((x) => x.name === name);
    assert.ok(m, `Missing synthesized ${name}`);
    for (const v of [eyeL, eyeR]) {
      const o = v * 3;
      assert.equal(m.deltas[o], 0, `${name} should not translate Eye vertex X`);
      assert.equal(m.deltas[o + 1], 0, `${name} should not translate Eye vertex Y`);
      assert.equal(m.deltas[o + 2], 0, `${name} should not translate Eye vertex Z`);
    }
  }
});

test('FaceMorphs: adaptMorphsTangentSpace preserves deltas on isolated side-facing vertices (unz === 0)', () => {
  const pos = new Float32Array([
    1, 0, -1,
    1, 0, 1,
    1, 1, 1,
    1, 1, -1,
  ]);
  const quads = new Uint32Array([0, 1, 2, 3]);
  const mesh = makeSimpleMesh(pos, quads);
  computeVertexNormals(mesh);

  const deltas = new Float32Array(mesh.vertCount * 3);
  deltas[0] = 0.01;
  deltas[1] = 0.02;
  deltas[2] = 0.03;

  const adapted = adaptMorphsTangentSpace(mesh, mesh, [{ name: 'test', deltas }]);
  assert.ok(Math.abs(adapted[0].deltas[0] - 0.01) < 1e-5);
  assert.ok(Math.abs(adapted[0].deltas[1] - 0.02) < 1e-5);
  assert.ok(Math.abs(adapted[0].deltas[2] - 0.03) < 1e-5);
});

test('Skeleton: regroundAndRecomputeIbms keeps ground-level Root at y=0 and shifts Hips', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });

  const rootJoint: JointDef = {
    name: 'Root',
    parentIndex: -1,
    restLocalPos: [0, 0, 0],
    restLocalRot: [0, 0, 0, 1],
    restWorldPos: [0, 0, 0],
    inverseBindMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
  };
  const shiftedJoints: JointDef[] = [
    rootJoint,
    ...bundle.joints.map((j) => ({
      ...j,
      parentIndex: j.parentIndex === -1 ? 0 : j.parentIndex + 1,
      restLocalPos: [...j.restLocalPos] as [number, number, number],
      restLocalRot: [...j.restLocalRot] as [number, number, number, number],
      restWorldPos: [...j.restWorldPos] as [number, number, number],
      inverseBindMatrix: [...j.inverseBindMatrix],
    })),
  ];
  for (let i = 0; i < bundle.mesh.boneIndices.length; i++) {
    bundle.mesh.boneIndices[i] += 1;
  }
  const bundleWithRoot = { ...bundle, joints: shiftedJoints };

  const baked = applyProportionsAndBake(
    bundleWithRoot,
    { ...DEFAULT_PROPORTIONS, legLength: 1.2 },
    false,
  );
  assert.equal(baked.joints[0].name, 'Root');
  assert.ok(Math.abs(baked.joints[0].restLocalPos[1]) < 1e-6, 'Root restLocalPos.y must stay 0');
  assert.ok(Math.abs(baked.joints[0].restWorldPos[1]) < 1e-6, 'Root restWorldPos.y must stay 0');

  for (let v = 0; v < baked.mesh.vertCount; v++) {
    baked.mesh.pos[v * 3 + 1] += 0.15;
  }
  regroundAndRecomputeIbms(baked.mesh, baked.joints);
  assert.ok(Math.abs(baked.joints[0].restLocalPos[1]) < 1e-6);
  assert.ok(Math.abs(baked.joints[0].restWorldPos[1]) < 1e-6);
});

test('Skeleton: bakeTPoseInPlace clears aToTRot so repeated calls do not double-rotate', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const baked = applyProportionsAndBake(bundle, DEFAULT_PROPORTIONS, true);
  for (const j of baked.joints) {
    assert.equal(j.aToTRot, undefined, `aToTRot should be cleared on ${j.name}`);
  }
  const posAfterFirst = new Float32Array(baked.mesh.pos);
  bakeTPoseInPlace(baked.mesh, baked.joints, baked.morphs, bundle.manifest.bindPose);
  for (let i = 0; i < posAfterFirst.length; i++) {
    assert.ok(Math.abs(baked.mesh.pos[i] - posAfterFirst[i]) < 1e-6);
  }
});

test('Normals: MouthInterior material boundary splits normals even without hard crease', () => {
  const pos = new Float32Array([
    0, 0, 0,
    1, 0, 0,
    1, 1, 0,
    0, 1, 0,
    0, 0, -1,
    0, 1, -1,
  ]);
  const quads = new Uint32Array([
    0, 1, 2, 3, // face 0: Lip (+Z normal)
    0, 3, 5, 4, // face 1: MouthInterior (-X normal)
  ]);
  const faceMaterial = new Uint8Array([MaterialSlot.Lip, MaterialSlot.MouthInterior]);
  const heCrease = new Float32Array(8).fill(0);
  const mesh = makeSimpleMesh(pos, quads, { faceMaterial, heCrease });
  computeVertexNormals(mesh);

  const rvTable = buildRenderVertexTable(mesh);
  const indices = triangulateQuadMesh(mesh, rvTable);
  const attrs = computeRenderGeometryAttributes(mesh, rvTable, indices, false);

  const normalsAtV0: [number, number, number][] = [];
  for (let rv = 0; rv < rvTable.renderVertCount; rv++) {
    if (rvTable.renderToMeshVert[rv] === 0) {
      normalsAtV0.push([attrs.normals[rv * 3], attrs.normals[rv * 3 + 1], attrs.normals[rv * 3 + 2]]);
    }
  }
  assert.ok(normalsAtV0.length >= 2, 'Shared vertex 0 must split across Lip/MouthInterior');
  const dot =
    normalsAtV0[0][0] * normalsAtV0[1][0] +
    normalsAtV0[0][1] * normalsAtV0[1][1] +
    normalsAtV0[0][2] * normalsAtV0[1][2];
  assert.ok(Math.abs(dot) < 0.1, `Expected orthogonal split normals at Lip/MouthInterior seam, got dot=${dot}`);
});

test('SculptField: mirrorX brush stroke is symmetric and independent of vertex index order near midline', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const mesh = bundle.mesh;

  let targetV = -1;
  for (let v = 0; v < mesh.vertCount; v++) {
    const x = mesh.pos[v * 3];
    const mv = mesh.mirrorVert[v];
    if (x > 0.005 && x < 0.05 && mv >= 0 && mv !== v) {
      targetV = v;
      break;
    }
  }
  assert.ok(targetV >= 0);
  const cx = mesh.pos[targetV * 3];
  const cy = mesh.pos[targetV * 3 + 1];
  const cz = mesh.pos[targetV * 3 + 2];

  const deltas = applySculptBrushStroke(mesh, [], {
    mode: 'grab',
    center: [cx, cy, cz],
    direction: [1, 0.2, 0.3],
    radius: cx * 3 + 0.05,
    strength: 0.02,
    mirrorX: true,
  });

  const deltaMap = new Map<number, [number, number, number]>();
  for (const [v, dx, dy, dz] of deltas) deltaMap.set(v, [dx, dy, dz]);

  for (const [v, [dx, dy, dz]] of deltaMap.entries()) {
    const mv = mesh.mirrorVert[v];
    if (mv === v || (mesh.vertFlags[v] & VertFlag.Centerline) !== 0) {
      assert.equal(dx, 0, 'Centerline delta X must be 0');
    } else if (mv >= 0) {
      const md = deltaMap.get(mv);
      assert.ok(md, `Partner vertex ${mv} must also have a mirrored delta`);
      assert.ok(Math.abs(dx + md[0]) < 1e-5, `X delta asymmetry at (${v}, ${mv})`);
      assert.ok(Math.abs(dy - md[1]) < 1e-5, `Y delta asymmetry at (${v}, ${mv})`);
      assert.ok(Math.abs(dz - md[2]) < 1e-5, `Z delta asymmetry at (${v}, ${mv})`);
    }
  }
});

test('Symmetry: symmetrizePositions average uses signed mirrored X rather than Math.abs', () => {
  const pos = new Float32Array([
    0.5, 0, 0,
    0, 0, 0,
    0, 1, 0,
    0.5, 1, 0,
    -0.5, 0, 0,
    -0.5, 1, 0,
  ]);
  const quads = new Uint32Array([
    0, 1, 2, 3,
    1, 4, 5, 2,
  ]);
  const mesh = makeSimpleMesh(pos, quads);

  mesh.pos[0] = -0.1;
  mesh.pos[4 * 3] = -0.5;
  symmetrizePositions(mesh, 'average');

  assert.ok(Math.abs(mesh.pos[0] - 0.2) < 1e-5, `Expected +0.2, got ${mesh.pos[0]}`);
  assert.ok(Math.abs(mesh.pos[4 * 3] + 0.2) < 1e-5, `Expected -0.2, got ${mesh.pos[4 * 3]}`);
});
