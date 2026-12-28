import assert from 'node:assert/strict';
import test from 'node:test';
import { loadArchetype } from '../src/core/archetypes/ArchetypeLoader.ts';
import { buildLoftedSkirt } from '../src/core/clothing/GarmentLofter.ts';
import { generateBasicHair } from '../src/core/hair/HairBuilder.ts';
import { appendLoftedBun } from '../src/core/hair/HairUpdos.ts';
import { appendPulledBackScalpDome, type HairAppendTarget } from '../src/core/hair/ScalpFlowDome.ts';
import { parseGlb, validateGlb } from '../src/core/io/GltfValidator.ts';
import { validateQuadObj } from '../src/core/io/QuadObjExporter.ts';
import {
  applyOutfitPresetToClothing,
  createDefaultRecipe,
} from '../src/core/io/RecipeSchema.ts';
import { validateVrm } from '../src/core/io/VrmPacker.ts';
import { applyLimbAnatomy } from '../src/core/mesh/LimbAnatomy.ts';
import { composeWorldMatrices, computeInverseBindMatrices } from '../src/core/math/mat4.ts';
import { computeRenderGeometryAttributes } from '../src/core/mesh/Normals.ts';
import { buildQuadMesh } from '../src/core/mesh/QuadMesh.ts';
import { buildRenderVertexTable } from '../src/core/mesh/RenderVertexTable.ts';
import { triangulateQuadMesh } from '../src/core/mesh/Triangulate.ts';
import { CharacterStack } from '../src/core/pipeline/CharacterStack.ts';
import { applyArmTwoBoneIkToPose } from '../src/core/rig/IK.ts';
import { synthesizeExportRigProfile } from '../src/core/rig/RigProfile.ts';
import { applyProportionsAndBake } from '../src/core/rig/Skeleton.ts';
import { MaterialSlot, VertFlag, ZoneId, type JointDef } from '../src/core/types.ts';
import { loadTestArchetypeFixture } from './fixtures/TestArchetypeBuilder.ts';

test('GarmentLofter skirt normals point outward across front, back, and sides', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const skirt = buildLoftedSkirt(
    bundle.mesh,
    bundle.joints,
    {
      length: 0.35,
      flare: 0.16,
      pleatCount: 12,
      pleatDepth: 0.02,
      offsetMeters: 0.008,
      ruffleAmp: 0,
      layerIndex: 2,
      materialSlot: MaterialSlot.ClothingSecondary,
    },
    false,
  );

  let outwardCount = 0;
  for (let v = 0; v < skirt.vertCount; v++) {
    const x = skirt.positions[v * 3];
    const z = skirt.positions[v * 3 + 2];
    const nx = skirt.normals[v * 3];
    const nz = skirt.normals[v * 3 + 2];
    const rLen = Math.hypot(x, z);
    if (rLen < 1e-4) continue;
    const dot = (x * nx + z * nz) / rLen;
    if (dot > 0) outwardCount++;
  }
  assert.equal(
    outwardCount,
    skirt.vertCount,
    `Expected all skirt normals outward, got ${outwardCount}/${skirt.vertCount}`,
  );
});

test('ScalpFlowDome crown and HairUpdos bun poles have zero open interior holes', () => {
  const countOpenInteriorEdges = (quads: number[]): number => {
    const counts = new Map<string, number>();
    for (let i = 0; i < quads.length; i += 4) {
      const q = [quads[i], quads[i + 1], quads[i + 2], quads[i + 3]];
      for (let k = 0; k < 4; k++) {
        const a = q[k];
        const b = q[(k + 1) % 4];
        const key = a < b ? `${a},${b}` : `${b},${a}`;
        counts.set(key, (counts.get(key) ?? 0) + 1);
      }
    }
    let open = 0;
    for (const c of counts.values()) if (c === 1) open++;
    return open;
  };

  // ScalpFlowDome: only bottom rim (lonSegs = 16 edges) may be open — zero crown hole!
  const domeQuads: number[] = [];
  let domeVerts = 0;
  const domeTarget: HairAppendTarget = {
    addVert() {
      return domeVerts++;
    },
    addQuad(a, b, c, d) {
      domeQuads.push(a, b, c, d);
    },
    addTri() {},
  };
  const { manifest, binary } = loadTestArchetypeFixture();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  appendPulledBackScalpDome(
    domeTarget,
    {
      headJointPos: [0, 1.52, 0],
      minX: -0.08,
      maxX: 0.08,
      minY: 1.50,
      maxY: 1.74,
      minZ: -0.09,
      maxZ: 0.09,
      centerX: 0,
      centerY: 1.62,
      centerZ: 0,
      halfWidth: 0.08,
      height: 0.24,
      depth: 0.18,
      eyeLineY: 1.63,
      frontZ: 0.09,
    },
    4,
    0.008,
    [],
    0.45,
  );
  assert.equal(
    countOpenInteriorEdges(domeQuads),
    16,
    `Expected strictly 16 bottom-rim boundary edges on ScalpFlowDome (no crown hole)`,
  );

  // Bun: completely watertight closed shell -> 0 open edges!
  const bunQuads: number[] = [];
  let bunVerts = 0;
  const bunTarget: HairAppendTarget = {
    addVert() {
      return bunVerts++;
    },
    addQuad(a, b, c, d) {
      bunQuads.push(a, b, c, d);
    },
    addTri() {},
  };
  appendLoftedBun(bunTarget, { center: [0, 1.68, -0.09], axis: [0, 0, -1], radius: 0.05, twistRidges: 0.5, chainName: 'Bun' }, 4);
  assert.equal(countOpenInteriorEdges(bunQuads), 0, 'Expected watertight HairUpdos bun with zero pole slits');
  void bundle;
});

test('Pointed-tip hair QuadObj export preserves all quads and every standalone tip triangle', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const stack = new CharacterStack();
  stack.loadArchetype(manifest, binary);

  const recipe = createDefaultRecipe({
    id: manifest.id,
    version: manifest.version,
    topologyHash: manifest.topologyHash,
    tagsHash: manifest.tagsHash,
    eyePivotOffset: manifest.eyePivotOffset,
  });
  recipe.hair.preset = 'long_straight';
  recipe.hair.tipMode = 'pointed';

  const hair = generateBasicHair(bundle.mesh, bundle.joints, recipe.hair, false);
  if (!hair) {
    assert.fail('Expected non-null hair output');
  }
  assert.ok(hair.extraTris.length > 0, 'Expected standalone tip triangles in pointed mode');

  const obj = stack.exportQuadObj(recipe);
  const check = validateQuadObj(obj);
  assert.equal(check.ok, true, `OBJ validation failed: ${check.errors.join('; ')}`);
  assert.equal(check.quadFaceCount, bundle.mesh.faceCount + hair.quadCount);
  assert.equal(check.triFaceCount, Math.floor(hair.extraTris.length / 3));
});

test('applyArmTwoBoneIkToPose propagates transforms to nested grandchild finger bones', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const joints: JointDef[] = bundle.joints.map((j) => ({
    ...j,
    restLocalPos: [...j.restLocalPos],
    restLocalRot: [...j.restLocalRot],
    restWorldPos: [...j.restWorldPos],
    inverseBindMatrix: [...j.inverseBindMatrix],
  }));
  const handIdx = joints.findIndex((j) => j.name === 'Hand_L');
  const hp = joints[handIdx].restWorldPos;
  const p1Idx = joints.length;
  joints.push({
    name: 'IndexProx_L',
    parentIndex: handIdx,
    restLocalPos: [0.04, 0, 0],
    restLocalRot: [0, 0, 0, 1],
    restWorldPos: [hp[0] + 0.04, hp[1], hp[2]],
    inverseBindMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -(hp[0] + 0.04), -hp[1], -hp[2], 1],
  });
  const p2Idx = joints.length;
  joints.push({
    name: 'IndexDist_L',
    parentIndex: p1Idx,
    restLocalPos: [0.03, 0, 0],
    restLocalRot: [0, 0, 0, 1],
    restWorldPos: [hp[0] + 0.07, hp[1], hp[2]],
    inverseBindMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, -(hp[0] + 0.07), -hp[1], -hp[2], 1],
  });
  const posed = composeWorldMatrices(joints);
  const oldDistY = posed[p2Idx * 16 + 13];
  const target: [number, number, number] = [hp[0] - 0.08, hp[1] + 0.16, hp[2] + 0.12];

  const solved = applyArmTwoBoneIkToPose(joints, posed, 'L', target);
  assert.equal(solved, true);
  const newHandX = posed[handIdx * 16 + 12];
  const newHandY = posed[handIdx * 16 + 13];
  const newHandZ = posed[handIdx * 16 + 14];
  const newDistX = posed[p2Idx * 16 + 12];
  const newDistY = posed[p2Idx * 16 + 13];
  const newDistZ = posed[p2Idx * 16 + 14];

  assert.ok(Math.abs(newDistY - oldDistY) > 0.05, 'Grandchild finger bone did not move with IK');
  const distFromHand = Math.hypot(newDistX - newHandX, newDistY - newHandY, newDistZ - newHandZ);
  assert.ok(
    Math.abs(distFromHand - 0.07) < 1e-4,
    `Expected grandchild distance 0.07m from hand, got ${distFromHand}`,
  );
});

test('RigProfile preserves non-identity parent rotations and exportVrm skins secondary bones', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });

  // Give Head joint a non-identity rotation (90 deg about Y) to verify child IBM & localPos math
  const rotatedJoints: JointDef[] = bundle.joints.map((j) => ({
    ...j,
    restLocalPos: [...j.restLocalPos],
    restLocalRot: [...j.restLocalRot],
    restWorldPos: [...j.restWorldPos],
    inverseBindMatrix: [...j.inverseBindMatrix],
  }));
  const headIdx = rotatedJoints.findIndex((j) => j.name === 'Head');
  const s = Math.SQRT1_2;
  rotatedJoints[headIdx].restLocalRot = [0, s, 0, s];
  const worldMats = composeWorldMatrices(rotatedJoints);
  const ibms = computeInverseBindMatrices(rotatedJoints);
  for (let i = 0; i < rotatedJoints.length; i++) {
    rotatedJoints[i].restWorldPos = [
      worldMats[i * 16 + 12],
      worldMats[i * 16 + 13],
      worldMats[i * 16 + 14],
    ];
    rotatedJoints[i].inverseBindMatrix = Array.from(ibms.subarray(i * 16, i * 16 + 16));
  }

  const profile = synthesizeExportRigProfile({
    baseMesh: bundle.mesh,
    baseJoints: rotatedJoints,
    eyePivotOffset: manifest.eyePivotOffset,
    hairBoneChains: [],
    hasSkirt: false,
    skirtLength: 0.3,
    includeSpringBones: true,
    includeTwistConstraints: true,
  });

  const composed = composeWorldMatrices(profile.joints);
  for (let i = 0; i < profile.joints.length; i++) {
    const j = profile.joints[i];
    const dx = composed[i * 16 + 12] - j.restWorldPos[0];
    const dy = composed[i * 16 + 13] - j.restWorldPos[1];
    const dz = composed[i * 16 + 14] - j.restWorldPos[2];
    assert.ok(
      Math.hypot(dx, dy, dz) < 1e-4,
      `Joint ${j.name} world position mismatch under rotated parent: (${dx}, ${dy}, ${dz})`,
    );
  }

  // Verify exportVrm writes multi-material GLB and skins Eye/secondary weights cleanly
  const stack = new CharacterStack();
  stack.loadArchetype(manifest, binary);
  const recipe = createDefaultRecipe({
    id: manifest.id,
    version: manifest.version,
    topologyHash: manifest.topologyHash,
    tagsHash: manifest.tagsHash,
    eyePivotOffset: manifest.eyePivotOffset,
  });
  recipe.hair.preset = 'ponytail';
  recipe.clothing = applyOutfitPresetToClothing('school_uniform', recipe.clothing);

  const glb = stack.exportGlb(recipe);
  const glbCheck = validateGlb(glb);
  assert.equal(glbCheck.ok, true, `GLB failed: ${glbCheck.errors.join('; ')}`);
  const glbParsed = parseGlb(glb);
  assert.ok(
    (glbParsed.json.materials?.length ?? 0) >= 4,
    `Expected multi-material .glb export, got ${glbParsed.json.materials?.length ?? 0}`,
  );

  const vrm = stack.exportVrm(recipe);
  const vrmCheck = validateVrm(vrm);
  assert.equal(vrmCheck.ok, true, `VRM failed: ${vrmCheck.errors.join('; ')}`);
});

test('Normals.ts preserves Lip/MouthInterior normals under default faceNormalTransfer and Skeleton does not mutate heCrease', () => {
  // Simple 2-quad mesh sharing an edge: quad 0 = Face, quad 1 = MouthInterior (reversed orientation)
  const mesh = buildQuadMesh({
    positions: new Float32Array([
      -0.02, 0, 0.08,
      0.02, 0, 0.08,
      0.02, 0.02, 0.08,
      -0.02, 0.02, 0.08,
      0.02, 0, 0.06,
      -0.02, 0, 0.06,
    ]),
    quads: new Uint32Array([
      0, 1, 2, 3, // Face (+Z)
      1, 0, 5, 4, // MouthInterior (-Y)
    ]),
    cornerUvs: new Float32Array([
      0, 0, 1, 0, 1, 1, 0, 1,
      0, 0, 1, 0, 1, 1, 0, 1,
    ]),
    boneIndices: new Uint16Array(6 * 4),
    boneWeights: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
    vertZone: new Uint8Array(6).fill(ZoneId.FaceMask),
    vertFlags: new Uint8Array(6).fill(VertFlag.FaceLocked),
    faceZone: new Uint8Array([ZoneId.FaceMask, ZoneId.FaceMask]),
    faceMaterial: new Uint8Array([MaterialSlot.Face, MaterialSlot.MouthInterior]),
    heCrease: new Float32Array(8),
    heFlags: new Uint8Array(8),
    outlineWidth: new Float32Array(6).fill(1),
    faceNormalBlend: new Float32Array(6),
  });
  const table = buildRenderVertexTable(mesh);
  const indices = triangulateQuadMesh(mesh, table);
  const noTransfer = computeRenderGeometryAttributes(mesh, table, indices, false, 0.0);
  const withTransfer = computeRenderGeometryAttributes(mesh, table, indices, false, 0.75);

  // MouthInterior render verts must NOT be flipped by faceNormalTransfer
  let checkedMouth = 0;
  for (let rv = 0; rv < table.renderVertCount; rv++) {
    const he = table.renderToHe[rv];
    if (mesh.faceMaterial[he >>> 2] !== MaterialSlot.MouthInterior) continue;
    checkedMouth++;
    const o = rv * 3;
    const dot =
      noTransfer.normals[o] * withTransfer.normals[o] +
      noTransfer.normals[o + 1] * withTransfer.normals[o + 1] +
      noTransfer.normals[o + 2] * withTransfer.normals[o + 2];
    assert.ok(dot > 0.999, `MouthInterior normal shifted under faceNormalTransfer (dot=${dot})`);
  }
  assert.ok(checkedMouth >= 4);

  // Skeleton must clone heCrease so LimbAnatomy does not mutate immutable bundle.mesh.heCrease
  const { manifest, binary } = loadTestArchetypeFixture();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const origCrease = new Float32Array(bundle.mesh.heCrease);
  const recipe = createDefaultRecipe({
    id: manifest.id,
    version: manifest.version,
    topologyHash: manifest.topologyHash,
    tagsHash: manifest.tagsHash,
    eyePivotOffset: manifest.eyePivotOffset,
  });
  const baked = applyProportionsAndBake(bundle, recipe.proportions, false);
  const basePos = new Float32Array(baked.mesh.pos);
  recipe.anatomy.underbustCrease = 1.0;
  applyLimbAnatomy(baked.mesh, baked.joints, recipe.anatomy, true);

  assert.deepEqual(bundle.mesh.heCrease, origCrease, 'Immutable bundle.mesh.heCrease was mutated!');
  let moved = 0;
  for (let i = 0; i < basePos.length; i++) {
    if (Math.abs(baked.mesh.pos[i] - basePos[i]) > 1e-6) moved++;
  }
  assert.ok(moved > 0, 'Changing underbustCrease alone must displace underbust geometry');
});
