import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  VertFlag,
  ZoneId,
  type ArchetypeManifest,
} from '../src/core/types.ts';
import { loadArchetype } from '../src/core/archetypes/ArchetypeLoader.ts';
import { validateGlb } from '../src/core/io/GltfValidator.ts';
import { validateVrm } from '../src/core/io/VrmPacker.ts';
import {
  cloneRecipe,
  createDefaultAnatomyParams,
  createDefaultRecipe,
  deserializeRecipe,
  serializeRecipe,
} from '../src/core/io/RecipeSchema.ts';
import { applyLimbAnatomy } from '../src/core/mesh/LimbAnatomy.ts';
import { validateQuadMeshInvariants } from '../src/core/mesh/QuadMesh.ts';
import { applySculptBrushStroke, applySculptField } from '../src/core/mesh/SculptField.ts';
import {
  evaluateFixedMeshSilhouetteGate,
  subdivideQuadMesh,
} from '../src/core/mesh/Subdiv.ts';
import {
  symmetrizePositions,
  symmetrizeSculptDeltas,
  verifyMeshSymmetry,
} from '../src/core/mesh/Symmetry.ts';
import { CharacterStack } from '../src/core/pipeline/CharacterStack.ts';
import {
  applyArmTwoBoneIkToPose,
  solveEyeAim,
  solveTwoBoneIk,
} from '../src/core/rig/IK.ts';
import { evaluateTestPose } from '../src/core/rig/Skinning.ts';

function loadPlaceholder(): { manifest: ArchetypeManifest; binary: ArrayBuffer } {
  const manifestPath = resolve('assets/archetypes/placeholder_v1/1.0.0/archetype.arch.json');
  const binPath = resolve('assets/archetypes/placeholder_v1/1.0.0/archetype.arch.bin');
  const manifest = JSON.parse(readFileSync(manifestPath, 'utf8')) as ArchetypeManifest;
  const raw = readFileSync(binPath);
  const binary = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
  return { manifest, binary };
}

function makeDefaultRecipe(manifest: ArchetypeManifest) {
  return createDefaultRecipe({
    id: manifest.id,
    version: manifest.version,
    topologyHash: manifest.topologyHash,
    tagsHash: manifest.tagsHash,
    eyePivotOffset: manifest.eyePivotOffset,
  });
}

test('applyLimbAnatomy preserves centerline, X-symmetry, minY>=0, and inner-thigh separation', () => {
  const { manifest, binary } = loadPlaceholder();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const origPos = new Float32Array(bundle.mesh.pos);

  applyLimbAnatomy(bundle.mesh, bundle.joints, {
    bustSize: 1.2,
    bustLift: 0.4,
    bustSpacing: 0.3,
    underbustCrease: 0.85,
    waistTaper: 0.6,
    gluteVolume: 0.7,
    thighFullness: 0.8,
    calfDefinition: 0.9,
    upperArmTone: 0.6,
    forearmTone: 0.5,
  });

  const sym = verifyMeshSymmetry(bundle.mesh);
  assert.equal(sym.ok, true, `Symmetry failed: maxError=${sym.maxError} at vert ${sym.worstVert}`);

  let minY = Infinity;
  let moved = 0;
  for (let v = 0; v < bundle.mesh.vertCount; v++) {
    const o = v * 3;
    if (bundle.mesh.pos[o + 1] < minY) minY = bundle.mesh.pos[o + 1];
    const d = Math.hypot(
      bundle.mesh.pos[o] - origPos[o],
      bundle.mesh.pos[o + 1] - origPos[o + 1],
      bundle.mesh.pos[o + 2] - origPos[o + 2],
    );
    if (d > 1e-5) moved += 1;

    if (bundle.mesh.mirrorVert[v] === v || (bundle.mesh.vertFlags[v] & VertFlag.Centerline) !== 0) {
      assert.equal(bundle.mesh.pos[o], 0);
    } else if (bundle.mesh.vertZone[v] === ZoneId.UpperLegL) {
      assert.ok(bundle.mesh.pos[o] >= 0.004, `Left thigh vertex ${v} crossed midline: x=${bundle.mesh.pos[o]}`);
    } else if (bundle.mesh.vertZone[v] === ZoneId.UpperLegR) {
      assert.ok(bundle.mesh.pos[o] <= -0.004, `Right thigh vertex ${v} crossed midline: x=${bundle.mesh.pos[o]}`);
    }
  }
  assert.ok(minY >= -1e-5);
  assert.ok(moved > 10);
});

test('Symmetry helpers mirror positions and sculpt deltas accurately with single-application centerline', () => {
  const { manifest, binary } = loadPlaceholder();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });

  // Perturb a non-centerline vertex on +X side
  let leftV = -1;
  for (let v = 0; v < bundle.mesh.vertCount; v++) {
    if (bundle.mesh.pos[v * 3] > 0.05 && bundle.mesh.mirrorVert[v] >= 0) {
      leftV = v;
      break;
    }
  }
  assert.ok(leftV >= 0);
  const rightV = bundle.mesh.mirrorVert[leftV];
  bundle.mesh.pos[leftV * 3] += 0.02;
  assert.equal(verifyMeshSymmetry(bundle.mesh).ok, false);

  symmetrizePositions(bundle.mesh, 'LtoR');
  assert.equal(verifyMeshSymmetry(bundle.mesh).ok, true);
  assert.ok(Math.abs(bundle.mesh.pos[leftV * 3] + bundle.mesh.pos[rightV * 3]) < 1e-6);

  const mirroredDeltas = symmetrizeSculptDeltas(
    bundle.mesh,
    [[leftV, 0.01, 0.02, -0.03]],
    'LtoR',
  );
  assert.equal(mirroredDeltas.length, 2);
  const dR = mirroredDeltas.find((d) => d[0] === rightV)!;
  assert.ok(Math.abs(dR[1] + 0.01) < 1e-6);
  assert.ok(Math.abs(dR[2] - 0.02) < 1e-6);
  assert.ok(Math.abs(dR[3] + 0.03) < 1e-6);
});

test('SculptField supports inflate, grab, smooth, flatten with mirrorX and zero centerline double-stamp', () => {
  const { manifest, binary } = loadPlaceholder();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });

  // Centerline vertex test for inflate
  const centerV = bundle.mesh.mirrorVert.findIndex((mv, i) => mv === i);
  assert.ok(centerV >= 0);
  const centerPos: [number, number, number] = [
    bundle.mesh.pos[centerV * 3],
    bundle.mesh.pos[centerV * 3 + 1],
    bundle.mesh.pos[centerV * 3 + 2],
  ];

  let deltas = applySculptBrushStroke(bundle.mesh, [], {
    center: centerPos,
    direction: [0, 0, 1],
    radius: 0.14,
    strength: 0.01,
    mode: 'inflate',
    mirrorX: true,
  });
  assert.ok(deltas.length > 0);
  const cd = deltas.find((d) => d[0] === centerV);
  if (cd) {
    assert.equal(cd[1], 0, 'Centerline delta X must remain 0');
    const expectedMag = 0.01;
    assert.ok(Math.hypot(cd[1], cd[2], cd[3]) <= expectedMag * 1.05, 'Centerline must not be double-stamped');
  }

  for (const mode of ['grab', 'smooth', 'flatten'] as const) {
    deltas = applySculptBrushStroke(bundle.mesh, deltas, {
      center: [0.08, 1.2, 0.08],
      direction: [0.2, 0.1, 1.0],
      radius: 0.12,
      strength: 0.008,
      mode,
      mirrorX: true,
    });
  }

  applySculptField(bundle.mesh, { deltas }, true);
  assert.equal(verifyMeshSymmetry(bundle.mesh).ok, true);
});

test('Subdiv Catmull-Clark level 1 quadruples faces, passes invariants, and exports valid GLB & VRM 1.0', () => {
  const { manifest, binary } = loadPlaceholder();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const sub = subdivideQuadMesh(bundle.mesh, 1);

  assert.equal(sub.faceCount, bundle.mesh.faceCount * 4);
  const inv = validateQuadMeshInvariants(sub);
  assert.equal(inv.ok, true, `SubD invariants failed: ${inv.errors.join('; ')}`);

  const stack = new CharacterStack();
  stack.loadArchetype(manifest, binary);
  const recipe = makeDefaultRecipe(manifest);
  recipe.subdivLevel = 1;

  const glb = stack.exportGlb(recipe);
  const glbRes = validateGlb(glb);
  assert.equal(glbRes.ok, true, `SubD GLB failed: ${glbRes.errors.join('; ')}`);

  const vrm = stack.exportVrm(recipe);
  const vrmRes = validateVrm(vrm);
  assert.equal(vrmRes.ok, true, `SubD VRM failed: ${vrmRes.errors.join('; ')}`);
});

test('IK solvers: solveTwoBoneIk reaches targets accurately, solveEyeAim clamps, and pose IK moves hand joint', () => {
  const root: [number, number, number] = [0.16, 1.34, 0];
  const mid: [number, number, number] = [0.36, 1.22, 0];
  const end: [number, number, number] = [0.55, 1.11, 0];
  const target: [number, number, number] = [0.38, 1.24, 0.28];
  const pole: [number, number, number] = [0.38, 1.15, -0.4];

  const solved = solveTwoBoneIk(root, mid, end, target, pole);
  assert.equal(solved.reached, true);
  assert.ok(solved.errorMeters < 1e-3);

  // Check bone length conservation
  const l1Orig = Math.hypot(mid[0] - root[0], mid[1] - root[1], mid[2] - root[2]);
  const l2Orig = Math.hypot(end[0] - mid[0], end[1] - mid[1], end[2] - mid[2]);
  const l1Solved = Math.hypot(solved.solvedMid[0] - root[0], solved.solvedMid[1] - root[1], solved.solvedMid[2] - root[2]);
  const l2Solved = Math.hypot(solved.solvedEnd[0] - solved.solvedMid[0], solved.solvedEnd[1] - solved.solvedMid[1], solved.solvedEnd[2] - solved.solvedMid[2]);
  assert.ok(Math.abs(l1Orig - l1Solved) < 1e-4);
  assert.ok(Math.abs(l2Orig - l2Solved) < 1e-4);

  // Eye aim clamping
  const aim = solveEyeAim([0, 1.52, 0], [0, 0.14, 0.08], [2.0, 2.5, 0.5]);
  assert.equal(aim.yaw, 25);
  assert.equal(aim.pitch, -20);

  // Apply to posedWorld
  const { manifest, binary } = loadPlaceholder();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const posedWorld = new Float32Array(bundle.joints.length * 16);
  evaluateTestPose(bundle.joints, 'idle', 0, posedWorld);
  const ok = applyArmTwoBoneIkToPose(bundle.joints, posedWorld, 'L', [0.38, 1.24, 0.28]);
  assert.equal(ok, true);
  const haIdx = bundle.joints.findIndex((j) => /^hand_l$/i.test(j.name));
  const hx = posedWorld[haIdx * 16 + 12];
  const hy = posedWorld[haIdx * 16 + 13];
  const hz = posedWorld[haIdx * 16 + 14];
  assert.ok(Math.hypot(hx - 0.38, hy - 1.24, hz - 0.28) < 1e-3);
});

test('Fixed-Mesh Silhouette Validation Gate passes extreme proportions & anatomy', () => {
  const { manifest, binary } = loadPlaceholder();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const report = evaluateFixedMeshSilhouetteGate(
    bundle,
    { height: 1.2, legLength: 1.3, shoulderWidth: 1.25, hipWidth: 1.3, headScale: 1.2 },
    {
      ...createDefaultAnatomyParams(),
      bustSize: 1.4,
      waistTaper: 0.85,
      gluteVolume: 0.9,
      thighFullness: 0.9,
      calfDefinition: 0.95,
    },
  );
  assert.equal(report.invertedQuadCount, 0);
  assert.equal(report.symmetryOk, true);
  assert.equal(report.passed, true, `Silhouette gate failed: ${JSON.stringify(report)}`);
});

test('RecipeSchema migrates legacy JSON missing M4 fields and CharacterStack stays < 16ms warm', () => {
  const { manifest, binary } = loadPlaceholder();
  const base = makeDefaultRecipe(manifest);
  const legacy = JSON.parse(serializeRecipe(base)) as Record<string, unknown>;
  delete legacy.anatomy;
  delete legacy.symmetry;
  delete legacy.sculpt;
  delete legacy.subdivLevel;
  delete (legacy.pose as Record<string, unknown>).ik;

  const migrated = deserializeRecipe(JSON.stringify(legacy));
  assert.equal(migrated.subdivLevel, 0);
  assert.equal(migrated.symmetry.body, true);
  assert.equal(migrated.sculpt.deltas.length, 0);
  assert.equal(migrated.pose.ik?.enabled, false);

  const active = cloneRecipe(migrated);
  active.anatomy.bustSize = 0.6;
  active.anatomy.calfDefinition = 0.5;
  active.pose.enabled = true;
  active.pose.ik!.enabled = true;
  assert.deepEqual(deserializeRecipe(serializeRecipe(active)), active);

  const stack = new CharacterStack();
  stack.loadArchetype(manifest, binary);
  stack.evaluate(active); // warm cache
  const warmSnap = stack.evaluate(active);
  assert.ok(warmSnap.evalTimeMs < 16, `Expected warm M4 evaluate < 16ms, got ${warmSnap.evalTimeMs.toFixed(2)}ms`);
});
