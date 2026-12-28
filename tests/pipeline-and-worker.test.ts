import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import test from 'node:test';
import {
  ZoneId,
  type ArchetypeManifest,
  type CharacterRecipe,
  type JointDef,
  type QuadMesh,
} from '../src/core/types.ts';
import { loadArchetype } from '../src/core/archetypes/ArchetypeLoader.ts';
import { createDefaultRecipe, cloneRecipe } from '../src/core/io/RecipeSchema.ts';
import { parseGlb, readAccessor, validateGlb } from '../src/core/io/GltfValidator.ts';
import { octDecode } from '../src/core/mesh/Normals.ts';
import { applyProportionsAndBake } from '../src/core/rig/Skeleton.ts';
import {
  evaluateTestPose,
  skinMeshDqs,
  skinMeshLbs,
} from '../src/core/rig/Skinning.ts';
import { CharacterStack } from '../src/core/pipeline/CharacterStack.ts';
import {
  getWorkerOutTransferList,
  SnapshotBufferPool,
  WorkerRuntime,
} from '../src/core/pipeline/CoreWorker.ts';

const PLACEHOLDER_DIR = resolve('assets/archetypes/placeholder_v1/1.0.0');

function loadCheckedInPlaceholder(): {
  manifest: ArchetypeManifest;
  binary: ArrayBuffer;
} {
  const manifest = JSON.parse(
    readFileSync(resolve(PLACEHOLDER_DIR, 'archetype.arch.json'), 'utf8'),
  ) as ArchetypeManifest;
  const buf = readFileSync(resolve(PLACEHOLDER_DIR, 'archetype.arch.bin'));
  const binary = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
  return { manifest, binary };
}

function makeDefaultRecipe(manifest: ArchetypeManifest): CharacterRecipe {
  return createDefaultRecipe({
    id: manifest.id,
    version: manifest.version,
    topologyHash: manifest.topologyHash,
    tagsHash: manifest.tagsHash,
    eyePivotOffset: manifest.eyePivotOffset,
  });
}

function assertAllFinite(arr: ArrayLike<number>, label: string): void {
  for (let i = 0; i < arr.length; i++) {
    assert.ok(Number.isFinite(arr[i]), `${label}[${i}] is non-finite: ${arr[i]}`);
  }
}

function computeBounds(pos: Float32Array): {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
} {
  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  for (let i = 0; i < pos.length; i += 3) {
    const x = pos[i];
    const y = pos[i + 1];
    const z = pos[i + 2];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }
  return { minX, maxX, minY, maxY, minZ, maxZ };
}

function assertMeshXSymmetry(mesh: QuadMesh, eps = 1e-4): void {
  for (let v = 0; v < mesh.vertCount; v++) {
    const mv = mesh.mirrorVert[v];
    assert.ok(mv >= 0, `expected matched mirrorVert for v=${v}, got ${mv}`);
    const x0 = mesh.pos[v * 3];
    const y0 = mesh.pos[v * 3 + 1];
    const z0 = mesh.pos[v * 3 + 2];
    const x1 = mesh.pos[mv * 3];
    const y1 = mesh.pos[mv * 3 + 1];
    const z1 = mesh.pos[mv * 3 + 2];

    if (mv === v) {
      assert.ok(Math.abs(x0) < eps, `centerline v=${v} drifted off X=0: ${x0}`);
    } else {
      assert.ok(
        Math.abs(x0 + x1) < eps &&
          Math.abs(y0 - y1) < eps &&
          Math.abs(z0 - z1) < eps,
        `symmetry broken between v=${v} (${x0},${y0},${z0}) and mv=${mv} (${x1},${y1},${z1})`,
      );
    }
  }
}

function assertJointsUnitScale(joints: JointDef[]): void {
  for (const j of joints) {
    const m = j.inverseBindMatrix;
    assert.equal(m.length, 16);
    assertAllFinite(m, `IBM(${j.name})`);
    const sx = Math.hypot(m[0], m[1], m[2]);
    const sy = Math.hypot(m[4], m[5], m[6]);
    const sz = Math.hypot(m[8], m[9], m[10]);
    assert.ok(
      Math.abs(sx - 1) < 1e-5 && Math.abs(sy - 1) < 1e-5 && Math.abs(sz - 1) < 1e-5,
      `joint "${j.name}" IBM is not unit scale: [${sx}, ${sy}, ${sz}]`,
    );
  }
}

function findJoint(joints: JointDef[], name: string): JointDef {
  const j = joints.find((x) => x.name === name);
  assert.ok(j, `missing joint ${name}`);
  return j;
}

function assertUnitNormals(normals: Float32Array, eps = 1e-4): void {
  assertAllFinite(normals, 'normals');
  for (let i = 0; i < normals.length; i += 3) {
    const len = Math.hypot(normals[i], normals[i + 1], normals[i + 2]);
    assert.ok(Math.abs(len - 1) < eps, `non-unit normal at v=${i / 3}: len=${len}`);
  }
}

function maxPositionDiff(a: Float32Array, b: Float32Array): number {
  assert.equal(a.length, b.length);
  let maxDiff = 0;
  for (let i = 0; i < a.length; i += 3) {
    const d = Math.hypot(a[i] - b[i], a[i + 1] - b[i + 1], a[i + 2] - b[i + 2]);
    if (d > maxDiff) maxDiff = d;
  }
  return maxDiff;
}

test('Skeleton.ts: all 5 proportion sliders deform symmetrically, ground minY=0, keep unit-scale IBMs, and pass validateGlb', () => {
  const { manifest, binary } = loadCheckedInPlaceholder();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const stack = new CharacterStack();
  stack.loadArchetype(manifest, binary);

  const baseRecipe = makeDefaultRecipe(manifest);
  const baseRest = applyProportionsAndBake(bundle, baseRecipe.proportions, false);
  const baseBounds = computeBounds(baseRest.mesh.pos);
  assert.ok(Math.abs(baseBounds.minY) < 1e-4, `base minY=${baseBounds.minY}`);
  assertMeshXSymmetry(baseRest.mesh);
  assertJointsUnitScale(baseRest.joints);

  // 1. height: 0.80 vs 1.22
  const shortR = cloneRecipe(baseRecipe);
  shortR.proportions.height = 0.80;
  const tallR = cloneRecipe(baseRecipe);
  tallR.proportions.height = 1.22;
  const shortRest = applyProportionsAndBake(bundle, shortR.proportions, false);
  const tallRest = applyProportionsAndBake(bundle, tallR.proportions, false);
  const shortBounds = computeBounds(shortRest.mesh.pos);
  const tallBounds = computeBounds(tallRest.mesh.pos);
  assert.ok(Math.abs(shortBounds.minY) < 1e-4);
  assert.ok(Math.abs(tallBounds.minY) < 1e-4);
  assert.ok(
    tallBounds.maxY - shortBounds.maxY > 0.4,
    `expected large height span, got short=${shortBounds.maxY}, tall=${tallBounds.maxY}`,
  );
  assertMeshXSymmetry(shortRest.mesh);
  assertMeshXSymmetry(tallRest.mesh);
  assertJointsUnitScale(tallRest.joints);

  // 2. legLength: 0.80 vs 1.30 (hips height rises while torso length stays steady)
  const shortLegR = cloneRecipe(baseRecipe);
  shortLegR.proportions.legLength = 0.80;
  const longLegR = cloneRecipe(baseRecipe);
  longLegR.proportions.legLength = 1.30;
  const shortLegRest = applyProportionsAndBake(bundle, shortLegR.proportions, false);
  const longLegRest = applyProportionsAndBake(bundle, longLegR.proportions, false);
  const shortHipY = findJoint(shortLegRest.joints, 'Hips').restWorldPos[1];
  const longHipY = findJoint(longLegRest.joints, 'Hips').restWorldPos[1];
  assert.ok(longHipY - shortHipY > 0.35, `expected hip height increase, got ${shortHipY} -> ${longHipY}`);
  const shortTorsoSpan = findJoint(shortLegRest.joints, 'Head').restWorldPos[1] - shortHipY;
  const longTorsoSpan = findJoint(longLegRest.joints, 'Head').restWorldPos[1] - longHipY;
  assert.ok(Math.abs(longTorsoSpan - shortTorsoSpan) < 1e-3, 'legLength must not stretch torso');

  // 3. shoulderWidth: 0.78 vs 1.28
  const narrowShoulderR = cloneRecipe(baseRecipe);
  narrowShoulderR.proportions.shoulderWidth = 0.78;
  const wideShoulderR = cloneRecipe(baseRecipe);
  wideShoulderR.proportions.shoulderWidth = 1.28;
  const narrowShoulderRest = applyProportionsAndBake(bundle, narrowShoulderR.proportions, false);
  const wideShoulderRest = applyProportionsAndBake(bundle, wideShoulderR.proportions, false);
  const narrowSpan =
    findJoint(narrowShoulderRest.joints, 'UpperArm_L').restWorldPos[0] -
    findJoint(narrowShoulderRest.joints, 'UpperArm_R').restWorldPos[0];
  const wideSpan =
    findJoint(wideShoulderRest.joints, 'UpperArm_L').restWorldPos[0] -
    findJoint(wideShoulderRest.joints, 'UpperArm_R').restWorldPos[0];
  assert.ok(wideSpan - narrowSpan > 0.12, `shoulder span delta too small: ${narrowSpan} -> ${wideSpan}`);

  // 4. hipWidth: 0.78 vs 1.32
  const narrowHipR = cloneRecipe(baseRecipe);
  narrowHipR.proportions.hipWidth = 0.78;
  const wideHipR = cloneRecipe(baseRecipe);
  wideHipR.proportions.hipWidth = 1.32;
  const narrowHipRest = applyProportionsAndBake(bundle, narrowHipR.proportions, false);
  const wideHipRest = applyProportionsAndBake(bundle, wideHipR.proportions, false);
  const narrowHipSpan =
    findJoint(narrowHipRest.joints, 'UpperLeg_L').restWorldPos[0] -
    findJoint(narrowHipRest.joints, 'UpperLeg_R').restWorldPos[0];
  const wideHipSpan =
    findJoint(wideHipRest.joints, 'UpperLeg_L').restWorldPos[0] -
    findJoint(wideHipRest.joints, 'UpperLeg_R').restWorldPos[0];
  assert.ok(wideHipSpan - narrowHipSpan > 0.08, `hip span delta too small: ${narrowHipSpan} -> ${wideHipSpan}`);

  // 5. headScale: 0.82 vs 1.28
  const smallHeadR = cloneRecipe(baseRecipe);
  smallHeadR.proportions.headScale = 0.82;
  const bigHeadR = cloneRecipe(baseRecipe);
  bigHeadR.proportions.headScale = 1.28;
  const smallHeadRest = applyProportionsAndBake(bundle, smallHeadR.proportions, false);
  const bigHeadRest = applyProportionsAndBake(bundle, bigHeadR.proportions, false);

  const headXWidth = (rest: typeof smallHeadRest): number => {
    let maxX = 0;
    for (let v = 0; v < rest.mesh.vertCount; v++) {
      const z = rest.mesh.vertZone[v];
      if (z === ZoneId.Head || z === ZoneId.FaceMask) {
        maxX = Math.max(maxX, Math.abs(rest.mesh.pos[v * 3]));
      }
    }
    return maxX * 2;
  };
  const smallHeadW = headXWidth(smallHeadRest);
  const bigHeadW = headXWidth(bigHeadRest);
  assert.ok(bigHeadW / smallHeadW > 1.45, `head width ratio too small: ${smallHeadW} -> ${bigHeadW}`);

  // Verify every extreme recipe passes grounding, symmetry, finite values, unit normals, and validateGlb
  for (const r of [shortR, tallR, shortLegR, longLegR, narrowShoulderR, wideShoulderR, narrowHipR, wideHipR, smallHeadR, bigHeadR]) {
    const rest = applyProportionsAndBake(bundle, r.proportions, false);
    const bounds = computeBounds(rest.mesh.pos);
    assert.ok(Math.abs(bounds.minY) < 1e-4, `minY=${bounds.minY}`);
    assertAllFinite(rest.mesh.pos, 'pos');
    assertUnitNormals(rest.mesh.normal);
    assertMeshXSymmetry(rest.mesh);
    assertJointsUnitScale(rest.joints);

    const glb = stack.exportGlb(r, true);
    const validation = validateGlb(glb, { expectedOutlinePacking: 'texcoord' });
    assert.equal(validation.ok, true, `GLB validation failed:\n${validation.errors.join('\n')}`);
  }
});

test('Skeleton.ts + CharacterStack.ts: bakeTPose: true raises A-pose arms cleanly and passes validateGlb', () => {
  const { manifest, binary } = loadCheckedInPlaceholder();
  const stack = new CharacterStack();
  const bundle = stack.loadArchetype(manifest, binary);

  const aPoseRest = applyProportionsAndBake(
    bundle,
    { height: 1.08, legLength: 1.12, shoulderWidth: 1.1, hipWidth: 1.05, headScale: 1.0 },
    false,
  );
  const tPoseRest = applyProportionsAndBake(
    bundle,
    { height: 1.08, legLength: 1.12, shoulderWidth: 1.1, hipWidth: 1.05, headScale: 1.0 },
    true,
  );

  const handLA = findJoint(aPoseRest.joints, 'Hand_L');
  const handRA = findJoint(aPoseRest.joints, 'Hand_R');
  const handLT = findJoint(tPoseRest.joints, 'Hand_L');
  const handRT = findJoint(tPoseRest.joints, 'Hand_R');
  const upperArmLT = findJoint(tPoseRest.joints, 'UpperArm_L');
  const upperArmRT = findJoint(tPoseRest.joints, 'UpperArm_R');

  assert.ok(handLT.restWorldPos[1] - handLA.restWorldPos[1] > 0.2, 'Hand_L Y should rise in T-pose');
  assert.ok(handRT.restWorldPos[1] - handRA.restWorldPos[1] > 0.2, 'Hand_R Y should rise in T-pose');
  assert.ok(
    Math.abs(handLT.restWorldPos[1] - upperArmLT.restWorldPos[1]) < 1e-3,
    'Hand_L should align horizontally with UpperArm_L in T-pose',
  );
  assert.ok(
    Math.abs(handRT.restWorldPos[1] - upperArmRT.restWorldPos[1]) < 1e-3,
    'Hand_R should align horizontally with UpperArm_R in T-pose',
  );

  // Verify T-pose vertices are grounded, symmetric, and pass validateGlb
  const bounds = computeBounds(tPoseRest.mesh.pos);
  assert.ok(Math.abs(bounds.minY) < 1e-4);
  assertMeshXSymmetry(tPoseRest.mesh);
  assertJointsUnitScale(tPoseRest.joints);

  const recipe = makeDefaultRecipe(manifest);
  recipe.proportions = { height: 1.08, legLength: 1.12, shoulderWidth: 1.1, hipWidth: 1.05, headScale: 1.0 };
  recipe.export.bakeTPose = true;

  const glb = stack.exportGlb(recipe, true);
  const validation = validateGlb(glb, { expectedOutlinePacking: 'texcoord' });
  assert.equal(validation.ok, true, `T-pose GLB validation failed:\n${validation.errors.join('\n')}`);

  // Confirm exported GLB mesh bounds match T-pose raised hands
  const parsed = parseGlb(glb);
  const posValues = readAccessor(
    parsed,
    parsed.json.meshes![0].primitives[0].attributes.POSITION,
  ).values as Float32Array;
  const glbBounds = computeBounds(posValues);
  assert.ok(Math.abs(glbBounds.minY) < 1e-4);
  assert.ok(glbBounds.maxX > 0.72, `expected wider T-pose arm reach in GLB, got maxX=${glbBounds.maxX}`);
});

test('Skinning.ts: LBS and DQS pose previews (idle, wave, squat) produce finite unit normals and distinct deformation', () => {
  const { manifest, binary } = loadCheckedInPlaceholder();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const rest = applyProportionsAndBake(
    bundle,
    { height: 1, legLength: 1, shoulderWidth: 1, hipWidth: 1, headScale: 1 },
    false,
  );

  const clips = ['idle', 'wave', 'squat'] as const;
  const lbsPositions: Record<string, Float32Array> = {};
  const dqsPositions: Record<string, Float32Array> = {};

  for (const clip of clips) {
    const posedWorlds = evaluateTestPose(rest.joints, clip, 0.35);
    assert.equal(posedWorlds.length, rest.joints.length * 16);
    assertAllFinite(posedWorlds, `posedWorlds(${clip})`);

    const outLbsPos = new Float32Array(rest.mesh.pos.length);
    const outLbsNorm = new Float32Array(rest.mesh.normal.length);
    skinMeshLbs(
      rest.mesh.pos,
      rest.mesh.normal,
      rest.mesh.boneIndices,
      rest.mesh.boneWeights,
      rest.joints,
      posedWorlds,
      outLbsPos,
      outLbsNorm,
    );
    assertAllFinite(outLbsPos, `lbsPos(${clip})`);
    assertUnitNormals(outLbsNorm);
    assert.ok(maxPositionDiff(rest.mesh.pos, outLbsPos) > 1e-3, `LBS ${clip} did not deform mesh`);
    lbsPositions[clip] = outLbsPos;

    const outDqsPos = new Float32Array(rest.mesh.pos.length);
    const outDqsNorm = new Float32Array(rest.mesh.normal.length);
    skinMeshDqs(
      rest.mesh.pos,
      rest.mesh.normal,
      rest.mesh.boneIndices,
      rest.mesh.boneWeights,
      rest.joints,
      posedWorlds,
      outDqsPos,
      outDqsNorm,
    );
    assertAllFinite(outDqsPos, `dqsPos(${clip})`);
    assertUnitNormals(outDqsNorm);
    assert.ok(maxPositionDiff(rest.mesh.pos, outDqsPos) > 1e-3, `DQS ${clip} did not deform mesh`);
    dqsPositions[clip] = outDqsPos;
  }

  // Distinct clips produce distinct poses
  assert.ok(maxPositionDiff(lbsPositions.idle, lbsPositions.wave) > 0.25);
  assert.ok(maxPositionDiff(lbsPositions.idle, lbsPositions.squat) > 0.25);
  assert.ok(maxPositionDiff(lbsPositions.wave, lbsPositions.squat) > 0.25);

  // DQS differs cleanly from LBS on large-rotation joints (squat knees / wave elbow)
  assert.ok(maxPositionDiff(lbsPositions.squat, dqsPositions.squat) > 1e-3);
  assert.ok(maxPositionDiff(lbsPositions.wave, dqsPositions.wave) > 1e-3);
});

test('SnapshotBufferPool: recycles buffers with zero new allocations across 10 frames after warming 3 slots', () => {
  const pool = new SnapshotBufferPool(3);
  const rvCount = 320;
  const idxCount = 1440;

  // Warm 3 slots
  const warmSlots = [
    pool.acquire(rvCount, idxCount),
    pool.acquire(rvCount, idxCount),
    pool.acquire(rvCount, idxCount),
  ];
  assert.equal(pool.allocCount, 3);
  assert.equal(pool.reuseCount, 0);

  for (const s of warmSlots) {
    const accepted = pool.recycle({
      positions: s.positions.buffer as ArrayBuffer,
      normals: s.normals.buffer as ArrayBuffer,
      tangents: s.tangents.buffer as ArrayBuffer,
      uv0: s.uv0.buffer as ArrayBuffer,
      outlineOct: s.outlineOct.buffer as ArrayBuffer,
      outlineParams: s.outlineParams.buffer as ArrayBuffer,
      indices: s.indices.buffer as ArrayBuffer,
    });
    assert.equal(accepted, true);
  }
  assert.equal(pool.poolSize, 3);

  // Across 10 subsequent frames (acquiring 2 active slots in flight and recycling), 0 new allocations!
  for (let frame = 0; frame < 10; frame++) {
    const active = pool.acquire(rvCount, idxCount);
    assert.equal(active.positions.length, rvCount * 3);
    assert.equal(active.indices.length, idxCount);
    const recycled = pool.recycle({
      positions: active.positions.buffer as ArrayBuffer,
      normals: active.normals.buffer as ArrayBuffer,
      tangents: active.tangents.buffer as ArrayBuffer,
      uv0: active.uv0.buffer as ArrayBuffer,
      outlineOct: active.outlineOct.buffer as ArrayBuffer,
      outlineParams: active.outlineParams.buffer as ArrayBuffer,
      indices: active.indices.buffer as ArrayBuffer,
    });
    assert.equal(recycled, true);
  }

  assert.equal(pool.allocCount, 3, 'expected zero new allocations after warming 3 slots');
  assert.equal(pool.reuseCount, 10);
});

test('WorkerRuntime: coalesces 10 rapid update messages into strictly 1 evaluation of the latest recipe', () => {
  const { manifest, binary } = loadCheckedInPlaceholder();
  const runtime = new WorkerRuntime(3);
  const baseRecipe = makeDefaultRecipe(manifest);

  const initOut = runtime.handleMessage({
    type: 'init',
    manifest,
    binary,
    recipe: baseRecipe,
  });
  assert.equal(initOut.length, 2);
  assert.equal(initOut[0].type, 'ready');
  assert.equal(initOut[1].type, 'snapshot');

  // Recycle initial snapshot buffer
  if (initOut[1].type === 'snapshot') {
    const s = initOut[1].snapshot;
    runtime.enqueue({
      type: 'recycle',
      buffers: {
        positions: s.positions.buffer as ArrayBuffer,
        normals: s.normals.buffer as ArrayBuffer,
        tangents: s.tangents.buffer as ArrayBuffer,
        uv0: s.uv0.buffer as ArrayBuffer,
        outlineOct: s.outlineOct.buffer as ArrayBuffer,
        outlineParams: s.outlineParams.buffer as ArrayBuffer,
        indices: s.indices.buffer as ArrayBuffer,
      },
    });
  }

  // Enqueue 10 rapid slider updates
  let latestRecipe = cloneRecipe(baseRecipe);
  for (let i = 1; i <= 10; i++) {
    const r = cloneRecipe(baseRecipe);
    r.proportions.height = 0.8 + i * 0.04; // 10th => 1.20
    r.proportions.shoulderWidth = 0.9 + i * 0.03; // 10th => 1.20
    runtime.enqueue({ type: 'update', recipe: r });
    latestRecipe = r;
  }

  assert.equal(runtime.getPendingUpdateCount(), 1);
  const batchOut = runtime.flush();
  assert.equal(runtime.getPendingUpdateCount(), 0);
  assert.equal(batchOut.length, 1, '10 rapid updates must coalesce into strictly 1 snapshot');
  assert.equal(batchOut[0].type, 'snapshot');

  if (batchOut[0].type === 'snapshot') {
    // Verify the single snapshot matches evaluating the 10th (latest) recipe directly
    const referenceStack = new CharacterStack();
    referenceStack.loadArchetype(manifest, binary);
    const expected = referenceStack.evaluate(latestRecipe);
    assert.deepEqual(batchOut[0].snapshot.positions, expected.positions);
    assert.deepEqual(batchOut[0].snapshot.normals, expected.normals);
  }

  // Verify export_glb via WorkerRuntime produces valid GLB
  const exportOut = runtime.handleMessage({
    type: 'export_glb',
    recipe: latestRecipe,
    requestId: 42,
  });
  assert.equal(exportOut.length, 1);
  assert.equal(exportOut[0].type, 'glb_ready');
  if (exportOut[0].type === 'glb_ready') {
    assert.equal(exportOut[0].requestId, 42);
    const val = validateGlb(exportOut[0].glb, { expectedOutlinePacking: 'texcoord' });
    assert.equal(val.ok, true, val.errors.join('\n'));
  }
});

test('CharacterStack: deterministic repeatability and < 16 ms single slider evaluation budget', () => {
  const { manifest, binary } = loadCheckedInPlaceholder();
  const stack = new CharacterStack();
  stack.loadArchetype(manifest, binary);

  const recipeA = makeDefaultRecipe(manifest);
  recipeA.proportions = {
    height: 1.14,
    legLength: 1.18,
    shoulderWidth: 0.92,
    hipWidth: 1.15,
    headScale: 0.94,
  };
  recipeA.pose = {
    enabled: true,
    skinningMode: 'lbs',
    clipName: 'wave',
    timeSec: 0.42,
  };

  const recipeB = makeDefaultRecipe(manifest);
  recipeB.proportions.height = 0.85;

  // First evaluation (warm JIT + test cold proportion bake)
  const snap1 = stack.evaluate(recipeA);
  // Switch to another recipe to bust baked cache, then return to recipeA
  stack.evaluate(recipeB);
  const snap2 = stack.evaluate(recipeA);

  assert.deepEqual(snap1.positions, snap2.positions, 'positions must be bit-identical');
  assert.deepEqual(snap1.normals, snap2.normals, 'normals must be bit-identical');
  assert.deepEqual(snap1.outlineOct, snap2.outlineOct, 'outlineOct must be bit-identical');

  // Measure uncached slider drag evaluation budget (< 16 ms)
  const timings: number[] = [];
  for (let i = 0; i < 10; i++) {
    const dragRecipe = cloneRecipe(recipeA);
    dragRecipe.proportions.height = 0.8 + i * 0.04;
    const snap = stack.evaluate(dragRecipe);
    timings.push(snap.evalTimeMs);
  }
  const maxEvalMs = Math.max(...timings);
  assert.ok(
    maxEvalMs < 16,
    `Single slider evaluation exceeded 16 ms budget: max=${maxEvalMs.toFixed(2)} ms (${timings.map((t) => t.toFixed(2)).join(', ')})`,
  );
});

test('CharacterStack + WorkerRuntime: dirty-stage caching, flipOutlineV polarity, transfer lists, and pre-init error handling', () => {
  const { manifest, binary } = loadCheckedInPlaceholder();

  // Pre-init error handling
  const coldRuntime = new WorkerRuntime(2);
  const coldRecipe = makeDefaultRecipe(manifest);
  const errOut = coldRuntime.handleMessage({ type: 'update', recipe: coldRecipe });
  assert.equal(errOut.length, 1);
  assert.equal(errOut[0].type, 'error');

  // Dirty-stage caching & flipOutlineV consistency
  const stack = new CharacterStack();
  stack.loadArchetype(manifest, binary);

  const r1 = makeDefaultRecipe(manifest);
  stack.evaluate(r1);
  const bakedRef1 = stack.getLastBakedRest();
  assert.ok(bakedRef1 !== null);

  // Changing only pose preserves cached bakedRest reference
  const r2 = cloneRecipe(r1);
  r2.pose = { enabled: true, skinningMode: 'dqs', clipName: 'squat', timeSec: 0.25 };
  stack.evaluate(r2);
  assert.equal(stack.getLastBakedRest(), bakedRef1, 'pose change must reuse cached bakedRest');

  // Changing bakeTPose invalidates cached bakedRest
  const r3 = cloneRecipe(r2);
  r3.export.bakeTPose = true;
  stack.evaluate(r3);
  assert.notEqual(stack.getLastBakedRest(), bakedRef1, 'bakeTPose change must re-bake rest state');

  // flipOutlineV polarity round-trip between evaluate() and exportGlb()
  const rNorm = makeDefaultRecipe(manifest);
  const rFlip = makeDefaultRecipe(manifest);
  rFlip.export.flipOutlineV = true;
  const snapNorm = stack.evaluate(rNorm);
  const snapFlip = stack.evaluate(rFlip);
  const glbFlip = stack.exportGlb(rFlip, false);
  const parsedFlip = parseGlb(glbFlip);
  const tc1Flip = readAccessor(
    parsedFlip,
    parsedFlip.json.meshes![0].primitives[0].attributes.TEXCOORD_1,
  ).values as Float32Array;

  for (let rv = 0; rv < snapNorm.renderVertCount; rv++) {
    const a = octDecode(snapNorm.outlineOct[rv * 2], snapNorm.outlineOct[rv * 2 + 1], false);
    const b = octDecode(snapFlip.outlineOct[rv * 2], snapFlip.outlineOct[rv * 2 + 1], true);
    const c = octDecode(tc1Flip[rv * 2], tc1Flip[rv * 2 + 1], true);
    assert.ok(Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < 1e-4);
    assert.ok(Math.hypot(a[0] - c[0], a[1] - c[1], a[2] - c[2]) < 1e-4);
  }

  // Transfer list uniqueness
  const snapTransfers = getWorkerOutTransferList({ type: 'snapshot', snapshot: snapNorm });
  assert.equal(snapTransfers.length, 7);
  assert.equal(new Set(snapTransfers).size, 7);
  const glbTransfers = getWorkerOutTransferList({ type: 'glb_ready', requestId: 1, glb: glbFlip });
  assert.equal(glbTransfers.length, 1);
});

