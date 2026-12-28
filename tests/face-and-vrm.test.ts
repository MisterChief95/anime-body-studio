import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  STANDARD_EXPRESSION_NAMES,
  VertFlag,
  ZoneId,
  type ArchetypeManifest,
} from '../src/core/types.ts';
import { loadArchetype } from '../src/core/archetypes/ArchetypeLoader.ts';
import {
  adaptMorphsTangentSpace,
  applyEyeGaze,
  applyFaceShapeDeformation,
  computeEyePivots,
  ensureStandardExpressionMorphs,
} from '../src/core/face/FaceMorphs.ts';
import {
  DEFAULT_ANIME_PALETTE,
  cloneRecipe,
  createDefaultRecipe,
  deserializeRecipe,
  serializeRecipe,
} from '../src/core/io/RecipeSchema.ts';
import { parseGlb } from '../src/core/io/GltfValidator.ts';
import {
  VRM_PRESET_EXPRESSIONS,
  VRM_REQUIRED_HUMANOID_BONES,
  packVrm,
  validateVrm,
} from '../src/core/io/VrmPacker.ts';
import { computeRenderGeometryAttributes, octDecode } from '../src/core/mesh/Normals.ts';
import { buildRenderVertexTable } from '../src/core/mesh/RenderVertexTable.ts';
import { triangulateQuadMesh } from '../src/core/mesh/Triangulate.ts';
import { applyProportionsAndBake } from '../src/core/rig/Skeleton.ts';
import { CharacterStack } from '../src/core/pipeline/CharacterStack.ts';
import { WorkerRuntime, getWorkerOutTransferList } from '../src/core/pipeline/CoreWorker.ts';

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

test('applyFaceShapeDeformation preserves centerline x=0 and exact X-symmetry across all 8 sliders', () => {
  const { manifest, binary } = loadPlaceholder();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const basePos = new Float32Array(bundle.mesh.pos);

  applyFaceShapeDeformation(bundle.mesh, bundle.joints, {
    jawWidth: 0.7,
    chinLength: 0.5,
    cheekFullness: -0.6,
    eyeSize: 0.8,
    eyeSpacing: 0.4,
    eyeHeight: -0.5,
    noseBridge: 0.9,
    mouthWidth: 0.6,
  });

  let movedVerts = 0;
  for (let v = 0; v < bundle.mesh.vertCount; v++) {
    const o = v * 3;
    const d = Math.hypot(
      bundle.mesh.pos[o] - basePos[o],
      bundle.mesh.pos[o + 1] - basePos[o + 1],
      bundle.mesh.pos[o + 2] - basePos[o + 2],
    );
    if (d > 1e-6) movedVerts++;

    const mv = bundle.mesh.mirrorVert[v];
    if (mv === v || (bundle.mesh.vertFlags[v] & VertFlag.Centerline) !== 0) {
      assert.equal(bundle.mesh.pos[o], 0, `Centerline vertex ${v} drifted off x=0`);
    } else if (mv >= 0) {
      assert.ok(
        Math.abs(bundle.mesh.pos[o] + bundle.mesh.pos[mv * 3]) < 1e-5,
        `X-symmetry violated for (${v}, ${mv})`,
      );
      assert.ok(
        Math.abs(bundle.mesh.pos[o + 1] - bundle.mesh.pos[mv * 3 + 1]) < 1e-5,
        `Y-symmetry violated for (${v}, ${mv})`,
      );
      assert.ok(
        Math.abs(bundle.mesh.pos[o + 2] - bundle.mesh.pos[mv * 3 + 2]) < 1e-5,
        `Z-symmetry violated for (${v}, ${mv})`,
      );
    }
  }
  assert.ok(movedVerts > 0, 'Expected face shape deformation to displace face vertices');
});

test('computeEyePivots + applyEyeGaze rotates only Eye vertices around behind-iris pivots', () => {
  const { manifest, binary } = loadPlaceholder();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const offset: [number, number, number] = [0, 0, -0.02];
  const pivots = computeEyePivots(bundle.mesh, bundle.joints, offset);

  assert.ok(Math.abs(pivots.leftPivot[0] + pivots.rightPivot[0]) < 1e-6);
  assert.equal(pivots.leftPivot[2], pivots.leftCenter[2] - 0.02);

  // Tag two symmetric FaceMask front vertices as Eyes to exercise the rotation path directly
  const eyeCandidates: number[] = [];
  for (let v = 0; v < bundle.mesh.vertCount; v++) {
    if (bundle.mesh.vertZone[v] === ZoneId.FaceMask && Math.abs(bundle.mesh.pos[v * 3]) > 1e-4) {
      eyeCandidates.push(v);
    }
  }
  assert.ok(eyeCandidates.length >= 2, 'Expected symmetric FaceMask vertices in placeholder_v1');
  const vL = eyeCandidates.find((v) => bundle.mesh.pos[v * 3] > 0)!;
  const vR = bundle.mesh.mirrorVert[vL];
  bundle.mesh.vertZone[vL] = ZoneId.Eyes;
  bundle.mesh.vertZone[vR] = ZoneId.Eyes;

  const pos = new Float32Array(bundle.mesh.pos);
  const changed = applyEyeGaze(pos, bundle.mesh, bundle.joints, offset, { yaw: 15, pitch: -10 });
  assert.equal(changed, true);

  for (let v = 0; v < bundle.mesh.vertCount; v++) {
    const o = v * 3;
    const dist = Math.hypot(
      pos[o] - bundle.mesh.pos[o],
      pos[o + 1] - bundle.mesh.pos[o + 1],
      pos[o + 2] - bundle.mesh.pos[o + 2],
    );
    if (v === vL || v === vR) {
      assert.ok(dist > 1e-4, `Expected Eye vertex ${v} to rotate`);
    } else {
      assert.equal(dist, 0, `Non-eye vertex ${v} should not move during gaze`);
    }
  }
});

test('adaptMorphsTangentSpace + ensureStandardExpressionMorphs produces all 12 symmetric expressions', () => {
  const { manifest, binary } = loadPlaceholder();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const baseRecipe = makeDefaultRecipe(manifest);
  const scaled = applyProportionsAndBake(
    bundle,
    { ...baseRecipe.proportions, headScale: 1.25 },
    false,
  );
  const adapted = adaptMorphsTangentSpace(bundle.mesh, scaled.mesh, bundle.morphs);
  const all = ensureStandardExpressionMorphs(scaled.mesh, scaled.joints, adapted);

  const names = all.map((m) => m.name);
  for (const std of STANDARD_EXPRESSION_NAMES) {
    assert.ok(names.includes(std), `Missing standard expression "${std}"`);
  }

  // Verify headScale 1.25 scaled blinkLeft delta magnitude upward
  const baseBlink = bundle.morphs.find((m) => m.name === 'blinkLeft')!;
  const adaptedBlink = all.find((m) => m.name === 'blinkLeft')!;
  const adaptedBlinkR = all.find((m) => m.name === 'blinkRight')!;

  const mag = (arr: Float32Array) => {
    let s = 0;
    for (let i = 0; i < arr.length; i++) s += arr[i] * arr[i];
    return Math.sqrt(s);
  };
  assert.ok(mag(adaptedBlink.deltas) > mag(baseBlink.deltas) * 1.1);
  assert.ok(Math.abs(mag(adaptedBlink.deltas) - mag(adaptedBlinkR.deltas)) < 1e-5);

  // Verify mirrored X-symmetry between blinkLeft and blinkRight
  for (let v = 0; v < scaled.mesh.vertCount; v++) {
    const mv = scaled.mesh.mirrorVert[v];
    if (mv < 0) continue;
    assert.ok(Math.abs(adaptedBlink.deltas[v * 3] + adaptedBlinkR.deltas[mv * 3]) < 1e-5);
    assert.ok(Math.abs(adaptedBlink.deltas[v * 3 + 1] - adaptedBlinkR.deltas[mv * 3 + 1]) < 1e-5);
    assert.ok(Math.abs(adaptedBlink.deltas[v * 3 + 2] - adaptedBlinkR.deltas[mv * 3 + 2]) < 1e-5);
  }
});

test('computeRenderGeometryAttributes with faceNormalTransfer smooths face normals cleanly', () => {
  const { manifest, binary } = loadPlaceholder();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const table = buildRenderVertexTable(bundle.mesh);
  const indices = triangulateQuadMesh(bundle.mesh, table);

  const rawAttrs = computeRenderGeometryAttributes(bundle.mesh, table, indices, false, 0);
  const smoothAttrs = computeRenderGeometryAttributes(bundle.mesh, table, indices, false, 1.0);

  let faceChanged = 0;
  for (let rv = 0; rv < table.renderVertCount; rv++) {
    const r3 = rv * 3;
    const len = Math.hypot(
      smoothAttrs.normals[r3],
      smoothAttrs.normals[r3 + 1],
      smoothAttrs.normals[r3 + 2],
    );
    assert.ok(Number.isFinite(len) && Math.abs(len - 1) < 1e-4);

    const diff = Math.hypot(
      smoothAttrs.normals[r3] - rawAttrs.normals[r3],
      smoothAttrs.normals[r3 + 1] - rawAttrs.normals[r3 + 1],
      smoothAttrs.normals[r3 + 2] - rawAttrs.normals[r3 + 2],
    );
    const mv = table.renderToMeshVert[rv];
    if (bundle.mesh.vertZone[mv] === ZoneId.FaceMask && diff > 1e-3) {
      faceChanged += 1;
    }

    // Verify outline oct decodes to valid unit vector
    const [ox, oy, oz] = octDecode(smoothAttrs.outlineOct[rv * 2], smoothAttrs.outlineOct[rv * 2 + 1]);
    assert.ok(Math.abs(Math.hypot(ox, oy, oz) - 1) < 1e-3);
  }
  assert.ok(faceChanged > 0, 'Expected faceNormalTransfer=1.0 to modify FaceMask normals');
});

test('RecipeSchema is backward-compatible with M1 v2 JSON and validates M2 fields strictly', () => {
  const { manifest } = loadPlaceholder();
  const legacyM1Json = JSON.stringify({
    schemaVersion: 2,
    archetype: {
      id: manifest.id,
      version: manifest.version,
      topologyHash: manifest.topologyHash,
      tagsHash: manifest.tagsHash,
      eyePivotOffset: manifest.eyePivotOffset,
    },
    proportions: {
      height: 1.0,
      legLength: 1.0,
      shoulderWidth: 1.0,
      hipWidth: 1.0,
      headScale: 1.0,
    },
    materials: {
      skinBase: '#FFE6D8',
      skinShadow: '#E6B2A2',
      outlineColor: '#2A1E24',
      eyeColor: '#3B6FD8',
    },
    pose: {
      enabled: false,
      skinningMode: 'lbs',
      clipName: 'idle',
      timeSec: 0,
    },
    export: {
      outlinePacking: 'texcoord',
      flipOutlineV: false,
      bakeTPose: false,
      embedControlRigMeta: true,
    },
  });

  const migrated = deserializeRecipe(legacyM1Json);
  assert.equal(migrated.face.shape.jawWidth, 0);
  assert.equal(migrated.face.expression.preset, 'none');
  assert.equal(migrated.materials.hairColor, DEFAULT_ANIME_PALETTE.hairColor);
  assert.equal(migrated.materials.faceNormalTransfer, DEFAULT_ANIME_PALETTE.faceNormalTransfer);

  // Round-trip mutated M2 recipe
  const mutated = cloneRecipe(migrated);
  mutated.face.shape.jawWidth = -0.35;
  mutated.face.eyeGaze.yaw = 12;
  mutated.face.expression = { preset: 'surprised', weight: 0.8 };
  mutated.materials.shadeToony = 0.92;
  const roundTripped = deserializeRecipe(serializeRecipe(mutated));
  assert.deepEqual(roundTripped, mutated);

  // Reject out-of-range M2 fields
  const bad = cloneRecipe(mutated);
  bad.face.eyeGaze.yaw = 90;
  assert.throws(() => serializeRecipe(bad));
});

test('CharacterStack.exportVrm + validateVrm forces T-pose bake and emits compliant VRM 1.0', () => {
  const { manifest, binary } = loadPlaceholder();
  const stack = new CharacterStack();
  stack.loadArchetype(manifest, binary);

  const recipe = makeDefaultRecipe(manifest);
  recipe.export.bakeTPose = false; // VRM must force T-pose bake anyway!
  recipe.proportions.headScale = 1.15;
  recipe.face.shape.cheekFullness = 0.4;

  const vrm = stack.exportVrm(recipe, { name: 'TestAnimeAvatar' });
  assert.equal(recipe.export.bakeTPose, false, 'exportVrm must not mutate caller recipe');

  const result = validateVrm(vrm, { expectedOutlinePacking: 'texcoord' });
  assert.equal(result.ok, true, `VRM validation failed: ${result.errors.join('; ')}`);
  assert.equal(result.vrmSpecVersion, '1.0');
  assert.equal(result.tPosePassed, true);
  assert.ok(result.humanoidBoneCount >= VRM_REQUIRED_HUMANOID_BONES.length);
  assert.equal(result.expressionPresetCount, VRM_PRESET_EXPRESSIONS.length);
  assert.ok(result.mtoonMaterialCount >= 1);
  assert.equal(result.stats.morphTargetCount, STANDARD_EXPRESSION_NAMES.length);

  // Negative test: unbaked A-pose packVrm must fail validateVrm T-pose check
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const table = buildRenderVertexTable(bundle.mesh);
  const indices = triangulateQuadMesh(bundle.mesh, table);
  const attrs = computeRenderGeometryAttributes(bundle.mesh, table, indices, false);
  const rvCount = table.renderVertCount;
  const bi = new Uint16Array(rvCount * 4);
  const bw = new Float32Array(rvCount * 4);
  for (let rv = 0; rv < rvCount; rv++) {
    const mv = table.renderToMeshVert[rv];
    bi.set(bundle.mesh.boneIndices.subarray(mv * 4, mv * 4 + 4), rv * 4);
    bw.set(bundle.mesh.boneWeights.subarray(mv * 4, mv * 4 + 4), rv * 4);
  }
  const unbakedVrm = packVrm({
    positions: attrs.positions,
    normals: attrs.normals,
    tangents: attrs.tangents,
    uv0: attrs.uv0,
    outlineOct: attrs.outlineOct,
    outlineParams: attrs.outlineParams,
    indices,
    renderBoneIndices: bi,
    renderBoneWeights: bw,
    joints: bundle.joints, // A-pose (30° down)
    materials: recipe.materials,
    exportSettings: recipe.export,
  });
  const badTPoseResult = validateVrm(unbakedVrm);
  assert.equal(badTPoseResult.ok, false);
  assert.equal(badTPoseResult.tPosePassed, false);

  // Confirm vertexCount isn't duplicated across multi-primitive MToon splits
  const parsedVrm = parseGlb(vrm);
  assert.ok((parsedVrm.json.meshes?.[0]?.primitives?.length ?? 0) >= 2);
  assert.equal(result.stats.vertexCount, table.renderVertCount);
});

test('WorkerRuntime handles export_vrm and CharacterStack.evaluate stays under 16ms with M2 active', () => {
  const { manifest, binary } = loadPlaceholder();
  const runtime = new WorkerRuntime(3);
  const recipe = makeDefaultRecipe(manifest);
  recipe.face.shape.jawWidth = 0.3;
  recipe.face.expression = { preset: 'happy', weight: 0.75 };
  recipe.face.eyeGaze = { yaw: 8, pitch: 4 };
  recipe.materials.faceNormalTransfer = 0.9;

  const initOut = runtime.handleMessage({ type: 'init', manifest, binary, recipe });
  const snapMsg = initOut.find((m) => m.type === 'snapshot');
  assert.ok(snapMsg && snapMsg.type === 'snapshot');
  assert.ok(snapMsg.snapshot.materialSlots instanceof Float32Array);
  assert.equal(snapMsg.snapshot.materialSlots.length, snapMsg.snapshot.renderVertCount);
  assert.ok(snapMsg.snapshot.evalTimeMs < 50, 'Initial cold bake should stay fast');

  // Verify transfer list still contains ONLY the 7 pooled GPU buffers (not materialSlots)
  const transfer = getWorkerOutTransferList(snapMsg);
  assert.equal(transfer.length, 7);

  // Warm evaluate budget check
  const warmSnap = runtime.stack.evaluate(recipe);
  assert.ok(
    warmSnap.evalTimeMs < 16,
    `Expected warm M2 evaluate < 16ms, got ${warmSnap.evalTimeMs.toFixed(2)}ms`,
  );

  // Export VRM via worker protocol
  const vrmOut = runtime.handleMessage({ type: 'export_vrm', recipe, requestId: 42 });
  assert.equal(vrmOut.length, 1);
  assert.equal(vrmOut[0].type, 'vrm_ready');
  if (vrmOut[0].type === 'vrm_ready') {
    assert.equal(vrmOut[0].requestId, 42);
    const vrmTransfer = getWorkerOutTransferList(vrmOut[0]);
    assert.deepEqual(vrmTransfer, [vrmOut[0].vrm]);
    assert.equal(validateVrm(vrmOut[0].vrm).ok, true);
  }
});
