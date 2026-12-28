import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  HAIR_PRESETS,
  HAIR_PROFILES,
  HAIR_TIP_MODES,
  MaterialSlot,
  STANDARD_EXPRESSION_NAMES,
  type ArchetypeManifest,
} from '../src/core/types.ts';
import { loadArchetype } from '../src/core/archetypes/ArchetypeLoader.ts';
import { buildBishopFrames, sampleCatmullRom } from '../src/core/hair/BishopFrame.ts';
import { generateBasicHair } from '../src/core/hair/HairBuilder.ts';
import { validateGlb, parseGlb } from '../src/core/io/GltfValidator.ts';
import { validateVrm } from '../src/core/io/VrmPacker.ts';
import {
  cloneRecipe,
  createDefaultHairParams,
  createDefaultRecipe,
  deserializeRecipe,
  serializeRecipe,
} from '../src/core/io/RecipeSchema.ts';
import { CharacterStack } from '../src/core/pipeline/CharacterStack.ts';
import { WorkerRuntime } from '../src/core/pipeline/CoreWorker.ts';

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

test('buildBishopFrames yields twist-free orthonormal frames over a 180° vertical arch', () => {
  const pts = sampleCatmullRom(
    [
      [0, 1.5, 0.12],
      [0, 1.78, 0.08],
      [0, 1.85, -0.02],
      [0, 1.74, -0.14],
      [0, 1.35, -0.16],
    ],
    24,
  );
  const frames = buildBishopFrames(pts, [0, 0, 1]);
  assert.equal(frames.length, 25);

  for (let i = 0; i < frames.length; i++) {
    const f = frames[i];
    const tLen = Math.hypot(...f.tangent);
    const nLen = Math.hypot(...f.normal);
    const bLen = Math.hypot(...f.binormal);
    assert.ok(Math.abs(tLen - 1) < 1e-5);
    assert.ok(Math.abs(nLen - 1) < 1e-5);
    assert.ok(Math.abs(bLen - 1) < 1e-5);

    const dotTN = f.tangent[0] * f.normal[0] + f.tangent[1] * f.normal[1] + f.tangent[2] * f.normal[2];
    const dotTB = f.tangent[0] * f.binormal[0] + f.tangent[1] * f.binormal[1] + f.tangent[2] * f.binormal[2];
    const dotNB = f.normal[0] * f.binormal[0] + f.normal[1] * f.binormal[1] + f.normal[2] * f.binormal[2];
    assert.ok(Math.abs(dotTN) < 1e-5);
    assert.ok(Math.abs(dotTB) < 1e-5);
    assert.ok(Math.abs(dotNB) < 1e-5);

    if (i > 0) {
      const prev = frames[i - 1];
      const continuity =
        f.normal[0] * prev.normal[0] +
        f.normal[1] * prev.normal[1] +
        f.normal[2] * prev.normal[2];
      assert.ok(continuity > 0.85, `Frame twist discontinuity at step ${i}: dot=${continuity}`);
    }
  }
});

test('generateBasicHair: all 4 presets x 4 profiles x 2 tip modes are valid, finite, and quad-clean in blunt mode', () => {
  const { manifest, binary } = loadPlaceholder();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });

  assert.equal(
    generateBasicHair(bundle.mesh, bundle.joints, createDefaultHairParams(), false),
    null,
  );

  for (const preset of HAIR_PRESETS) {
    if (preset === 'none') continue;
    for (const profile of HAIR_PROFILES) {
      for (const tipMode of HAIR_TIP_MODES) {
        const hair = generateBasicHair(
          bundle.mesh,
          bundle.joints,
          {
            ...createDefaultHairParams(),
            preset,
            profile,
            tipMode,
            strandCount: 16,
          },
          false,
        );
        assert.ok(hair !== null);
        assert.ok(hair.vertCount > 0);
        assert.ok(hair.indexCount > 0 && hair.indexCount % 3 === 0);

        if (tipMode === 'blunt') {
          assert.equal(
            hair.quadCount * 6,
            hair.indexCount,
            `Expected 100% quad output in blunt mode for ${preset}/${profile}`,
          );
        }

        for (let v = 0; v < hair.vertCount; v++) {
          assert.equal(hair.materialSlots[v], MaterialSlot.Hair);
          const nLen = Math.hypot(
            hair.normals[v * 3],
            hair.normals[v * 3 + 1],
            hair.normals[v * 3 + 2],
          );
          assert.ok(Number.isFinite(nLen) && Math.abs(nLen - 1) < 1e-4);
          const tLen = Math.hypot(
            hair.tangents[v * 4],
            hair.tangents[v * 4 + 1],
            hair.tangents[v * 4 + 2],
          );
          assert.ok(Number.isFinite(tLen) && Math.abs(tLen - 1) < 1e-4);
          const wSum: number =
            hair.boneWeights[v * 4] +
            hair.boneWeights[v * 4 + 1] +
            hair.boneWeights[v * 4 + 2] +
            hair.boneWeights[v * 4 + 3];
          assert.ok(Math.abs(wSum - 1) < 1e-4);
        }

        for (let i = 0; i < hair.indices.length; i++) {
          assert.ok(hair.indices[i] < hair.vertCount);
        }
        for (let t = 0; t < hair.triangleMaterials.length; t++) {
          assert.equal(hair.triangleMaterials[t], MaterialSlot.Hair);
        }
      }
    }
  }
});

test('generateBasicHair maintains X-balanced silhouette when mirrorSymmetry is enabled', () => {
  const { manifest, binary } = loadPlaceholder();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const hair = generateBasicHair(
    bundle.mesh,
    bundle.joints,
    { ...createDefaultHairParams(), preset: 'short_bob', mirrorSymmetry: true },
    false,
  );
  assert.ok(hair !== null);

  let minX = Infinity;
  let maxX = -Infinity;
  for (let v = 0; v < hair.vertCount; v++) {
    const x = hair.positions[v * 3];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
  }
  assert.ok(
    Math.abs(Math.abs(minX) - Math.abs(maxX)) < 1e-4,
    `Expected mirrored X extents, got minX=${minX}, maxX=${maxX}`,
  );
});

test('CharacterStack exports valid GLB & VRM 1.0 with long_straight hair and AnimeHair MToon material', () => {
  const { manifest, binary } = loadPlaceholder();
  const stack = new CharacterStack();
  stack.loadArchetype(manifest, binary);

  const recipe = makeDefaultRecipe(manifest);
  recipe.hair.preset = 'long_straight';
  recipe.hair.length = 1.15;
  recipe.hair.strandCount = 20;

  const glb = stack.exportGlb(recipe);
  const glbRes = validateGlb(glb);
  assert.equal(glbRes.ok, true, `GLB validation failed: ${glbRes.errors.join('; ')}`);
  assert.equal(glbRes.stats.morphTargetCount, STANDARD_EXPRESSION_NAMES.length);

  const vrm = stack.exportVrm(recipe, { name: 'HairAvatar' });
  const vrmRes = validateVrm(vrm);
  assert.equal(vrmRes.ok, true, `VRM validation failed: ${vrmRes.errors.join('; ')}`);
  const parsedVrm = parseGlb(vrm);
  const matNames = (parsedVrm.json.materials ?? []).map((m) => String(m.name ?? ''));
  assert.ok(matNames.includes('AnimeHair'), `Expected AnimeHair material in ${matNames.join(', ')}`);

  // Verify LBS pose skinning moves hair vertices with Head animation
  const restSnap = stack.evaluate(recipe);
  const posedRecipe = cloneRecipe(recipe);
  posedRecipe.pose.enabled = true;
  posedRecipe.pose.clipName = 'idle';
  posedRecipe.pose.timeSec = 1.0;
  const posedSnap = stack.evaluate(posedRecipe);
  let hairMoved = false;
  for (let v = 0; v < posedSnap.renderVertCount; v++) {
    if (posedSnap.materialSlots?.[v] !== MaterialSlot.Hair) continue;
    const o = v * 3;
    const d = Math.hypot(
      posedSnap.positions[o] - restSnap.positions[o],
      posedSnap.positions[o + 1] - restSnap.positions[o + 1],
      posedSnap.positions[o + 2] - restSnap.positions[o + 2],
    );
    if (d > 1e-4) {
      hairMoved = true;
      break;
    }
  }
  assert.equal(hairMoved, true, 'Expected hair vertices to move under Head/Chest pose skinning');
});

test('RecipeSchema migrates legacy JSON without hair and validates M3 hair bounds', () => {
  const { manifest } = loadPlaceholder();
  const base = makeDefaultRecipe(manifest);
  const withoutHair = JSON.parse(serializeRecipe(base)) as Record<string, unknown>;
  delete withoutHair.hair;

  const migrated = deserializeRecipe(JSON.stringify(withoutHair));
  assert.equal(migrated.hair.preset, 'none');
  assert.equal(migrated.hair.profile, 'vfold');

  const custom = cloneRecipe(migrated);
  custom.hair = {
    ...createDefaultHairParams(),
    preset: 'spiky',
    profile: 'diamond',
    tipMode: 'blunt',
    length: 1.4,
    volume: 1.25,
    bangsLength: 0.9,
    strandWidth: 1.15,
    strandCount: 24,
    scalpOffset: 0.012,
    mirrorSymmetry: false,
  };
  assert.deepEqual(deserializeRecipe(serializeRecipe(custom)), custom);

  const bad = cloneRecipe(custom);
  bad.hair.strandCount = 15.5;
  assert.throws(() => serializeRecipe(bad));
});

test('WorkerRuntime toggles hair presets cleanly, bumps topologyRevision, recycles buffers, and stays < 16ms warm', () => {
  const { manifest, binary } = loadPlaceholder();
  const runtime = new WorkerRuntime(3);
  const recipe = makeDefaultRecipe(manifest);

  const initOut = runtime.handleMessage({ type: 'init', manifest, binary, recipe });
  const baseSnap = initOut.find((m) => m.type === 'snapshot');
  assert.ok(baseSnap && baseSnap.type === 'snapshot');
  const rev0 = baseSnap.snapshot.topologyRevision;
  const baseVerts = baseSnap.snapshot.renderVertCount;

  const bobRecipe = cloneRecipe(recipe);
  bobRecipe.hair.preset = 'short_bob';
  const bobOut = runtime.handleMessage({ type: 'update', recipe: bobRecipe });
  const bobSnap = bobOut.find((m) => m.type === 'snapshot');
  assert.ok(bobSnap && bobSnap.type === 'snapshot');
  assert.ok(bobSnap.snapshot.topologyRevision > rev0);
  assert.ok(bobSnap.snapshot.renderVertCount > baseVerts);

  // Warm pool with bob-sized slot and verify zero extra allocations
  const s = bobSnap.snapshot;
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
  const allocsBefore = runtime.pool.allocCount;
  const bobOut2 = runtime.handleMessage({ type: 'update', recipe: bobRecipe });
  const bobSnap2 = bobOut2.find((m) => m.type === 'snapshot');
  assert.ok(bobSnap2 && bobSnap2.type === 'snapshot');
  assert.equal(runtime.pool.allocCount, allocsBefore);
  assert.ok(
    bobSnap2.snapshot.evalTimeMs < 16,
    `Expected warm hair evaluate < 16ms, got ${bobSnap2.snapshot.evalTimeMs.toFixed(2)}ms`,
  );

  // Switch preset to long_straight -> bumps revision again
  const longRecipe = cloneRecipe(bobRecipe);
  longRecipe.hair.preset = 'long_straight';
  const longOut = runtime.handleMessage({ type: 'update', recipe: longRecipe });
  const longSnap = longOut.find((m) => m.type === 'snapshot');
  assert.ok(longSnap && longSnap.type === 'snapshot');
  assert.ok(longSnap.snapshot.topologyRevision > bobSnap2.snapshot.topologyRevision);
});
