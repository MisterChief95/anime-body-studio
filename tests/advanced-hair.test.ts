import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  HAIR_TIP_MODES,
  MaterialSlot,
  type ArchetypeManifest,
  type HairPresetId,
} from '../src/core/types.ts';
import { loadArchetype } from '../src/core/archetypes/ArchetypeLoader.ts';
import { computeHeadFaceBounds } from '../src/core/face/FaceMorphs.ts';
import { generateBasicHair } from '../src/core/hair/HairBuilder.ts';
import { appendPulledBackScalpDome, type HairAppendTarget } from '../src/core/hair/ScalpFlowDome.ts';
import { validateGlb } from '../src/core/io/GltfValidator.ts';
import { validateVrm } from '../src/core/io/VrmPacker.ts';
import {
  cloneRecipe,
  createDefaultHairParams,
  createDefaultRecipe,
  deserializeRecipe,
  serializeRecipe,
} from '../src/core/io/RecipeSchema.ts';
import { CharacterStack } from '../src/core/pipeline/CharacterStack.ts';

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

const M6_PRESETS: readonly HairPresetId[] = [
  'ponytail',
  'twintails',
  'twin_braids',
  'single_braid',
  'twin_buns',
  'high_bun',
];

test('ScalpFlowDome generates all-quad pulled-back dome with tension ridges and clamped centerline', () => {
  const { manifest, binary } = loadPlaceholder();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const bounds = computeHeadFaceBounds(bundle.mesh, bundle.joints);

  const runDome = (ridges: number) => {
    const positions: number[] = [];
    const uvs: number[] = [];
    const quads: number[] = [];
    const tris: number[] = [];
    const target: HairAppendTarget = {
      addVert: (p, u, v) => {
        const idx = positions.length / 3;
        positions.push(p[0], p[1], p[2]);
        uvs.push(u, v);
        return idx;
      },
      addQuad: (a, b, c, d) => { quads.push(a, b, c, d); },
      addTri: (a, b, c) => { tris.push(a, b, c); },
    };
    appendPulledBackScalpDome(
      target,
      bounds,
      4,
      0.008,
      [
        { pos: [0.09, bounds.centerY + 0.04, bounds.centerZ - 0.06] },
        { pos: [-0.09, bounds.centerY + 0.04, bounds.centerZ - 0.06] },
      ],
      ridges,
    );
    return { positions, uvs, quads, tris };
  };

  const smooth = runDome(0);
  const ridged = runDome(0.8);
  assert.equal(smooth.tris.length, 0);
  assert.ok(smooth.quads.length > 0);
  for (let i = 0; i < smooth.uvs.length; i++) {
    assert.ok(smooth.uvs[i] >= 0 && smooth.uvs[i] <= 1);
  }

  let maxDiff = 0;
  for (let i = 0; i < smooth.positions.length; i++) {
    const d = Math.abs(ridged.positions[i] - smooth.positions[i]);
    if (d > maxDiff) maxDiff = d;
  }
  assert.ok(maxDiff > 5e-4, 'Expected tension ridges to displace pulled-back dome');
});

test('All 6 M6 advanced hair presets pass quad/normal/tangent/weight/boneChain invariants', () => {
  const { manifest, binary } = loadPlaceholder();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });

  for (const preset of M6_PRESETS) {
    for (const tipMode of HAIR_TIP_MODES) {
      const hair = generateBasicHair(
        bundle.mesh,
        bundle.joints,
        {
          ...createDefaultHairParams(),
          preset,
          tipMode,
          braidSegments: 10,
        },
        false,
      );
      assert.ok(hair !== null);
      assert.ok(hair.vertCount > 50);
      assert.ok(hair.boneChains.length > 0, `Expected boneChains for ${preset}`);

      if (tipMode === 'blunt') {
        assert.equal(
          hair.quadCount * 6,
          hair.indexCount,
          `Expected 100% quad topology in blunt mode for ${preset}`,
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

      if (preset === 'twintails' || preset === 'twin_braids' || preset === 'twin_buns') {
        let minX = Infinity;
        let maxX = -Infinity;
        for (let v = 0; v < hair.vertCount; v++) {
          const x = hair.positions[v * 3];
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
        }
        assert.ok(
          Math.abs(Math.abs(minX) - Math.abs(maxX)) < 1e-3,
          `Symmetric preset ${preset} imbalanced: minX=${minX}, maxX=${maxX}`,
        );
      }
    }
  }
});

test('CharacterStack exports twintails and twin_braids to valid GLB & VRM 1.0 under 16ms warm', () => {
  const { manifest, binary } = loadPlaceholder();
  const stack = new CharacterStack();
  stack.loadArchetype(manifest, binary);

  for (const preset of ['twintails', 'twin_braids'] as const) {
    const recipe = makeDefaultRecipe(manifest);
    recipe.hair.preset = preset;
    recipe.hair.braidSegments = 12;

    stack.evaluate(recipe);
    const warmSnap = stack.evaluate(recipe);
    assert.ok(warmSnap.evalTimeMs < 16, `Expected warm ${preset} < 16ms, got ${warmSnap.evalTimeMs.toFixed(2)}ms`);
    assert.ok(stack.getLastHairBoneChains().length >= 2);

    assert.equal(validateGlb(stack.exportGlb(recipe)).ok, true);
    assert.equal(validateVrm(stack.exportVrm(recipe)).ok, true);
  }
});

test('RecipeSchema migrates legacy hair params missing M6 fields and rejects bad braidSegments', () => {
  const { manifest } = loadPlaceholder();
  const base = makeDefaultRecipe(manifest);
  const raw = JSON.parse(serializeRecipe(base)) as { hair: Record<string, unknown> };
  delete raw.hair.tieHeight;
  delete raw.hair.tieSpread;
  delete raw.hair.braidSegments;
  delete raw.hair.bunSize;
  delete raw.hair.tensionRidges;

  const migrated = deserializeRecipe(JSON.stringify(raw));
  assert.equal(migrated.hair.braidSegments, 12);
  assert.equal(migrated.hair.bunSize, 1.0);

  const bad = cloneRecipe(migrated);
  bad.hair.braidSegments = 9.5;
  assert.throws(() => serializeRecipe(bad));
});
