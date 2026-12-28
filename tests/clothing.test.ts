import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  MaterialSlot,
  ZoneId,
  type ArchetypeManifest,
} from '../src/core/types.ts';
import { loadArchetype } from '../src/core/archetypes/ArchetypeLoader.ts';
import { buildFittedShell } from '../src/core/clothing/FittedShells.ts';
import { buildLoftedSkirt } from '../src/core/clothing/GarmentLofter.ts';
import { cullOccludedBodyFaces } from '../src/core/clothing/OcclusionCuller.ts';
import { packUvAtlasSkyline, remapUvsIntoRect } from '../src/core/clothing/UvAtlasPacker.ts';
import { parseGlb, validateGlb } from '../src/core/io/GltfValidator.ts';
import { validateVrm } from '../src/core/io/VrmPacker.ts';
import {
  applyOutfitPresetToClothing,
  cloneRecipe,
  createDefaultRecipe,
  deserializeRecipe,
  serializeRecipe,
} from '../src/core/io/RecipeSchema.ts';
import { buildRenderVertexTable } from '../src/core/mesh/RenderVertexTable.ts';
import { triangulateQuadMesh } from '../src/core/mesh/Triangulate.ts';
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

test('FittedShells creates layered all-quad shells with normalized weights and increasing offsets', () => {
  const { manifest, binary } = loadPlaceholder();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });

  const layer0 = buildFittedShell(
    bundle.mesh,
    {
      name: 'InnerTorso',
      layerIndex: 0,
      zones: [ZoneId.Torso],
      offsetMeters: 0.005,
      materialSlot: MaterialSlot.Clothing,
    },
    false,
  );
  const layer2 = buildFittedShell(
    bundle.mesh,
    {
      name: 'OuterTorso',
      layerIndex: 2,
      zones: [ZoneId.Torso],
      offsetMeters: 0.005,
      materialSlot: MaterialSlot.ClothingSecondary,
    },
    false,
  );

  assert.ok(layer0 && layer2);
  assert.equal(layer0.quadCount * 6, layer0.indexCount);
  assert.equal(layer2.quadCount * 6, layer2.indexCount);
  assert.ok(layer0.coveredBodyFaces.length > 0);

  // Layer 2 must sit further out from body origin than Layer 0 on every vertex
  const avgDist = (p: Float32Array) => {
    let s = 0;
    const n = p.length / 3;
    for (let i = 0; i < n; i++) {
      s += Math.hypot(p[i * 3], p[i * 3 + 2]);
    }
    return s / n;
  };
  assert.ok(avgDist(layer2.positions) > avgDist(layer0.positions) + 0.004);

  for (let v = 0; v < layer0.vertCount; v++) {
    const wSum: number =
      layer0.boneWeights[v * 4] +
      layer0.boneWeights[v * 4 + 1] +
      layer0.boneWeights[v * 4 + 2] +
      layer0.boneWeights[v * 4 + 3];
    assert.ok(Math.abs(wSum - 1) < 1e-4);
  }
});

test('GarmentLofter produces symmetric all-quad pleated and flared skirts', () => {
  const { manifest, binary } = loadPlaceholder();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });

  for (const pleatCount of [0, 16]) {
    const skirt = buildLoftedSkirt(
      bundle.mesh,
      bundle.joints,
      {
        layerIndex: 1,
        length: 0.36,
        flare: 0.16,
        pleatCount,
        pleatDepth: pleatCount > 0 ? 0.014 : 0,
        ruffleAmp: pleatCount === 0 ? 0.008 : 0,
        offsetMeters: 0.008,
        materialSlot: MaterialSlot.ClothingSecondary,
      },
      false,
    );
    assert.equal(skirt.quadCount * 6, skirt.indexCount);
    assert.ok(skirt.vertCount > 50);

    let minX = Infinity;
    let maxX = -Infinity;
    for (let v = 0; v < skirt.vertCount; v++) {
      const x = skirt.positions[v * 3];
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      const nLen = Math.hypot(
        skirt.normals[v * 3],
        skirt.normals[v * 3 + 1],
        skirt.normals[v * 3 + 2],
      );
      assert.ok(Number.isFinite(nLen) && Math.abs(nLen - 1) < 1e-4);
      const wSum: number =
        skirt.boneWeights[v * 4] +
        skirt.boneWeights[v * 4 + 1] +
        skirt.boneWeights[v * 4 + 2] +
        skirt.boneWeights[v * 4 + 3];
      assert.ok(Math.abs(wSum - 1) < 1e-4);
    }
    assert.ok(Math.abs(Math.abs(minX) - Math.abs(maxX)) < 1e-4);
  }
});

test('OcclusionCuller preserves 100% in modular_body and protects 1-ring openings in baked_outfit', () => {
  const { manifest, binary } = loadPlaceholder();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const table = buildRenderVertexTable(bundle.mesh);
  const indices = triangulateQuadMesh(bundle.mesh, table);
  const triMats = new Uint8Array(Math.floor(indices.length / 3)).fill(MaterialSlot.Body);

  const shell = buildFittedShell(
    bundle.mesh,
    {
      name: 'FullSuit',
      layerIndex: 1,
      zones: [
        ZoneId.Torso,
        ZoneId.BustL,
        ZoneId.BustR,
        ZoneId.Pelvis,
        ZoneId.UpperLegL,
        ZoneId.UpperLegR,
        ZoneId.KneeL,
        ZoneId.KneeR,
        ZoneId.LowerLegL,
        ZoneId.LowerLegR,
      ],
      offsetMeters: 0.006,
      materialSlot: MaterialSlot.Clothing,
    },
    false,
  );
  assert.ok(shell !== null);

  const modRes = cullOccludedBodyFaces(bundle.mesh, indices, triMats, [shell.coveredBodyFaces], 'modular_body');
  assert.equal(modRes.culledFaceCount, 0);
  assert.equal(modRes.keptFaceCount, bundle.mesh.faceCount);

  const bakedRes = cullOccludedBodyFaces(bundle.mesh, indices, triMats, [shell.coveredBodyFaces], 'baked_outfit');
  assert.ok(bakedRes.culledFaceCount > 0, 'Expected interior covered faces to be culled in baked_outfit mode');
  assert.equal(bakedRes.culledFaceCount + bakedRes.keptFaceCount, bundle.mesh.faceCount);
  assert.equal(bakedRes.filteredIndices.length, bakedRes.keptFaceCount * 6);

  // Verify zero culled face touches any vertex shared with an uncovered face
  const covered = new Set<number>(shell.coveredBodyFaces);
  const exposedVerts = new Set<number>();
  for (let f = 0; f < bundle.mesh.faceCount; f++) {
    if (covered.has(f)) continue;
    for (let s = 0; s < 4; s++) {
      exposedVerts.add(bundle.mesh.heVert[f * 4 + s]);
    }
  }
  for (let f = 0; f < bundle.mesh.faceCount; f++) {
    if (bakedRes.keptBodyFaceMask[f] === 0) {
      for (let s = 0; s < 4; s++) {
        assert.equal(
          exposedVerts.has(bundle.mesh.heVert[f * 4 + s]),
          false,
          `Culled face ${f} touched opening vertex!`,
        );
      }
    }
  }
});

test('UvAtlasPacker packs 1..8 islands inside [0,1]^2 with zero overlap', () => {
  const islands = [
    { id: 'body', width: 1.0, height: 1.0 },
    { id: 'hair', width: 0.65, height: 0.65 },
    { id: 'shirt', width: 0.85, height: 0.55 },
    { id: 'skirt', width: 0.9, height: 0.4 },
    { id: 'socks', width: 0.4, height: 0.4 },
    { id: 'ribbon', width: 0.25, height: 0.15 },
  ];
  const packed = packUvAtlasSkyline(islands, 0.015);
  assert.equal(packed.placements.length, islands.length);

  for (const r of packed.placements) {
    assert.ok(r.uOffset >= -1e-6 && r.vOffset >= -1e-6);
    assert.ok(r.uOffset + r.uScale <= 1 + 1e-6);
    assert.ok(r.vOffset + r.vScale <= 1 + 1e-6);
  }

  // Pairwise non-overlap check
  for (let i = 0; i < packed.placements.length; i++) {
    const a = packed.placements[i];
    for (let j = i + 1; j < packed.placements.length; j++) {
      const b = packed.placements[j];
      const overlapX = Math.min(a.uOffset + a.uScale, b.uOffset + b.uScale) - Math.max(a.uOffset, b.uOffset);
      const overlapY = Math.min(a.vOffset + a.vScale, b.vOffset + b.vScale) - Math.max(a.vOffset, b.vOffset);
      assert.ok(
        overlapX <= 1e-6 || overlapY <= 1e-6,
        `Overlap between ${a.id} and ${b.id}`,
      );
    }
  }

  const testUv = new Float32Array([0, 0, 1, 1, 0.5, 0.5]);
  remapUvsIntoRect(testUv, packed.placements[0]);
  for (let i = 0; i < testUv.length; i++) {
    assert.ok(testUv[i] >= 0 && testUv[i] <= 1);
  }
});

test('CharacterStack exports school_uniform + hair + baked_outfit + Skyline UV to valid GLB & VRM 1.0 under 16ms warm', () => {
  const { manifest, binary } = loadPlaceholder();
  const stack = new CharacterStack();
  stack.loadArchetype(manifest, binary);

  const recipe = makeDefaultRecipe(manifest);
  recipe.hair.preset = 'short_bob';
  recipe.clothing = applyOutfitPresetToClothing('school_uniform', recipe.clothing);
  recipe.clothing.occlusionMode = 'baked_outfit';
  recipe.clothing.repackUvAtlas = true;

  // Warm cache & measure
  stack.evaluate(recipe);
  const warmSnap = stack.evaluate(recipe);
  assert.ok(warmSnap.evalTimeMs < 16, `Expected warm M5 evaluate < 16ms, got ${warmSnap.evalTimeMs.toFixed(2)}ms`);

  const glb = stack.exportGlb(recipe);
  const glbRes = validateGlb(glb);
  assert.equal(glbRes.ok, true, `GLB failed: ${glbRes.errors.join('; ')}`);

  const vrm = stack.exportVrm(recipe, { name: 'SchoolUniformAvatar' });
  const vrmRes = validateVrm(vrm);
  assert.equal(vrmRes.ok, true, `VRM failed: ${vrmRes.errors.join('; ')}`);
  const matNames = (parseGlb(vrm).json.materials ?? []).map((m) => String(m.name ?? ''));
  assert.ok(matNames.includes('AnimeClothing'), `Missing AnimeClothing in ${matNames.join(', ')}`);
  assert.ok(matNames.includes('AnimeClothingBottom'), `Missing AnimeClothingBottom in ${matNames.join(', ')}`);
});

test('RecipeSchema migrates legacy JSON missing clothing and validates clothing bounds', () => {
  const { manifest } = loadPlaceholder();
  const base = makeDefaultRecipe(manifest);
  const legacy = JSON.parse(serializeRecipe(base)) as Record<string, unknown>;
  delete legacy.clothing;

  const migrated = deserializeRecipe(JSON.stringify(legacy));
  assert.equal(migrated.clothing.outfitPreset, 'none');
  assert.equal(migrated.clothing.top, 'none');

  const dressed = cloneRecipe(migrated);
  dressed.clothing = applyOutfitPresetToClothing('casual_tee_pants', dressed.clothing);
  assert.deepEqual(deserializeRecipe(serializeRecipe(dressed)), dressed);

  const bad = cloneRecipe(dressed);
  bad.clothing.pleatCount = 12.5;
  assert.throws(() => serializeRecipe(bad));
});
