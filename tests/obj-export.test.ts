import test from 'node:test';
import assert from 'node:assert/strict';
import { loadTestArchetypeFixture } from './fixtures/TestArchetypeBuilder.ts';
import { createDefaultRecipe } from '../src/core/io/RecipeSchema.ts';
import { CharacterStack } from '../src/core/pipeline/CharacterStack.ts';
import { exportQuadObj, validateQuadObj } from '../src/core/io/QuadObjExporter.ts';
import { generateClothing } from '../src/core/clothing/ClothingBuilder.ts';
import { generateBasicHair } from '../src/core/hair/HairBuilder.ts';
import { MaterialSlot } from '../src/core/types.ts';

test('OBJ flips V to the bottom-left origin', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const stack = new CharacterStack();
  const { mesh } = stack.loadArchetype(manifest, binary);
  const obj = exportQuadObj({ characterName: 'c', bodyMesh: mesh });
  const firstVt = obj.split('\n').find((l) => l.startsWith('vt '))!;
  const [, u, v] = firstVt.split(' ').map(Number);
  assert.ok(Math.abs(u - mesh.heUv[0]) < 1e-5);
  assert.ok(Math.abs(v - (1 - mesh.heUv[1])) < 1e-5);
});

test('OBJ keeps separate top and bottom clothing materials', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const recipe = createDefaultRecipe(manifest);
  recipe.clothing.top = 'shirt';
  recipe.clothing.bottom = 'pants';
  const stack = new CharacterStack();
  stack.loadArchetype(manifest, binary);
  const obj = stack.exportQuadObj(recipe);
  assert.match(obj, /^usemtl AnimeClothing$/m);
  assert.match(obj, /^usemtl AnimeClothingBottom$/m);
});

test('OBJ extra layers flip uv0 and switch materials for quads and triangles', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const stack = new CharacterStack();
  const { mesh } = stack.loadArchetype(manifest, binary);
  const obj = exportQuadObj({
    characterName: 'c',
    bodyMesh: mesh,
    keptBodyFaceMask: new Uint8Array(mesh.faceCount),
    extraLayers: [
      {
        name: 'layer',
        materialName: 'unused',
        positions: new Float32Array(9),
        normals: new Float32Array(9),
        uv0: new Float32Array([0.25, 0.1, 0, 0, 0, 0]),
        quads: new Uint32Array(0),
        extraTris: new Uint32Array([0, 1, 2]),
        materialSlots: new Float32Array(3).fill(MaterialSlot.ClothingSecondary),
      },
    ],
  });
  const layer = obj.slice(obj.indexOf('g layer'));
  assert.match(layer, /^vt 0\.250000 0\.900000$/m);
  assert.match(layer, /^usemtl AnimeClothingBottom\nf /m);
});

test('generated skirt and scalp UVs use the top-left origin (v = 0 at the top)', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const stack = new CharacterStack();
  const { mesh, joints } = stack.loadArchetype(manifest, binary);
  const recipe = createDefaultRecipe(manifest);
  recipe.clothing.top = 'none';
  recipe.clothing.bottom = 'pleated_skirt';
  recipe.clothing.socks = 'none';

  /** Mean v of the highest tenth of vertices minus that of the lowest tenth. */
  const topMinusBottom = (positions: Float32Array, uv0: Float32Array, count: number) => {
    const order = Array.from({ length: count }, (_, i) => i).sort((a, b) => positions[b * 3 + 1] - positions[a * 3 + 1]);
    const n = Math.max(1, Math.floor(count / 10));
    const mean = (ids: number[]) => ids.reduce((sum, i) => sum + uv0[i * 2 + 1], 0) / ids.length;
    return mean(order.slice(0, n)) - mean(order.slice(-n));
  };

  const skirt = generateClothing(mesh, joints, recipe.clothing, false)!;
  assert.ok(topMinusBottom(skirt.positions, skirt.uv0, skirt.vertCount) < -0.5, 'skirt');

  // The scalp cap is emitted first and is the only hair here with v tied to height.
  const hair = generateBasicHair(mesh, joints, { ...recipe.hair, preset: 'short_bob' }, false)!;
  const firstStrandRoot = Array.from({ length: hair.vertCount }, (_, i) => i).find(
    (i) => i > 0 && hair.uv0[i * 2 + 1] === 0 && hair.uv0[i * 2] === 0,
  )!;
  assert.ok(topMinusBottom(hair.positions, hair.uv0, firstStrandRoot) < 0, 'scalp cap');
});

test('OBJ keeps materials when top, bottom and socks are combined', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const recipe = createDefaultRecipe(manifest);
  recipe.clothing.top = 'shirt';
  recipe.clothing.bottom = 'pleated_skirt';
  recipe.clothing.socks = 'knee_socks';
  const stack = new CharacterStack();
  const { mesh, joints } = stack.loadArchetype(manifest, binary);
  const obj = stack.exportQuadObj(recipe);
  const clothing = obj.slice(obj.indexOf('_Clothing'));
  const used = [...clothing.matchAll(/^usemtl (\w+)$/gm)].map((m) => m[1]);
  const expected = generateClothing(mesh, joints, recipe.clothing, false)!;
  const slots = new Set(expected.materialSlots);
  assert.equal(new Set(used).size, slots.size, used.join());
  assert.equal(validateQuadObj(obj).ok, true);
});
