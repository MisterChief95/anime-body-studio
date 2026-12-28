import test from 'node:test';
import assert from 'node:assert/strict';
import { loadTestArchetypeFixture } from './fixtures/TestArchetypeBuilder.ts';
import { createDefaultRecipe } from '../src/core/io/RecipeSchema.ts';
import { CharacterStack } from '../src/core/pipeline/CharacterStack.ts';
import { exportQuadObj } from '../src/core/io/QuadObjExporter.ts';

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
