import test from 'node:test';
import assert from 'node:assert/strict';
import { loadTestArchetypeFixture } from './fixtures/TestArchetypeBuilder.ts';
import { createDefaultRecipe } from '../src/core/io/RecipeSchema.ts';
import { CharacterStack } from '../src/core/pipeline/CharacterStack.ts';

test('exporting VRM does not change what later GLB or VRM exports produce', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const recipe = createDefaultRecipe(manifest);
  const stack = new CharacterStack();
  stack.loadArchetype(manifest, binary);

  const glbBefore = new Uint8Array(stack.exportGlb(recipe));
  const vrmFirst = new Uint8Array(stack.exportVrm(recipe));
  const vrmSecond = new Uint8Array(stack.exportVrm(recipe));
  const glbAfter = new Uint8Array(stack.exportGlb(recipe));

  assert.deepEqual(vrmSecond, vrmFirst);
  assert.deepEqual(glbAfter, glbBefore);
});
