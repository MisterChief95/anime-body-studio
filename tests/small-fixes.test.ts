import test from 'node:test';
import assert from 'node:assert/strict';
import { loadTestArchetypeFixture } from './fixtures/TestArchetypeBuilder.ts';
import { parseGlb } from '../src/core/io/GltfValidator.ts';
import { createDefaultRecipe } from '../src/core/io/RecipeSchema.ts';
import { CharacterStack } from '../src/core/pipeline/CharacterStack.ts';

test('exported control rig metadata describes the exported character', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const recipe = createDefaultRecipe(manifest);
  recipe.face.eyePivotOffset = [0, 0, -0.02];
  const stack = new CharacterStack();
  stack.loadArchetype(manifest, binary);

  const { json } = parseGlb(stack.exportGlb(recipe));
  const text = JSON.stringify(json);
  assert.ok(text.includes('"eyePivotOffset":[0,0,-0.02]'), 'recipe eye pivot');
});

test('fitted garment triangles mirror left to right', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const recipe = createDefaultRecipe(manifest);
  recipe.clothing.top = 'long_sleeve';
  recipe.clothing.bottom = 'pants';
  const stack = new CharacterStack();
  stack.loadArchetype(manifest, binary);

  const snapshot = stack.evaluate(recipe);
  const bodyVerts = stack.getRenderVertexTable()!.renderVertCount;
  assert.ok(snapshot.renderVertCount > bodyVerts, 'expected clothing vertices');

  const key = (v: number, sx: number) =>
    [sx * snapshot.positions[v * 3], snapshot.positions[v * 3 + 1], snapshot.positions[v * 3 + 2]]
      .map((c) => (Math.round(c * 1e4) || 0).toString())
      .join(',');
  const tris = (sx: number) => {
    const out = new Set<string>();
    for (let i = 0; i < snapshot.indexCount; i += 3) {
      const corners = [0, 1, 2].map((k) => snapshot.indices[i + k]);
      if (corners.every((v) => v >= bodyVerts)) out.add(corners.map((v) => key(v, sx)).sort().join('|'));
    }
    return out;
  };

  const mirrored = tris(-1);
  const unmatched = [...tris(1)].filter((t) => !mirrored.has(t));
  assert.equal(unmatched.length, 0, `${unmatched.length} garment triangles have no mirror`);
});
