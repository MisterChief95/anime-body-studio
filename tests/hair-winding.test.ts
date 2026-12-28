import test from 'node:test';
import assert from 'node:assert/strict';
import { loadTestArchetypeFixture } from './fixtures/TestArchetypeBuilder.ts';
import { HAIR_PRESETS, HAIR_PROFILES, HAIR_TIP_MODES } from '../src/core/types.ts';
import { loadArchetype } from '../src/core/archetypes/ArchetypeLoader.ts';
import { generateBasicHair } from '../src/core/hair/HairBuilder.ts';
import { createDefaultHairParams } from '../src/core/io/RecipeSchema.ts';

/** Signed volume of each connected component, measured about its own centroid. */
function componentVolumes(positions: Float32Array, indices: Uint32Array): number[] {
  const parent = Array.from({ length: positions.length / 3 }, (_, i) => i);
  const find = (i: number): number => (parent[i] === i ? i : (parent[i] = find(parent[i])));
  for (let i = 0; i < indices.length; i += 3) {
    parent[find(indices[i + 1])] = find(indices[i]);
    parent[find(indices[i + 2])] = find(indices[i]);
  }

  const sums = new Map<number, [number, number, number, number]>();
  for (let v = 0; v < parent.length; v++) {
    const s = sums.get(find(v)) ?? [0, 0, 0, 0];
    s[0] += positions[v * 3];
    s[1] += positions[v * 3 + 1];
    s[2] += positions[v * 3 + 2];
    s[3] += 1;
    sums.set(find(v), s);
  }

  const volumes = new Map<number, number>();
  for (let i = 0; i < indices.length; i += 3) {
    const root = find(indices[i]);
    const [sx, sy, sz, n] = sums.get(root)!;
    const [a, b, c] = [0, 1, 2].map((k) => {
      const o = indices[i + k] * 3;
      return [positions[o] - sx / n, positions[o + 1] - sy / n, positions[o + 2] - sz / n];
    });
    const det =
      a[0] * (b[1] * c[2] - b[2] * c[1]) -
      a[1] * (b[0] * c[2] - b[2] * c[0]) +
      a[2] * (b[0] * c[1] - b[1] * c[0]);
    volumes.set(root, (volumes.get(root) ?? 0) + det / 6);
  }
  return [...volumes.values()];
}

test('every hair component is wound outward (positive signed volume)', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const bundle = loadArchetype(manifest, binary);
  for (const preset of HAIR_PRESETS) {
    for (const tipMode of HAIR_TIP_MODES) {
      for (const profile of HAIR_PROFILES) {
        const params = { ...createDefaultHairParams(), preset, tipMode, profile };
        const hair = generateBasicHair(bundle.mesh, bundle.joints, params, false);
        if (!hair) continue;
        const volumes = componentVolumes(hair.positions, hair.indices);
        const inward = volumes.filter((v) => v <= 0).length;
        assert.equal(inward, 0, `${preset}/${tipMode}/${profile}: ${inward} of ${volumes.length} components inward`);
      }
    }
  }
});
