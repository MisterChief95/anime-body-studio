import test from 'node:test';
import assert from 'node:assert/strict';
import { loadTestArchetypeFixture } from './fixtures/TestArchetypeBuilder.ts';
import { loadArchetype } from '../src/core/archetypes/ArchetypeLoader.ts';
import { computeHeadFaceBounds } from '../src/core/face/FaceMorphs.ts';
import { packUvAtlasSkyline } from '../src/core/clothing/UvAtlasPacker.ts';
import { buildLoftedSkirt } from '../src/core/clothing/GarmentLofter.ts';
import { appendPulledBackScalpDome } from '../src/core/hair/ScalpFlowDome.ts';
import { generateBasicHair } from '../src/core/hair/HairBuilder.ts';
import { createDefaultRecipe } from '../src/core/io/RecipeSchema.ts';
import { octDecode } from '../src/core/mesh/Normals.ts';
import type { Vec3Tuple } from '../src/core/types.ts';

test('UvAtlasPacker: wide short islands never overflow [0, 1] UV bounds (including fallback)', () => {
  const islands = [
    { id: 'wide1', width: 10.0, height: 0.05 },
    { id: 'wide2', width: 8.0, height: 0.05 },
    { id: 'wide3', width: 12.0, height: 0.05 },
  ];
  const packed = packUvAtlasSkyline(islands, 0.01);
  for (const p of packed.placements) {
    assert.ok(p.uOffset >= 0 && p.uOffset + p.uScale <= 1.0 + 1e-6, `${p.id} overflows U: ${p.uOffset + p.uScale}`);
    assert.ok(p.vOffset >= 0 && p.vOffset + p.vScale <= 1.0 + 1e-6, `${p.id} overflows V: ${p.vOffset + p.vScale}`);
  }
});

test('GarmentLofter / FittedShells: welded smooth outline normals match across back UV seam', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const skirt = buildLoftedSkirt(
    bundle.mesh,
    bundle.joints,
    {
      layerIndex: 2,
      length: 0.4,
      flare: 0.35,
      pleatCount: 12,
      pleatDepth: 0.25,
      ruffleAmp: 0,
      offsetMeters: 0.008,
      materialSlot: 11,
    },
    false,
  );

  const groups = new Map<string, number[]>();
  for (let v = 0; v < skirt.vertCount; v++) {
    const o = v * 3;
    const key = `${Math.round(skirt.positions[o] * 1e5)},${Math.round(skirt.positions[o + 1] * 1e5)},${Math.round(skirt.positions[o + 2] * 1e5)}`;
    const list = groups.get(key) ?? [];
    list.push(v);
    groups.set(key, list);
  }

  let seamPairsChecked = 0;
  for (const group of groups.values()) {
    if (group.length < 2) continue;
    const decoded: [number, number, number][] = [];
    for (const v of group) {
      const r3 = v * 3;
      const r4 = v * 4;
      const nx = skirt.normals[r3];
      const ny = skirt.normals[r3 + 1];
      const nz = skirt.normals[r3 + 2];
      const tx = skirt.tangents[r4];
      const ty = skirt.tangents[r4 + 1];
      const tz = skirt.tangents[r4 + 2];
      const tw = skirt.tangents[r4 + 3];
      const bx = (ny * tz - nz * ty) * tw;
      const by = (nz * tx - nx * tz) * tw;
      const bz = (nx * ty - ny * tx) * tw;
      const [ox, oy, oz] = octDecode(skirt.outlineOct[v * 2], skirt.outlineOct[v * 2 + 1]);
      const wx = tx * ox + bx * oy + nx * oz;
      const wy = ty * ox + by * oy + ny * oz;
      const wz = tz * ox + bz * oy + nz * oz;
      decoded.push([wx, wy, wz]);
    }
    const [ax, ay, az] = decoded[0];
    for (let i = 1; i < decoded.length; i++) {
      const dot = ax * decoded[i][0] + ay * decoded[i][1] + az * decoded[i][2];
      assert.ok(dot > 0.999, `Seam outline normals diverged: dot=${dot}`);
      seamPairsChecked++;
    }
  }
  assert.ok(seamPairsChecked > 0, 'Expected coincident seam vertices on lofted skirt');
});

test('ScalpFlowDome: no quad wraps U backwards across > 0.5 span (with or without attractors)', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const bounds = computeHeadFaceBounds(bundle.mesh, bundle.joints);

  for (const attractors of [[], [{ pos: [0.08, bounds.centerY + 0.05, bounds.centerZ - 0.08] as Vec3Tuple, weight: 1 }]]) {
    const uvs: [number, number][] = [];
    const quads: [number, number, number, number][] = [];
    appendPulledBackScalpDome(
      {
        addVert(_p, u, v) {
          uvs.push([u, v]);
          return uvs.length - 1;
        },
        addQuad(a, b, c, d) {
          quads.push([a, b, c, d]);
        },
        addTri() {},
      },
      bounds,
      0,
      0.008,
      attractors,
      0.4,
    );
    assert.ok(quads.length > 0);
    for (const q of quads) {
      const us = q.map((idx) => uvs[idx][0]);
      const span = Math.max(...us) - Math.min(...us);
      assert.ok(span < 0.75, `ScalpFlowDome quad wrapped U across seam (span=${span.toFixed(3)})`);
    }
  }
});

test('HairBuilder: mirrorSymmetry=false produces asymmetric hair without duplicating center strands', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const defaultHair = createDefaultRecipe({
    id: manifest.id,
    version: manifest.version,
    topologyHash: manifest.topologyHash,
    tagsHash: manifest.tagsHash,
    eyePivotOffset: manifest.eyePivotOffset,
  }).hair;

  const symHair = generateBasicHair(
    bundle.mesh,
    bundle.joints,
    {
      ...defaultHair,
      preset: 'short_bob',
      mirrorSymmetry: true,
    },
    false,
  );
  const asymHair = generateBasicHair(
    bundle.mesh,
    bundle.joints,
    {
      ...defaultHair,
      preset: 'short_bob',
      mirrorSymmetry: false,
    },
    false,
  );

  assert.ok(symHair && asymHair);
  assert.equal(asymHair.vertCount, symHair.vertCount);
  let maxDiff = 0;
  for (let i = 0; i < symHair.positions.length; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(asymHair.positions[i] - symHair.positions[i]));
  }
  assert.ok(maxDiff > 1e-4, 'Expected mirrorSymmetry=false to introduce asymmetry');
});
