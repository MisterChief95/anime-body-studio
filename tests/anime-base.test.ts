import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import test from 'node:test';
import { buildAnimeBaseArchetype } from '../src/core/archetypes/AnimeBaseBuilder.ts';
import { loadArchetype } from '../src/core/archetypes/ArchetypeLoader.ts';
import { validateGlb } from '../src/core/io/GltfValidator.ts';
import { validateQuadObj } from '../src/core/io/QuadObjExporter.ts';
import { applyOutfitPresetToClothing, createDefaultRecipe } from '../src/core/io/RecipeSchema.ts';
import { validateVrm } from '../src/core/io/VrmPacker.ts';
import { faceOf } from '../src/core/mesh/QuadMesh.ts';
import { CharacterStack } from '../src/core/pipeline/CharacterStack.ts';
import {
  MaterialSlot,
  STANDARD_EXPRESSION_NAMES,
  VertFlag,
  ZoneId,
  type ArchetypeManifest,
} from '../src/core/types.ts';

function loadCheckedInAnimeBase(): { manifest: ArchetypeManifest; binary: ArrayBuffer } {
  const dir = resolve('assets', 'archetypes', 'anime_base_v1', '1.0.0');
  const manifest = JSON.parse(readFileSync(resolve(dir, 'archetype.arch.json'), 'utf8')) as ArchetypeManifest;
  const raw = readFileSync(resolve(dir, 'archetype.arch.bin'));
  const binary = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
  return { manifest, binary };
}

test('checked-in anime_base_v1 matches builder and passes all QuadMesh & symmetry invariants', () => {
  const built = buildAnimeBaseArchetype();
  const checkedIn = loadCheckedInAnimeBase();

  assert.equal(checkedIn.manifest.id, 'anime_base_v1');
  assert.equal(checkedIn.manifest.version, '1.0.0');
  assert.equal(checkedIn.manifest.topologyHash, built.manifest.topologyHash);
  assert.equal(checkedIn.manifest.tagsHash, built.manifest.tagsHash);
  assert.equal(checkedIn.manifest.vertCount, built.manifest.vertCount);
  assert.equal(checkedIn.manifest.faceCount, built.manifest.faceCount);
  assert.equal(checkedIn.binary.byteLength, built.binary.byteLength);

  const bundle = loadArchetype(checkedIn.manifest, checkedIn.binary, { validateInvariants: true });
  const { mesh } = bundle;

  let unmatchedMirVert = 0;
  for (let v = 0; v < mesh.vertCount; v++) {
    if (mesh.mirrorVert[v] === -1) unmatchedMirVert++;
  }
  assert.equal(unmatchedMirVert, 0, 'Every vertex must have an exact symmetric partner or centerline self-match');

  let unmatchedMirHe = 0;
  for (let h = 0; h < mesh.mirrorBaseHe.length; h++) {
    if (mesh.mirrorBaseHe[h] === -1) unmatchedMirHe++;
  }
  assert.equal(unmatchedMirHe, 0, 'Every half-edge must satisfy winding-reversed mirrorBaseHe symmetry');

  // Verify watertightness for all closed shells (only floating Eyes, EyeSclera, EyeHighlight may have borders)
  const openAllowed = new Set<number>([
    MaterialSlot.Eyes,
    MaterialSlot.EyeSclera,
    MaterialSlot.EyeHighlight,
  ]);
  for (let h = 0; h < mesh.heVert.length; h++) {
    if (mesh.heTwin[h] !== -1) continue;
    const mat = mesh.faceMaterial[faceOf(h)];
    assert.ok(
      openAllowed.has(mat),
      `Unexpected open boundary edge on material slot ${mat} (face ${faceOf(h)})`,
    );
  }
});

test('anime_base_v1 meets ~10k quad Endfield target proportions, grounding, and normals', () => {
  const { manifest, binary } = loadCheckedInAnimeBase();
  const { mesh } = loadArchetype(manifest, binary, { validateInvariants: true });

  assert.ok(
    mesh.faceCount >= 9200 && mesh.faceCount <= 11500,
    `Expected ~10k quads in [9200, 11500], got ${mesh.faceCount}`,
  );

  let minY = Infinity;
  let maxY = -Infinity;
  for (let v = 0; v < mesh.vertCount; v++) {
    const y = mesh.pos[v * 3 + 1];
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    const nx = mesh.normal[v * 3];
    const ny = mesh.normal[v * 3 + 1];
    const nz = mesh.normal[v * 3 + 2];
    assert.ok(Number.isFinite(nx) && Number.isFinite(ny) && Number.isFinite(nz));
    assert.ok(Math.hypot(nx, ny, nz) > 0.5, `Degenerate normal at vert ${v}`);
  }
  const height = maxY - minY;
  assert.ok(minY >= -1e-4, `Expected grounded feet (minY >= 0), got ${minY}`);
  assert.ok(height >= 1.62 && height <= 1.74, `Expected ~1.68m height, got ${height}`);
});

test('anime_base_v1 includes all sculpted face material slots and L/R Eyes zones', () => {
  const { manifest, binary } = loadCheckedInAnimeBase();
  const { mesh } = loadArchetype(manifest, binary, { validateInvariants: true });

  const slotCounts = new Map<number, number>();
  for (let f = 0; f < mesh.faceCount; f++) {
    const mat = mesh.faceMaterial[f];
    slotCounts.set(mat, (slotCounts.get(mat) ?? 0) + 1);
  }

  for (const required of [
    MaterialSlot.Face,
    MaterialSlot.Eyes,
    MaterialSlot.Body,
    MaterialSlot.EyeSclera,
    MaterialSlot.EyeHighlight,
    MaterialSlot.Lash,
    MaterialSlot.Brow,
    MaterialSlot.Lip,
    MaterialSlot.MouthInterior,
  ]) {
    assert.ok(
      (slotCounts.get(required) ?? 0) > 0,
      `Expected non-zero quads for MaterialSlot ${required}`,
    );
  }

  let leftEye = 0;
  let rightEye = 0;
  for (let v = 0; v < mesh.vertCount; v++) {
    if (mesh.vertZone[v] !== ZoneId.Eyes) continue;
    if (mesh.pos[v * 3] > 0) leftEye++;
    else if (mesh.pos[v * 3] < 0) rightEye++;
  }
  assert.ok(leftEye > 50 && rightEye > 50, `Expected dense iris verts on both sides, got L=${leftEye} R=${rightEye}`);
  assert.equal(leftEye, rightEye);
});

test('anime_base_v1 authors all 12 standard expression morphs with exact symmetry', () => {
  const { manifest, binary } = loadCheckedInAnimeBase();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const { mesh, morphs } = bundle;

  assert.equal(morphs.length, STANDARD_EXPRESSION_NAMES.length);
  const byName = new Map(morphs.map((m) => [m.name, m]));

  for (const name of STANDARD_EXPRESSION_NAMES) {
    const morph = byName.get(name);
    if (!morph) {
      assert.fail(`Missing standard morph "${name}"`);
    }
    let nonZero = 0;
    for (let v = 0; v < mesh.vertCount; v++) {
      const dx: number = morph.deltas[v * 3];
      const dy: number = morph.deltas[v * 3 + 1];
      const dz: number = morph.deltas[v * 3 + 2];
      if (Math.hypot(dx, dy, dz) > 1e-6) nonZero++;
      if (mesh.mirrorVert[v] === v || (mesh.vertFlags[v] & VertFlag.Centerline) !== 0) {
        assert.equal(dx, 0, `Morph "${name}" drifted centerline vert ${v} off x=0`);
      }
    }
    assert.ok(nonZero > 0, `Morph "${name}" has zero displacements`);
  }

  // Verify exact blinkLeft <-> blinkRight mirror
  const bl = byName.get('blinkLeft')!;
  const br = byName.get('blinkRight')!;
  for (let v = 0; v < mesh.vertCount; v++) {
    const mv = mesh.mirrorVert[v];
    assert.ok(Math.abs(bl.deltas[v * 3] + br.deltas[mv * 3]) < 1e-6);
    assert.ok(Math.abs(bl.deltas[v * 3 + 1] - br.deltas[mv * 3 + 1]) < 1e-6);
    assert.ok(Math.abs(bl.deltas[v * 3 + 2] - br.deltas[mv * 3 + 2]) < 1e-6);
  }
});

test('anime_base_v1 evaluates cleanly through CharacterStack and passes GLB, VRM, and OBJ validation', () => {
  const { manifest, binary } = loadCheckedInAnimeBase();
  const stack = new CharacterStack();
  stack.loadArchetype(manifest, binary);

  const recipe = createDefaultRecipe({
    id: manifest.id,
    version: manifest.version,
    topologyHash: manifest.topologyHash,
    tagsHash: manifest.tagsHash,
    eyePivotOffset: manifest.eyePivotOffset,
  });
  recipe.proportions.height = 1.04;
  recipe.anatomy.bustSize = 0.25;
  recipe.anatomy.waistTaper = 0.2;
  recipe.face.shape.eyeSize = 0.1;
  recipe.face.eyeGaze.yaw = 8;
  recipe.face.expression = { preset: 'happy', weight: 0.6 };
  recipe.hair.preset = 'ponytail';
  recipe.clothing = applyOutfitPresetToClothing('school_uniform', recipe.clothing);

  const snap = stack.evaluate(recipe);
  assert.ok(snap.renderVertCount > 10000);
  assert.ok(snap.indexCount > 60000);

  const glb = stack.exportGlb(recipe);
  const glbCheck = validateGlb(glb);
  assert.equal(glbCheck.ok, true, `GLB validation failed: ${glbCheck.errors.join('; ')}`);

  const vrm = stack.exportVrm(recipe);
  const vrmCheck = validateVrm(vrm);
  assert.equal(vrmCheck.ok, true, `VRM validation failed: ${vrmCheck.errors.join('; ')}`);
  assert.equal(vrmCheck.tPosePassed, true);
  assert.ok(vrmCheck.mtoonMaterialCount >= 9);
  assert.ok(vrmCheck.springChainCount > 0);
  assert.ok(vrmCheck.nodeConstraintCount > 0);

  const obj = stack.exportQuadObj(recipe);
  const objCheck = validateQuadObj(obj);
  assert.equal(objCheck.ok, true, `OBJ validation failed: ${objCheck.errors.join('; ')}`);
  assert.ok(objCheck.quadFaceCount >= 5000, `Expected >= 5000 quads (baked_outfit), got ${objCheck.quadFaceCount}`);

  // Also verify modular_body keeps all 10k+ body quads + hair + clothing
  recipe.clothing.occlusionMode = 'modular_body';
  const objFull = stack.exportQuadObj(recipe);
  const objFullCheck = validateQuadObj(objFull);
  assert.equal(objFullCheck.ok, true, `Full OBJ validation failed: ${objFullCheck.errors.join('; ')}`);
  assert.ok(objFullCheck.quadFaceCount >= 10000, `Expected >= 10000 quads (modular_body), got ${objFullCheck.quadFaceCount}`);
});
