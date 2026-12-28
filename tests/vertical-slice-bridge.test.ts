import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import type { ArchetypeManifest } from '../src/core/types.ts';
import { loadArchetype, buildControlRigMeta } from '../src/core/archetypes/ArchetypeLoader.ts';
import { buildRenderVertexTable } from '../src/core/mesh/RenderVertexTable.ts';
import { triangulateQuadMesh } from '../src/core/mesh/Triangulate.ts';
import { computeRenderGeometryAttributes, octDecode } from '../src/core/mesh/Normals.ts';
import { createDefaultRecipe } from '../src/core/io/RecipeSchema.ts';
import { packGlb, createProceduralTestAnimation } from '../src/core/io/GltfPacker.ts';
import { validateGlb, parseGlb, readAccessor } from '../src/core/io/GltfValidator.ts';

const PLACEHOLDER_DIR = resolve('assets/archetypes/placeholder_v1/1.0.0');

function loadCheckedInPlaceholder() {
  const manifestJson = readFileSync(resolve(PLACEHOLDER_DIR, 'archetype.arch.json'), 'utf8');
  const manifest = JSON.parse(manifestJson) as ArchetypeManifest;
  const binBuf = readFileSync(resolve(PLACEHOLDER_DIR, 'archetype.arch.bin'));
  const binary = binBuf.buffer.slice(binBuf.byteOffset, binBuf.byteOffset + binBuf.byteLength);
  return loadArchetype(manifest, binary, { validateInvariants: true });
}

test('End-to-end Wave 1 gate: placeholder_v1 -> QuadMesh -> RenderVertexTable -> animated GLB validates cleanly', () => {
  const bundle = loadCheckedInPlaceholder();
  const { manifest, mesh, joints, morphs } = bundle;

  // Build shared vertex-split table (splits UV seams cleanly)
  const table = buildRenderVertexTable(mesh);
  assert.ok(
    table.renderVertCount > mesh.vertCount,
    `Expected UV seam vertex splits: renderVertCount=${table.renderVertCount} vs mesh.vertCount=${mesh.vertCount}`,
  );

  // Deterministic mirror-consistent triangulation
  const indices = triangulateQuadMesh(mesh, table);
  assert.equal(indices.length, mesh.faceCount * 6);

  // Tangent-space oct-encoded outline normals
  const attrs = computeRenderGeometryAttributes(mesh, table, indices, false);
  assert.equal(attrs.positions.length, table.renderVertCount * 3);
  assert.equal(attrs.outlineOct.length, table.renderVertCount * 2);

  // Split skinning weights and morphs via the shared RenderVertexTable
  const renderBoneIndices = new Uint16Array(table.renderVertCount * 4);
  const renderBoneWeights = new Float32Array(table.renderVertCount * 4);
  for (let rv = 0; rv < table.renderVertCount; rv++) {
    const mv = table.renderToMeshVert[rv];
    for (let k = 0; k < 4; k++) {
      renderBoneIndices[rv * 4 + k] = mesh.boneIndices[mv * 4 + k];
      renderBoneWeights[rv * 4 + k] = mesh.boneWeights[mv * 4 + k];
    }
  }

  const splitMorphs = morphs.map((m) => {
    const posDeltas = new Float32Array(table.renderVertCount * 3);
    for (let rv = 0; rv < table.renderVertCount; rv++) {
      const mv = table.renderToMeshVert[rv];
      posDeltas[rv * 3] = m.deltas[mv * 3];
      posDeltas[rv * 3 + 1] = m.deltas[mv * 3 + 1];
      posDeltas[rv * 3 + 2] = m.deltas[mv * 3 + 2];
    }
    return { name: m.name, positionDeltas: posDeltas };
  });

  const recipe = createDefaultRecipe({
    id: manifest.id,
    version: manifest.version,
    topologyHash: manifest.topologyHash,
    tagsHash: manifest.tagsHash,
    eyePivotOffset: manifest.eyePivotOffset,
  });

  const controlRigMeta = buildControlRigMeta(manifest, joints);
  const testAnimation = createProceduralTestAnimation(joints);

  const glb = packGlb({
    meshName: 'PlaceholderBody',
    positions: attrs.positions,
    normals: attrs.normals,
    tangents: attrs.tangents,
    uv0: attrs.uv0,
    outlineOct: attrs.outlineOct,
    outlineParams: attrs.outlineParams,
    indices,
    renderBoneIndices,
    renderBoneWeights,
    joints,
    morphs: splitMorphs,
    materials: recipe.materials,
    exportSettings: recipe.export,
    controlRigMeta,
    testAnimation,
  });

  const validation = validateGlb(glb, { expectedOutlinePacking: 'texcoord' });
  assert.equal(validation.ok, true, `GLB validation failed:\n${validation.errors.join('\n')}`);
  assert.equal(validation.stats.vertexCount, table.renderVertCount);
  assert.equal(validation.stats.jointCount, joints.length);
  assert.equal(validation.stats.morphTargetCount, morphs.length);
  assert.equal(validation.stats.hasColor0, false);
  assert.equal(validation.stats.hasTexcoord1, true);
  assert.equal(validation.stats.hasTexcoord2, true);
  assert.ok(validation.stats.animationCount >= 1);

  // Verify V-flip polarity round-trip on exported TEXCOORD_1
  const glbFlipped = packGlb({
    meshName: 'PlaceholderBody',
    positions: attrs.positions,
    normals: attrs.normals,
    tangents: attrs.tangents,
    uv0: attrs.uv0,
    outlineOct: attrs.outlineOct,
    outlineParams: attrs.outlineParams,
    indices,
    renderBoneIndices,
    renderBoneWeights,
    joints,
    morphs: splitMorphs,
    materials: recipe.materials,
    exportSettings: { ...recipe.export, flipOutlineV: true },
    controlRigMeta,
  });

  const pNormal = parseGlb(glb);
  const pFlipped = parseGlb(glbFlipped);
  const tc1Normal = readAccessor(
    pNormal,
    pNormal.json.meshes![0].primitives[0].attributes.TEXCOORD_1,
  ).values as Float32Array;
  const tc1Flipped = readAccessor(
    pFlipped,
    pFlipped.json.meshes![0].primitives[0].attributes.TEXCOORD_1,
  ).values as Float32Array;

  for (let rv = 0; rv < table.renderVertCount; rv++) {
    const a = octDecode(tc1Normal[rv * 2], tc1Normal[rv * 2 + 1], false);
    const b = octDecode(tc1Flipped[rv * 2], tc1Flipped[rv * 2 + 1], true);
    assert.ok(Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) < 1e-4);
  }
});
