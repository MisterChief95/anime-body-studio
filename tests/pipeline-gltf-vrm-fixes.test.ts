import test from 'node:test';
import assert from 'node:assert/strict';
import { loadTestArchetypeFixture } from './fixtures/TestArchetypeBuilder.ts';
import { CharacterStack } from '../src/core/pipeline/CharacterStack.ts';
import { createDefaultRecipe } from '../src/core/io/RecipeSchema.ts';
import { parseGlb } from '../src/core/io/GltfValidator.ts';
import { VRM_PRESET_EXPRESSIONS, packVrm, validateVrm } from '../src/core/io/VrmPacker.ts';
import { loadArchetype } from '../src/core/archetypes/ArchetypeLoader.ts';
import { buildRenderVertexTable } from '../src/core/mesh/RenderVertexTable.ts';
import { triangulateQuadMesh } from '../src/core/mesh/Triangulate.ts';
import { computeRenderGeometryAttributes } from '../src/core/mesh/Normals.ts';
import { applyProportionsAndBake } from '../src/core/rig/Skeleton.ts';
import type { JointDef } from '../src/core/types.ts';

test('CharacterStack: pose mode skins hair & clothing tangents orthogonally to posed normals', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const stack = new CharacterStack();
  stack.loadArchetype(manifest, binary);

  const recipe = createDefaultRecipe({
    id: manifest.id,
    version: manifest.version,
    topologyHash: manifest.topologyHash,
    tagsHash: manifest.tagsHash,
    eyePivotOffset: manifest.eyePivotOffset,
  });
  recipe.hair.preset = 'long_straight';
  recipe.clothing.top = 'shirt';
  recipe.clothing.bottom = 'pleated_skirt';
  recipe.pose.enabled = true;
  recipe.pose.clipName = 'squat';
  recipe.pose.timeSec = 0.5;

  const snap = stack.evaluate(recipe);
  const rvCount = snap.positions.length / 3;
  for (let v = 0; v < rvCount; v++) {
    const n3 = v * 3;
    const t4 = v * 4;
    const nx = snap.normals[n3];
    const ny = snap.normals[n3 + 1];
    const nz = snap.normals[n3 + 2];
    const tx = snap.tangents[t4];
    const ty = snap.tangents[t4 + 1];
    const tz = snap.tangents[t4 + 2];
    const tw = snap.tangents[t4 + 3];
    const tLen = Math.hypot(tx, ty, tz);
    const ndt = Math.abs(nx * tx + ny * ty + nz * tz);
    assert.ok(Math.abs(tLen - 1) < 1e-4, `Vertex ${v} tangent not unit length: ${tLen}`);
    assert.ok(ndt < 1e-3, `Vertex ${v} tangent not orthogonal to posed normal: dot=${ndt}`);
    assert.ok(tw === 1 || tw === -1, `Vertex ${v} tangent.w invalid: ${tw}`);
  }
});

test('GltfPacker: grouped GLB export does not emit an orphaned unused indices accessor', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const stack = new CharacterStack();
  stack.loadArchetype(manifest, binary);
  const recipe = createDefaultRecipe({
    id: manifest.id,
    version: manifest.version,
    topologyHash: manifest.topologyHash,
    tagsHash: manifest.tagsHash,
    eyePivotOffset: manifest.eyePivotOffset,
  });
  recipe.hair.preset = 'short_bob';

  const glb = stack.exportGlb(recipe);
  const parsed = parseGlb(glb);
  const accessors = parsed.json.accessors ?? [];
  const bufferViews = parsed.json.bufferViews ?? [];

  // Collect all ELEMENT_ARRAY_BUFFER (34963) accessors and verify every single one is referenced by a primitive
  const referencedIndices = new Set<number>();
  const meshes = (parsed.json.meshes as Array<{ primitives: Array<{ indices?: number }> }>) ?? [];
  for (const m of meshes) {
    for (const p of m.primitives) {
      if (typeof p.indices === 'number') referencedIndices.add(p.indices);
    }
  }

  for (let i = 0; i < accessors.length; i++) {
    const bvIdx = accessors[i].bufferView as number;
    const bv = bufferViews[bvIdx];
    if (bv && bv.target === 34963) {
      assert.ok(
        referencedIndices.has(i),
        `Orphaned ELEMENT_ARRAY_BUFFER accessor ${i} is not referenced by any primitive`,
      );
    }
  }
});

test('VrmPacker: maps finger humanoid bones, emits neutral/look* presets, and uses outputScale=1 in expression lookAt', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const recipe = createDefaultRecipe({
    id: manifest.id,
    version: manifest.version,
    topologyHash: manifest.topologyHash,
    tagsHash: manifest.tagsHash,
    eyePivotOffset: manifest.eyePivotOffset,
  });
  const baked = applyProportionsAndBake(bundle, recipe.proportions, true);

  // Add a sample finger bone under Hand_L to verify finger humanoid mapping
  const handLIdx = baked.joints.findIndex((j) => /hand_?l/i.test(j.name));
  assert.ok(handLIdx >= 0);
  const fingerJoint: JointDef = {
    name: 'Index01_L',
    parentIndex: handLIdx,
    restLocalPos: [0.04, 0, 0],
    restLocalRot: [0, 0, 0, 1],
    restWorldPos: [
      baked.joints[handLIdx].restWorldPos[0] + 0.04,
      baked.joints[handLIdx].restWorldPos[1],
      baked.joints[handLIdx].restWorldPos[2],
    ],
    inverseBindMatrix: [
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      -(baked.joints[handLIdx].restWorldPos[0] + 0.04),
      -baked.joints[handLIdx].restWorldPos[1],
      -baked.joints[handLIdx].restWorldPos[2],
      1,
    ],
  };
  const jointsWithFinger = [...baked.joints, fingerJoint];

  const rvTable = buildRenderVertexTable(baked.mesh);
  const indices = triangulateQuadMesh(baked.mesh, rvTable);
  const attrs = computeRenderGeometryAttributes(baked.mesh, rvTable, indices, false);
  const renderBoneIndices = new Uint16Array(rvTable.renderVertCount * 4);
  const renderBoneWeights = new Float32Array(rvTable.renderVertCount * 4);
  for (let rv = 0; rv < rvTable.renderVertCount; rv++) {
    const mv = rvTable.renderToMeshVert[rv];
    for (let k = 0; k < 4; k++) {
      renderBoneIndices[rv * 4 + k] = baked.mesh.boneIndices[mv * 4 + k];
      renderBoneWeights[rv * 4 + k] = baked.mesh.boneWeights[mv * 4 + k];
    }
  }

  const vrm = packVrm({
    positions: attrs.positions,
    normals: attrs.normals,
    tangents: attrs.tangents,
    uv0: attrs.uv0,
    outlineOct: attrs.outlineOct,
    outlineParams: attrs.outlineParams,
    indices,
    renderBoneIndices,
    renderBoneWeights,
    joints: jointsWithFinger,
    materials: recipe.materials,
    exportSettings: recipe.export,
  });

  const val = validateVrm(vrm);
  assert.equal(val.ok, true, val.errors.join('; '));

  const parsed = parseGlb(vrm);
  const vrmExt = (parsed.json.extensions as Record<string, any>).VRMC_vrm;
  assert.ok('leftIndexProximal' in vrmExt.humanoid.humanBones, 'Expected leftIndexProximal finger bone');
  assert.equal(vrmExt.lookAt.type, 'expression');
  assert.equal(vrmExt.lookAt.rangeMapHorizontalInner.outputScale, 1);
  assert.equal(vrmExt.lookAt.rangeMapVerticalUp.outputScale, 1);
  for (const preset of ['neutral', 'lookUp', 'lookDown', 'lookLeft', 'lookRight'] as const) {
    assert.ok(preset in vrmExt.expressions.preset, `Missing VRM preset ${preset}`);
  }
  assert.equal(vrmExt.expressions.preset.happy.overrideBlink, 'block');
  assert.equal(vrmExt.expressions.preset.relaxed.overrideBlink, 'block');
  assert.equal(VRM_PRESET_EXPRESSIONS.length, 18);
});
