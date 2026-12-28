import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import type { ControlRigMeta, JointDef, MaterialPalette } from '../src/core/types.ts';
import {
  DEFAULT_ANIME_PALETTE,
  RecipeHistory,
  cloneRecipe,
  createDefaultRecipe,
  deserializeRecipe,
  serializeRecipe,
} from '../src/core/io/RecipeSchema.ts';
import {
  GLB_CHUNK_BIN,
  GLB_CHUNK_JSON,
  GLB_MAGIC,
  GLB_VERSION,
  createProceduralTestAnimation,
  decodeOctNormal,
  encodeOctNormal,
  packGlb,
} from '../src/core/io/GltfPacker.ts';
import { parseGlb, readAccessor, validateGlb } from '../src/core/io/GltfValidator.ts';

function makeTestArchetypeMeta() {
  return {
    id: 'anime_base_v1',
    version: '1.0.0',
    topologyHash: 'topo_abc123',
    tagsHash: 'tags_def456',
    eyePivotOffset: [0.032, 1.48, 0.045] as [number, number, number],
  };
}

function makeInvertTranslationMatrix(tx: number, ty: number, tz: number): number[] {
  // Column-major 4x4 translation(-tx, -ty, -tz) with strictly unit scale
  return [
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    -tx, -ty, -tz, 1,
  ];
}

function makeSkinnedTestAsset() {
  const joints: JointDef[] = [
    {
      name: 'Hips',
      parentIndex: -1,
      restLocalPos: [0, 0.9, 0],
      restLocalRot: [0, 0, 0, 1],
      restWorldPos: [0, 0.9, 0],
      inverseBindMatrix: makeInvertTranslationMatrix(0, 0.9, 0),
    },
    {
      name: 'Spine',
      parentIndex: 0,
      restLocalPos: [0, 0.2, 0],
      restLocalRot: [0, 0, 0, 1],
      restWorldPos: [0, 1.1, 0],
      inverseBindMatrix: makeInvertTranslationMatrix(0, 1.1, 0),
    },
    {
      name: 'UpperArm_L',
      parentIndex: 1,
      restLocalPos: [0.16, 0.25, 0],
      restLocalRot: [0, 0, 0, 1],
      restWorldPos: [0.16, 1.35, 0],
      inverseBindMatrix: makeInvertTranslationMatrix(0.16, 1.35, 0),
    },
    {
      name: 'Forearm_L',
      parentIndex: 2,
      restLocalPos: [0.24, 0, 0],
      restLocalRot: [0, 0, 0, 1],
      restWorldPos: [0.40, 1.35, 0],
      inverseBindMatrix: makeInvertTranslationMatrix(0.40, 1.35, 0),
    },
  ];

  // 6 vertices forming 4 triangles (double-quad strip across spine + arm)
  const positions = new Float32Array([
    -0.1, 0.9, 0.05,
     0.1, 0.9, 0.05,
     0.1, 1.35, 0.05,
    -0.1, 1.35, 0.05,
     0.40, 1.30, 0.05,
     0.40, 1.40, 0.05,
  ]);
  const normals = new Float32Array([
    0, 0, 1,
    0, 0, 1,
    0, 0, 1,
    0, 0, 1,
    0, 0, 1,
    0, 0, 1,
  ]);
  const tangents = new Float32Array([
    1, 0, 0, 1,
    1, 0, 0, 1,
    1, 0, 0, 1,
    1, 0, 0, 1,
    1, 0, 0, 1,
    1, 0, 0, 1,
  ]);
  const uv0 = new Float32Array([
    0.0, 0.0,
    0.5, 0.0,
    0.5, 1.0,
    0.0, 1.0,
    1.0, 0.2,
    1.0, 0.8,
  ]);

  // Include both +Z and -Z hemisphere tangent-space outline normals to test full oct folding
  const sourceOutlineNormals: [number, number, number][] = [
    [0.0, 0.0, 1.0],
    [0.4, 0.5, 0.7681146],
    [-0.5, 0.4, 0.7681146],
    [0.6, -0.6, -0.5291503],
    [-0.3, -0.7, -0.6480741],
    [0.2, 0.8, -0.5656854],
  ];
  const outlineOct = new Float32Array(sourceOutlineNormals.length * 2);
  for (let i = 0; i < sourceOutlineNormals.length; i++) {
    const [nx, ny, nz] = sourceOutlineNormals[i];
    const [ox, oy] = encodeOctNormal(nx, ny, nz);
    outlineOct[i * 2] = ox;
    outlineOct[i * 2 + 1] = oy;
  }

  const outlineParams = new Float32Array([
    0.85, 1.0,
    0.70, 0.9,
    0.65, 0.95,
    0.80, 0.85,
    0.50, 0.8,
    0.60, 1.0,
  ]);

  const indices = new Uint16Array([
    0, 1, 2,
    0, 2, 3,
    1, 4, 5,
    1, 5, 2,
  ]);

  const renderBoneIndices = new Uint16Array([
    0, 1, 0, 0,
    0, 1, 0, 0,
    1, 2, 0, 0,
    1, 0, 0, 0,
    2, 3, 0, 0,
    2, 3, 0, 0,
  ]);

  const renderBoneWeights = new Float32Array([
    0.8, 0.2, 0.0, 0.0,
    0.8, 0.2, 0.0, 0.0,
    0.5, 0.5, 0.0, 0.0,
    0.4, 0.6, 0.0, 0.0,
    0.25, 0.75, 0.0, 0.0,
    0.25, 0.75, 0.0, 0.0,
  ]);

  const morphs = [
    {
      name: 'blinkL',
      positionDeltas: new Float32Array(6 * 3).map((_, i) => (i % 3 === 1 ? -0.01 : 0)),
    },
    {
      name: 'happy',
      positionDeltas: new Float32Array(6 * 3).map((_, i) => (i % 3 === 0 ? 0.005 : 0)),
      normalDeltas: new Float32Array(6 * 3).map((_, i) => (i % 3 === 2 ? 0.02 : 0)),
    },
  ];

  const materials: MaterialPalette = {
    ...DEFAULT_ANIME_PALETTE,
    skinBase: '#FFE6D8',
    skinShadow: '#E6B2A2',
    outlineColor: '#2A1E24',
    eyeColor: '#3B6FD8',
  };

  const controlRigMeta: ControlRigMeta = {
    schemaVersion: 1,
    bindPose: 'a_pose',
    eyePivotOffset: [0.032, 1.48, 0.045],
    limbChains: {
      armL: ['UpperArm_L', 'Forearm_L'],
      armR: ['UpperArm_R', 'Forearm_R'],
      legL: ['UpperLeg_L', 'LowerLeg_L'],
      legR: ['UpperLeg_R', 'LowerLeg_R'],
    },
    poleHints: {
      elbowL: [0.3, 1.35, -0.3],
      elbowR: [-0.3, 1.35, -0.3],
      kneeL: [0.1, 0.5, 0.3],
      kneeR: [-0.1, 0.5, 0.3],
    },
    footRollPivots: {
      heelL: [0.1, 0.0, -0.05],
      toeL: [0.1, 0.0, 0.12],
      heelR: [-0.1, 0.0, -0.05],
      toeR: [-0.1, 0.0, 0.12],
    },
    morphNames: ['blinkL', 'happy'],
  };

  const testAnimation = createProceduralTestAnimation(joints, 'wave');

  return {
    joints,
    positions,
    normals,
    tangents,
    uv0,
    outlineOct,
    outlineParams,
    sourceOutlineNormals,
    indices,
    renderBoneIndices,
    renderBoneWeights,
    morphs,
    materials,
    controlRigMeta,
    testAnimation,
  };
}

function buildGlbFromJsonAndBin(jsonObj: unknown, binBytes: Uint8Array): ArrayBuffer {
  const rawJson = new TextEncoder().encode(JSON.stringify(jsonObj));
  const jsonPad = (4 - (rawJson.byteLength & 3)) & 3;
  const jsonChunkLen = rawJson.byteLength + jsonPad;
  const binPad = (4 - (binBytes.byteLength & 3)) & 3;
  const binChunkLen = binBytes.byteLength + binPad;
  const totalLen = 12 + 8 + jsonChunkLen + 8 + binChunkLen;
  const buf = new ArrayBuffer(totalLen);
  const out = new Uint8Array(buf);
  const view = new DataView(buf);

  view.setUint32(0, GLB_MAGIC, true);
  view.setUint32(4, GLB_VERSION, true);
  view.setUint32(8, totalLen, true);

  let offset = 12;
  view.setUint32(offset, jsonChunkLen, true);
  view.setUint32(offset + 4, GLB_CHUNK_JSON, true);
  offset += 8;
  out.set(rawJson, offset);
  for (let i = 0; i < jsonPad; i++) out[offset + rawJson.byteLength + i] = 0x20;
  offset += jsonChunkLen;

  view.setUint32(offset, binChunkLen, true);
  view.setUint32(offset + 4, GLB_CHUNK_BIN, true);
  offset += 8;
  out.set(binBytes, offset);

  return buf;
}

describe('RecipeSchema & RecipeHistory', () => {
  it('createDefaultRecipe returns valid v2 recipe with neutral proportions and compliant defaults', () => {
    const meta = makeTestArchetypeMeta();
    const recipe = createDefaultRecipe(meta);

    assert.equal(recipe.schemaVersion, 2);
    assert.deepEqual(recipe.archetype, meta);
    assert.deepEqual(recipe.proportions, {
      height: 1.0,
      legLength: 1.0,
      shoulderWidth: 1.0,
      hipWidth: 1.0,
      headScale: 1.0,
    });
    assert.equal(recipe.pose.enabled, false);
    assert.equal(recipe.pose.skinningMode, 'lbs');
    assert.equal(recipe.export.outlinePacking, 'texcoord');
    assert.equal(recipe.export.flipOutlineV, false);
    assert.equal(recipe.export.bakeTPose, false);
    assert.equal(recipe.export.embedControlRigMeta, true);

    // Mutating input meta tuple must not mutate created recipe
    meta.eyePivotOffset[0] = 999;
    assert.equal(recipe.archetype.eyePivotOffset[0], 0.032);
  });

  it('cloneRecipe, serializeRecipe, and deserializeRecipe round-trip faithfully', () => {
    const recipe = createDefaultRecipe(makeTestArchetypeMeta());
    recipe.proportions.height = 1.12;
    recipe.proportions.shoulderWidth = 0.88;
    recipe.materials.eyeColor = '#FF3399';
    recipe.export.flipOutlineV = true;

    const cloned = cloneRecipe(recipe);
    cloned.proportions.height = 0.9;
    assert.equal(recipe.proportions.height, 1.12);

    const json = serializeRecipe(recipe);
    const restored = deserializeRecipe(json);
    assert.deepEqual(restored, recipe);
  });

  it('deserializeRecipe rejects invalid schemaVersion, malformed JSON, and out-of-range fields', () => {
    const base = createDefaultRecipe(makeTestArchetypeMeta());

    assert.throws(() => deserializeRecipe('{not json'), /parse recipe JSON/i);
    assert.throws(
      () => deserializeRecipe(JSON.stringify({ ...base, schemaVersion: 1 })),
      /schemaVersion/i,
    );
    assert.throws(
      () =>
        deserializeRecipe(
          JSON.stringify({
            ...base,
            proportions: { ...base.proportions, height: 1.9 },
          }),
        ),
      /out of bounds/i,
    );
    assert.throws(
      () =>
        deserializeRecipe(
          JSON.stringify({
            ...base,
            materials: { ...base.materials, skinBase: 'pink' },
          }),
        ),
      /Invalid recipe color/i,
    );
    assert.throws(
      () =>
        deserializeRecipe(
          JSON.stringify({
            ...base,
            export: { ...base.export, outlinePacking: 'vertex_color' },
          }),
        ),
      /outlinePacking/i,
    );
    assert.throws(
      () =>
        deserializeRecipe(
          JSON.stringify({
            ...base,
            pose: { ...base.pose, timeSec: -0.5 },
          }),
        ),
      /timeSec/i,
    );
  });

  it('RecipeHistory coalesces drag updates into strictly 1 undo step and supports undo/redo', () => {
    const initial = createDefaultRecipe(makeTestArchetypeMeta());
    const history = new RecipeHistory(initial);

    assert.equal(history.canUndo(), false);
    assert.equal(history.canRedo(), false);

    // Begin slider drag + 10 live preview updates
    history.beginDrag('Height slider');
    assert.equal(history.isDragging(), true);

    for (let i = 1; i <= 10; i++) {
      const next = cloneRecipe(history.getCurrent());
      next.proportions.height = 1.0 + i * 0.02;
      history.updatePreview(next);
      assert.equal(history.canUndo(), false, 'updatePreview must NOT push undo entries');
      assert.equal(history.getUndoCount(), 0);
    }

    assert.ok(Math.abs(history.getCurrent().proportions.height - 1.2) < 1e-9);

    const committed = history.commitDrag();
    assert.equal(committed, true);
    assert.equal(history.isDragging(), false);
    assert.equal(history.canUndo(), true);
    assert.equal(history.getUndoCount(), 1, '10 preview updates must coalesce into strictly 1 undo step');
    assert.equal(history.peekUndoLabel(), 'Height slider');

    // Undo restores exact pre-drag state
    const undone = history.undo();
    assert.ok(undone !== null);
    assert.deepEqual(undone, initial);
    assert.equal(history.canUndo(), false);
    assert.equal(history.canRedo(), true);
    assert.equal(history.peekRedoLabel(), 'Height slider');

    // Redo restores exact post-drag state
    const redone = history.redo();
    assert.ok(redone !== null);
    assert.ok(Math.abs(redone.proportions.height - 1.2) < 1e-9);
    assert.equal(history.canUndo(), true);
    assert.equal(history.canRedo(), false);

    // Atomic non-drag command clears redo stack
    assert.ok(history.undo() !== null);
    assert.equal(history.canRedo(), true);

    const colorEdit = cloneRecipe(history.getCurrent());
    colorEdit.materials.eyeColor = '#11AAEE';
    assert.equal(history.applyCommand('Eye color', colorEdit), true);
    assert.equal(history.canRedo(), false, 'new command must clear redo stack');
    assert.equal(history.getUndoCount(), 1);

    // Drag that ends back at starting value should NOT push an undo entry
    history.beginDrag('No-op drag');
    const temp = cloneRecipe(history.getCurrent());
    temp.proportions.headScale = 1.15;
    history.updatePreview(temp);
    history.updatePreview(colorEdit);
    assert.equal(history.commitDrag(), false);
    assert.equal(history.getUndoCount(), 1);
  });
});

describe('GltfPacker & GltfValidator', () => {
  it('packs and validates skinned GLB with morphs, controlRigMeta, animation, and default texcoord outlines', () => {
    const asset = makeSkinnedTestAsset();
    const glb = packGlb({
      meshName: 'AnimeHeroine',
      positions: asset.positions,
      normals: asset.normals,
      tangents: asset.tangents,
      uv0: asset.uv0,
      outlineOct: asset.outlineOct,
      outlineParams: asset.outlineParams,
      indices: asset.indices,
      renderBoneIndices: asset.renderBoneIndices,
      renderBoneWeights: asset.renderBoneWeights,
      joints: asset.joints,
      morphs: asset.morphs,
      materials: asset.materials,
      exportSettings: {
        outlinePacking: 'texcoord',
        flipOutlineV: false,
        bakeTPose: false,
        embedControlRigMeta: true,
      },
      controlRigMeta: asset.controlRigMeta,
      testAnimation: asset.testAnimation,
    });

    // Verify raw GLB binary container alignment and padding bytes
    assert.equal(glb.byteLength % 4, 0);
    const view = new DataView(glb);
    assert.equal(view.getUint32(0, true), GLB_MAGIC);
    assert.equal(view.getUint32(4, true), GLB_VERSION);
    assert.equal(view.getUint32(8, true), glb.byteLength);

    const parsed = parseGlb(glb);
    assert.equal(parsed.jsonChunkByteLength % 4, 0);
    assert.equal(parsed.binChunkByteLength % 4, 0);

    // Verify JSON chunk trailing padding bytes are 0x20 (ASCII space)
    const rawBytes = new Uint8Array(glb);
    const jsonEnd = 12 + 8 + parsed.jsonChunkByteLength;
    const jsonStr = new TextDecoder().decode(rawBytes.subarray(20, jsonEnd));
    assert.equal(jsonStr.trimEnd().length + (jsonStr.length - jsonStr.trimEnd().length), parsed.jsonChunkByteLength);
    for (let p = jsonStr.trimEnd().length; p < parsed.jsonChunkByteLength; p++) {
      assert.equal(rawBytes[20 + p], 0x20, 'JSON chunk padding byte must be 0x20');
    }

    // Run full structural & compliance validator
    const result = validateGlb(glb);
    assert.equal(result.ok, true, `Expected valid GLB, got errors: ${result.errors.join('; ')}`);
    assert.deepEqual(result.errors, []);
    assert.equal(result.stats.vertexCount, 6);
    assert.equal(result.stats.triangleCount, 4);
    assert.equal(result.stats.jointCount, 4);
    assert.equal(result.stats.morphTargetCount, 2);
    assert.equal(result.stats.animationCount, 1);
    assert.equal(result.stats.animationChannelCount, 2);
    assert.equal(result.stats.hasColor0, false);
    assert.equal(result.stats.hasTexcoord1, true);
    assert.equal(result.stats.hasTexcoord2, true);
    assert.equal(result.stats.hasControlRigMeta, true);

    // Verify unit-scale skeleton nodes (no scale property on any joint)
    const skin = parsed.json.skins![0];
    assert.equal(skin.joints.length, 4);
    for (const nodeIdx of skin.joints) {
      const node = parsed.json.nodes![nodeIdx];
      assert.equal(node.scale, undefined, `Joint "${node.name}" must not emit scale`);
    }

    // Verify controlRigMeta embedded on root Armature node
    const armature = parsed.json.nodes![0];
    assert.equal(armature.name, 'Armature');
    assert.deepEqual(armature.extras?.controlRigMeta, asset.controlRigMeta);

    // Verify TEXCOORD_1 decodes back to exact original tangent-space outline normals
    const prim = parsed.json.meshes![0].primitives[0];
    assert.equal(prim.attributes.COLOR_0, undefined);
    const tc1 = readAccessor(parsed, prim.attributes.TEXCOORD_1);
    const tc2 = readAccessor(parsed, prim.attributes.TEXCOORD_2);
    for (let i = 0; i < 6; i++) {
      const [nx, ny, nz] = decodeOctNormal(tc1.values[i * 2], tc1.values[i * 2 + 1]);
      const [ex, ey, ez] = asset.sourceOutlineNormals[i];
      const len = Math.hypot(ex, ey, ez);
      assert.ok(Math.abs(nx - ex / len) < 1e-5, `outline normal X mismatch at ${i}`);
      assert.ok(Math.abs(ny - ey / len) < 1e-5, `outline normal Y mismatch at ${i}`);
      assert.ok(Math.abs(nz - ez / len) < 1e-5, `outline normal Z mismatch at ${i}`);
      assert.ok(Math.abs(tc2.values[i * 2] - asset.outlineParams[i * 2]) < 1e-6);
      assert.ok(Math.abs(tc2.values[i * 2 + 1] - asset.outlineParams[i * 2 + 1]) < 1e-6);
    }

    // Verify morph targets & targetNames
    assert.equal(prim.targets?.length, 2);
    assert.deepEqual(parsed.json.meshes![0].extras?.targetNames, ['blinkL', 'happy']);

    // Verify animation timestamps and joint targets
    const anim = parsed.json.animations![0];
    assert.equal(anim.name, 'wave_2s');
    const times0 = readAccessor(parsed, anim.samplers[0].input);
    assert.deepEqual(Array.from(times0.values), [0, 0.5, 1, 1.5, 2]);
  });

  it('flipOutlineV: true flips TEXCOORD_1.y (v\' = 1 - v) cleanly on round-trip', () => {
    const asset = makeSkinnedTestAsset();
    const unflippedGlb = packGlb({
      positions: asset.positions,
      normals: asset.normals,
      tangents: asset.tangents,
      uv0: asset.uv0,
      outlineOct: asset.outlineOct,
      outlineParams: asset.outlineParams,
      indices: asset.indices,
      renderBoneIndices: asset.renderBoneIndices,
      renderBoneWeights: asset.renderBoneWeights,
      joints: asset.joints,
      materials: asset.materials,
      exportSettings: {
        outlinePacking: 'texcoord',
        flipOutlineV: false,
        bakeTPose: false,
        embedControlRigMeta: false,
      },
    });

    const flippedGlb = packGlb({
      positions: asset.positions,
      normals: asset.normals,
      tangents: asset.tangents,
      uv0: asset.uv0,
      outlineOct: asset.outlineOct,
      outlineParams: asset.outlineParams,
      indices: asset.indices,
      renderBoneIndices: asset.renderBoneIndices,
      renderBoneWeights: asset.renderBoneWeights,
      joints: asset.joints,
      materials: asset.materials,
      exportSettings: {
        outlinePacking: 'texcoord',
        flipOutlineV: true,
        bakeTPose: false,
        embedControlRigMeta: false,
      },
    });

    const res = validateGlb(flippedGlb);
    assert.equal(res.ok, true, res.errors.join('; '));
    assert.equal(res.stats.hasControlRigMeta, false);

    const parsedUnflipped = parseGlb(unflippedGlb);
    const parsedFlipped = parseGlb(flippedGlb);
    const tc1Unflipped = readAccessor(
      parsedUnflipped,
      parsedUnflipped.json.meshes![0].primitives[0].attributes.TEXCOORD_1,
    );
    const tc1Flipped = readAccessor(
      parsedFlipped,
      parsedFlipped.json.meshes![0].primitives[0].attributes.TEXCOORD_1,
    );

    for (let i = 0; i < 6; i++) {
      const u0 = tc1Unflipped.values[i * 2];
      const v0 = tc1Unflipped.values[i * 2 + 1];
      const u1 = tc1Flipped.values[i * 2];
      const v1 = tc1Flipped.values[i * 2 + 1];

      assert.ok(Math.abs(u1 - u0) < 1e-6);
      assert.ok(Math.abs(v1 - (1 - v0)) < 1e-6, `Expected flipped V = ${1 - v0}, got ${v1}`);

      // Un-flipping on shader/importer side recovers exact tangent-space outline normal
      const [nx, ny, nz] = decodeOctNormal(u1, 1 - v1);
      const [ex, ey, ez] = asset.sourceOutlineNormals[i];
      const len = Math.hypot(ex, ey, ez);
      assert.ok(Math.abs(nx - ex / len) < 1e-5);
      assert.ok(Math.abs(ny - ey / len) < 1e-5);
      assert.ok(Math.abs(nz - ez / len) < 1e-5);
    }
  });

  it('opt-in outlinePacking: color0 emits COLOR_0 in [0,1]^4 and omits TEXCOORD_1/2', () => {
    const asset = makeSkinnedTestAsset();
    const glb = packGlb({
      positions: asset.positions,
      normals: asset.normals,
      tangents: asset.tangents,
      uv0: asset.uv0,
      outlineOct: asset.outlineOct,
      outlineParams: asset.outlineParams,
      indices: asset.indices,
      renderBoneIndices: asset.renderBoneIndices,
      renderBoneWeights: asset.renderBoneWeights,
      joints: asset.joints,
      materials: asset.materials,
      exportSettings: {
        outlinePacking: 'color0',
        flipOutlineV: false,
        bakeTPose: false,
        embedControlRigMeta: false,
      },
    });

    // Should fail default 'texcoord' compliance check, and pass 'color0' check
    const defaultCheck = validateGlb(glb);
    assert.equal(defaultCheck.ok, false);
    assert.ok(defaultCheck.errors.some((e) => e.includes('COLOR_0')));

    const color0Check = validateGlb(glb, { expectedOutlinePacking: 'color0' });
    assert.equal(color0Check.ok, true, color0Check.errors.join('; '));
    assert.equal(color0Check.stats.hasColor0, true);
    assert.equal(color0Check.stats.hasTexcoord1, false);
    assert.equal(color0Check.stats.hasTexcoord2, false);

    const parsed = parseGlb(glb);
    const prim = parsed.json.meshes![0].primitives[0];
    assert.equal(prim.attributes.TEXCOORD_1, undefined);
    assert.equal(prim.attributes.TEXCOORD_2, undefined);

    const color0 = readAccessor(parsed, prim.attributes.COLOR_0);
    for (let i = 0; i < 6; i++) {
      const r = color0.values[i * 4];
      const g = color0.values[i * 4 + 1];
      const b = color0.values[i * 4 + 2];
      const a = color0.values[i * 4 + 3];
      assert.ok(r >= 0 && r <= 1 && g >= 0 && g <= 1 && b >= 0 && b <= 1 && a >= 0 && a <= 1);
      assert.ok(Math.abs(a - asset.outlineParams[i * 2]) < 1e-6);

      const dx = r * 2 - 1;
      const dy = g * 2 - 1;
      const dz = b * 2 - 1;
      const [ex, ey, ez] = asset.sourceOutlineNormals[i];
      const elen = Math.hypot(ex, ey, ez);
      assert.ok(Math.abs(dx - ex / elen) < 1e-5);
      assert.ok(Math.abs(dy - ey / elen) < 1e-5);
      assert.ok(Math.abs(dz - ez / elen) < 1e-5);
    }
  });

  it('validateGlb rejects non-unit joint scale, bad weights, non-monotonic animation, and corrupt headers', () => {
    const asset = makeSkinnedTestAsset();
    const validGlb = packGlb({
      positions: asset.positions,
      normals: asset.normals,
      tangents: asset.tangents,
      uv0: asset.uv0,
      outlineOct: asset.outlineOct,
      outlineParams: asset.outlineParams,
      indices: asset.indices,
      renderBoneIndices: asset.renderBoneIndices,
      renderBoneWeights: asset.renderBoneWeights,
      joints: asset.joints,
      materials: asset.materials,
      exportSettings: {
        outlinePacking: 'texcoord',
        flipOutlineV: false,
        bakeTPose: false,
        embedControlRigMeta: true,
      },
      testAnimation: asset.testAnimation,
    });

    // 1. Corrupt header / truncated buffer
    const truncated = validGlb.slice(0, 10);
    assert.equal(validateGlb(truncated).ok, false);

    // 2. Non-unit joint scale injected into JSON chunk
    const parsed = parseGlb(validGlb);
    const scaledJson = structuredClone(parsed.json);
    scaledJson.nodes![scaledJson.skins![0].joints[0]].scale = [1.25, 1.0, 1.0];
    const badScaleGlb = buildGlbFromJsonAndBin(scaledJson, parsed.bin!);
    const scaleRes = validateGlb(badScaleGlb);
    assert.equal(scaleRes.ok, false);
    assert.ok(scaleRes.errors.some((e) => e.includes('non-unit scale')));

    // 3. Non-monotonic animation timestamps in BIN chunk
    const badAnimBin = parsed.bin!.slice();
    const animTimeAccIdx = parsed.json.animations![0].samplers[0].input;
    const animTimeBv = parsed.json.bufferViews![parsed.json.accessors![animTimeAccIdx].bufferView!];
    const animView = new DataView(badAnimBin.buffer, badAnimBin.byteOffset + (animTimeBv.byteOffset ?? 0));
    // Overwrite timestamp[2] (1.0) with 0.25 (< timestamp[1] = 0.5)
    animView.setFloat32(2 * 4, 0.25, true);
    const badAnimGlb = buildGlbFromJsonAndBin(parsed.json, badAnimBin);
    const animRes = validateGlb(badAnimGlb);
    assert.equal(animRes.ok, false);
    assert.ok(animRes.errors.some((e) => e.includes('strictly increasing')));

    // 4. Weight sum != 1.0
    const badWeightBin = parsed.bin!.slice();
    const wAccIdx = parsed.json.meshes![0].primitives[0].attributes.WEIGHTS_0;
    const wBv = parsed.json.bufferViews![parsed.json.accessors![wAccIdx].bufferView!];
    const wView = new DataView(badWeightBin.buffer, badWeightBin.byteOffset + (wBv.byteOffset ?? 0));
    wView.setFloat32(0, 0.1, true);
    const badWeightGlb = buildGlbFromJsonAndBin(parsed.json, badWeightBin);
    const weightRes = validateGlb(badWeightGlb);
    assert.equal(weightRes.ok, false);
    assert.ok(weightRes.errors.some((e) => e.includes('WEIGHTS_0')));
  });
});
