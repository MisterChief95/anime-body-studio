import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import type { ArchetypeManifest } from '../src/core/types.ts';
import { buildControlRigMeta, loadArchetype } from '../src/core/archetypes/ArchetypeLoader.ts';
import { generateBasicHair } from '../src/core/hair/HairBuilder.ts';
import { validateQuadObj } from '../src/core/io/QuadObjExporter.ts';
import {
  applyOutfitPresetToClothing,
  createDefaultHairParams,
  createDefaultRecipe,
} from '../src/core/io/RecipeSchema.ts';
import { parseGlb } from '../src/core/io/GltfValidator.ts';
import { validateVrm } from '../src/core/io/VrmPacker.ts';
import { CharacterStack } from '../src/core/pipeline/CharacterStack.ts';
import { WorkerRuntime } from '../src/core/pipeline/CoreWorker.ts';
import { synthesizeExportRigProfile } from '../src/core/rig/RigProfile.ts';

function loadPlaceholder(): { manifest: ArchetypeManifest; binary: ArrayBuffer } {
  const manifestPath = resolve('assets/archetypes/placeholder_v1/1.0.0/archetype.arch.json');
  const binPath = resolve('assets/archetypes/placeholder_v1/1.0.0/archetype.arch.bin');
  const manifest = JSON.parse(readFileSync(manifestPath, 'utf8')) as ArchetypeManifest;
  const raw = readFileSync(binPath);
  const binary = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
  return { manifest, binary };
}

function makeDefaultRecipe(manifest: ArchetypeManifest) {
  return createDefaultRecipe({
    id: manifest.id,
    version: manifest.version,
    topologyHash: manifest.topologyHash,
    tagsHash: manifest.tagsHash,
    eyePivotOffset: manifest.eyePivotOffset,
  });
}

test('RigProfile synthesizes Eye_L/R, twist constraints, soft tissue, hair, and skirt chains with unit-scale IBMs', () => {
  const { manifest, binary } = loadPlaceholder();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const hair = generateBasicHair(
    bundle.mesh,
    bundle.joints,
    { ...createDefaultHairParams(), preset: 'twintails' },
    false,
  );
  assert.ok(hair !== null);

  const profile = synthesizeExportRigProfile({
    baseMesh: bundle.mesh,
    baseJoints: bundle.joints,
    eyePivotOffset: manifest.eyePivotOffset,
    hairBoneChains: hair.boneChains,
    hasSkirt: true,
    skirtLength: 0.36,
    includeSpringBones: true,
    includeTwistConstraints: true,
  });

  // Base joints preserved verbatim at indices [0..baseCount-1]
  for (let i = 0; i < bundle.joints.length; i++) {
    assert.equal(profile.joints[i].name, bundle.joints[i].name);
  }
  assert.ok(profile.joints.some((j) => j.name === 'Eye_L'));
  assert.ok(profile.joints.some((j) => j.name === 'Eye_R'));
  assert.equal(profile.twistConstraints.length, 2);
  assert.ok(profile.springChains.length >= 12); // bust(2)+glute(2)+thigh(2)+twintails(2)+skirt(4)

  for (const j of profile.joints) {
    const m = j.inverseBindMatrix;
    const sx = Math.hypot(m[0], m[1], m[2]);
    const sy = Math.hypot(m[4], m[5], m[6]);
    const sz = Math.hypot(m[8], m[9], m[10]);
    assert.ok(Math.abs(sx - 1) < 1e-4 && Math.abs(sy - 1) < 1e-4 && Math.abs(sz - 1) < 1e-4);
  }
});

test('CharacterStack.exportVrm emits compliant VRMC_springBone, VRMC_node_constraint, and bone lookAt', () => {
  const { manifest, binary } = loadPlaceholder();
  const stack = new CharacterStack();
  stack.loadArchetype(manifest, binary);

  const recipe = makeDefaultRecipe(manifest);
  recipe.hair.preset = 'twintails';
  recipe.clothing = applyOutfitPresetToClothing('school_uniform', recipe.clothing);

  const vrm = stack.exportVrm(recipe, { name: 'FullPhysicsAvatar' });
  const res = validateVrm(vrm);
  assert.equal(res.ok, true, `VRM physics validation failed: ${res.errors.join('; ')}`);
  assert.ok(res.springChainCount >= 12, `Expected >= 12 spring chains, got ${res.springChainCount}`);
  assert.equal(res.nodeConstraintCount, 2);

  const parsed = parseGlb(vrm);
  const vrmExt = parsed.json.extensions?.VRMC_vrm as {
    lookAt?: { type?: string };
    humanoid?: { humanBones?: Record<string, unknown> };
  };
  assert.equal(vrmExt.lookAt?.type, 'bone');
  assert.ok(vrmExt.humanoid?.humanBones && 'leftEye' in vrmExt.humanoid.humanBones);
  assert.ok(vrmExt.humanoid?.humanBones && 'rightEye' in vrmExt.humanoid.humanBones);
});

test('QuadObjExporter exports 100% pure quads for body + blunt hair + pleated skirt and handles pointed tips', () => {
  const { manifest, binary } = loadPlaceholder();
  const stack = new CharacterStack();
  stack.loadArchetype(manifest, binary);

  // Body + blunt hair + pleated skirt -> strictly 0 triangles (100% pure quads!)
  const bluntRecipe = makeDefaultRecipe(manifest);
  bluntRecipe.hair.preset = 'twin_braids';
  bluntRecipe.hair.tipMode = 'blunt';
  bluntRecipe.clothing = applyOutfitPresetToClothing('school_uniform', bluntRecipe.clothing);

  const bluntObj = stack.exportQuadObj(bluntRecipe);
  const bluntVal = validateQuadObj(bluntObj);
  assert.equal(bluntVal.ok, true, `Quad OBJ failed: ${bluntVal.errors.join('; ')}`);
  assert.equal(bluntVal.triFaceCount, 0, 'Expected 0 triangles in blunt DCC quad export');
  assert.ok(bluntVal.quadFaceCount > 400);

  // Pointed hair allows trailing triangles at tips while body + skirt stay pure quads
  const pointedRecipe = makeDefaultRecipe(manifest);
  pointedRecipe.hair.preset = 'twintails';
  pointedRecipe.hair.tipMode = 'pointed';
  const pointedObj = stack.exportQuadObj(pointedRecipe);
  const pointedVal = validateQuadObj(pointedObj);
  assert.equal(pointedVal.ok, true, `Pointed OBJ failed: ${pointedVal.errors.join('; ')}`);
  assert.ok(pointedVal.quadFaceCount > 300);
  assert.ok(pointedVal.triFaceCount > 0);
});

test('WorkerRuntime handles export_obj cleanly returning obj_ready', () => {
  const { manifest, binary } = loadPlaceholder();
  const runtime = new WorkerRuntime(3);
  const recipe = makeDefaultRecipe(manifest);
  runtime.handleMessage({ type: 'init', manifest, binary, recipe });

  const out = runtime.handleMessage({ type: 'export_obj', recipe, requestId: 77 });
  assert.equal(out.length, 1);
  assert.equal(out[0].type, 'obj_ready');
  if (out[0].type === 'obj_ready') {
    assert.equal(out[0].requestId, 77);
    assert.equal(validateQuadObj(out[0].objText).ok, true);
  }
});

test('tools/blender/build_control_rig.py produces valid Rigify-free control rig plan from ControlRigMeta', () => {
  const { manifest, binary } = loadPlaceholder();
  const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
  const meta = buildControlRigMeta(manifest, bundle.joints);
  const metaJson = JSON.stringify(meta);

  const pyScript = `
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path('tools/blender').resolve()))
import build_control_rig
meta = json.loads(sys.stdin.read())
plan = build_control_rig.build_control_rig_plan(meta)
assert len(plan['ikChains']) == 4, len(plan['ikChains'])
assert len(plan['footRolls']) == 2
assert len(plan['twistDrivers']) == 2
assert plan['eyeAim']['constraintType'] == 'DAMPED_TRACK'
assert len(plan['morphDrivers']) == len(meta['morphNames'])
print('CONTROL_RIG_PLAN_OK')
`;

  let stdout = '';
  let lastErr: unknown;
  for (const pyBin of ['python', 'python3']) {
    try {
      stdout = execFileSync(pyBin, ['-c', pyScript], {
        input: metaJson,
        encoding: 'utf8',
      });
      lastErr = undefined;
      break;
    } catch (err) {
      lastErr = err;
    }
  }
  if (lastErr !== undefined) throw lastErr;
  assert.equal(stdout.trim(), 'CONTROL_RIG_PLAN_OK');
});
