import test from 'node:test';
import assert from 'node:assert/strict';
import { loadTestArchetypeFixture } from './fixtures/TestArchetypeBuilder.ts';
import { loadArchetype } from '../src/core/archetypes/ArchetypeLoader.ts';
import { createProceduralTestAnimation } from '../src/core/io/GltfPacker.ts';
import { findJointByPriority } from '../src/core/rig/JointLookup.ts';
import { applyProportionsAndBake } from '../src/core/rig/Skeleton.ts';
import { createDefaultRecipe } from '../src/core/io/RecipeSchema.ts';

/** The fixture skeleton with a ground-level Root joint in front of Hips. */
function loadWithGroundRoot() {
  const { manifest, binary } = loadTestArchetypeFixture();
  const bundle = loadArchetype(manifest, binary);
  const joints = bundle.joints.map((j) => ({
    ...j,
    parentIndex: j.parentIndex < 0 ? 0 : j.parentIndex + 1,
  }));
  joints.unshift({
    ...joints[0],
    name: 'Root',
    parentIndex: -1,
    restLocalPos: [0, 0, 0],
    restLocalRot: [0, 0, 0, 1],
    restWorldPos: [0, 0, 0],
    inverseBindMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
  });
  const boneIndices = bundle.mesh.boneIndices.map((i) => i + 1);
  return { manifest, bundle: { ...bundle, joints, mesh: { ...bundle.mesh, boneIndices } } };
}

test('joint lookup prefers Hips over Root and Chest over Spine', () => {
  const { joints } = loadWithGroundRoot().bundle;
  const name = (i: number) => joints[i]?.name;
  assert.equal(name(findJointByPriority(joints, /^(hips|pelvis)$/i, /^root$/i)), 'Hips');
  assert.equal(name(findJointByPriority(joints, /^chest$/i, /^spine/i)), 'Chest');
  assert.equal(findJointByPriority(joints, /^tail$/i), -1);
});

test('height scales the hips above a ground-level Root', () => {
  const { manifest, bundle } = loadWithGroundRoot();
  const proportions = createDefaultRecipe(manifest).proportions;
  const jointY = (height: number, name: string) =>
    applyProportionsAndBake(bundle, { ...proportions, height }, false).joints.find(
      (j) => j.name === name,
    )!.restWorldPos[1];
  // Unscaled hips would push the feet underground, and re-grounding would lift Root to hide it.
  assert.ok(Math.abs(jointY(1.2, 'Root')) < 0.03, `Root left the ground: ${jointY(1.2, 'Root')}`);
  const hipsY = (height: number) => jointY(height, 'Hips');
  assert.ok(Math.abs(hipsY(1.2) / hipsY(1) - 1.2) < 0.02, `${hipsY(1)} -> ${hipsY(1.2)}`);
});

test('the wave clip drives the upper arm, not the shoulder', () => {
  const { joints } = loadWithGroundRoot().bundle;
  const animated = createProceduralTestAnimation(joints, 'wave').channels.map(
    (c) => joints[c.jointIndex].name,
  );
  assert.equal(animated[0], 'UpperArm_L');
});
