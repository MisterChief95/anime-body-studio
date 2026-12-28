import test from 'node:test';
import assert from 'node:assert/strict';
import { loadTestArchetypeFixture } from './fixtures/TestArchetypeBuilder.ts';
import { loadArchetype } from '../src/core/archetypes/ArchetypeLoader.ts';
import { createProceduralTestAnimation } from '../src/core/io/GltfPacker.ts';
import { createDefaultRecipe } from '../src/core/io/RecipeSchema.ts';
import { quatConjugate, quatFromAxisAngle, quatMultiply, quatRotateVec3 } from '../src/core/math/dualquat.ts';
import { restWorldRotation } from '../src/core/rig/RestFrames.ts';
import { synthesizeExportRigProfile } from '../src/core/rig/RigProfile.ts';
import { applyProportionsAndBake } from '../src/core/rig/Skeleton.ts';
import { composePosedWorldMatrices, evaluateTestPose, skinMeshLbs } from '../src/core/rig/Skinning.ts';
import type { ArchetypeBundle, JointDef, Vec3Tuple } from '../src/core/types.ts';

/** Same joint positions, but every joint gets its own arbitrary rest orientation. */
function rotateRestFrames(joints: readonly JointDef[]): JointDef[] {
  const world = joints.map((_, i) =>
    quatFromAxisAngle([Math.sin(i + 1), Math.cos(2 * i), 0.5], 0.4 + i * 0.37),
  );
  return joints.map((j, i) => {
    const p = j.parentIndex;
    const parentInv = p < 0 ? new Float32Array([0, 0, 0, 1]) : quatConjugate(world[p]);
    const offset: Vec3Tuple =
      p < 0
        ? [...j.restWorldPos]
        : [0, 1, 2].map((k) => j.restWorldPos[k] - joints[p].restWorldPos[k]) as Vec3Tuple;
    const local = quatRotateVec3(parentInv, offset);
    const rot = quatMultiply(parentInv, world[i]);
    const ibmRot = quatConjugate(world[i]);
    const t = quatRotateVec3(ibmRot, j.restWorldPos);
    const axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map((a) => quatRotateVec3(ibmRot, a));
    return {
      ...j,
      restLocalPos: [local[0], local[1], local[2]],
      restLocalRot: [rot[0], rot[1], rot[2], rot[3]],
      inverseBindMatrix: [
        ...axes.flatMap((c) => [c[0], c[1], c[2], 0]),
        -t[0], -t[1], -t[2], 1,
      ],
    };
  });
}

function loadBoth(): { identity: ArchetypeBundle; rotated: ArchetypeBundle } {
  const { manifest, binary } = loadTestArchetypeFixture();
  const identity = loadArchetype(manifest, binary);
  return { identity, rotated: { ...identity, joints: rotateRestFrames(identity.joints) } };
}

function assertClose(a: ArrayLike<number>, b: ArrayLike<number>, what: string): void {
  let worst = 0;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]));
  assert.ok(worst < 1e-4, `${what}: differs by ${worst}`);
}

test('proportions do not depend on joint rest orientation', () => {
  const { identity, rotated } = loadBoth();
  const proportions = { ...createDefaultRecipe(identity.manifest).proportions, legLength: 1.3, shoulderWidth: 1.2 };
  assertClose(
    applyProportionsAndBake(identity, proportions, false).mesh.pos,
    applyProportionsAndBake(rotated, proportions, false).mesh.pos,
    'proportioned mesh',
  );
});

test('test poses do not depend on joint rest orientation', () => {
  const { identity, rotated } = loadBoth();
  const skin = (bundle: ArchetypeBundle, posed: Float32Array) => {
    const out = new Float32Array(bundle.mesh.vertCount * 3);
    const { mesh, joints } = bundle;
    skinMeshLbs(mesh.pos, mesh.normal, mesh.boneIndices, mesh.boneWeights, joints, posed, out, new Float32Array(out.length));
    return out;
  };
  for (const clip of ['idle', 'wave', 'squat'] as const) {
    assertClose(
      skin(identity, evaluateTestPose(identity.joints, clip, 0.7)),
      skin(rotated, evaluateTestPose(rotated.joints, clip, 0.7)),
      clip,
    );
  }
});

test('exported animation and colliders do not depend on joint rest orientation', () => {
  const { identity, rotated } = loadBoth();

  for (const clip of ['idle', 'wave'] as const) {
    const posed = ({ joints }: ArchetypeBundle) => {
      const rots = new Float32Array(joints.length * 4);
      for (let j = 0; j < joints.length; j++) rots[j * 4 + 3] = 1;
      for (const ch of createProceduralTestAnimation(joints, clip).channels) {
        const rest = joints[ch.jointIndex].restLocalRot;
        rots.set(quatMultiply(quatConjugate(rest), ch.values.slice(4, 8)), ch.jointIndex * 4);
      }
      const world = composePosedWorldMatrices(joints, new Float32Array(joints.length * 3), rots);
      return Array.from({ length: joints.length }, (_, j) => [...world.slice(j * 16 + 12, j * 16 + 15)]).flat();
    };
    assertClose(posed(identity), posed(rotated), `${clip} animation`);
  }

  const colliderWorldOffsets = (bundle: ArchetypeBundle) => {
    const profile = synthesizeExportRigProfile({
      baseMesh: bundle.mesh,
      baseJoints: bundle.joints,
      eyePivotOffset: bundle.manifest.eyePivotOffset,
      hairBoneChains: [],
      hasSkirt: true,
      skirtLength: 0.4,
      includeSpringBones: true,
      includeTwistConstraints: true,
    });
    return profile.colliders.flatMap((c) => {
      const q = restWorldRotation(profile.joints, profile.joints.findIndex((j) => j.name === c.jointName));
      return [c.offset, c.tail ?? c.offset].flatMap((v) => [...quatRotateVec3(q, v)]);
    });
  };
  assertClose(colliderWorldOffsets(identity), colliderWorldOffsets(rotated), 'colliders');
});
