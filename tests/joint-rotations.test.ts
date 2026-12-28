import test from 'node:test';
import assert from 'node:assert/strict';
import { loadTestArchetypeFixture } from './fixtures/TestArchetypeBuilder.ts';
import { loadArchetype } from '../src/core/archetypes/ArchetypeLoader.ts';
import { parseGlb } from '../src/core/io/GltfValidator.ts';
import { createProceduralTestAnimation } from '../src/core/io/GltfPacker.ts';
import { createDefaultRecipe } from '../src/core/io/RecipeSchema.ts';
import { quatConjugate, quatFromAxisAngle, quatMultiply, quatRotateVec3 } from '../src/core/math/dualquat.ts';
import { mat4Multiply } from '../src/core/math/mat4.ts';
import { CharacterStack } from '../src/core/pipeline/CharacterStack.ts';
import { restWorldRotation } from '../src/core/rig/RestFrames.ts';
import { synthesizeExportRigProfile } from '../src/core/rig/RigProfile.ts';
import { applyProportionsAndBake } from '../src/core/rig/Skeleton.ts';
import { composePosedWorldMatrices, evaluateTestPose, skinMeshLbs } from '../src/core/rig/Skinning.ts';
import type { ArchetypeBundle, JointDef, QuatTuple, Vec3Tuple } from '../src/core/types.ts';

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
      // Same A-to-T rotation in world terms, expressed in the new local frame.
      ...(j.aToTRot
        ? { aToTRot: [...quatMultiply(quatMultiply(quatConjugate(world[i]), j.aToTRot), world[i])] as QuatTuple }
        : {}),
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
    // Skin matrices (posed world * inverse bind) capture rotation, including roll on leaf bones.
    const skinMatrices = ({ joints }: ArchetypeBundle) => {
      const channels = createProceduralTestAnimation(joints, clip).channels;
      const out: number[] = [];
      for (let key = 0; key < channels[0].times.length; key++) {
        const rots = new Float32Array(joints.length * 4);
        for (let j = 0; j < joints.length; j++) rots[j * 4 + 3] = 1;
        for (const ch of channels) {
          const rest = joints[ch.jointIndex].restLocalRot;
          const value = ch.values.slice(key * 4, key * 4 + 4);
          rots.set(quatMultiply(quatConjugate(rest), value), ch.jointIndex * 4);
        }
        const world = composePosedWorldMatrices(joints, new Float32Array(joints.length * 3), rots);
        joints.forEach((joint, j) => {
          out.push(...mat4Multiply(world.subarray(j * 16, j * 16 + 16), new Float32Array(joint.inverseBindMatrix)));
        });
      }
      return out;
    };
    assertClose(skinMatrices(identity), skinMatrices(rotated), `${clip} animation`);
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

test('VRM look-at offset is expressed in the head bone frame', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const recipe = createDefaultRecipe(manifest);
  const worldOffset = (rotate: boolean) => {
    const stack = new CharacterStack();
    const bundle = stack.loadArchetype(manifest, binary.slice(0));
    if (rotate) bundle.joints = rotateRestFrames(bundle.joints);
    const { json } = parseGlb(stack.exportVrm(recipe));
    const vrm = (json as { extensions: { VRMC_vrm: { lookAt: { offsetFromHeadBone: Vec3Tuple } } } })
      .extensions.VRMC_vrm;
    const head = bundle.joints.findIndex((j) => j.name === 'Head');
    return quatRotateVec3(restWorldRotation(bundle.joints, head), vrm.lookAt.offsetFromHeadBone);
  };
  assertClose(worldOffset(false), worldOffset(true), 'look-at offset');
});
