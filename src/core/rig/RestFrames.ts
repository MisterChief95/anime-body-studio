import { quatConjugate, quatMultiply, quatNormalize, quatRotateVec3 } from '../math/dualquat.ts';
import type { VecLike } from '../math/vec.ts';
import type { JointDef, QuatTuple, Vec3Tuple } from '../types.ts';

/**
 * Rest poses may be rotated (Blender bones point along their own +Y), while
 * offsets and clip rotations in this engine are authored in world axes. These
 * helpers convert between the two.
 */
export function restWorldRotation(joints: readonly JointDef[], idx: number): QuatTuple {
  const acc = new Float32Array([0, 0, 0, 1]);
  const tmp = new Float32Array(4);
  for (let cur = idx; cur >= 0 && cur < joints.length; cur = joints[cur].parentIndex) {
    quatMultiply(joints[cur].restLocalRot, acc, tmp);
    quatNormalize(tmp, acc);
  }
  return [acc[0], acc[1], acc[2], acc[3]];
}

/** A world-axis vector expressed in the rest frame of joint `idx` (-1 = world). */
export function worldVecToRestLocal(joints: readonly JointDef[], idx: number, v: Vec3Tuple): Vec3Tuple {
  const inverse = quatConjugate(restWorldRotation(joints, idx));
  const out = new Float32Array(3);
  quatRotateVec3(inverse, v, out);
  return [out[0], out[1], out[2]];
}

/** A world-axis delta rotation as the delta to post-multiply onto joint `idx`'s `restLocalRot`. */
export function worldDeltaToRestLocal(joints: readonly JointDef[], idx: number, delta: VecLike): QuatTuple {
  const rest = restWorldRotation(joints, idx);
  const tmp = quatMultiply(quatConjugate(rest), delta);
  const out = quatMultiply(tmp, rest);
  return [out[0], out[1], out[2], out[3]];
}
