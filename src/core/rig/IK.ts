import type {
  EyeGazeParams,
  JointDef,
  QuatTuple,
  Vec3Tuple,
} from '../types.ts';
import {
  quatMultiply,
  quatNormalize,
  quatRotateVec3,
} from '../math/dualquat.ts';
import { mat4FromTranslationRotationScale, mat4Multiply } from '../math/mat4.ts';
import { mat4ToQuat } from './Skinning.ts';

const EPS = Math.fround(1e-7);
const RAD_TO_DEG = 180 / Math.PI;

export interface TwoBoneIkResult {
  rootRotDelta: QuatTuple;
  midRotDelta: QuatTuple;
  solvedMid: Vec3Tuple;
  solvedEnd: Vec3Tuple;
  reached: boolean;
  errorMeters: number;
}

function vSub(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function vDot(a: Vec3Tuple, b: Vec3Tuple): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function vCross(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function vNorm(v: Vec3Tuple, fallback: Vec3Tuple = [0, 1, 0]): Vec3Tuple {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (len <= EPS) return [fallback[0], fallback[1], fallback[2]];
  const inv = 1 / len;
  return [v[0] * inv, v[1] * inv, v[2] * inv];
}

function quatFromTwoUnitVectors(from: Vec3Tuple, to: Vec3Tuple): QuatTuple {
  const dot = Math.min(1, Math.max(-1, vDot(from, to)));
  if (dot > 0.999999) {
    return [0, 0, 0, 1];
  }
  if (dot < -0.999999) {
    // 180-degree flip about an orthogonal axis
    let axis = vCross([1, 0, 0], from);
    if (Math.hypot(...axis) < 1e-4) {
      axis = vCross([0, 1, 0], from);
    }
    const n = vNorm(axis);
    return [n[0], n[1], n[2], 0];
  }
  const c = vCross(from, to);
  const w = 1 + dot;
  const q = quatNormalize([c[0], c[1], c[2], w]);
  return [q[0], q[1], q[2], q[3]];
}

/**
 * Analytical Law-of-Cosines 2-Bone IK solver.
 * Returns world-space delta quaternions rotating `mid - root` and `end - mid`
 * into the solved plane oriented toward `polePos`.
 */
export function solveTwoBoneIk(
  rootPos: Vec3Tuple,
  midPos: Vec3Tuple,
  endPos: Vec3Tuple,
  targetPos: Vec3Tuple,
  polePos: Vec3Tuple,
): TwoBoneIkResult {
  const uRest = vSub(midPos, rootPos);
  const lRest = vSub(endPos, midPos);
  const L1 = Math.hypot(uRest[0], uRest[1], uRest[2]);
  const L2 = Math.hypot(lRest[0], lRest[1], lRest[2]);

  if (L1 <= EPS || L2 <= EPS) {
    return {
      rootRotDelta: [0, 0, 0, 1],
      midRotDelta: [0, 0, 0, 1],
      solvedMid: [...midPos],
      solvedEnd: [...endPos],
      reached: false,
      errorMeters: Math.hypot(...vSub(targetPos, endPos)),
    };
  }

  const toTarget = vSub(targetPos, rootPos);
  const rawDist = Math.hypot(toTarget[0], toTarget[1], toTarget[2]);
  const minDist = Math.abs(L1 - L2) + 1e-4;
  const maxDist = (L1 + L2) * 0.9995;
  const d = Math.min(maxDist, Math.max(minDist, rawDist));
  const dir = vNorm(toTarget, [1, 0, 0]);

  // Orthogonalize pole direction against dir
  const toPole = vSub(polePos, rootPos);
  const poleProj = vDot(toPole, dir);
  const polePerpRaw: Vec3Tuple = [
    toPole[0] - dir[0] * poleProj,
    toPole[1] - dir[1] * poleProj,
    toPole[2] - dir[2] * poleProj,
  ];
  const poleFallback: Vec3Tuple = Math.abs(dir[2]) < 0.9 ? [0, 0, -1] : [0, 1, 0];
  const poleDir = vNorm(polePerpRaw, poleFallback);

  const cosAlpha = Math.min(1, Math.max(-1, (L1 * L1 + d * d - L2 * L2) / (2 * L1 * d)));
  const sinAlpha = Math.sqrt(Math.max(0, 1 - cosAlpha * cosAlpha));

  const solvedMid: Vec3Tuple = [
    rootPos[0] + (dir[0] * cosAlpha + poleDir[0] * sinAlpha) * L1,
    rootPos[1] + (dir[1] * cosAlpha + poleDir[1] * sinAlpha) * L1,
    rootPos[2] + (dir[2] * cosAlpha + poleDir[2] * sinAlpha) * L1,
  ];
  const solvedEnd: Vec3Tuple = [
    rootPos[0] + dir[0] * d,
    rootPos[1] + dir[1] * d,
    rootPos[2] + dir[2] * d,
  ];

  const uRestDir = vNorm(uRest);
  const uSolvedDir = vNorm(vSub(solvedMid, rootPos));
  const rootRotDelta = quatFromTwoUnitVectors(uRestDir, uSolvedDir);

  const lRestAfterRootArr = quatRotateVec3(rootRotDelta, lRest);
  const lRestAfterRootDir = vNorm([
    lRestAfterRootArr[0],
    lRestAfterRootArr[1],
    lRestAfterRootArr[2],
  ]);
  const lSolvedDir = vNorm(vSub(solvedEnd, solvedMid));
  const midRotDelta = quatFromTwoUnitVectors(lRestAfterRootDir, lSolvedDir);

  const err = Math.hypot(
    targetPos[0] - solvedEnd[0],
    targetPos[1] - solvedEnd[1],
    targetPos[2] - solvedEnd[2],
  );

  return {
    rootRotDelta,
    midRotDelta,
    solvedMid,
    solvedEnd,
    reached: rawDist >= minDist && rawDist <= maxDist && err < 1e-3,
    errorMeters: err,
  };
}

/**
 * Applies analytical 2-Bone IK directly onto `posedWorld` for Left or Right arm,
 * propagating the solved transform to the Hand joint and its descendants.
 */
export function applyArmTwoBoneIkToPose(
  joints: readonly JointDef[],
  posedWorld: Float32Array,
  side: 'L' | 'R',
  targetPos: Vec3Tuple,
  poleHint?: Vec3Tuple,
): boolean {
  const uaRe = side === 'L' ? /^upper_?arm_?l$/i : /^upper_?arm_?r$/i;
  const laRe = side === 'L' ? /^lower_?arm_?l$|^forearm_?l$/i : /^lower_?arm_?r$|^forearm_?r$/i;
  const haRe = side === 'L' ? /^hand_?l$/i : /^hand_?r$/i;

  const uaIdx = joints.findIndex((j) => uaRe.test(j.name));
  const laIdx = joints.findIndex((j) => laRe.test(j.name));
  const haIdx = joints.findIndex((j) => haRe.test(j.name));
  if (uaIdx < 0 || laIdx < 0 || haIdx < 0) return false;

  const getPos = (idx: number): Vec3Tuple => {
    const o = idx * 16;
    return [posedWorld[o + 12], posedWorld[o + 13], posedWorld[o + 14]];
  };

  const rootPos = getPos(uaIdx);
  const midPos = getPos(laIdx);
  const endPos = getPos(haIdx);
  const defaultPole: Vec3Tuple = [
    rootPos[0] + (side === 'L' ? 0.25 : -0.25),
    rootPos[1] - 0.15,
    rootPos[2] - 0.45,
  ];
  const result = solveTwoBoneIk(rootPos, midPos, endPos, targetPos, poleHint ?? defaultPole);

  // Extract current world rotations
  const uaOldQ = mat4ToQuat(posedWorld, uaIdx * 16);
  const laOldQ = mat4ToQuat(posedWorld, laIdx * 16);
  const haOldQ = mat4ToQuat(posedWorld, haIdx * 16);

  const uaNewQ = quatNormalize(quatMultiply(result.rootRotDelta, uaOldQ));
  const laDeltaQ = quatNormalize(quatMultiply(result.midRotDelta, result.rootRotDelta));
  const laNewQ = quatNormalize(quatMultiply(laDeltaQ, laOldQ));
  const haNewQ = quatNormalize(quatMultiply(laDeltaQ, haOldQ));

  const uaMat = mat4FromTranslationRotationScale(rootPos, uaNewQ, [1, 1, 1]);
  const laMat = mat4FromTranslationRotationScale(result.solvedMid, laNewQ, [1, 1, 1]);
  const haMat = mat4FromTranslationRotationScale(result.solvedEnd, haNewQ, [1, 1, 1]);

  posedWorld.set(uaMat, uaIdx * 16);
  posedWorld.set(laMat, laIdx * 16);
  posedWorld.set(haMat, haIdx * 16);

  // Propagate solved Hand transform recursively to ALL descendants (full finger phalanx chains)
  const queue: number[] = [haIdx];
  while (queue.length > 0) {
    const parentIdx = queue.shift()!;
    const parentMat = posedWorld.subarray(parentIdx * 16, parentIdx * 16 + 16);
    for (let j = 0; j < joints.length; j++) {
      if (joints[j].parentIndex === parentIdx) {
        const local = mat4FromTranslationRotationScale(
          joints[j].restLocalPos,
          joints[j].restLocalRot,
          [1, 1, 1],
        );
        const out = mat4Multiply(parentMat, local);
        posedWorld.set(out, j * 16);
        queue.push(j);
      }
    }
  }

  return true;
}

/**
 * Solves local yaw/pitch degrees for eye aim toward `targetPos`,
 * clamped to anatomical anime eye gaze limits (`yaw: ±25°`, `pitch: ±20°`).
 */
export function solveEyeAim(
  headWorldPos: Vec3Tuple,
  eyeCenterOffset: Vec3Tuple,
  targetPos: Vec3Tuple,
): EyeGazeParams {
  const ox = headWorldPos[0] + eyeCenterOffset[0];
  const oy = headWorldPos[1] + eyeCenterOffset[1];
  const oz = headWorldPos[2] + eyeCenterOffset[2];
  const dx = targetPos[0] - ox;
  const dy = targetPos[1] - oy;
  const dz = Math.max(0.05, targetPos[2] - oz);

  const yaw = Math.atan2(dx, dz) * RAD_TO_DEG;
  const horiz = Math.hypot(dx, dz);
  const pitch = -Math.atan2(dy, horiz) * RAD_TO_DEG;

  return {
    yaw: Math.min(25, Math.max(-25, yaw)),
    pitch: Math.min(20, Math.max(-20, pitch)),
  };
}
