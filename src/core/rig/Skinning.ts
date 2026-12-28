import type { Vec3Tuple } from '../types.ts';
import { worldDeltaToRestLocal, worldVecToRestLocal } from './RestFrames.ts';
import type { JointDef } from '../types.ts';
import {
  mat4FromTranslationRotationScale,
  mat4Multiply,
} from '../math/mat4.ts';
import {
  blendDqs4,
  dqFromRotTrans,
  quatFromAxisAngle,
  quatMultiply,
  quatNormalize,
  quatRotateVec3,
  transformPointDqs,
} from '../math/dualquat.ts';

const SKIN_EPS = Math.fround(1e-12);
const WEIGHT_EPS = Math.fround(1e-8);
const UNIT_SCALE: readonly [number, number, number] = [1, 1, 1];

/**
 * Extracts a unit quaternion [x, y, z, w] from the upper-left 3x3
 * of a column-major 4x4 transform matrix (normalizing basis columns defensively).
 */
export function mat4ToQuat(
  m: ArrayLike<number>,
  offset = 0,
  out?: Float32Array,
): Float32Array {
  const q = out ?? new Float32Array(4);

  let m00 = m[offset];
  let m10 = m[offset + 1];
  let m20 = m[offset + 2];
  const l0 = Math.hypot(m00, m10, m20);
  if (l0 > SKIN_EPS) {
    const inv = 1 / l0;
    m00 *= inv;
    m10 *= inv;
    m20 *= inv;
  } else {
    m00 = 1;
    m10 = 0;
    m20 = 0;
  }

  let m01 = m[offset + 4];
  let m11 = m[offset + 5];
  let m21 = m[offset + 6];
  const l1 = Math.hypot(m01, m11, m21);
  if (l1 > SKIN_EPS) {
    const inv = 1 / l1;
    m01 *= inv;
    m11 *= inv;
    m21 *= inv;
  } else {
    m01 = 0;
    m11 = 1;
    m21 = 0;
  }

  let m02 = m[offset + 8];
  let m12 = m[offset + 9];
  let m22 = m[offset + 10];
  const l2 = Math.hypot(m02, m12, m22);
  if (l2 > SKIN_EPS) {
    const inv = 1 / l2;
    m02 *= inv;
    m12 *= inv;
    m22 *= inv;
  } else {
    m02 = 0;
    m12 = 0;
    m22 = 1;
  }

  const trace = m00 + m11 + m22;
  if (trace > 0) {
    const s = Math.sqrt(trace + 1) * 2;
    const invS = 1 / s;
    q[0] = (m21 - m12) * invS;
    q[1] = (m02 - m20) * invS;
    q[2] = (m10 - m01) * invS;
    q[3] = 0.25 * s;
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1 + m00 - m11 - m22) * 2;
    const invS = 1 / s;
    q[0] = 0.25 * s;
    q[1] = (m01 + m10) * invS;
    q[2] = (m02 + m20) * invS;
    q[3] = (m21 - m12) * invS;
  } else if (m11 > m22) {
    const s = Math.sqrt(1 + m11 - m00 - m22) * 2;
    const invS = 1 / s;
    q[0] = (m01 + m10) * invS;
    q[1] = 0.25 * s;
    q[2] = (m12 + m21) * invS;
    q[3] = (m02 - m20) * invS;
  } else {
    const s = Math.sqrt(1 + m22 - m00 - m11) * 2;
    const invS = 1 / s;
    q[0] = (m02 + m20) * invS;
    q[1] = (m12 + m21) * invS;
    q[2] = 0.25 * s;
    q[3] = (m10 - m01) * invS;
  }

  return quatNormalize(q, q);
}

/**
 * Composes posed column-major 4x4 world matrices given per-joint local
 * position offsets and delta rotations applied on top of restLocalPos/restLocalRot.
 */
export function composePosedWorldMatrices(
  joints: readonly JointDef[],
  localPosOffsets: Float32Array,
  localDeltaRots: Float32Array,
  outWorldMatrices?: Float32Array,
): Float32Array {
  const n = joints.length;
  const needed = n * 16;
  const world = outWorldMatrices && outWorldMatrices.length >= needed
    ? outWorldMatrices
    : new Float32Array(needed);

  const localPosScratch = new Float32Array(3);
  const localRotScratch = new Float32Array(4);
  const deltaRotScratch = new Float32Array(4);
  const localMat = new Float32Array(16);
  const visited = new Uint8Array(n);

  const computeJoint = (idx: number): void => {
    if (visited[idx] === 2) return;
    if (visited[idx] === 1) {
      throw new Error(`Cycle detected in joint hierarchy at index ${idx}`);
    }
    visited[idx] = 1;

    const j = joints[idx];
    const p = j.parentIndex;
    if (p >= 0) {
      if (p >= n) {
        throw new Error(`Invalid parentIndex ${p} on joint ${idx} (${j.name})`);
      }
      computeJoint(p);
    }

    const pOff = idx * 3;
    localPosScratch[0] = j.restLocalPos[0] + localPosOffsets[pOff];
    localPosScratch[1] = j.restLocalPos[1] + localPosOffsets[pOff + 1];
    localPosScratch[2] = j.restLocalPos[2] + localPosOffsets[pOff + 2];

    const rOff = idx * 4;
    deltaRotScratch[0] = localDeltaRots[rOff];
    deltaRotScratch[1] = localDeltaRots[rOff + 1];
    deltaRotScratch[2] = localDeltaRots[rOff + 2];
    deltaRotScratch[3] = localDeltaRots[rOff + 3];
    quatMultiply(j.restLocalRot, deltaRotScratch, localRotScratch);

    mat4FromTranslationRotationScale(localPosScratch, localRotScratch, UNIT_SCALE, localMat);

    const dst = world.subarray(idx * 16, idx * 16 + 16);
    if (p >= 0) {
      const parentWorld = world.subarray(p * 16, p * 16 + 16);
      mat4Multiply(parentWorld, localMat, dst);
    } else {
      dst.set(localMat);
    }

    visited[idx] = 2;
  };

  for (let i = 0; i < n; i++) {
    computeJoint(i);
  }

  return world;
}

function findJointIndex(joints: readonly JointDef[], pattern: RegExp): number {
  return joints.findIndex((j) => pattern.test(j.name));
}

function setDeltaAxisAngle(
  deltaRots: Float32Array,
  jointIdx: number,
  ax: number,
  ay: number,
  az: number,
  angleRad: number,
  scratchA: Float32Array,
  scratchB: Float32Array,
): void {
  if (jointIdx < 0) return;
  const off = jointIdx * 4;
  scratchA[0] = deltaRots[off];
  scratchA[1] = deltaRots[off + 1];
  scratchA[2] = deltaRots[off + 2];
  scratchA[3] = deltaRots[off + 3];
  quatFromAxisAngle([ax, ay, az], angleRad, scratchB);
  const res = quatMultiply(scratchA, scratchB);
  deltaRots[off] = res[0];
  deltaRots[off + 1] = res[1];
  deltaRots[off + 2] = res[2];
  deltaRots[off + 3] = res[3];
}

/**
 * Evaluates procedural test animation clips ('idle' | 'wave' | 'squat')
 * into column-major 4x4 posed world matrices (joints.length * 16).
 */
export function evaluateTestPose(
  joints: readonly JointDef[],
  clipName: 'idle' | 'wave' | 'squat',
  timeSec: number,
  outWorldMatrices?: Float32Array,
): Float32Array {
  const n = joints.length;
  const posOffsets = new Float32Array(n * 3);
  const deltaRots = new Float32Array(n * 4);
  for (let i = 0; i < n; i++) {
    deltaRots[i * 4 + 3] = 1;
  }

  const scratchA = new Float32Array(4);
  const scratchB = new Float32Array(4);

  const hipsIdx = findJointIndex(joints, /^hips$|^pelvis$/i);
  const spineIdx = findJointIndex(joints, /^spine$/i);
  const chestIdx = findJointIndex(joints, /^chest$/i);
  const neckIdx = findJointIndex(joints, /^neck$/i);
  const headIdx = findJointIndex(joints, /^head$/i);

  const upperArmL = findJointIndex(joints, /^upper_?arm_?l$/i);
  const lowerArmL = findJointIndex(joints, /^lower_?arm_?l$|^forearm_?l$/i);
  const upperArmR = findJointIndex(joints, /^upper_?arm_?r$/i);
  const lowerArmR = findJointIndex(joints, /^lower_?arm_?r$|^forearm_?r$/i);
  const handR = findJointIndex(joints, /^hand_?r$/i);

  const upperLegL = findJointIndex(joints, /^upper_?leg_?l$/i);
  const lowerLegL = findJointIndex(joints, /^lower_?leg_?l$/i);
  const footL = findJointIndex(joints, /^foot_?l$/i);
  const upperLegR = findJointIndex(joints, /^upper_?leg_?r$/i);
  const lowerLegR = findJointIndex(joints, /^lower_?leg_?r$/i);
  const footR = findJointIndex(joints, /^foot_?r$/i);

  if (clipName === 'idle') {
    const breath = Math.cos(timeSec * 2.2);
    const sway = Math.sin(timeSec * 1.1);
    if (hipsIdx >= 0) {
      posOffsets[hipsIdx * 3 + 1] = 0.005 * breath;
      setDeltaAxisAngle(deltaRots, hipsIdx, 0, 1, 0, 0.03 * sway, scratchA, scratchB);
    }
    setDeltaAxisAngle(deltaRots, spineIdx, 0, 0, 1, 0.02 * sway, scratchA, scratchB);
    setDeltaAxisAngle(deltaRots, chestIdx, 1, 0, 0, 0.035 * (0.5 + 0.5 * breath), scratchA, scratchB);
    setDeltaAxisAngle(deltaRots, headIdx, 1, 0, 0, -0.025 * breath, scratchA, scratchB);
    setDeltaAxisAngle(deltaRots, upperArmL, 0, 0, 1, -0.04 + 0.02 * breath, scratchA, scratchB);
    setDeltaAxisAngle(deltaRots, upperArmR, 0, 0, 1, 0.04 - 0.02 * breath, scratchA, scratchB);
  } else if (clipName === 'wave') {
    const waveOsc = Math.sin(timeSec * 5.0);
    // Raise right arm (-Z rotates -X arm up toward +Y; adjust if already in T-pose)
    setDeltaAxisAngle(deltaRots, upperArmR, 0, 0, 1, -1.25, scratchA, scratchB);
    setDeltaAxisAngle(deltaRots, upperArmR, 0, 1, 0, 0.25, scratchA, scratchB);
    // Bend right elbow & wave forearm/hand
    setDeltaAxisAngle(deltaRots, lowerArmR, 0, 0, 1, -1.1 + 0.35 * waveOsc, scratchA, scratchB);
    setDeltaAxisAngle(deltaRots, handR, 0, 0, 1, 0.25 * Math.sin(timeSec * 5.0 + 0.5), scratchA, scratchB);
    // Relax left arm slightly downward
    setDeltaAxisAngle(deltaRots, upperArmL, 0, 0, 1, -0.15, scratchA, scratchB);
    setDeltaAxisAngle(deltaRots, lowerArmL, 0, 1, 0, 0.15, scratchA, scratchB);
    // Friendly torso & head tilt
    setDeltaAxisAngle(deltaRots, spineIdx, 0, 0, 1, 0.06, scratchA, scratchB);
    setDeltaAxisAngle(deltaRots, headIdx, 0, 0, 1, 0.08 + 0.04 * waveOsc, scratchA, scratchB);
  } else {
    // 'squat': deep knee/hip bend + torso lean
    const phase = 0.55 + 0.45 * Math.sin(timeSec * 2.5);
    const hipY = hipsIdx >= 0 ? joints[hipsIdx].restWorldPos[1] : 0.9;
    if (hipsIdx >= 0) {
      posOffsets[hipsIdx * 3 + 1] = -hipY * 0.26 * phase;
      posOffsets[hipsIdx * 3 + 2] = -0.05 * phase;
    }
    const hipFlex = -0.95 * phase; // swing thigh forward (+Z)
    const kneeBend = 1.65 * phase; // swing shin back (-Z)
    const ankleBend = -0.70 * phase; // keep foot level

    setDeltaAxisAngle(deltaRots, upperLegL, 1, 0, 0, hipFlex, scratchA, scratchB);
    setDeltaAxisAngle(deltaRots, upperLegR, 1, 0, 0, hipFlex, scratchA, scratchB);
    setDeltaAxisAngle(deltaRots, lowerLegL, 1, 0, 0, kneeBend, scratchA, scratchB);
    setDeltaAxisAngle(deltaRots, lowerLegR, 1, 0, 0, kneeBend, scratchA, scratchB);
    setDeltaAxisAngle(deltaRots, footL, 1, 0, 0, ankleBend, scratchA, scratchB);
    setDeltaAxisAngle(deltaRots, footR, 1, 0, 0, ankleBend, scratchA, scratchB);

    // Forward torso lean + counterbalancing arms forward
    setDeltaAxisAngle(deltaRots, spineIdx, 1, 0, 0, 0.28 * phase, scratchA, scratchB);
    setDeltaAxisAngle(deltaRots, chestIdx, 1, 0, 0, 0.18 * phase, scratchA, scratchB);
    setDeltaAxisAngle(deltaRots, neckIdx, 1, 0, 0, -0.15 * phase, scratchA, scratchB);
    setDeltaAxisAngle(deltaRots, headIdx, 1, 0, 0, -0.20 * phase, scratchA, scratchB);
    setDeltaAxisAngle(deltaRots, upperArmL, 0, 1, 0, -0.65 * phase, scratchA, scratchB);
    setDeltaAxisAngle(deltaRots, upperArmR, 0, 1, 0, 0.65 * phase, scratchA, scratchB);
  }

  // The clips above are authored in world axes.
  for (let j = 0; j < n; j++) {
    const offset: Vec3Tuple = [posOffsets[j * 3], posOffsets[j * 3 + 1], posOffsets[j * 3 + 2]];
    posOffsets.set(worldVecToRestLocal(joints, joints[j].parentIndex, offset), j * 3);
    deltaRots.set(worldDeltaToRestLocal(joints, j, deltaRots.subarray(j * 4, j * 4 + 4)), j * 4);
  }

  return composePosedWorldMatrices(joints, posOffsets, deltaRots, outWorldMatrices);
}

/**
 * Linear Blend Skinning (LBS — default game-engine preview).
 * Computes skinMat = posedWorld * IBM per joint, blends 4 bone transforms per vertex,
 * and normalizes `outNorm`.
 */
export function skinMeshLbs(
  restPos: Float32Array,
  restNorm: Float32Array,
  boneIndices: Uint16Array,
  boneWeights: Float32Array,
  joints: readonly JointDef[],
  posedWorldMatrices: Float32Array,
  outPos: Float32Array,
  outNorm: Float32Array,
): void {
  const jointCount = joints.length;
  const vertCount = Math.floor(restPos.length / 3);
  const skinMats = new Float32Array(jointCount * 16);

  for (let j = 0; j < jointCount; j++) {
    const wSlice = posedWorldMatrices.subarray(j * 16, j * 16 + 16);
    const sSlice = skinMats.subarray(j * 16, j * 16 + 16);
    mat4Multiply(wSlice, joints[j].inverseBindMatrix, sSlice);
  }

  for (let v = 0; v < vertCount; v++) {
    const bOff = v * 4;
    let m00 = 0, m10 = 0, m20 = 0;
    let m01 = 0, m11 = 0, m21 = 0;
    let m02 = 0, m12 = 0, m22 = 0;
    let m03 = 0, m13 = 0, m23 = 0;
    let wTotal = 0;

    for (let k = 0; k < 4; k++) {
      const w = boneWeights[bOff + k];
      if (w <= 0) continue;
      const ji = boneIndices[bOff + k];
      const sOff = ji * 16;
      wTotal += w;

      m00 += skinMats[sOff] * w;
      m10 += skinMats[sOff + 1] * w;
      m20 += skinMats[sOff + 2] * w;

      m01 += skinMats[sOff + 4] * w;
      m11 += skinMats[sOff + 5] * w;
      m21 += skinMats[sOff + 6] * w;

      m02 += skinMats[sOff + 8] * w;
      m12 += skinMats[sOff + 9] * w;
      m22 += skinMats[sOff + 10] * w;

      m03 += skinMats[sOff + 12] * w;
      m13 += skinMats[sOff + 13] * w;
      m23 += skinMats[sOff + 14] * w;
    }

    const vOff = v * 3;
    const px = restPos[vOff];
    const py = restPos[vOff + 1];
    const pz = restPos[vOff + 2];
    const nx = restNorm[vOff];
    const ny = restNorm[vOff + 1];
    const nz = restNorm[vOff + 2];

    if (wTotal <= WEIGHT_EPS) {
      outPos[vOff] = px;
      outPos[vOff + 1] = py;
      outPos[vOff + 2] = pz;
      outNorm[vOff] = nx;
      outNorm[vOff + 1] = ny;
      outNorm[vOff + 2] = nz;
      continue;
    }

    outPos[vOff] = m00 * px + m01 * py + m02 * pz + m03;
    outPos[vOff + 1] = m10 * px + m11 * py + m12 * pz + m13;
    outPos[vOff + 2] = m20 * px + m21 * py + m22 * pz + m23;

    const rnx = m00 * nx + m01 * ny + m02 * nz;
    const rny = m10 * nx + m11 * ny + m12 * nz;
    const rnz = m20 * nx + m21 * ny + m22 * nz;
    const nLen = Math.hypot(rnx, rny, rnz);
    if (nLen > SKIN_EPS) {
      const inv = 1 / nLen;
      outNorm[vOff] = rnx * inv;
      outNorm[vOff + 1] = rny * inv;
      outNorm[vOff + 2] = rnz * inv;
    } else {
      outNorm[vOff] = 0;
      outNorm[vOff + 1] = 1;
      outNorm[vOff + 2] = 0;
    }
  }
}

/**
 * Dual-Quaternion Skinning (DQS) using rigid dual quaternions from posedWorld * IBM,
 * antipodal sign alignment, and Plucker normalization.
 */
export function skinMeshDqs(
  restPos: Float32Array,
  restNorm: Float32Array,
  boneIndices: Uint16Array,
  boneWeights: Float32Array,
  joints: readonly JointDef[],
  posedWorldMatrices: Float32Array,
  outPos: Float32Array,
  outNorm: Float32Array,
): void {
  const jointCount = joints.length;
  const vertCount = Math.floor(restPos.length / 3);
  const dqPalette = new Float32Array(jointCount * 8);
  const skinMat = new Float32Array(16);
  const rotQuat = new Float32Array(4);
  const transVec = new Float32Array(3);

  for (let j = 0; j < jointCount; j++) {
    const wSlice = posedWorldMatrices.subarray(j * 16, j * 16 + 16);
    mat4Multiply(wSlice, joints[j].inverseBindMatrix, skinMat);
    mat4ToQuat(skinMat, 0, rotQuat);
    transVec[0] = skinMat[12];
    transVec[1] = skinMat[13];
    transVec[2] = skinMat[14];
    dqFromRotTrans(rotQuat, transVec, dqPalette.subarray(j * 8, j * 8 + 8));
  }

  const blendedDq = new Float32Array(8);
  const vIn = new Float32Array(3);
  const vOut = new Float32Array(3);
  const nIn = new Float32Array(3);
  const nOut = new Float32Array(3);

  for (let v = 0; v < vertCount; v++) {
    blendDqs4(dqPalette, boneIndices, boneWeights, v, blendedDq);

    const vOff = v * 3;
    vIn[0] = restPos[vOff];
    vIn[1] = restPos[vOff + 1];
    vIn[2] = restPos[vOff + 2];
    transformPointDqs(blendedDq, vIn, vOut);
    outPos[vOff] = vOut[0];
    outPos[vOff + 1] = vOut[1];
    outPos[vOff + 2] = vOut[2];

    nIn[0] = restNorm[vOff];
    nIn[1] = restNorm[vOff + 1];
    nIn[2] = restNorm[vOff + 2];
    quatRotateVec3(blendedDq, nIn, nOut);
    const nLen = Math.hypot(nOut[0], nOut[1], nOut[2]);
    if (nLen > SKIN_EPS) {
      const inv = 1 / nLen;
      outNorm[vOff] = nOut[0] * inv;
      outNorm[vOff + 1] = nOut[1] * inv;
      outNorm[vOff + 2] = nOut[2] * inv;
    } else {
      outNorm[vOff] = 0;
      outNorm[vOff + 1] = 1;
      outNorm[vOff + 2] = 0;
    }
  }
}
