import type {
  ArchetypeBundle,
  JointDef,
  MorphTargetDef,
  ProportionParams,
  QuadMesh,
  QuatTuple,
  Vec3Tuple,
} from '../types.ts';
import { ZoneId } from '../types.ts';
import {
  composeWorldMatrices,
  computeInverseBindMatrices,
  mat4FromTranslationRotationScale,
  mat4Multiply,
} from '../math/mat4.ts';
import {
  quatConjugate,
  quatMultiply,
  quatNormalize,
  quatRotateVec3,
} from '../math/dualquat.ts';
import { computeVertexNormals } from '../mesh/Normals.ts';
import { mat4ToQuat, skinMeshLbs } from './Skinning.ts';

export interface BakedCharacterRest {
  mesh: QuadMesh;
  joints: JointDef[];
  morphs: MorphTargetDef[];
}

const BoneRole = {
  Hips: 0,
  Spine: 1,
  Chest: 2,
  Neck: 3,
  Head: 4,
  Shoulder: 5,
  UpperArm: 6,
  LowerArm: 7,
  Hand: 8,
  UpperLeg: 9,
  LowerLeg: 10,
  Foot: 11,
  Toe: 12,
  Other: 13,
} as const;
type BoneRole = (typeof BoneRole)[keyof typeof BoneRole];

const UNIT_SCALE: readonly [number, number, number] = [1, 1, 1];
const WEIGHT_EPS = Math.fround(1e-8);

function classifyJointRole(name: string): BoneRole {
  if (/^hips$|^pelvis$|^root$/i.test(name)) return BoneRole.Hips;
  if (/^spine/i.test(name)) return BoneRole.Spine;
  if (/^chest|^upper_?chest|^torso/i.test(name)) return BoneRole.Chest;
  if (/^neck/i.test(name)) return BoneRole.Neck;
  if (/^head/i.test(name)) return BoneRole.Head;
  if (/^shoulder/i.test(name)) return BoneRole.Shoulder;
  if (/^upper_?arm/i.test(name)) return BoneRole.UpperArm;
  if (/^lower_?arm|^forearm/i.test(name)) return BoneRole.LowerArm;
  if (/^hand|^wrist/i.test(name)) return BoneRole.Hand;
  if (/^upper_?leg|^thigh/i.test(name)) return BoneRole.UpperLeg;
  if (/^lower_?leg|^shin|^calf/i.test(name)) return BoneRole.LowerLeg;
  if (/^foot|^ankle/i.test(name)) return BoneRole.Foot;
  if (/^toe/i.test(name)) return BoneRole.Toe;
  return BoneRole.Other;
}

function getZoneFallbackScale(zone: number, p: ProportionParams): Vec3Tuple {
  const legSy = p.legLength * p.height;
  switch (zone) {
    case ZoneId.FaceMask:
    case ZoneId.Eyes:
    case ZoneId.Head:
      return [p.headScale, p.headScale, p.headScale];
    case ZoneId.Neck:
      return [0.5 * (1 + p.headScale), p.height, 0.5 * (1 + p.headScale)];
    case ZoneId.Pelvis:
      return [p.hipWidth, p.height, 1];
    case ZoneId.UpperLegL:
    case ZoneId.UpperLegR:
    case ZoneId.KneeL:
    case ZoneId.KneeR:
    case ZoneId.LowerLegL:
    case ZoneId.LowerLegR:
      return [1, legSy, 1];
    case ZoneId.AnkleL:
    case ZoneId.AnkleR:
    case ZoneId.FootL:
    case ZoneId.FootR:
      return [1, p.height, p.height];
    case ZoneId.ShoulderL:
    case ZoneId.ShoulderR:
      return [p.shoulderWidth, p.height, 1];
    case ZoneId.UpperArmL:
    case ZoneId.UpperArmR:
    case ZoneId.ElbowL:
    case ZoneId.ElbowR:
    case ZoneId.ForearmL:
    case ZoneId.ForearmR:
    case ZoneId.WristL:
    case ZoneId.WristR:
    case ZoneId.HandL:
    case ZoneId.HandR:
      return [p.height, p.height, p.height];
    default:
      return [1, p.height, 1];
  }
}

function getRoleScales(
  role: BoneRole,
  p: ProportionParams,
): { offsetScale: Vec3Tuple; vertScale: Vec3Tuple } {
  const legSy = p.legLength * p.height;
  const spineWidth = 1 + (p.hipWidth - 1) * 0.35 + (p.shoulderWidth - 1) * 0.35;
  const chestWidth = 1 + (p.shoulderWidth - 1) * 0.85;
  const thighWidth = 1 + (p.hipWidth - 1) * 0.4;
  const neckScaleXZ = 0.5 * (1 + p.headScale);

  switch (role) {
    case BoneRole.Hips:
      // The offset only applies when the hips hang off a ground-level Root joint.
      return { offsetScale: [1, p.height, 1], vertScale: [p.hipWidth, p.height, 1] };
    case BoneRole.Spine:
      return { offsetScale: [1, p.height, 1], vertScale: [spineWidth, p.height, 1] };
    case BoneRole.Chest:
      return { offsetScale: [1, p.height, 1], vertScale: [chestWidth, p.height, 1] };
    case BoneRole.Neck:
      return {
        offsetScale: [1, p.height, 1],
        vertScale: [neckScaleXZ, p.height, neckScaleXZ],
      };
    case BoneRole.Head:
      return {
        offsetScale: [1, 0.5 * (p.height + p.headScale), 1],
        vertScale: [p.headScale, p.headScale, p.headScale],
      };
    case BoneRole.Shoulder:
      return {
        offsetScale: [p.shoulderWidth, p.height, 1],
        vertScale: [p.shoulderWidth, p.height, 1],
      };
    case BoneRole.UpperArm:
      return {
        offsetScale: [p.shoulderWidth, p.height, 1],
        vertScale: [p.height, p.height, p.height],
      };
    case BoneRole.LowerArm:
      return {
        offsetScale: [p.height, p.height, p.height],
        vertScale: [p.height, p.height, p.height],
      };
    case BoneRole.Hand:
      return {
        offsetScale: [p.height, p.height, p.height],
        vertScale: [p.height, p.height, p.height],
      };
    case BoneRole.UpperLeg:
      return {
        offsetScale: [p.hipWidth, p.height, 1],
        vertScale: [thighWidth, legSy, 1],
      };
    case BoneRole.LowerLeg:
      return { offsetScale: [1, legSy, 1], vertScale: [1, legSy, 1] };
    case BoneRole.Foot:
      return { offsetScale: [1, legSy, 1], vertScale: [1, p.height, p.height] };
    case BoneRole.Toe:
      return { offsetScale: [1, p.height, p.height], vertScale: [1, p.height, p.height] };
    case BoneRole.Other:
      return { offsetScale: [1, p.height, 1], vertScale: [1, p.height, 1] };
  }
}

function cloneJoints(joints: readonly JointDef[]): JointDef[] {
  return joints.map((j) => ({
    name: j.name,
    parentIndex: j.parentIndex,
    restLocalPos: [j.restLocalPos[0], j.restLocalPos[1], j.restLocalPos[2]],
    restLocalRot: [j.restLocalRot[0], j.restLocalRot[1], j.restLocalRot[2], j.restLocalRot[3]],
    restWorldPos: [j.restWorldPos[0], j.restWorldPos[1], j.restWorldPos[2]],
    inverseBindMatrix: [...j.inverseBindMatrix],
    ...(j.aToTRot
      ? {
          aToTRot: [
            j.aToTRot[0],
            j.aToTRot[1],
            j.aToTRot[2],
            j.aToTRot[3],
          ] as QuatTuple,
        }
      : {}),
  }));
}

/**
 * Applies the 5 Milestone 1 proportion sliders using separated bone-local affine
 * scaling + rigid joint retargeting, optionally bakes A-pose -> T-pose via LBS,
 * re-grounds minY to y = 0, recomputes strictly unit-scale inverse bind matrices,
 * and recomputes vertex normals.
 */
export function applyProportionsAndBake(
  bundle: ArchetypeBundle,
  proportions: ProportionParams,
  bakeTPose: boolean,
): BakedCharacterRest {
  const { mesh: srcMesh, manifest } = bundle;
  const vertCount = srcMesh.vertCount;
  const joints = cloneJoints(bundle.joints);
  const jointCount = joints.length;

  // 1. Extract original world positions & orientations from source joints
  const origWorldMats = composeWorldMatrices(bundle.joints);
  const origWorldPos = new Float32Array(jointCount * 3);
  const origWorldInvQuats = new Float32Array(jointCount * 4);
  const qTmp = new Float32Array(4);

  for (let j = 0; j < jointCount; j++) {
    const mOff = j * 16;
    const pOff = j * 3;
    origWorldPos[pOff] = origWorldMats[mOff + 12];
    origWorldPos[pOff + 1] = origWorldMats[mOff + 13];
    origWorldPos[pOff + 2] = origWorldMats[mOff + 14];

    mat4ToQuat(origWorldMats, mOff, qTmp);
    quatConjugate(qTmp, origWorldInvQuats.subarray(j * 4, j * 4 + 4));
  }

  // 2. Classify roles & compute per-bone offsetScale / vertScale
  const offsetScales = new Float32Array(jointCount * 3);
  const vertScales = new Float32Array(jointCount * 3);

  for (let j = 0; j < jointCount; j++) {
    const role = classifyJointRole(joints[j].name);
    const { offsetScale, vertScale } = getRoleScales(role, proportions);
    offsetScales[j * 3] = offsetScale[0];
    offsetScales[j * 3 + 1] = offsetScale[1];
    offsetScales[j * 3 + 2] = offsetScale[2];
    vertScales[j * 3] = vertScale[0];
    vertScales[j * 3 + 1] = vertScale[1];
    vertScales[j * 3 + 2] = vertScale[2];
  }

  // 3. Propagate retargeted joint world positions down the hierarchy
  const newWorldPos = new Float32Array(jointCount * 3);
  const visited = new Uint8Array(jointCount);
  const deltaScratch = new Float32Array(3);
  const localDeltaScratch = new Float32Array(3);

  const retargetJoint = (idx: number): void => {
    if (visited[idx] === 2) return;
    if (visited[idx] === 1) {
      throw new Error(`Cycle detected in joint hierarchy at index ${idx}`);
    }
    visited[idx] = 1;

    const j = joints[idx];
    const p = j.parentIndex;
    const idx3 = idx * 3;
    if (p < 0) {
      newWorldPos[idx3] = origWorldPos[idx3];
      newWorldPos[idx3 + 1] = origWorldPos[idx3 + 1];
      newWorldPos[idx3 + 2] = origWorldPos[idx3 + 2];
      j.restLocalPos = [newWorldPos[idx3], newWorldPos[idx3 + 1], newWorldPos[idx3 + 2]];
    } else {
      retargetJoint(p);
      const p3 = p * 3;
      const dx = (origWorldPos[idx3] - origWorldPos[p3]) * offsetScales[idx3];
      const dy = (origWorldPos[idx3 + 1] - origWorldPos[p3 + 1]) * offsetScales[idx3 + 1];
      const dz = (origWorldPos[idx3 + 2] - origWorldPos[p3 + 2]) * offsetScales[idx3 + 2];

      newWorldPos[idx3] = newWorldPos[p3] + dx;
      newWorldPos[idx3 + 1] = newWorldPos[p3 + 1] + dy;
      newWorldPos[idx3 + 2] = newWorldPos[p3 + 2] + dz;

      deltaScratch[0] = dx;
      deltaScratch[1] = dy;
      deltaScratch[2] = dz;
      const pInvQ = origWorldInvQuats.subarray(p * 4, p * 4 + 4);
      quatRotateVec3(pInvQ, deltaScratch, localDeltaScratch);
      j.restLocalPos = [
        localDeltaScratch[0],
        localDeltaScratch[1],
        localDeltaScratch[2],
      ];
    }

    j.restWorldPos = [newWorldPos[idx3], newWorldPos[idx3 + 1], newWorldPos[idx3 + 2]];
    visited[idx] = 2;
  };

  for (let j = 0; j < jointCount; j++) {
    retargetJoint(j);
  }

  // 4. Deform rest vertex positions via blended bone-local affine scaling
  const newPos = new Float32Array(vertCount * 3);
  const vertScaleAccum = new Float32Array(vertCount * 3);

  for (let v = 0; v < vertCount; v++) {
    const v3 = v * 3;
    const vx = srcMesh.pos[v3];
    const vy = srcMesh.pos[v3 + 1];
    const vz = srcMesh.pos[v3 + 2];

    const b4 = v * 4;
    let accumX = 0;
    let accumY = 0;
    let accumZ = 0;
    let sxAccum = 0;
    let syAccum = 0;
    let szAccum = 0;
    let wSum = 0;

    for (let k = 0; k < 4; k++) {
      const w = srcMesh.boneWeights[b4 + k];
      if (w <= 0) continue;
      const ji = srcMesh.boneIndices[b4 + k];
      if (ji >= jointCount) continue;

      const j3 = ji * 3;
      wSum += w;

      const dx = vx - origWorldPos[j3];
      const dy = vy - origWorldPos[j3 + 1];
      const dz = vz - origWorldPos[j3 + 2];

      const sx = vertScales[j3];
      const sy = vertScales[j3 + 1];
      const sz = vertScales[j3 + 2];
      sxAccum += sx * w;
      syAccum += sy * w;
      szAccum += sz * w;

      // Proportion scales are defined in world axes, whatever the bone's rest orientation.
      accumX += (newWorldPos[j3] + dx * sx) * w;
      accumY += (newWorldPos[j3 + 1] + dy * sy) * w;
      accumZ += (newWorldPos[j3 + 2] + dz * sz) * w;
    }

    if (wSum > WEIGHT_EPS) {
      const invW = 1 / wSum;
      newPos[v3] = accumX * invW;
      newPos[v3 + 1] = accumY * invW;
      newPos[v3 + 2] = accumZ * invW;
      vertScaleAccum[v3] = sxAccum * invW;
      vertScaleAccum[v3 + 1] = syAccum * invW;
      vertScaleAccum[v3 + 2] = szAccum * invW;
    } else {
      const [fx, fy, fz] = getZoneFallbackScale(srcMesh.vertZone[v], proportions);
      newPos[v3] = vx * fx;
      newPos[v3 + 1] = vy * fy;
      newPos[v3 + 2] = vz * fz;
      vertScaleAccum[v3] = fx;
      vertScaleAccum[v3 + 1] = fy;
      vertScaleAccum[v3 + 2] = fz;
    }
  }

  // 5. Compute scale-free IBMs for the proportioned rest skeleton
  const propIbms = computeInverseBindMatrices(joints);
  for (let j = 0; j < jointCount; j++) {
    const slice = propIbms.subarray(j * 16, j * 16 + 16);
    for (let k = 0; k < 16; k++) {
      joints[j].inverseBindMatrix[k] = slice[k];
    }
  }

  // Build morph copies scaled by per-vertex local affine scale
  const morphs: MorphTargetDef[] = bundle.morphs.map((m) => {
    const deltas = new Float32Array(m.deltas.length);
    for (let v = 0; v < vertCount; v++) {
      const v3 = v * 3;
      const dx = m.deltas[v3];
      const dy = m.deltas[v3 + 1];
      const dz = m.deltas[v3 + 2];
      if (dx === 0 && dy === 0 && dz === 0) continue;
      deltas[v3] = dx * vertScaleAccum[v3];
      deltas[v3 + 1] = dy * vertScaleAccum[v3 + 1];
      deltas[v3 + 2] = dz * vertScaleAccum[v3 + 2];
    }
    return { name: m.name, deltas };
  });

  const outMesh: QuadMesh = {
    ...srcMesh,
    pos: newPos,
    normal: new Float32Array(vertCount * 3),
    heCrease: new Float32Array(srcMesh.heCrease),
  };

  // 6. Optional A-pose -> T-pose bake via LBS
  if (bakeTPose && manifest.bindPose === 'a_pose') {
    bakeTPoseInPlace(outMesh, joints, morphs, manifest.bindPose);
  }

  // 7. Re-ground character so lowest foot vertex sits cleanly at y = 0
  regroundAndRecomputeIbms(outMesh, joints);

  return { mesh: outMesh, joints, morphs };
}

/**
 * Bakes A-pose -> T-pose in-place on `outMesh`, `joints`, and `morphs`,
 * rotating A-pose sculpt deltas cleanly with the arms/hands.
 */
export function bakeTPoseInPlace(
  outMesh: QuadMesh,
  joints: JointDef[],
  morphs: MorphTargetDef[],
  bindPose: 'a_pose' | 't_pose',
): void {
  if (bindPose !== 'a_pose') return;
  const hasAToT = joints.some((j) => j.aToTRot !== undefined);
  if (!hasAToT) return;

  const vertCount = outMesh.vertCount;
  const jointCount = joints.length;
  computeVertexNormals(outMesh);

  const tPoseWorldMats = new Float32Array(jointCount * 16);
  const tPoseLocalRots: QuatTuple[] = new Array(jointCount);
  const localMat = new Float32Array(16);
  const tVisited = new Uint8Array(jointCount);
  const rotOut = new Float32Array(4);

  const composeTPose = (idx: number): void => {
    if (tVisited[idx] === 2) return;
    tVisited[idx] = 1;
    const j = joints[idx];
    const p = j.parentIndex;
    if (p >= 0) composeTPose(p);

    if (j.aToTRot) {
      quatMultiply(j.restLocalRot, j.aToTRot, rotOut);
      quatNormalize(rotOut, rotOut);
      tPoseLocalRots[idx] = [rotOut[0], rotOut[1], rotOut[2], rotOut[3]];
    } else {
      tPoseLocalRots[idx] = [
        j.restLocalRot[0],
        j.restLocalRot[1],
        j.restLocalRot[2],
        j.restLocalRot[3],
      ];
    }

    mat4FromTranslationRotationScale(j.restLocalPos, tPoseLocalRots[idx], UNIT_SCALE, localMat);
    const dst = tPoseWorldMats.subarray(idx * 16, idx * 16 + 16);
    if (p >= 0) {
      mat4Multiply(tPoseWorldMats.subarray(p * 16, p * 16 + 16), localMat, dst);
    } else {
      dst.set(localMat);
    }
    tVisited[idx] = 2;
  };

  for (let j = 0; j < jointCount; j++) {
    composeTPose(j);
  }

  const bakedPos = new Float32Array(vertCount * 3);
  const bakedNorm = new Float32Array(vertCount * 3);
  skinMeshLbs(
    outMesh.pos,
    outMesh.normal,
    outMesh.boneIndices,
    outMesh.boneWeights,
    joints,
    tPoseWorldMats,
    bakedPos,
    bakedNorm,
  );
  outMesh.pos.set(bakedPos);

  if (morphs.length > 0) {
    const skinMats = new Float32Array(jointCount * 16);
    for (let j = 0; j < jointCount; j++) {
      mat4Multiply(
        tPoseWorldMats.subarray(j * 16, j * 16 + 16),
        joints[j].inverseBindMatrix,
        skinMats.subarray(j * 16, j * 16 + 16),
      );
    }
    for (let m = 0; m < morphs.length; m++) {
      const deltas = morphs[m].deltas;
      for (let v = 0; v < vertCount; v++) {
        const v3 = v * 3;
        const dx = deltas[v3];
        const dy = deltas[v3 + 1];
        const dz = deltas[v3 + 2];
        if (dx === 0 && dy === 0 && dz === 0) continue;

        const b4 = v * 4;
        let r00 = 0, r10 = 0, r20 = 0;
        let r01 = 0, r11 = 0, r21 = 0;
        let r02 = 0, r12 = 0, r22 = 0;
        let wTotal = 0;
        for (let k = 0; k < 4; k++) {
          const w = outMesh.boneWeights[b4 + k];
          if (w <= 0) continue;
          const ji = outMesh.boneIndices[b4 + k];
          if (ji >= jointCount) continue;
          wTotal += w;
          const sOff = ji * 16;
          r00 += skinMats[sOff] * w; r10 += skinMats[sOff + 1] * w; r20 += skinMats[sOff + 2] * w;
          r01 += skinMats[sOff + 4] * w; r11 += skinMats[sOff + 5] * w; r21 += skinMats[sOff + 6] * w;
          r02 += skinMats[sOff + 8] * w; r12 += skinMats[sOff + 9] * w; r22 += skinMats[sOff + 10] * w;
        }
        if (wTotal > WEIGHT_EPS) {
          const invW = 1 / wTotal;
          deltas[v3] = (r00 * dx + r01 * dy + r02 * dz) * invW;
          deltas[v3 + 1] = (r10 * dx + r11 * dy + r12 * dz) * invW;
          deltas[v3 + 2] = (r20 * dx + r21 * dy + r22 * dz) * invW;
        }
      }
    }
  }

  for (let j = 0; j < jointCount; j++) {
    joints[j].restLocalRot = tPoseLocalRots[j];
    const mOff = j * 16;
    joints[j].restWorldPos = [
      tPoseWorldMats[mOff + 12],
      tPoseWorldMats[mOff + 13],
      tPoseWorldMats[mOff + 14],
    ];
    delete joints[j].aToTRot;
  }

  regroundAndRecomputeIbms(outMesh, joints);
}

/**
 * Re-grounds `outMesh` + `joints` to minY = 0 and recomputes strictly unit-scale IBMs.
 * Preserves a ground-level `Root` bone at y = 0 by absorbing the vertical shift into its direct children.
 */
export function regroundAndRecomputeIbms(outMesh: QuadMesh, joints: JointDef[]): void {
  const vertCount = outMesh.vertCount;
  const jointCount = joints.length;
  let minY = Infinity;
  for (let v = 0; v < vertCount; v++) {
    const y = outMesh.pos[v * 3 + 1];
    if (y < minY) minY = y;
  }
  if (Number.isFinite(minY) && minY !== 0) {
    for (let v = 0; v < vertCount; v++) {
      outMesh.pos[v * 3 + 1] -= minY;
    }

    const groundRoot = new Uint8Array(jointCount);
    for (let j = 0; j < jointCount; j++) {
      if (
        joints[j].parentIndex === -1 &&
        /^root$/i.test(joints[j].name) &&
        Math.abs(joints[j].restWorldPos[1]) < 1e-4 &&
        joints.some((c) => c.parentIndex === j)
      ) {
        groundRoot[j] = 1;
      }
    }

    const worldMats = composeWorldMatrices(joints);
    const qTmp = new Float32Array(4);
    const qInv = new Float32Array(4);
    const deltaW = new Float32Array([0, -minY, 0]);
    const deltaL = new Float32Array(3);

    for (let j = 0; j < jointCount; j++) {
      if (groundRoot[j]) continue;
      joints[j].restWorldPos[1] -= minY;
      const p = joints[j].parentIndex;
      if (p === -1) {
        joints[j].restLocalPos[1] -= minY;
      } else if (groundRoot[p]) {
        mat4ToQuat(worldMats, p * 16, qTmp);
        quatConjugate(qTmp, qInv);
        quatRotateVec3(qInv, deltaW, deltaL);
        joints[j].restLocalPos[0] += deltaL[0];
        joints[j].restLocalPos[1] += deltaL[1];
        joints[j].restLocalPos[2] += deltaL[2];
      }
    }
  }

  const finalIbms = computeInverseBindMatrices(joints);
  for (let j = 0; j < jointCount; j++) {
    const slice = finalIbms.subarray(j * 16, j * 16 + 16);
    for (let k = 0; k < 16; k++) {
      joints[j].inverseBindMatrix[k] = slice[k];
    }
  }

  computeVertexNormals(outMesh);
}
