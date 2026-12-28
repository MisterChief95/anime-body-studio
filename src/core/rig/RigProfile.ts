import { findJointByPriority } from './JointLookup.ts';
import {
  MaterialSlot,
  ZoneId,
  type HairBoneChainDef,
  type JointDef,
  type QuadMesh,
  type QuatTuple,
  type RenderVertexTable,
  type Vec3Tuple,
} from '../types.ts';
import { computeEyePivots } from '../face/FaceMorphs.ts';
import { quatConjugate, quatMultiply, quatNormalize } from '../math/dualquat.ts';

export interface TwistConstraintSpec {
  targetJointName: string;
  sourceJointName: string;
  rollAxis: 'X' | 'Y' | 'Z';
  weight: number;
}

export interface SpringColliderSpec {
  group: string;
  jointName: string;
  shape: 'sphere' | 'capsule';
  offset: Vec3Tuple;
  radius: number;
  tail?: Vec3Tuple;
}

export interface SpringChainSpec {
  name: string;
  jointNames: string[];
  hitRadius: number;
  stiffness: number;
  dragForce: number;
  gravityPower: number;
  colliderGroups: string[];
}

export interface RigProfileOutput {
  /** Base joints [0..baseCount-1] preserved verbatim + appended auxiliary joints. */
  joints: JointDef[];
  twistConstraints: TwistConstraintSpec[];
  colliders: SpringColliderSpec[];
  springChains: SpringChainSpec[];
}

function makeUnitScaleTranslationIbm(worldPos: Vec3Tuple): number[] {
  return [
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    -worldPos[0], -worldPos[1], -worldPos[2], 1,
  ];
}

function findJointIdx(joints: readonly JointDef[], pattern: RegExp): number {
  return joints.findIndex((j) => pattern.test(j.name));
}

function computeWorldRotation(joints: readonly JointDef[], idx: number): QuatTuple {
  if (idx < 0 || idx >= joints.length) return [0, 0, 0, 1];
  const chain: number[] = [];
  let cur = idx;
  while (cur >= 0) {
    chain.push(cur);
    cur = joints[cur].parentIndex;
  }
  const acc = new Float32Array([0, 0, 0, 1]);
  const tmp = new Float32Array(4);
  for (let i = chain.length - 1; i >= 0; i--) {
    quatMultiply(acc, joints[chain[i]].restLocalRot, tmp);
    quatNormalize(tmp, acc);
  }
  return [acc[0], acc[1], acc[2], acc[3]];
}

function appendChildJoint(
  joints: JointDef[],
  name: string,
  parentIndex: number,
  worldPos: Vec3Tuple,
): number {
  const existing = joints.findIndex((j) => j.name === name);
  if (existing >= 0) return existing;

  let restLocalPos: Vec3Tuple = [worldPos[0], worldPos[1], worldPos[2]];
  let restLocalRot: QuatTuple = [0, 0, 0, 1];

  if (parentIndex >= 0) {
    const parent = joints[parentIndex];
    const ibm = parent.inverseBindMatrix;
    // Transform worldPos into parent's local frame using parent's inverseBindMatrix
    restLocalPos = [
      ibm[0] * worldPos[0] + ibm[4] * worldPos[1] + ibm[8] * worldPos[2] + ibm[12],
      ibm[1] * worldPos[0] + ibm[5] * worldPos[1] + ibm[9] * worldPos[2] + ibm[13],
      ibm[2] * worldPos[0] + ibm[6] * worldPos[1] + ibm[10] * worldPos[2] + ibm[14],
    ];
    // Counter-rotate by parent world rotation so auxiliary child bone remains world-aligned
    const pWorldRot = computeWorldRotation(joints, parentIndex);
    const invParentRot = quatConjugate(pWorldRot);
    restLocalRot = [invParentRot[0], invParentRot[1], invParentRot[2], invParentRot[3]];
  }

  const def: JointDef = {
    name,
    parentIndex,
    restLocalPos,
    restLocalRot,
    restWorldPos: [worldPos[0], worldPos[1], worldPos[2]],
    inverseBindMatrix: makeUnitScaleTranslationIbm(worldPos),
  };
  joints.push(def);
  return joints.length - 1;
}

export interface SynthesizeRigProfileInput {
  baseMesh: QuadMesh;
  baseJoints: readonly JointDef[];
  eyePivotOffset: Vec3Tuple;
  hairBoneChains: readonly HairBoneChainDef[];
  hasSkirt: boolean;
  skirtLength: number;
  includeSpringBones: boolean;
  includeTwistConstraints: boolean;
}

/**
 * Synthesizes auxiliary export-rig joints with strictly unit-scale IBMs:
 * - `Eye_L` / `Eye_R` (enables VRM 1.0 `lookAt.type = 'bone'`)
 * - `ForearmTwist_L` / `ForearmTwist_R` (`VRMC_node_constraint` roll drivers)
 * - Soft-tissue (`Bust_L/R`, `Glute_L/R`, `ThighSoft_L/R`), hair, and skirt
 *   `VRMC_springBone` chains with body collider groups.
 */
export function synthesizeExportRigProfile(
  input: SynthesizeRigProfileInput,
): RigProfileOutput {
  const joints: JointDef[] = input.baseJoints.map((j) => ({
    ...j,
    restLocalPos: [...j.restLocalPos],
    restLocalRot: [...j.restLocalRot],
    restWorldPos: [...j.restWorldPos],
    inverseBindMatrix: [...j.inverseBindMatrix],
    ...(j.aToTRot ? { aToTRot: [...j.aToTRot] } : {}),
  }));

  const twistConstraints: TwistConstraintSpec[] = [];
  const colliders: SpringColliderSpec[] = [];
  const springChains: SpringChainSpec[] = [];

  const hipsIdx = findJointByPriority(joints, /^(hips|pelvis)$/i, /^root$/i);
  const chestIdx = findJointByPriority(joints, /^chest$/i, /^upper_?chest$/i, /^spine/i);
  const headIdx = findJointIdx(joints, /^head$/i);
  const laLIdx = findJointIdx(joints, /^lower_?arm_?l$|^forearm_?l$/i);
  const haLIdx = findJointIdx(joints, /^hand_?l$/i);
  const laRIdx = findJointIdx(joints, /^lower_?arm_?r$|^forearm_?r$/i);
  const haRIdx = findJointIdx(joints, /^hand_?r$/i);
  const ulLIdx = findJointIdx(joints, /^upper_?leg_?l|^thigh_?l$/i);
  const ulRIdx = findJointIdx(joints, /^upper_?leg_?r|^thigh_?r$/i);

  // 1. Eye bones (enables VRM 1.0 bone lookAt)
  if (headIdx >= 0) {
    const pivots = computeEyePivots(input.baseMesh, input.baseJoints, input.eyePivotOffset);
    if (findJointIdx(joints, /^(eye_?l|left_?eye)$/i) < 0) {
      appendChildJoint(joints, 'Eye_L', headIdx, pivots.leftPivot);
    }
    if (findJointIdx(joints, /^(eye_?r|right_?eye)$/i) < 0) {
      appendChildJoint(joints, 'Eye_R', headIdx, pivots.rightPivot);
    }
  }

  // 2. Forearm twist bones + roll drivers (VRMC_node_constraint 1.0)
  if (input.includeTwistConstraints) {
    if (laLIdx >= 0 && haLIdx >= 0) {
      const a = joints[laLIdx].restWorldPos;
      const b = joints[haLIdx].restWorldPos;
      const mid: Vec3Tuple = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])];
      appendChildJoint(joints, 'ForearmTwist_L', laLIdx, mid);
      twistConstraints.push({
        targetJointName: 'ForearmTwist_L',
        sourceJointName: joints[haLIdx].name,
        rollAxis: 'X',
        weight: 0.5,
      });
    }
    if (laRIdx >= 0 && haRIdx >= 0) {
      const a = joints[laRIdx].restWorldPos;
      const b = joints[haRIdx].restWorldPos;
      const mid: Vec3Tuple = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])];
      appendChildJoint(joints, 'ForearmTwist_R', laRIdx, mid);
      twistConstraints.push({
        targetJointName: 'ForearmTwist_R',
        sourceJointName: joints[haRIdx].name,
        rollAxis: 'X',
        weight: 0.5,
      });
    }
  }

  // 3. Spring bones + body collider groups (VRMC_springBone 1.0)
  if (input.includeSpringBones) {
    // Colliders
    if (headIdx >= 0) {
      colliders.push({
        group: 'head',
        jointName: joints[headIdx].name,
        shape: 'sphere',
        offset: [0, 0.12, 0],
        radius: 0.11,
      });
    }
    if (chestIdx >= 0) {
      colliders.push({
        group: 'torso',
        jointName: joints[chestIdx].name,
        shape: 'sphere',
        offset: [0, 0.04, 0],
        radius: 0.12,
      });
    }
    if (hipsIdx >= 0) {
      colliders.push({
        group: 'torso',
        jointName: joints[hipsIdx].name,
        shape: 'sphere',
        offset: [0, 0.0, 0],
        radius: 0.11,
      });
    }
    if (ulLIdx >= 0) {
      colliders.push({
        group: 'legs',
        jointName: joints[ulLIdx].name,
        shape: 'capsule',
        offset: [0, -0.02, 0],
        tail: [0, -0.34, 0],
        radius: 0.068,
      });
    }
    if (ulRIdx >= 0) {
      colliders.push({
        group: 'legs',
        jointName: joints[ulRIdx].name,
        shape: 'capsule',
        offset: [0, -0.02, 0],
        tail: [0, -0.34, 0],
        radius: 0.068,
      });
    }

    const addChain = (
      chainName: string,
      parentIdx: number,
      worldPositions: readonly Vec3Tuple[],
      opts: { hitRadius: number; stiffness: number; dragForce: number; gravityPower: number; colliderGroups: string[] },
    ) => {
      if (parentIdx < 0 || worldPositions.length < 2) return;
      let curParent = parentIdx;
      const jointNames: string[] = [];
      for (let i = 0; i < worldPositions.length; i++) {
        const jName = `${chainName}_${i}`;
        curParent = appendChildJoint(joints, jName, curParent, worldPositions[i]);
        jointNames.push(jName);
      }
      springChains.push({
        name: chainName,
        jointNames,
        hitRadius: opts.hitRadius,
        stiffness: opts.stiffness,
        dragForce: opts.dragForce,
        gravityPower: opts.gravityPower,
        colliderGroups: opts.colliderGroups,
      });
    };

    // Soft-tissue: Bust L/R
    if (chestIdx >= 0) {
      const cp = joints[chestIdx].restWorldPos;
      addChain(
        'Bust_L',
        chestIdx,
        [
          [cp[0] + 0.068, cp[1] - 0.02, cp[2] + 0.06],
          [cp[0] + 0.072, cp[1] - 0.03, cp[2] + 0.125],
        ],
        { hitRadius: 0.04, stiffness: 1.35, dragForce: 0.55, gravityPower: 0.15, colliderGroups: [] },
      );
      addChain(
        'Bust_R',
        chestIdx,
        [
          [cp[0] - 0.068, cp[1] - 0.02, cp[2] + 0.06],
          [cp[0] - 0.072, cp[1] - 0.03, cp[2] + 0.125],
        ],
        { hitRadius: 0.04, stiffness: 1.35, dragForce: 0.55, gravityPower: 0.15, colliderGroups: [] },
      );
    }

    // Soft-tissue: Glute L/R
    if (hipsIdx >= 0) {
      const hp = joints[hipsIdx].restWorldPos;
      addChain(
        'Glute_L',
        hipsIdx,
        [
          [hp[0] + 0.065, hp[1] - 0.05, hp[2] - 0.05],
          [hp[0] + 0.068, hp[1] - 0.06, hp[2] - 0.11],
        ],
        { hitRadius: 0.045, stiffness: 1.6, dragForce: 0.6, gravityPower: 0.08, colliderGroups: [] },
      );
      addChain(
        'Glute_R',
        hipsIdx,
        [
          [hp[0] - 0.065, hp[1] - 0.05, hp[2] - 0.05],
          [hp[0] - 0.068, hp[1] - 0.06, hp[2] - 0.11],
        ],
        { hitRadius: 0.045, stiffness: 1.6, dragForce: 0.6, gravityPower: 0.08, colliderGroups: [] },
      );
    }

    // Soft-tissue: ThighSoft L/R
    if (ulLIdx >= 0) {
      const lp = joints[ulLIdx].restWorldPos;
      addChain(
        'ThighSoft_L',
        ulLIdx,
        [
          [lp[0] + 0.01, lp[1] - 0.12, lp[2] + 0.02],
          [lp[0] + 0.02, lp[1] - 0.22, lp[2] + 0.03],
        ],
        { hitRadius: 0.04, stiffness: 1.8, dragForce: 0.65, gravityPower: 0.05, colliderGroups: [] },
      );
    }
    if (ulRIdx >= 0) {
      const rp = joints[ulRIdx].restWorldPos;
      addChain(
        'ThighSoft_R',
        ulRIdx,
        [
          [rp[0] - 0.01, rp[1] - 0.12, rp[2] + 0.02],
          [rp[0] - 0.02, rp[1] - 0.22, rp[2] + 0.03],
        ],
        { hitRadius: 0.04, stiffness: 1.8, dragForce: 0.65, gravityPower: 0.05, colliderGroups: [] },
      );
    }

    // Hair chains (from M3/M6 HairBuilder)
    for (const hc of input.hairBoneChains) {
      const parentIdx = findJointIdx(joints, new RegExp(`^${hc.parentJointName}$`, 'i'));
      const resolvedParent = parentIdx >= 0 ? parentIdx : headIdx;
      addChain(
        hc.chainName,
        resolvedParent,
        hc.nodes.map((n) => n.worldPos),
        {
          hitRadius: hc.nodes[0]?.hitRadius ?? 0.025,
          stiffness: hc.stiffness,
          dragForce: hc.dragForce,
          gravityPower: hc.gravityPower,
          colliderGroups: ['head', 'torso'],
        },
      );
    }

    // Skirt chains (4 symmetric 3-node chains around Hips)
    if (input.hasSkirt && hipsIdx >= 0) {
      const hp = joints[hipsIdx].restWorldPos;
      const waistY = hp[1] + 0.06;
      const len = Math.max(0.18, input.skirtLength);
      const skirtDefs: Array<{ name: string; x: number; z: number; dx: number; dz: number }> = [
        { name: 'SkirtFront_L', x: 0.09, z: 0.11, dx: 0.03, dz: 0.07 },
        { name: 'SkirtFront_R', x: -0.09, z: 0.11, dx: -0.03, dz: 0.07 },
        { name: 'SkirtBack_L', x: 0.09, z: -0.11, dx: 0.03, dz: -0.07 },
        { name: 'SkirtBack_R', x: -0.09, z: -0.11, dx: -0.03, dz: -0.07 },
      ];
      for (const sd of skirtDefs) {
        addChain(
          sd.name,
          hipsIdx,
          [
            [sd.x, waistY, sd.z],
            [sd.x + sd.dx * 0.5, waistY - len * 0.5, sd.z + sd.dz * 0.5],
            [sd.x + sd.dx, waistY - len, sd.z + sd.dz],
          ],
          { hitRadius: 0.025, stiffness: 0.9, dragForce: 0.45, gravityPower: 0.3, colliderGroups: ['legs'] },
        );
      }
    }
  }

  return {
    joints,
    twistConstraints,
    colliders,
    springChains,
  };
}

function blendBoneWeight(
  boneIndices: Uint16Array,
  boneWeights: Float32Array,
  vertIdx: number,
  targetJointIdx: number,
  blendAmount: number,
): void {
  const b = Math.min(1, Math.max(0, blendAmount));
  if (b <= 0 || targetJointIdx < 0) return;

  const off = vertIdx * 4;
  if (b >= 0.999) {
    boneIndices[off] = targetJointIdx;
    boneIndices[off + 1] = 0;
    boneIndices[off + 2] = 0;
    boneIndices[off + 3] = 0;
    boneWeights[off] = 1;
    boneWeights[off + 1] = 0;
    boneWeights[off + 2] = 0;
    boneWeights[off + 3] = 0;
    return;
  }

  const map = new Map<number, number>();
  map.set(targetJointIdx, b);
  const keep = 1 - b;
  for (let k = 0; k < 4; k++) {
    const w = boneWeights[off + k];
    if (w <= 0) continue;
    const j = boneIndices[off + k];
    map.set(j, (map.get(j) ?? 0) + w * keep);
  }
  const top = Array.from(map.entries())
    .sort((a, c) => c[1] - a[1])
    .slice(0, 4);
  let sum = 0;
  for (const [, w] of top) sum += w;
  for (let k = 0; k < 4; k++) {
    if (k < top.length) {
      boneIndices[off + k] = top[k][0];
      boneWeights[off + k] = top[k][1] / (sum || 1);
    } else {
      boneIndices[off + k] = 0;
      boneWeights[off + k] = 0;
    }
  }
}

export interface BindSecondaryRigWeightsInput {
  bodyMesh: QuadMesh;
  bodyTable: RenderVertexTable;
  positions: Float32Array;
  boneIndices: Uint16Array;
  boneWeights: Float32Array;
  rigProfile: RigProfileOutput;
  hairStartVert: number;
  hairVertCount: number;
  clothStartVert: number;
  clothVertCount: number;
  clothMaterialSlots?: Float32Array;
}

/**
 * Transfers normalized vertex skin weights onto synthesized secondary bones
 * (Eye_L/R, ForearmTwist_L/R, Bust_L/R, Glute_L/R, ThighSoft_L/R, hair & skirt spring chains)
 * so VRM 1.0 eye tracking, twist roll drivers, and springBone physics deform real geometry.
 */
export function bindSecondaryRigWeights(input: BindSecondaryRigWeightsInput): void {
  const {
    bodyMesh,
    bodyTable,
    positions,
    boneIndices,
    boneWeights,
    rigProfile,
    hairStartVert,
    hairVertCount,
    clothStartVert,
    clothVertCount,
    clothMaterialSlots,
  } = input;
  const joints = rigProfile.joints;
  const jIdx = (name: string): number => joints.findIndex((j) => j.name === name);

  const eyeL = jIdx('Eye_L');
  const eyeR = jIdx('Eye_R');
  const twistL = jIdx('ForearmTwist_L');
  const twistR = jIdx('ForearmTwist_R');
  const bustL = jIdx('Bust_L_0');
  const bustR = jIdx('Bust_R_0');
  const gluteL = jIdx('Glute_L_0');
  const gluteR = jIdx('Glute_R_0');
  const thighL = jIdx('ThighSoft_L_0');
  const thighR = jIdx('ThighSoft_R_0');

  const bodyRvCount = bodyTable.renderVertCount;
  for (let rv = 0; rv < bodyRvCount; rv++) {
    const mv = bodyTable.renderToMeshVert[rv];
    const zone = bodyMesh.vertZone[mv];
    const px = positions[rv * 3];
    const pz = positions[rv * 3 + 2];

    if (zone === ZoneId.Eyes) {
      if (px > 0 && eyeL >= 0) blendBoneWeight(boneIndices, boneWeights, rv, eyeL, 1.0);
      else if (px < 0 && eyeR >= 0) blendBoneWeight(boneIndices, boneWeights, rv, eyeR, 1.0);
    } else if (zone === ZoneId.ForearmL && twistL >= 0) {
      blendBoneWeight(boneIndices, boneWeights, rv, twistL, 0.35);
    } else if (zone === ZoneId.ForearmR && twistR >= 0) {
      blendBoneWeight(boneIndices, boneWeights, rv, twistR, 0.35);
    } else if (zone === ZoneId.BustL && bustL >= 0) {
      blendBoneWeight(boneIndices, boneWeights, rv, bustL, 0.45);
    } else if (zone === ZoneId.BustR && bustR >= 0) {
      blendBoneWeight(boneIndices, boneWeights, rv, bustR, 0.45);
    } else if (zone === ZoneId.Pelvis && pz < -0.02) {
      if (px > 0.01 && gluteL >= 0) blendBoneWeight(boneIndices, boneWeights, rv, gluteL, 0.35);
      else if (px < -0.01 && gluteR >= 0) blendBoneWeight(boneIndices, boneWeights, rv, gluteR, 0.35);
    } else if (zone === ZoneId.UpperLegL && thighL >= 0) {
      blendBoneWeight(boneIndices, boneWeights, rv, thighL, 0.25);
    } else if (zone === ZoneId.UpperLegR && thighR >= 0) {
      blendBoneWeight(boneIndices, boneWeights, rv, thighR, 0.25);
    }
  }

  // Bind hair vertices near hair spring-chain nodes
  const hairNodes: Array<{ idx: number; pos: Vec3Tuple }> = [];
  const skirtNodes: Array<{ idx: number; pos: Vec3Tuple }> = [];
  for (const ch of rigProfile.springChains) {
    if (
      ch.name.startsWith('Bust_') ||
      ch.name.startsWith('Glute_') ||
      ch.name.startsWith('ThighSoft_')
    ) {
      continue;
    }
    const targetList = ch.name.startsWith('Skirt') ? skirtNodes : hairNodes;
    for (const jn of ch.jointNames) {
      const idx = jIdx(jn);
      if (idx >= 0) targetList.push({ idx, pos: joints[idx].restWorldPos });
    }
  }

  if (hairVertCount > 0 && hairNodes.length > 0) {
    const end = hairStartVert + hairVertCount;
    for (let v = hairStartVert; v < end; v++) {
      const vx = positions[v * 3];
      const vy = positions[v * 3 + 1];
      const vz = positions[v * 3 + 2];
      let bestIdx = -1;
      let bestDistSq = Infinity;
      for (const node of hairNodes) {
        const dx = vx - node.pos[0];
        const dy = vy - node.pos[1];
        const dz = vz - node.pos[2];
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < bestDistSq) {
          bestDistSq = d2;
          bestIdx = node.idx;
        }
      }
      if (bestIdx >= 0 && bestDistSq < 0.08 * 0.08) {
        const w = Math.max(0.15, 0.65 * (1 - Math.sqrt(bestDistSq) / 0.08));
        blendBoneWeight(boneIndices, boneWeights, v, bestIdx, w);
      }
    }
  }

  if (clothVertCount > 0 && skirtNodes.length > 0) {
    const end = clothStartVert + clothVertCount;
    for (let v = clothStartVert; v < end; v++) {
      const localSlot = clothMaterialSlots ? clothMaterialSlots[v - clothStartVert] : MaterialSlot.ClothingSecondary;
      if (localSlot !== MaterialSlot.ClothingSecondary) continue;
      const vx = positions[v * 3];
      const vy = positions[v * 3 + 1];
      const vz = positions[v * 3 + 2];
      let bestIdx = -1;
      let bestDistSq = Infinity;
      for (const node of skirtNodes) {
        const dx = vx - node.pos[0];
        const dy = vy - node.pos[1];
        const dz = vz - node.pos[2];
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < bestDistSq) {
          bestDistSq = d2;
          bestIdx = node.idx;
        }
      }
      if (bestIdx >= 0 && bestDistSq < 0.25 * 0.25) {
        const w = Math.max(0.2, 0.6 * (1 - Math.sqrt(bestDistSq) / 0.25));
        blendBoneWeight(boneIndices, boneWeights, v, bestIdx, w);
      }
    }
  }
}
