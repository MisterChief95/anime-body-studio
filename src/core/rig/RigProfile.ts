import type {
  HairBoneChainDef,
  JointDef,
  QuadMesh,
  Vec3Tuple,
} from '../types.ts';
import { computeEyePivots } from '../face/FaceMorphs.ts';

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

function appendChildJoint(
  joints: JointDef[],
  name: string,
  parentIndex: number,
  worldPos: Vec3Tuple,
): number {
  const existing = joints.findIndex((j) => j.name === name);
  if (existing >= 0) return existing;
  const parentPos: Vec3Tuple =
    parentIndex >= 0 ? joints[parentIndex].restWorldPos : [0, 0, 0];
  const def: JointDef = {
    name,
    parentIndex,
    restLocalPos: [
      worldPos[0] - parentPos[0],
      worldPos[1] - parentPos[1],
      worldPos[2] - parentPos[2],
    ],
    restLocalRot: [0, 0, 0, 1],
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

  const hipsIdx = findJointIdx(joints, /^(hips|pelvis|root)$/i);
  const chestIdx = findJointIdx(joints, /^(chest|upper_?chest|spine)$/i);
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
