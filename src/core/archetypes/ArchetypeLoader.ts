import type {
  ArchetypeBundle,
  ArchetypeManifest,
  ControlRigMeta,
  JointDef,
  Vec3Tuple,
} from '../types.ts';
import { unpackArchetype } from './ArchetypeFormat.ts';
import { buildQuadMesh, validateQuadMeshInvariants } from '../mesh/QuadMesh.ts';
import { computeVertexNormals } from '../mesh/Normals.ts';

export interface LoadArchetypeOptions {
  validateInvariants?: boolean;
  symmetryEps?: number;
}

/**
 * Unpacks a .arch.json + .arch.bin bundle into a validated QuadMesh + Skeleton + Morphs.
 */
export function loadArchetype(
  manifest: ArchetypeManifest,
  binary: ArrayBuffer,
  options: LoadArchetypeOptions = {},
): ArchetypeBundle {
  const unpacked = unpackArchetype(manifest, binary);

  const mesh = buildQuadMesh({
    positions: unpacked.positions,
    quads: unpacked.quads,
    cornerUvs: unpacked.cornerUvs,
    boneIndices: unpacked.boneIndices,
    boneWeights: unpacked.boneWeights,
    vertZone: unpacked.vertZone,
    vertFlags: unpacked.vertFlags,
    faceZone: unpacked.faceZone,
    faceMaterial: unpacked.faceMaterial,
    heCrease: unpacked.heCrease,
    heFlags: unpacked.heFlags,
    outlineWidth: unpacked.outlineWidth,
    faceNormalBlend: unpacked.faceNormalBlend,
    symmetryEps: options.symmetryEps,
  });

  computeVertexNormals(mesh);

  if (options.validateInvariants !== false) {
    const check = validateQuadMeshInvariants(mesh, options.symmetryEps);
    if (!check.ok) {
      throw new Error(
        `Archetype "${manifest.id}@${manifest.version}" failed QuadMesh invariants:\n` +
          check.errors.slice(0, 10).join('\n'),
      );
    }
  }

  return {
    manifest: unpacked.manifest,
    mesh,
    joints: unpacked.joints,
    morphs: unpacked.morphs,
  };
}

function findJointPos(joints: JointDef[], name: string, fallback: Vec3Tuple): Vec3Tuple {
  const j = joints.find((x) => x.name === name);
  return j ? [j.restWorldPos[0], j.restWorldPos[1], j.restWorldPos[2]] : fallback;
}

/**
 * Derives clean control-rig landmarks for extras.controlRigMeta from current rest joints.
 * `exported` describes the evaluated character where it can differ from the manifest.
 */
export function buildControlRigMeta(
  manifest: ArchetypeManifest,
  joints: JointDef[],
  exported: Partial<Pick<ControlRigMeta, 'bindPose' | 'eyePivotOffset' | 'morphNames'>> = {},
): ControlRigMeta {
  const eyePivotOffset = exported.eyePivotOffset ?? manifest.eyePivotOffset;
  const elbowL = findJointPos(joints, 'LowerArm_L', [0.35, 1.3, 0]);
  const elbowR = findJointPos(joints, 'LowerArm_R', [-0.35, 1.3, 0]);
  const kneeL = findJointPos(joints, 'LowerLeg_L', [0.1, 0.45, 0]);
  const kneeR = findJointPos(joints, 'LowerLeg_R', [-0.1, 0.45, 0]);
  const footL = findJointPos(joints, 'Foot_L', [0.1, 0.06, 0]);
  const toeL = findJointPos(joints, 'Toe_L', [0.1, 0.02, 0.14]);
  const footR = findJointPos(joints, 'Foot_R', [-0.1, 0.06, 0]);
  const toeR = findJointPos(joints, 'Toe_R', [-0.1, 0.02, 0.14]);

  return {
    schemaVersion: 1,
    bindPose: exported.bindPose ?? manifest.bindPose,
    eyePivotOffset: [eyePivotOffset[0], eyePivotOffset[1], eyePivotOffset[2]],
    limbChains: {
      armL: ['Shoulder_L', 'UpperArm_L', 'LowerArm_L', 'Hand_L'],
      armR: ['Shoulder_R', 'UpperArm_R', 'LowerArm_R', 'Hand_R'],
      legL: ['UpperLeg_L', 'LowerLeg_L', 'Foot_L', 'Toe_L'],
      legR: ['UpperLeg_R', 'LowerLeg_R', 'Foot_R', 'Toe_R'],
    },
    poleHints: {
      elbowL: [elbowL[0], elbowL[1], elbowL[2] - 0.35],
      elbowR: [elbowR[0], elbowR[1], elbowR[2] - 0.35],
      kneeL: [kneeL[0], kneeL[1], kneeL[2] + 0.35],
      kneeR: [kneeR[0], kneeR[1], kneeR[2] + 0.35],
    },
    footRollPivots: {
      heelL: [footL[0], 0, footL[2] - 0.06],
      toeL: [toeL[0], 0, toeL[2] + 0.03],
      heelR: [footR[0], 0, footR[2] - 0.06],
      toeR: [toeR[0], 0, toeR[2] + 0.03],
    },
    morphNames: [...(exported.morphNames ?? manifest.morphNames)],
  };
}
