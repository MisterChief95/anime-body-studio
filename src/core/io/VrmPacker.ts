import { findJointByPriority } from '../rig/JointLookup.ts';
import {
  MaterialSlot,
  type ControlRigMeta,
  type ExportSettings,
  type JointDef,
  type MaterialPalette,
  type Vec3Tuple,
} from '../types.ts';
import type { RigProfileOutput } from '../rig/RigProfile.ts';
import {
  mat4FromTranslationRotationScale,
  mat4Multiply,
} from '../math/mat4.ts';
import {
  buildGlbDocument,
  encodeGlbFromDocument,
  parseHexToLinearRgba,
  type GlbMorphTargetInput,
  type GlbPrimitiveGroupInput,
} from './GltfPacker.ts';
import {
  parseGlb,
  validateGlb,
  type GlbValidationResult,
  type ValidateGlbOptions,
} from './GltfValidator.ts';

export const VRM_REQUIRED_HUMANOID_BONES = [
  'hips',
  'spine',
  'head',
  'leftUpperArm',
  'leftLowerArm',
  'leftHand',
  'rightUpperArm',
  'rightLowerArm',
  'rightHand',
  'leftUpperLeg',
  'leftLowerLeg',
  'leftFoot',
  'rightUpperLeg',
  'rightLowerLeg',
  'rightFoot',
] as const;

export const VRM_PRESET_EXPRESSIONS = [
  'happy',
  'angry',
  'sad',
  'relaxed',
  'surprised',
  'aa',
  'ih',
  'ou',
  'ee',
  'oh',
  'blink',
  'blinkLeft',
  'blinkRight',
  'lookUp',
  'lookDown',
  'lookLeft',
  'lookRight',
  'neutral',
] as const;

const BLINK_OVERRIDE_PRESETS = new Set<string>(['happy', 'relaxed', 'angry', 'sad']);

export interface VrmMetaInput {
  name?: string;
  version?: string;
  authors?: string[];
  copyrightInformation?: string;
  contactInformation?: string;
  licenseUrl?: string;
  avatarPermission?: 'onlyAuthor' | 'onlySeparatelyLicensedPerson' | 'everyone';
  allowExcessivelyViolentUsage?: boolean;
  allowExcessivelySexualUsage?: boolean;
  commercialUsage?: 'personalNonProfit' | 'personalProfit' | 'corporation';
  allowPoliticalOrReligiousUsage?: boolean;
  allowAntisocialOrHateUsage?: boolean;
  creditNotation?: 'required' | 'unnecessary';
  allowRedistribution?: boolean;
  modification?: 'prohibited' | 'allowModification' | 'allowModificationRedistribution';
}

export interface VrmExportInput {
  meshName?: string;
  positions: Float32Array;
  normals: Float32Array;
  tangents: Float32Array;
  uv0: Float32Array;
  outlineOct: Float32Array;
  outlineParams: Float32Array;
  indices: Uint32Array | Uint16Array;
  /** Optional per-triangle MaterialSlot (length = indices.length / 3). */
  triangleMaterials?: Uint8Array;
  renderBoneIndices: Uint16Array;
  renderBoneWeights: Float32Array;
  joints: JointDef[];
  morphs?: GlbMorphTargetInput[];
  materials: MaterialPalette;
  exportSettings: ExportSettings;
  controlRigMeta?: ControlRigMeta;
  /** Offset from the Head bone position to the eye look-at center in meters. */
  eyeLookAtOffset?: Vec3Tuple;
  /** Optional world-space outline thickness in meters (default 0.002). */
  outlineWidthMeters?: number;
  /** Optional clothing colors for MaterialSlot.Clothing and ClothingSecondary. */
  clothingColors?: { topColor: string; bottomColor: string };
  /** Optional export rig profile for VRMC_springBone & VRMC_node_constraint. */
  rigProfile?: RigProfileOutput;
  vrmMeta?: VrmMetaInput;
}

export interface VrmValidationResult extends GlbValidationResult {
  vrmSpecVersion?: string;
  humanoidBoneCount: number;
  expressionPresetCount: number;
  mtoonMaterialCount: number;
  springChainCount: number;
  nodeConstraintCount: number;
  tPosePassed: boolean;
}

interface BoneMatcher {
  vrmName: string;
  pattern: RegExp;
  fallback?: RegExp;
}

const HUMANOID_MATCHERS: readonly BoneMatcher[] = [
  { vrmName: 'hips', pattern: /^(hips|pelvis)$/i, fallback: /^root$/i },
  { vrmName: 'spine', pattern: /^spine(_?0?1)?$/i },
  { vrmName: 'chest', pattern: /^(chest|upper_?spine|spine_?0?2)$/i },
  { vrmName: 'upperChest', pattern: /^(upper_?chest|spine_?0?3)$/i },
  { vrmName: 'neck', pattern: /^neck$/i },
  { vrmName: 'head', pattern: /^head$/i },
  { vrmName: 'leftShoulder', pattern: /^(shoulder_?l|left_?shoulder|clavicle_?l)$/i },
  { vrmName: 'leftUpperArm', pattern: /^(upper_?arm_?l|left_?upper_?arm|arm_?l)$/i },
  { vrmName: 'leftLowerArm', pattern: /^(lower_?arm_?l|forearm_?l|left_?lower_?arm)$/i },
  { vrmName: 'leftHand', pattern: /^(hand_?l|wrist_?l|left_?hand)$/i },
  { vrmName: 'rightShoulder', pattern: /^(shoulder_?r|right_?shoulder|clavicle_?r)$/i },
  { vrmName: 'rightUpperArm', pattern: /^(upper_?arm_?r|right_?upper_?arm|arm_?r)$/i },
  { vrmName: 'rightLowerArm', pattern: /^(lower_?arm_?r|forearm_?r|right_?lower_?arm)$/i },
  { vrmName: 'rightHand', pattern: /^(hand_?r|wrist_?r|right_?hand)$/i },
  { vrmName: 'leftUpperLeg', pattern: /^(upper_?leg_?l|thigh_?l|left_?upper_?leg)$/i },
  { vrmName: 'leftLowerLeg', pattern: /^(lower_?leg_?l|shin_?l|calf_?l|left_?lower_?leg)$/i },
  { vrmName: 'leftFoot', pattern: /^(foot_?l|ankle_?l|left_?foot)$/i },
  { vrmName: 'leftToes', pattern: /^(toe_?l|toes_?l|left_?toes?)$/i },
  { vrmName: 'rightUpperLeg', pattern: /^(upper_?leg_?r|thigh_?r|right_?upper_?leg)$/i },
  { vrmName: 'rightLowerLeg', pattern: /^(lower_?leg_?r|shin_?r|calf_?r|right_?lower_?leg)$/i },
  { vrmName: 'rightFoot', pattern: /^(foot_?r|ankle_?r|right_?foot)$/i },
  { vrmName: 'rightToes', pattern: /^(toe_?r|toes_?r|right_?toes?)$/i },
  { vrmName: 'leftEye', pattern: /^(eye_?l|left_?eye)$/i },
  { vrmName: 'rightEye', pattern: /^(eye_?r|right_?eye)$/i },
  // Optional VRM 1.0 finger humanoid bones (30 bones)
  { vrmName: 'leftThumbMetacarpal', pattern: /^(thumb_?0?1_?l|left_?thumb_?metacarpal|thumb_?metacarpal_?l)$/i },
  { vrmName: 'leftThumbProximal', pattern: /^(thumb_?0?2_?l|left_?thumb_?proximal|thumb_?proximal_?l)$/i },
  { vrmName: 'leftThumbDistal', pattern: /^(thumb_?0?3_?l|left_?thumb_?distal|thumb_?distal_?l)$/i },
  { vrmName: 'leftIndexProximal', pattern: /^(index_?0?1_?l|left_?index_?proximal|index_?proximal_?l)$/i },
  { vrmName: 'leftIndexIntermediate', pattern: /^(index_?0?2_?l|left_?index_?intermediate|index_?intermediate_?l)$/i },
  { vrmName: 'leftIndexDistal', pattern: /^(index_?0?3_?l|left_?index_?distal|index_?distal_?l)$/i },
  { vrmName: 'leftMiddleProximal', pattern: /^(middle_?0?1_?l|left_?middle_?proximal|middle_?proximal_?l)$/i },
  { vrmName: 'leftMiddleIntermediate', pattern: /^(middle_?0?2_?l|left_?middle_?intermediate|middle_?intermediate_?l)$/i },
  { vrmName: 'leftMiddleDistal', pattern: /^(middle_?0?3_?l|left_?middle_?distal|middle_?distal_?l)$/i },
  { vrmName: 'leftRingProximal', pattern: /^(ring_?0?1_?l|left_?ring_?proximal|ring_?proximal_?l)$/i },
  { vrmName: 'leftRingIntermediate', pattern: /^(ring_?0?2_?l|left_?ring_?intermediate|ring_?intermediate_?l)$/i },
  { vrmName: 'leftRingDistal', pattern: /^(ring_?0?3_?l|left_?ring_?distal|ring_?distal_?l)$/i },
  { vrmName: 'leftLittleProximal', pattern: /^((little|pinky)_?0?1_?l|left_?(little|pinky)_?proximal|(little|pinky)_?proximal_?l)$/i },
  { vrmName: 'leftLittleIntermediate', pattern: /^((little|pinky)_?0?2_?l|left_?(little|pinky)_?intermediate|(little|pinky)_?intermediate_?l)$/i },
  { vrmName: 'leftLittleDistal', pattern: /^((little|pinky)_?0?3_?l|left_?(little|pinky)_?distal|(little|pinky)_?distal_?l)$/i },
  { vrmName: 'rightThumbMetacarpal', pattern: /^(thumb_?0?1_?r|right_?thumb_?metacarpal|thumb_?metacarpal_?r)$/i },
  { vrmName: 'rightThumbProximal', pattern: /^(thumb_?0?2_?r|right_?thumb_?proximal|thumb_?proximal_?r)$/i },
  { vrmName: 'rightThumbDistal', pattern: /^(thumb_?0?3_?r|right_?thumb_?distal|thumb_?distal_?r)$/i },
  { vrmName: 'rightIndexProximal', pattern: /^(index_?0?1_?r|right_?index_?proximal|index_?proximal_?r)$/i },
  { vrmName: 'rightIndexIntermediate', pattern: /^(index_?0?2_?r|right_?index_?intermediate|index_?intermediate_?r)$/i },
  { vrmName: 'rightIndexDistal', pattern: /^(index_?0?3_?r|right_?index_?distal|index_?distal_?r)$/i },
  { vrmName: 'rightMiddleProximal', pattern: /^(middle_?0?1_?r|right_?middle_?proximal|middle_?proximal_?r)$/i },
  { vrmName: 'rightMiddleIntermediate', pattern: /^(middle_?0?2_?r|right_?middle_?intermediate|middle_?intermediate_?r)$/i },
  { vrmName: 'rightMiddleDistal', pattern: /^(middle_?0?3_?r|right_?middle_?distal|middle_?distal_?r)$/i },
  { vrmName: 'rightRingProximal', pattern: /^(ring_?0?1_?r|right_?ring_?proximal|ring_?proximal_?r)$/i },
  { vrmName: 'rightRingIntermediate', pattern: /^(ring_?0?2_?r|right_?ring_?intermediate|ring_?intermediate_?r)$/i },
  { vrmName: 'rightRingDistal', pattern: /^(ring_?0?3_?r|right_?ring_?distal|ring_?distal_?r)$/i },
  { vrmName: 'rightLittleProximal', pattern: /^((little|pinky)_?0?1_?r|right_?(little|pinky)_?proximal|(little|pinky)_?proximal_?r)$/i },
  { vrmName: 'rightLittleIntermediate', pattern: /^((little|pinky)_?0?2_?r|right_?(little|pinky)_?intermediate|(little|pinky)_?intermediate_?r)$/i },
  { vrmName: 'rightLittleDistal', pattern: /^((little|pinky)_?0?3_?r|right_?(little|pinky)_?distal|(little|pinky)_?distal_?r)$/i },
];

export function mapJointsToVrmHumanoid(
  joints: readonly JointDef[],
  skinJointNodeIndices: readonly number[],
): Record<string, { node: number }> {
  const humanBones: Record<string, { node: number }> = {};

  for (const matcher of HUMANOID_MATCHERS) {
    const idx = findJointByPriority(
      joints,
      matcher.pattern,
      ...(matcher.fallback ? [matcher.fallback] : []),
    );
    if (idx >= 0) {
      humanBones[matcher.vrmName] = { node: skinJointNodeIndices[idx] };
    }
  }

  const missing: string[] = [];
  for (const req of VRM_REQUIRED_HUMANOID_BONES) {
    if (!(req in humanBones)) {
      missing.push(req);
    }
  }
  if (missing.length > 0) {
    throw new Error(
      `packVrm: missing required VRM 1.0 humanoid bones: ${missing.join(', ')}`,
    );
  }

  return humanBones;
}

function darkenHexColor(hex: string, factor: number): [number, number, number] {
  const lin = parseHexToLinearRgba(hex);
  return [
    Math.min(1, Math.max(0, lin[0] * factor)),
    Math.min(1, Math.max(0, lin[1] * factor)),
    Math.min(1, Math.max(0, lin[2] * factor)),
  ];
}

interface MaterialSlotStyle {
  roughnessFactor?: number;
  disableOutline?: boolean;
  disableRim?: boolean;
}

function buildMToonMaterial(
  name: string,
  baseHex: string,
  shadeRgb: [number, number, number],
  palette: MaterialPalette,
  outlineWidthMeters: number,
  style: MaterialSlotStyle = {},
): Record<string, unknown> {
  const baseColorFactor = parseHexToLinearRgba(baseHex);
  const rimLin = parseHexToLinearRgba(palette.rimColor);
  const outlineLin = parseHexToLinearRgba(palette.outlineColor);
  const rimScale = style.disableRim ? 0.0 : palette.rimIntensity;

  return {
    name,
    pbrMetallicRoughness: {
      baseColorFactor,
      metallicFactor: 0.0,
      roughnessFactor: style.roughnessFactor ?? 0.9,
    },
    extensions: {
      VRMC_materials_mtoon: {
        specVersion: '1.0',
        transparentWithZWrite: false,
        renderQueueOffsetNumber: 0,
        shadeColorFactor: shadeRgb,
        shadingShiftFactor: palette.shadeShift,
        shadingToonyFactor: palette.shadeToony,
        giEqualizationFactor: 0.9,
        parametricRimColorFactor: [
          rimLin[0] * rimScale,
          rimLin[1] * rimScale,
          rimLin[2] * rimScale,
        ],
        parametricRimFresnelPowerFactor: 4.0,
        parametricRimLiftFactor: 0.0,
        outlineWidthMode: style.disableOutline ? 'none' : 'worldCoordinates',
        outlineWidthFactor: style.disableOutline ? 0.0 : outlineWidthMeters,
        outlineColorFactor: [outlineLin[0], outlineLin[1], outlineLin[2]],
        outlineLightingMixFactor: 0.0,
      },
    },
  };
}

function buildPbrMaterial(name: string, baseHex: string, roughnessFactor = 0.85): Record<string, unknown> {
  return {
    name,
    pbrMetallicRoughness: {
      baseColorFactor: parseHexToLinearRgba(baseHex),
      metallicFactor: 0.0,
      roughnessFactor,
    },
  };
}

export function buildGltfMaterialGroups(
  indices: Uint32Array | Uint16Array,
  triangleMaterials: Uint8Array | undefined,
  palette: MaterialPalette,
  clothingColors?: { topColor: string; bottomColor: string },
): { materialDefs: Record<string, unknown>[]; primitiveGroups: GlbPrimitiveGroupInput[] } {
  const topHex = clothingColors?.topColor ?? '#F2F4F8';
  const bottomHex = clothingColors?.bottomColor ?? '#2F3B5C';
  const slotDefs: Array<{ slot: number; name: string; baseHex: string; roughness: number }> = [
    { slot: MaterialSlot.Face, name: 'AnimeFace', baseHex: palette.skinBase, roughness: 0.85 },
    { slot: MaterialSlot.Eyes, name: 'AnimeEyes', baseHex: palette.eyeColor, roughness: 0.2 },
    { slot: MaterialSlot.Body, name: 'AnimeBody', baseHex: palette.skinBase, roughness: 0.85 },
    { slot: MaterialSlot.Hair, name: 'AnimeHair', baseHex: palette.hairColor, roughness: 0.75 },
    { slot: MaterialSlot.Clothing, name: 'AnimeClothing', baseHex: topHex, roughness: 0.9 },
    { slot: MaterialSlot.ClothingSecondary, name: 'AnimeClothingBottom', baseHex: bottomHex, roughness: 0.9 },
    { slot: MaterialSlot.EyeSclera, name: 'AnimeEyeSclera', baseHex: '#F7F8FC', roughness: 0.25 },
    { slot: MaterialSlot.EyeHighlight, name: 'AnimeEyeHighlight', baseHex: '#FFFFFF', roughness: 0.1 },
    { slot: MaterialSlot.Lash, name: 'AnimeLash', baseHex: palette.outlineColor, roughness: 0.9 },
    { slot: MaterialSlot.Brow, name: 'AnimeBrow', baseHex: palette.browColor, roughness: 0.9 },
    { slot: MaterialSlot.Lip, name: 'AnimeLip', baseHex: palette.lipColor, roughness: 0.65 },
    { slot: MaterialSlot.MouthInterior, name: 'AnimeMouthInterior', baseHex: '#5A2835', roughness: 0.9 },
  ];

  const triCount = Math.floor(indices.length / 3);
  if (!triangleMaterials || triangleMaterials.length !== triCount) {
    return {
      materialDefs: [buildPbrMaterial('AnimeSkin', palette.skinBase, 0.85)],
      primitiveGroups: [{ materialIndex: 0, indices }],
    };
  }

  const buckets = new Map<number, number[]>();
  for (let t = 0; t < triCount; t++) {
    const slot = triangleMaterials[t];
    let list = buckets.get(slot);
    if (!list) {
      list = [];
      buckets.set(slot, list);
    }
    const base = t * 3;
    list.push(indices[base], indices[base + 1], indices[base + 2]);
  }

  const materialDefs: Record<string, unknown>[] = [];
  const primitiveGroups: GlbPrimitiveGroupInput[] = [];
  for (const def of slotDefs) {
    const list = buckets.get(def.slot);
    if (!list || list.length === 0) continue;
    const matIdx = materialDefs.length;
    materialDefs.push(buildPbrMaterial(def.name, def.baseHex, def.roughness));
    primitiveGroups.push({ materialIndex: matIdx, indices: new Uint32Array(list) });
  }

  if (primitiveGroups.length === 0) {
    return {
      materialDefs: [buildPbrMaterial('AnimeSkin', palette.skinBase, 0.85)],
      primitiveGroups: [{ materialIndex: 0, indices }],
    };
  }
  return { materialDefs, primitiveGroups };
}

function buildMaterialGroups(
  indices: Uint32Array | Uint16Array,
  triangleMaterials: Uint8Array | undefined,
  palette: MaterialPalette,
  outlineWidthMeters: number,
  clothingColors?: { topColor: string; bottomColor: string },
): { materialDefs: Record<string, unknown>[]; primitiveGroups: GlbPrimitiveGroupInput[] } {
  const skinShade = parseHexToLinearRgba(palette.skinShadow).slice(0, 3) as [number, number, number];
  const topHex = clothingColors?.topColor ?? '#F2F4F8';
  const bottomHex = clothingColors?.bottomColor ?? '#2F3B5C';
  const slotDefs: Array<{ slot: number; name: string; baseHex: string; shade: [number, number, number]; style?: MaterialSlotStyle }> = [
    { slot: MaterialSlot.Face, name: 'AnimeFace', baseHex: palette.skinBase, shade: skinShade },
    { slot: MaterialSlot.Eyes, name: 'AnimeEyes', baseHex: palette.eyeColor, shade: darkenHexColor(palette.eyeColor, 0.72), style: { roughnessFactor: 0.2, disableOutline: true, disableRim: true } },
    { slot: MaterialSlot.Body, name: 'AnimeBody', baseHex: palette.skinBase, shade: skinShade },
    { slot: MaterialSlot.Hair, name: 'AnimeHair', baseHex: palette.hairColor, shade: darkenHexColor(palette.hairColor, 0.7) },
    { slot: MaterialSlot.Clothing, name: 'AnimeClothing', baseHex: topHex, shade: darkenHexColor(topHex, 0.78) },
    { slot: MaterialSlot.ClothingSecondary, name: 'AnimeClothingBottom', baseHex: bottomHex, shade: darkenHexColor(bottomHex, 0.75) },
    { slot: MaterialSlot.EyeSclera, name: 'AnimeEyeSclera', baseHex: '#F7F8FC', shade: darkenHexColor('#F7F8FC', 0.85), style: { roughnessFactor: 0.3, disableOutline: true, disableRim: true } },
    { slot: MaterialSlot.EyeHighlight, name: 'AnimeEyeHighlight', baseHex: '#FFFFFF', shade: [1, 1, 1], style: { roughnessFactor: 0.1, disableOutline: true, disableRim: true } },
    { slot: MaterialSlot.Lash, name: 'AnimeLash', baseHex: palette.outlineColor, shade: darkenHexColor(palette.outlineColor, 0.7), style: { roughnessFactor: 0.9, disableOutline: true, disableRim: true } },
    { slot: MaterialSlot.Brow, name: 'AnimeBrow', baseHex: palette.browColor, shade: darkenHexColor(palette.browColor, 0.75), style: { roughnessFactor: 0.9, disableOutline: true, disableRim: true } },
    { slot: MaterialSlot.Lip, name: 'AnimeLip', baseHex: palette.lipColor, shade: darkenHexColor(palette.lipColor, 0.78), style: { roughnessFactor: 0.65, disableOutline: false, disableRim: false } },
    { slot: MaterialSlot.MouthInterior, name: 'AnimeMouthInterior', baseHex: '#5A2835', shade: darkenHexColor('#5A2835', 0.55), style: { roughnessFactor: 0.9, disableOutline: true, disableRim: true } },
  ];

  const triCount = Math.floor(indices.length / 3);
  if (!triangleMaterials || triangleMaterials.length !== triCount) {
    return {
      materialDefs: [
        buildMToonMaterial('AnimeBody', palette.skinBase, skinShade, palette, outlineWidthMeters),
      ],
      primitiveGroups: [{ materialIndex: 0, indices }],
    };
  }

  const buckets = new Map<number, number[]>();
  for (let t = 0; t < triCount; t++) {
    const slot = triangleMaterials[t];
    let list = buckets.get(slot);
    if (!list) {
      list = [];
      buckets.set(slot, list);
    }
    const base = t * 3;
    list.push(indices[base], indices[base + 1], indices[base + 2]);
  }

  const materialDefs: Record<string, unknown>[] = [];
  const primitiveGroups: GlbPrimitiveGroupInput[] = [];

  for (const def of slotDefs) {
    const list = buckets.get(def.slot);
    if (!list || list.length === 0) continue;
    const matIdx = materialDefs.length;
    materialDefs.push(
      buildMToonMaterial(def.name, def.baseHex, def.shade, palette, outlineWidthMeters, def.style),
    );
    primitiveGroups.push({
      materialIndex: matIdx,
      indices: new Uint32Array(list),
    });
  }

  if (primitiveGroups.length === 0) {
    return {
      materialDefs: [
        buildMToonMaterial('AnimeBody', palette.skinBase, skinShade, palette, outlineWidthMeters),
      ],
      primitiveGroups: [{ materialIndex: 0, indices }],
    };
  }

  return { materialDefs, primitiveGroups };
}

/**
 * Pure zero-dependency VRM 1.0 (`.vrm`) exporter built on `GltfPacker`.
 * Emits `VRMC_vrm` 1.0 (meta, humanoid, firstPerson, lookAt, preset expressions)
 * and `VRMC_materials_mtoon` 1.0 materials.
 */
export function packVrm(input: VrmExportInput): ArrayBuffer {
  const outlineWidthMeters = input.outlineWidthMeters ?? 0.002;
  const { materialDefs, primitiveGroups } = buildMaterialGroups(
    input.indices,
    input.triangleMaterials,
    input.materials,
    outlineWidthMeters,
    input.clothingColors,
  );

  // VRM 1.0 export omits embedded test animations and writes MToon multi-slot materials.
  const doc = buildGlbDocument({
    meshName: input.meshName ?? 'CharacterBody',
    positions: input.positions,
    normals: input.normals,
    tangents: input.tangents,
    uv0: input.uv0,
    outlineOct: input.outlineOct,
    outlineParams: input.outlineParams,
    indices: input.indices,
    renderBoneIndices: input.renderBoneIndices,
    renderBoneWeights: input.renderBoneWeights,
    joints: input.joints,
    morphs: input.morphs,
    materials: input.materials,
    exportSettings: input.exportSettings,
    controlRigMeta: input.controlRigMeta,
    primitiveGroups,
    materialDefs,
  });

  const humanBones = mapJointsToVrmHumanoid(input.joints, doc.skinJointNodeIndices);

  const morphIndexByName = new Map<string, number>();
  for (let i = 0; i < doc.morphNames.length; i++) {
    morphIndexByName.set(doc.morphNames[i], i);
  }

  const presetExpressions: Record<string, unknown> = {};
  for (const preset of VRM_PRESET_EXPRESSIONS) {
    const morphTargetBinds: Array<{ node: number; index: number; weight: number }> = [];
    if (preset === 'blink') {
      const lIdx = morphIndexByName.get('blinkLeft');
      const rIdx = morphIndexByName.get('blinkRight');
      if (lIdx !== undefined) {
        morphTargetBinds.push({ node: doc.meshNodeIndex, index: lIdx, weight: 1.0 });
      }
      if (rIdx !== undefined) {
        morphTargetBinds.push({ node: doc.meshNodeIndex, index: rIdx, weight: 1.0 });
      }
      if (morphTargetBinds.length === 0) {
        const bIdx = morphIndexByName.get('blink');
        if (bIdx !== undefined) {
          morphTargetBinds.push({ node: doc.meshNodeIndex, index: bIdx, weight: 1.0 });
        }
      }
    } else {
      const idx = morphIndexByName.get(preset);
      if (idx !== undefined) {
        morphTargetBinds.push({ node: doc.meshNodeIndex, index: idx, weight: 1.0 });
      }
    }

    presetExpressions[preset] = {
      morphTargetBinds,
      isBinary: false,
      overrideBlink: BLINK_OVERRIDE_PRESETS.has(preset) ? 'block' : 'none',
      overrideLookAt: 'none',
      overrideMouth: 'none',
    };
  }

  const hasEyeBones = 'leftEye' in humanBones && 'rightEye' in humanBones;
  const lookAtOutputScale = hasEyeBones ? 10 : 1;
  const lookAtOffset: Vec3Tuple = input.eyeLookAtOffset
    ? [input.eyeLookAtOffset[0], input.eyeLookAtOffset[1], input.eyeLookAtOffset[2]]
    : [0, 0.14, 0.04];

  const metaOverrides = input.vrmMeta ?? {};
  const vrmExtension = {
    specVersion: '1.0',
    meta: {
      name: metaOverrides.name && metaOverrides.name.trim().length > 0
        ? metaOverrides.name
        : input.meshName ?? 'AnimeBodyStudioCharacter',
      version: metaOverrides.version ?? '1.0.0',
      authors:
        metaOverrides.authors && metaOverrides.authors.length > 0
          ? metaOverrides.authors
          : ['Anime Body Studio User'],
      copyrightInformation: metaOverrides.copyrightInformation ?? '',
      contactInformation: metaOverrides.contactInformation ?? '',
      licenseUrl: metaOverrides.licenseUrl ?? 'https://vrm.dev/licenses/1.0/',
      avatarPermission: metaOverrides.avatarPermission ?? 'everyone',
      allowExcessivelyViolentUsage: metaOverrides.allowExcessivelyViolentUsage ?? false,
      allowExcessivelySexualUsage: metaOverrides.allowExcessivelySexualUsage ?? false,
      commercialUsage: metaOverrides.commercialUsage ?? 'personalNonProfit',
      allowPoliticalOrReligiousUsage: metaOverrides.allowPoliticalOrReligiousUsage ?? false,
      allowAntisocialOrHateUsage: metaOverrides.allowAntisocialOrHateUsage ?? false,
      creditNotation: metaOverrides.creditNotation ?? 'unnecessary',
      allowRedistribution: metaOverrides.allowRedistribution ?? true,
      modification: metaOverrides.modification ?? 'allowModificationRedistribution',
    },
    humanoid: {
      humanBones,
    },
    firstPerson: {
      meshAnnotations: [{ node: doc.meshNodeIndex, type: 'auto' }],
    },
    lookAt: {
      offsetFromHeadBone: lookAtOffset,
      type: hasEyeBones ? 'bone' : 'expression',
      rangeMapHorizontalInner: { inputMaxValue: 90, outputScale: lookAtOutputScale },
      rangeMapHorizontalOuter: { inputMaxValue: 90, outputScale: lookAtOutputScale },
      rangeMapVerticalDown: { inputMaxValue: 90, outputScale: lookAtOutputScale },
      rangeMapVerticalUp: { inputMaxValue: 90, outputScale: lookAtOutputScale },
    },
    expressions: {
      preset: presetExpressions,
    },
  };

  const extensionsUsed: string[] = ['VRMC_vrm', 'VRMC_materials_mtoon'];
  const extensions: Record<string, unknown> = {
    VRMC_vrm: vrmExtension,
  };

  if (input.rigProfile) {
    const nodeIdxByName = new Map<string, number>();
    for (let j = 0; j < input.joints.length; j++) {
      nodeIdxByName.set(input.joints[j].name, doc.skinJointNodeIndices[j]);
    }
    const gltfNodes = doc.gltfJson.nodes as Array<Record<string, unknown>>;

    // VRMC_node_constraint 1.0 (twist roll drivers)
    let attachedConstraints = 0;
    for (const tc of input.rigProfile.twistConstraints) {
      const targetNode = nodeIdxByName.get(tc.targetJointName);
      const sourceNode = nodeIdxByName.get(tc.sourceJointName);
      if (targetNode === undefined || sourceNode === undefined) continue;
      const nodeObj = gltfNodes[targetNode];
      if (!nodeObj) continue;
      const nodeExt = (nodeObj.extensions as Record<string, unknown> | undefined) ?? {};
      nodeExt.VRMC_node_constraint = {
        specVersion: '1.0',
        constraint: {
          roll: {
            source: sourceNode,
            rollAxis: tc.rollAxis,
            weight: tc.weight,
          },
        },
      };
      nodeObj.extensions = nodeExt;
      attachedConstraints += 1;
    }
    if (attachedConstraints > 0) {
      extensionsUsed.push('VRMC_node_constraint');
    }

    // VRMC_springBone 1.0 (colliders, colliderGroups, springs)
    if (input.rigProfile.springChains.length > 0) {
      const colliders: Array<Record<string, unknown>> = [];
      const groupMap = new Map<string, number[]>();
      for (const col of input.rigProfile.colliders) {
        const nodeIdx = nodeIdxByName.get(col.jointName);
        if (nodeIdx === undefined) continue;
        const cIdx = colliders.length;
        colliders.push({
          node: nodeIdx,
          shape:
            col.shape === 'capsule'
              ? {
                  capsule: {
                    offset: col.offset,
                    tail: col.tail ?? [col.offset[0], col.offset[1] - 0.2, col.offset[2]],
                    radius: col.radius,
                  },
                }
              : {
                  sphere: {
                    offset: col.offset,
                    radius: col.radius,
                  },
                },
        });
        let list = groupMap.get(col.group);
        if (!list) {
          list = [];
          groupMap.set(col.group, list);
        }
        list.push(cIdx);
      }

      const colliderGroups: Array<{ name: string; colliders: number[] }> = [];
      const groupIdxByName = new Map<string, number>();
      for (const [groupName, colIndices] of groupMap.entries()) {
        groupIdxByName.set(groupName, colliderGroups.length);
        colliderGroups.push({ name: groupName, colliders: colIndices });
      }

      const springs: Array<Record<string, unknown>> = [];
      for (const chain of input.rigProfile.springChains) {
        const springJoints: Array<Record<string, unknown>> = [];
        for (const jName of chain.jointNames) {
          const nIdx = nodeIdxByName.get(jName);
          if (nIdx === undefined) continue;
          springJoints.push({
            node: nIdx,
            hitRadius: chain.hitRadius,
            stiffness: chain.stiffness,
            gravityPower: chain.gravityPower,
            gravityDir: [0, -1, 0],
            dragForce: chain.dragForce,
          });
        }
        if (springJoints.length < 2) continue;
        const cGroups: number[] = [];
        for (const gn of chain.colliderGroups) {
          const gi = groupIdxByName.get(gn);
          if (gi !== undefined) cGroups.push(gi);
        }
        springs.push({
          name: chain.name,
          joints: springJoints,
          colliderGroups: cGroups,
        });
      }

      if (springs.length > 0) {
        extensionsUsed.push('VRMC_springBone');
        extensions.VRMC_springBone = {
          specVersion: '1.0',
          colliders,
          colliderGroups,
          springs,
        };
      }
    }
  }

  doc.gltfJson.extensionsUsed = extensionsUsed;
  doc.gltfJson.extensions = extensions;

  return encodeGlbFromDocument(doc.gltfJson, doc.binBytes);
}

function computeGltfNodeWorldPositions(
  nodes: NonNullable<ReturnType<typeof parseGlb>['json']['nodes']>,
): Vec3Tuple[] {
  const parentOf = new Int32Array(nodes.length).fill(-1);
  for (let i = 0; i < nodes.length; i++) {
    const children = nodes[i].children;
    if (!children) continue;
    for (const c of children) {
      if (c >= 0 && c < nodes.length) {
        parentOf[c] = i;
      }
    }
  }

  const worldMats: (Float32Array | null)[] = new Array(nodes.length).fill(null);
  const getWorld = (idx: number): Float32Array => {
    const cached = worldMats[idx];
    if (cached) return cached;
    const node = nodes[idx];
    const t = node.translation ?? [0, 0, 0];
    const r = node.rotation ?? [0, 0, 0, 1];
    const s = node.scale ?? [1, 1, 1];
    const local = mat4FromTranslationRotationScale(
      [t[0] ?? 0, t[1] ?? 0, t[2] ?? 0],
      [r[0] ?? 0, r[1] ?? 0, r[2] ?? 0, r[3] ?? 1],
      [s[0] ?? 1, s[1] ?? 1, s[2] ?? 1],
    );
    const p = parentOf[idx];
    if (p >= 0) {
      const out = mat4Multiply(getWorld(p), local);
      worldMats[idx] = out;
      return out;
    }
    worldMats[idx] = local;
    return local;
  };

  return nodes.map((_, i) => {
    const m = getWorld(i);
    return [m[12], m[13], m[14]];
  });
}

/**
 * Validates a VRM 1.0 binary file for glTF compliance, VRMC_vrm 1.0 metadata & humanoid
 * mapping, baked T-pose arm alignment (within 15° of ±X), expression bindings, and MToon materials.
 */
export function validateVrm(
  buffer: ArrayBuffer,
  options?: ValidateGlbOptions,
): VrmValidationResult {
  const glbResult = validateGlb(buffer, options);
  const errors = [...glbResult.errors];

  let vrmSpecVersion: string | undefined;
  let humanoidBoneCount = 0;
  let expressionPresetCount = 0;
  let mtoonMaterialCount = 0;
  let springChainCount = 0;
  let nodeConstraintCount = 0;
  let tPosePassed = false;

  let parsed: ReturnType<typeof parseGlb>;
  try {
    parsed = parseGlb(buffer);
  } catch (err) {
    errors.push(err instanceof Error ? err.message : String(err));
    return {
      ...glbResult,
      ok: false,
      errors,
      humanoidBoneCount,
      expressionPresetCount,
      mtoonMaterialCount,
      springChainCount,
      nodeConstraintCount,
      tPosePassed,
    };
  }

  const json = parsed.json;
  const nodes = json.nodes ?? [];
  const meshes = json.meshes ?? [];
  const materials = json.materials ?? [];
  const extUsed = Array.isArray(json.extensionsUsed) ? json.extensionsUsed : [];

  if (!extUsed.includes('VRMC_vrm')) {
    errors.push('VRM missing "VRMC_vrm" in extensionsUsed');
  }
  if (!extUsed.includes('VRMC_materials_mtoon')) {
    errors.push('VRM missing "VRMC_materials_mtoon" in extensionsUsed');
  }

  const vrmExt = (json.extensions?.VRMC_vrm ?? null) as Record<string, unknown> | null;
  if (!vrmExt || typeof vrmExt !== 'object') {
    errors.push('VRM missing extensions.VRMC_vrm object');
    return {
      ...glbResult,
      ok: false,
      errors,
      humanoidBoneCount,
      expressionPresetCount,
      mtoonMaterialCount,
      springChainCount,
      nodeConstraintCount,
      tPosePassed,
    };
  }

  vrmSpecVersion = typeof vrmExt.specVersion === 'string' ? vrmExt.specVersion : undefined;
  if (vrmSpecVersion !== '1.0') {
    errors.push(`VRM specVersion must be "1.0", got "${String(vrmSpecVersion)}"`);
  }

  // Meta validation
  const meta = vrmExt.meta as Record<string, unknown> | undefined;
  if (!meta || typeof meta !== 'object') {
    errors.push('VRM missing VRMC_vrm.meta');
  } else {
    if (typeof meta.name !== 'string' || meta.name.trim().length === 0) {
      errors.push('VRM meta.name must be a non-empty string');
    }
    if (typeof meta.licenseUrl !== 'string' || meta.licenseUrl.trim().length === 0) {
      errors.push('VRM meta.licenseUrl must be a non-empty string');
    }
    if (!Array.isArray(meta.authors) || meta.authors.length === 0) {
      errors.push('VRM meta.authors must be a non-empty array');
    }
  }

  // Humanoid bones validation + T-pose check
  const humanoid = vrmExt.humanoid as { humanBones?: Record<string, { node?: number }> } | undefined;
  const humanBones = humanoid?.humanBones;
  if (!humanBones || typeof humanBones !== 'object') {
    errors.push('VRM missing VRMC_vrm.humanoid.humanBones');
  } else {
    humanoidBoneCount = Object.keys(humanBones).length;
    const validSkinNodes = new Set<number>();
    for (const skin of json.skins ?? []) {
      for (const jn of skin.joints) validSkinNodes.add(jn);
    }

    for (const req of VRM_REQUIRED_HUMANOID_BONES) {
      const entry = humanBones[req];
      if (!entry || typeof entry.node !== 'number' || !Number.isInteger(entry.node)) {
        errors.push(`VRM missing required humanoid bone "${req}"`);
      } else if (entry.node < 0 || entry.node >= nodes.length || !validSkinNodes.has(entry.node)) {
        errors.push(`VRM humanoid bone "${req}" node ${entry.node} is not a valid skin joint node`);
      }
    }

    // Check T-pose arm alignment (within 15 deg of +X / -X)
    const lua = humanBones.leftUpperArm?.node;
    const lla = humanBones.leftLowerArm?.node;
    const rua = humanBones.rightUpperArm?.node;
    const rla = humanBones.rightLowerArm?.node;
    if (
      lua !== undefined &&
      lla !== undefined &&
      rua !== undefined &&
      rla !== undefined &&
      lua >= 0 && lla >= 0 && rua >= 0 && rla >= 0
    ) {
      const worldPos = computeGltfNodeWorldPositions(nodes);
      const ldx = worldPos[lla][0] - worldPos[lua][0];
      const ldy = worldPos[lla][1] - worldPos[lua][1];
      const ldz = worldPos[lla][2] - worldPos[lua][2];
      const lLen = Math.hypot(ldx, ldy, ldz);
      const rdx = worldPos[rla][0] - worldPos[rua][0];
      const rdy = worldPos[rla][1] - worldPos[rua][1];
      const rdz = worldPos[rla][2] - worldPos[rua][2];
      const rLen = Math.hypot(rdx, rdy, rdz);
      const minCos = Math.cos((15 * Math.PI) / 180);

      const leftCos = lLen > 1e-6 ? ldx / lLen : 0;
      const rightCos = rLen > 1e-6 ? -rdx / rLen : 0;
      tPosePassed = leftCos >= minCos && rightCos >= minCos;
      if (!tPosePassed) {
        const lDeg = (Math.acos(Math.min(1, Math.max(-1, leftCos))) * 180) / Math.PI;
        const rDeg = (Math.acos(Math.min(1, Math.max(-1, rightCos))) * 180) / Math.PI;
        errors.push(
          `VRM T-pose check failed: arms deviate from ±X by L=${lDeg.toFixed(1)}°, R=${rDeg.toFixed(1)}° (max 15°)`,
        );
      }
    }
  }

  // Expressions validation
  const expressions = vrmExt.expressions as { preset?: Record<string, { morphTargetBinds?: Array<{ node?: number; index?: number }> }> } | undefined;
  const presets = expressions?.preset;
  if (!presets || typeof presets !== 'object') {
    errors.push('VRM missing VRMC_vrm.expressions.preset');
  } else {
    expressionPresetCount = Object.keys(presets).length;
    for (const [presetName, def] of Object.entries(presets)) {
      const binds = def?.morphTargetBinds ?? [];
      for (const bind of binds) {
        const nodeIdx = bind.node;
        const morphIdx = bind.index;
        if (
          typeof nodeIdx !== 'number' ||
          nodeIdx < 0 ||
          nodeIdx >= nodes.length ||
          nodes[nodeIdx].mesh === undefined
        ) {
          errors.push(`VRM expression "${presetName}" bind references invalid mesh node ${String(nodeIdx)}`);
          continue;
        }
        const mesh = meshes[nodes[nodeIdx].mesh!];
        const morphCount = mesh?.primitives?.[0]?.targets?.length ?? 0;
        if (
          typeof morphIdx !== 'number' ||
          !Number.isInteger(morphIdx) ||
          morphIdx < 0 ||
          morphIdx >= morphCount
        ) {
          errors.push(
            `VRM expression "${presetName}" bind morph index ${String(morphIdx)} out of range [0, ${morphCount - 1}]`,
          );
        }
      }
    }
  }

  // MToon material validation
  if (materials.length === 0) {
    errors.push('VRM must contain at least one material');
  } else {
    for (let i = 0; i < materials.length; i++) {
      const matExt = (materials[i] as { extensions?: Record<string, { specVersion?: string }> }).extensions;
      const mtoon = matExt?.VRMC_materials_mtoon;
      if (!mtoon || mtoon.specVersion !== '1.0') {
        errors.push(`VRM material[${i}] missing VRMC_materials_mtoon specVersion "1.0"`);
      } else {
        mtoonMaterialCount += 1;
      }
    }
  }

  // Optional VRMC_springBone 1.0 validation
  const springExt = json.extensions?.VRMC_springBone as
    | {
        specVersion?: string;
        colliders?: Array<{ node?: number }>;
        colliderGroups?: Array<{ name?: string; colliders?: number[] }>;
        springs?: Array<{
          name?: string;
          joints?: Array<{ node?: number; hitRadius?: number; stiffness?: number; dragForce?: number; gravityPower?: number }>;
          colliderGroups?: number[];
        }>;
      }
    | undefined;
  if (springExt) {
    if (!extUsed.includes('VRMC_springBone')) {
      errors.push('VRM has VRMC_springBone extension without listing it in extensionsUsed');
    }
    if (springExt.specVersion !== '1.0') {
      errors.push(`VRM VRMC_springBone specVersion must be "1.0", got "${String(springExt.specVersion)}"`);
    }
    const cols = springExt.colliders ?? [];
    for (let i = 0; i < cols.length; i++) {
      const n = cols[i]?.node;
      if (typeof n !== 'number' || !Number.isInteger(n) || n < 0 || n >= nodes.length) {
        errors.push(`VRM springBone collider[${i}] has invalid node index ${String(n)}`);
      }
    }
    const groups = springExt.colliderGroups ?? [];
    for (let i = 0; i < groups.length; i++) {
      for (const ci of groups[i]?.colliders ?? []) {
        if (!Number.isInteger(ci) || ci < 0 || ci >= cols.length) {
          errors.push(`VRM springBone colliderGroup[${i}] references invalid collider ${String(ci)}`);
        }
      }
    }
    const springs = springExt.springs ?? [];
    springChainCount = springs.length;
    for (let i = 0; i < springs.length; i++) {
      const sp = springs[i];
      const joints = sp?.joints ?? [];
      if (joints.length < 2) {
        errors.push(`VRM springBone spring[${i}] "${sp?.name ?? ''}" must have >= 2 joints`);
      }
      for (let j = 0; j < joints.length; j++) {
        const sj = joints[j];
        if (typeof sj?.node !== 'number' || !Number.isInteger(sj.node) || sj.node < 0 || sj.node >= nodes.length) {
          errors.push(`VRM springBone spring[${i}].joints[${j}] invalid node ${String(sj?.node)}`);
        }
        if (
          !Number.isFinite(sj?.hitRadius ?? NaN) ||
          !Number.isFinite(sj?.stiffness ?? NaN) ||
          !Number.isFinite(sj?.dragForce ?? NaN) ||
          !Number.isFinite(sj?.gravityPower ?? NaN)
        ) {
          errors.push(`VRM springBone spring[${i}].joints[${j}] contains non-finite physics value`);
        }
      }
      for (const gi of sp?.colliderGroups ?? []) {
        if (!Number.isInteger(gi) || gi < 0 || gi >= groups.length) {
          errors.push(`VRM springBone spring[${i}] references invalid colliderGroup ${String(gi)}`);
        }
      }
    }
  }

  // Optional VRMC_node_constraint 1.0 validation
  for (let i = 0; i < nodes.length; i++) {
    const nc = (nodes[i] as { extensions?: Record<string, { specVersion?: string; constraint?: { roll?: { source?: number; rollAxis?: string; weight?: number } } }> }).extensions?.VRMC_node_constraint;
    if (!nc) continue;
    nodeConstraintCount += 1;
    if (!extUsed.includes('VRMC_node_constraint')) {
      errors.push(`VRM node[${i}] uses VRMC_node_constraint without listing it in extensionsUsed`);
    }
    if (nc.specVersion !== '1.0') {
      errors.push(`VRM node[${i}] VRMC_node_constraint specVersion must be "1.0"`);
    }
    const roll = nc.constraint?.roll;
    if (roll) {
      if (typeof roll.source !== 'number' || !Number.isInteger(roll.source) || roll.source < 0 || roll.source >= nodes.length) {
        errors.push(`VRM node[${i}] roll constraint has invalid source node ${String(roll.source)}`);
      }
      if (roll.rollAxis !== 'X' && roll.rollAxis !== 'Y' && roll.rollAxis !== 'Z') {
        errors.push(`VRM node[${i}] roll constraint has invalid rollAxis "${String(roll.rollAxis)}"`);
      }
      if (typeof roll.weight !== 'number' || !Number.isFinite(roll.weight) || roll.weight < 0 || roll.weight > 1) {
        errors.push(`VRM node[${i}] roll constraint weight out of [0,1]: ${String(roll.weight)}`);
      }
    }
  }

  return {
    ...glbResult,
    ok: errors.length === 0,
    errors,
    vrmSpecVersion,
    humanoidBoneCount,
    expressionPresetCount,
    mtoonMaterialCount,
    springChainCount,
    nodeConstraintCount,
    tPosePassed,
  };
}
