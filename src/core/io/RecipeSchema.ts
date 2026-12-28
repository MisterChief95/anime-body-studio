import {
  BOTTOM_STYLES,
  HAIR_PRESETS,
  HAIR_PROFILES,
  HAIR_TIP_MODES,
  OCCLUSION_MODES,
  OUTFIT_PRESETS,
  SOCK_STYLES,
  STANDARD_EXPRESSION_NAMES,
  TOP_STYLES,
  type AnatomyParams,
  type BottomStyle,
  type CharacterRecipe,
  type ClothingParams,
  type ExportSettings,
  type ExpressionPreviewName,
  type EyeGazeParams,
  type FaceParams,
  type FaceShapeParams,
  type HairParams,
  type HairPresetId,
  type HairProfileType,
  type HairTipMode,
  type MaterialPalette,
  type OcclusionMode,
  type OutfitPresetId,
  type PoseIkState,
  type PosePreviewState,
  type ProportionParams,
  type SculptParams,
  type SockStyle,
  type SparseSculptDelta,
  type SymmetrySettings,
  type TopStyle,
  type Vec3Tuple,
} from '../types.ts';

export const RECIPE_SCHEMA_VERSION = 2 as const;

export const PROPORTION_BOUNDS = {
  height: { min: 0.75, max: 1.25 },
  legLength: { min: 0.75, max: 1.35 },
  shoulderWidth: { min: 0.75, max: 1.30 },
  hipWidth: { min: 0.75, max: 1.35 },
  headScale: { min: 0.80, max: 1.30 },
} as const;

export const FACE_SHAPE_BOUNDS = {
  jawWidth: { min: -1, max: 1 },
  chinLength: { min: -1, max: 1 },
  cheekFullness: { min: -1, max: 1 },
  eyeSize: { min: -1, max: 1 },
  eyeSpacing: { min: -1, max: 1 },
  eyeHeight: { min: -1, max: 1 },
  noseBridge: { min: -1, max: 1 },
  mouthWidth: { min: -1, max: 1 },
} as const;

export const EYE_PIVOT_BOUNDS = {
  min: -0.05,
  max: 0.05,
} as const;

export const EYE_GAZE_BOUNDS = {
  yaw: { min: -25, max: 25 },
  pitch: { min: -20, max: 20 },
} as const;

export const MATERIAL_RAMP_BOUNDS = {
  shadeShift: { min: -0.5, max: 0.5 },
  shadeToony: { min: 0, max: 1 },
  rimIntensity: { min: 0, max: 1 },
  faceNormalTransfer: { min: 0, max: 1 },
} as const;

export const HAIR_BOUNDS = {
  length: { min: 0.4, max: 2.0 },
  volume: { min: 0.5, max: 1.8 },
  bangsLength: { min: 0.3, max: 1.6 },
  strandWidth: { min: 0.5, max: 1.8 },
  strandCount: { min: 8, max: 48 },
  scalpOffset: { min: 0.002, max: 0.025 },
  tieHeight: { min: -1.0, max: 1.0 },
  tieSpread: { min: 0.3, max: 1.6 },
  braidSegments: { min: 6, max: 24 },
  bunSize: { min: 0.5, max: 1.6 },
  tensionRidges: { min: 0.0, max: 1.0 },
} as const;

export const ANATOMY_BOUNDS = {
  bustSize: { min: -1, max: 1.5 },
  bustLift: { min: -1, max: 1 },
  bustSpacing: { min: -1, max: 1 },
  underbustCrease: { min: 0, max: 1 },
  waistTaper: { min: -1, max: 1 },
  gluteVolume: { min: -1, max: 1 },
  thighFullness: { min: -1, max: 1 },
  calfDefinition: { min: -1, max: 1 },
  upperArmTone: { min: -1, max: 1 },
  forearmTone: { min: -1, max: 1 },
} as const;

export function createDefaultAnatomyParams(): AnatomyParams {
  return {
    bustSize: 0,
    bustLift: 0,
    bustSpacing: 0,
    underbustCrease: 0.5,
    waistTaper: 0,
    gluteVolume: 0,
    thighFullness: 0,
    calfDefinition: 0,
    upperArmTone: 0,
    forearmTone: 0,
  };
}

export function createDefaultSymmetrySettings(): SymmetrySettings {
  return {
    body: true,
    face: true,
    hair: true,
    clothing: true,
  };
}

export function createDefaultSculptParams(): SculptParams {
  return { deltas: [] };
}

export function createDefaultPoseIkState(): PoseIkState {
  return {
    enabled: false,
    handLTarget: [0.42, 1.05, 0.25],
    handRTarget: [-0.42, 1.05, 0.25],
    eyeAimEnabled: false,
    eyeAimTarget: [0, 1.65, 1.0],
  };
}

export const CLOTHING_BOUNDS = {
  skirtLength: { min: 0.20, max: 0.85 },
  skirtFlare: { min: 0.05, max: 0.55 },
  pleatCount: { min: 0, max: 28 },
  pleatDepth: { min: 0.0, max: 0.03 },
  fabricOffset: { min: 0.003, max: 0.020 },
} as const;

export function createDefaultClothingParams(): ClothingParams {
  return {
    outfitPreset: 'none',
    top: 'none',
    bottom: 'none',
    socks: 'none',
    occlusionMode: 'modular_body',
    repackUvAtlas: false,
    skirtLength: 0.36,
    skirtFlare: 0.16,
    pleatCount: 16,
    pleatDepth: 0.014,
    fabricOffset: 0.006,
    topColor: '#F2F4F8',
    bottomColor: '#2F3B5C',
  };
}

export function applyOutfitPresetToClothing(
  preset: OutfitPresetId,
  current: ClothingParams,
): ClothingParams {
  const base: ClothingParams = { ...current, outfitPreset: preset };
  switch (preset) {
    case 'school_uniform':
      return {
        ...base,
        top: 'shirt',
        bottom: 'pleated_skirt',
        socks: 'knee_socks',
        topColor: '#F2F4F8',
        bottomColor: '#2F3B5C',
      };
    case 'casual_tee_pants':
      return {
        ...base,
        top: 'shirt',
        bottom: 'pants',
        socks: 'ankle_socks',
        topColor: '#EAE6F2',
        bottomColor: '#3C4A63',
      };
    case 'athletic':
      return {
        ...base,
        top: 'cropped_top',
        bottom: 'flare_skirt',
        socks: 'ankle_socks',
        topColor: '#E85A71',
        bottomColor: '#272C3D',
      };
    case 'none':
    default:
      return {
        ...base,
        top: 'none',
        bottom: 'none',
        socks: 'none',
      };
  }
}

export function createDefaultHairParams(): HairParams {
  return {
    preset: 'none',
    profile: 'vfold',
    tipMode: 'pointed',
    length: 1.0,
    volume: 1.0,
    bangsLength: 1.0,
    strandWidth: 1.0,
    strandCount: 20,
    scalpOffset: 0.008,
    mirrorSymmetry: true,
    tieHeight: 0.2,
    tieSpread: 1.0,
    braidSegments: 12,
    bunSize: 1.0,
    tensionRidges: 0.45,
  };
}

export const EXPRESSION_PREVIEW_PRESETS: readonly ExpressionPreviewName[] = [
  'none',
  'blink',
  ...STANDARD_EXPRESSION_NAMES,
];

export const DEFAULT_ANIME_PALETTE: MaterialPalette = {
  skinBase: '#FFE6D8',
  skinShadow: '#E6B2A2',
  outlineColor: '#2A1E24',
  eyeColor: '#3B6FD8',
  hairColor: '#3A4668',
  lipColor: '#E28C8A',
  browColor: '#3B2D32',
  rimColor: '#FFF8F5',
  shadeShift: 0.04,
  shadeToony: 0.85,
  rimIntensity: 0.28,
  faceNormalTransfer: 0.75,
};

export function createDefaultFaceParams(
  eyePivotOffset: Vec3Tuple = [0, 0, -0.014],
): FaceParams {
  const clampPivot = (v: number): number =>
    Math.min(EYE_PIVOT_BOUNDS.max, Math.max(EYE_PIVOT_BOUNDS.min, v));
  return {
    shape: {
      jawWidth: 0,
      chinLength: 0,
      cheekFullness: 0,
      eyeSize: 0,
      eyeSpacing: 0,
      eyeHeight: 0,
      noseBridge: 0,
      mouthWidth: 0,
    },
    eyePivotOffset: [
      clampPivot(eyePivotOffset[0]),
      clampPivot(eyePivotOffset[1]),
      clampPivot(eyePivotOffset[2]),
    ],
    eyeGaze: {
      yaw: 0,
      pitch: 0,
    },
    expression: {
      preset: 'none',
      weight: 1.0,
    },
  };
}

export interface RecipeArchetypeMeta {
  id: string;
  version: string;
  topologyHash: string;
  tagsHash: string;
  eyePivotOffset: Vec3Tuple;
}

const HEX_COLOR_RE = /^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function assertNonEmptyString(value: unknown, field: string): string {
  if (typeof value !== 'string' || value.length === 0) {
    throw new Error(`Invalid recipe field "${field}": expected non-empty string`);
  }
  return value;
}

function assertHexColor(value: unknown, field: string): string {
  if (typeof value !== 'string' || !HEX_COLOR_RE.test(value)) {
    throw new Error(`Invalid recipe color "${field}": expected #RGB, #RRGGBB, or #RRGGBBAA`);
  }
  return value;
}

function assertBoolean(value: unknown, field: string): boolean {
  if (typeof value !== 'boolean') {
    throw new Error(`Invalid recipe field "${field}": expected boolean`);
  }
  return value;
}

function assertBoundedNumber(
  value: unknown,
  field: string,
  min: number,
  max: number,
): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new Error(`Invalid recipe field "${field}": expected finite number`);
  }
  const fVal = Math.fround(value);
  const fMin = Math.fround(min);
  const fMax = Math.fround(max);
  if (fVal < fMin || fVal > fMax) {
    throw new Error(
      `Recipe field "${field}" (${value}) out of bounds [${min}, ${max}]`,
    );
  }
  return value;
}

function assertVec3Tuple(value: unknown, field: string): Vec3Tuple {
  if (!Array.isArray(value) || value.length !== 3) {
    throw new Error(`Invalid recipe field "${field}": expected [x, y, z] tuple`);
  }
  const x = value[0];
  const y = value[1];
  const z = value[2];
  if (
    typeof x !== 'number' || !Number.isFinite(x) ||
    typeof y !== 'number' || !Number.isFinite(y) ||
    typeof z !== 'number' || !Number.isFinite(z)
  ) {
    throw new Error(`Invalid recipe field "${field}": tuple elements must be finite numbers`);
  }
  return [x, y, z];
}

export function createDefaultRecipe(archetypeMeta: RecipeArchetypeMeta): CharacterRecipe {
  const id = assertNonEmptyString(archetypeMeta.id, 'archetypeMeta.id');
  const version = assertNonEmptyString(archetypeMeta.version, 'archetypeMeta.version');
  const topologyHash = assertNonEmptyString(
    archetypeMeta.topologyHash,
    'archetypeMeta.topologyHash',
  );
  const tagsHash = assertNonEmptyString(archetypeMeta.tagsHash, 'archetypeMeta.tagsHash');
  const eyePivotOffset = assertVec3Tuple(
    archetypeMeta.eyePivotOffset,
    'archetypeMeta.eyePivotOffset',
  );

  return {
    schemaVersion: RECIPE_SCHEMA_VERSION,
    archetype: {
      id,
      version,
      topologyHash,
      tagsHash,
      eyePivotOffset,
    },
    proportions: {
      height: 1.0,
      legLength: 1.0,
      shoulderWidth: 1.0,
      hipWidth: 1.0,
      headScale: 1.0,
    },
    anatomy: createDefaultAnatomyParams(),
    face: createDefaultFaceParams(eyePivotOffset),
    hair: createDefaultHairParams(),
    clothing: createDefaultClothingParams(),
    symmetry: createDefaultSymmetrySettings(),
    sculpt: createDefaultSculptParams(),
    subdivLevel: 0,
    materials: { ...DEFAULT_ANIME_PALETTE },
    pose: {
      enabled: false,
      skinningMode: 'lbs',
      clipName: 'idle',
      timeSec: 0,
      ik: createDefaultPoseIkState(),
    },
    export: {
      outlinePacking: 'texcoord',
      flipOutlineV: false,
      bakeTPose: false,
      embedControlRigMeta: true,
      includeSpringBones: true,
      includeTwistConstraints: true,
    },
  };
}

/**
 * Re-targets a recipe saved for another base mesh. Sculpt deltas index vertices of
 * the original topology, so they are dropped. Mutates `recipe`.
 */
export function rebindRecipeToArchetype(
  recipe: CharacterRecipe,
  archetype: CharacterRecipe['archetype'],
): void {
  recipe.archetype = { ...archetype, eyePivotOffset: [...archetype.eyePivotOffset] };
  recipe.sculpt.deltas = [];
}

export function cloneRecipe(recipe: CharacterRecipe): CharacterRecipe {
  return {
    schemaVersion: recipe.schemaVersion,
    archetype: {
      id: recipe.archetype.id,
      version: recipe.archetype.version,
      topologyHash: recipe.archetype.topologyHash,
      tagsHash: recipe.archetype.tagsHash,
      eyePivotOffset: [
        recipe.archetype.eyePivotOffset[0],
        recipe.archetype.eyePivotOffset[1],
        recipe.archetype.eyePivotOffset[2],
      ],
    },
    proportions: {
      height: recipe.proportions.height,
      legLength: recipe.proportions.legLength,
      shoulderWidth: recipe.proportions.shoulderWidth,
      hipWidth: recipe.proportions.hipWidth,
      headScale: recipe.proportions.headScale,
    },
    anatomy: {
      bustSize: recipe.anatomy.bustSize,
      bustLift: recipe.anatomy.bustLift,
      bustSpacing: recipe.anatomy.bustSpacing,
      underbustCrease: recipe.anatomy.underbustCrease,
      waistTaper: recipe.anatomy.waistTaper,
      gluteVolume: recipe.anatomy.gluteVolume,
      thighFullness: recipe.anatomy.thighFullness,
      calfDefinition: recipe.anatomy.calfDefinition,
      upperArmTone: recipe.anatomy.upperArmTone,
      forearmTone: recipe.anatomy.forearmTone,
    },
    face: {
      shape: {
        jawWidth: recipe.face.shape.jawWidth,
        chinLength: recipe.face.shape.chinLength,
        cheekFullness: recipe.face.shape.cheekFullness,
        eyeSize: recipe.face.shape.eyeSize,
        eyeSpacing: recipe.face.shape.eyeSpacing,
        eyeHeight: recipe.face.shape.eyeHeight,
        noseBridge: recipe.face.shape.noseBridge,
        mouthWidth: recipe.face.shape.mouthWidth,
      },
      eyePivotOffset: [
        recipe.face.eyePivotOffset[0],
        recipe.face.eyePivotOffset[1],
        recipe.face.eyePivotOffset[2],
      ],
      eyeGaze: {
        yaw: recipe.face.eyeGaze.yaw,
        pitch: recipe.face.eyeGaze.pitch,
      },
      expression: {
        preset: recipe.face.expression.preset,
        weight: recipe.face.expression.weight,
      },
    },
    hair: {
      preset: recipe.hair.preset,
      profile: recipe.hair.profile,
      tipMode: recipe.hair.tipMode,
      length: recipe.hair.length,
      volume: recipe.hair.volume,
      bangsLength: recipe.hair.bangsLength,
      strandWidth: recipe.hair.strandWidth,
      strandCount: recipe.hair.strandCount,
      scalpOffset: recipe.hair.scalpOffset,
      mirrorSymmetry: recipe.hair.mirrorSymmetry,
      tieHeight: recipe.hair.tieHeight,
      tieSpread: recipe.hair.tieSpread,
      braidSegments: recipe.hair.braidSegments,
      bunSize: recipe.hair.bunSize,
      tensionRidges: recipe.hair.tensionRidges,
    },
    clothing: {
      outfitPreset: recipe.clothing.outfitPreset,
      top: recipe.clothing.top,
      bottom: recipe.clothing.bottom,
      socks: recipe.clothing.socks,
      occlusionMode: recipe.clothing.occlusionMode,
      repackUvAtlas: recipe.clothing.repackUvAtlas,
      skirtLength: recipe.clothing.skirtLength,
      skirtFlare: recipe.clothing.skirtFlare,
      pleatCount: recipe.clothing.pleatCount,
      pleatDepth: recipe.clothing.pleatDepth,
      fabricOffset: recipe.clothing.fabricOffset,
      topColor: recipe.clothing.topColor,
      bottomColor: recipe.clothing.bottomColor,
    },
    symmetry: {
      body: recipe.symmetry.body,
      face: recipe.symmetry.face,
      hair: recipe.symmetry.hair,
      clothing: recipe.symmetry.clothing,
    },
    sculpt: {
      deltas: recipe.sculpt.deltas.map((d) => [d[0], d[1], d[2], d[3]] as SparseSculptDelta),
    },
    subdivLevel: recipe.subdivLevel,
    materials: {
      skinBase: recipe.materials.skinBase,
      skinShadow: recipe.materials.skinShadow,
      outlineColor: recipe.materials.outlineColor,
      eyeColor: recipe.materials.eyeColor,
      hairColor: recipe.materials.hairColor,
      lipColor: recipe.materials.lipColor,
      browColor: recipe.materials.browColor,
      rimColor: recipe.materials.rimColor,
      shadeShift: recipe.materials.shadeShift,
      shadeToony: recipe.materials.shadeToony,
      rimIntensity: recipe.materials.rimIntensity,
      faceNormalTransfer: recipe.materials.faceNormalTransfer,
    },
    pose: {
      enabled: recipe.pose.enabled,
      skinningMode: recipe.pose.skinningMode,
      clipName: recipe.pose.clipName,
      timeSec: recipe.pose.timeSec,
      ik: recipe.pose.ik
        ? {
            enabled: recipe.pose.ik.enabled,
            handLTarget: [...recipe.pose.ik.handLTarget],
            handRTarget: [...recipe.pose.ik.handRTarget],
            eyeAimEnabled: recipe.pose.ik.eyeAimEnabled,
            eyeAimTarget: [...recipe.pose.ik.eyeAimTarget],
          }
        : createDefaultPoseIkState(),
    },
    export: {
      outlinePacking: recipe.export.outlinePacking,
      flipOutlineV: recipe.export.flipOutlineV,
      bakeTPose: recipe.export.bakeTPose,
      embedControlRigMeta: recipe.export.embedControlRigMeta,
      includeSpringBones: recipe.export.includeSpringBones ?? true,
      includeTwistConstraints: recipe.export.includeTwistConstraints ?? true,
    },
  };
}

export function validateRecipe(value: unknown): CharacterRecipe {
  if (!isRecord(value)) {
    throw new Error('Invalid recipe: expected JSON object');
  }
  if (value.schemaVersion !== RECIPE_SCHEMA_VERSION) {
    throw new Error(
      `Unsupported recipe schemaVersion: expected ${RECIPE_SCHEMA_VERSION}, got ${String(value.schemaVersion)}`,
    );
  }

  if (!isRecord(value.archetype)) {
    throw new Error('Invalid recipe field "archetype": expected object');
  }
  const archetype = {
    id: assertNonEmptyString(value.archetype.id, 'archetype.id'),
    version: assertNonEmptyString(value.archetype.version, 'archetype.version'),
    topologyHash: assertNonEmptyString(
      value.archetype.topologyHash,
      'archetype.topologyHash',
    ),
    tagsHash: assertNonEmptyString(value.archetype.tagsHash, 'archetype.tagsHash'),
    eyePivotOffset: assertVec3Tuple(
      value.archetype.eyePivotOffset,
      'archetype.eyePivotOffset',
    ),
  };

  if (!isRecord(value.proportions)) {
    throw new Error('Invalid recipe field "proportions": expected object');
  }
  const proportions: ProportionParams = {
    height: assertBoundedNumber(
      value.proportions.height,
      'proportions.height',
      PROPORTION_BOUNDS.height.min,
      PROPORTION_BOUNDS.height.max,
    ),
    legLength: assertBoundedNumber(
      value.proportions.legLength,
      'proportions.legLength',
      PROPORTION_BOUNDS.legLength.min,
      PROPORTION_BOUNDS.legLength.max,
    ),
    shoulderWidth: assertBoundedNumber(
      value.proportions.shoulderWidth,
      'proportions.shoulderWidth',
      PROPORTION_BOUNDS.shoulderWidth.min,
      PROPORTION_BOUNDS.shoulderWidth.max,
    ),
    hipWidth: assertBoundedNumber(
      value.proportions.hipWidth,
      'proportions.hipWidth',
      PROPORTION_BOUNDS.hipWidth.min,
      PROPORTION_BOUNDS.hipWidth.max,
    ),
    headScale: assertBoundedNumber(
      value.proportions.headScale,
      'proportions.headScale',
      PROPORTION_BOUNDS.headScale.min,
      PROPORTION_BOUNDS.headScale.max,
    ),
  };

  // Backward-compatible anatomy section (defaults if omitted)
  let anatomy: AnatomyParams;
  if (value.anatomy === undefined) {
    anatomy = createDefaultAnatomyParams();
  } else {
    if (!isRecord(value.anatomy)) {
      throw new Error('Invalid recipe field "anatomy": expected object');
    }
    const dAnat = createDefaultAnatomyParams();
    anatomy = {
      bustSize: assertBoundedNumber(value.anatomy.bustSize ?? dAnat.bustSize, 'anatomy.bustSize', ANATOMY_BOUNDS.bustSize.min, ANATOMY_BOUNDS.bustSize.max),
      bustLift: assertBoundedNumber(value.anatomy.bustLift ?? dAnat.bustLift, 'anatomy.bustLift', ANATOMY_BOUNDS.bustLift.min, ANATOMY_BOUNDS.bustLift.max),
      bustSpacing: assertBoundedNumber(value.anatomy.bustSpacing ?? dAnat.bustSpacing, 'anatomy.bustSpacing', ANATOMY_BOUNDS.bustSpacing.min, ANATOMY_BOUNDS.bustSpacing.max),
      underbustCrease: assertBoundedNumber(value.anatomy.underbustCrease ?? dAnat.underbustCrease, 'anatomy.underbustCrease', ANATOMY_BOUNDS.underbustCrease.min, ANATOMY_BOUNDS.underbustCrease.max),
      waistTaper: assertBoundedNumber(value.anatomy.waistTaper ?? dAnat.waistTaper, 'anatomy.waistTaper', ANATOMY_BOUNDS.waistTaper.min, ANATOMY_BOUNDS.waistTaper.max),
      gluteVolume: assertBoundedNumber(value.anatomy.gluteVolume ?? dAnat.gluteVolume, 'anatomy.gluteVolume', ANATOMY_BOUNDS.gluteVolume.min, ANATOMY_BOUNDS.gluteVolume.max),
      thighFullness: assertBoundedNumber(value.anatomy.thighFullness ?? dAnat.thighFullness, 'anatomy.thighFullness', ANATOMY_BOUNDS.thighFullness.min, ANATOMY_BOUNDS.thighFullness.max),
      calfDefinition: assertBoundedNumber(value.anatomy.calfDefinition ?? dAnat.calfDefinition, 'anatomy.calfDefinition', ANATOMY_BOUNDS.calfDefinition.min, ANATOMY_BOUNDS.calfDefinition.max),
      upperArmTone: assertBoundedNumber(value.anatomy.upperArmTone ?? dAnat.upperArmTone, 'anatomy.upperArmTone', ANATOMY_BOUNDS.upperArmTone.min, ANATOMY_BOUNDS.upperArmTone.max),
      forearmTone: assertBoundedNumber(value.anatomy.forearmTone ?? dAnat.forearmTone, 'anatomy.forearmTone', ANATOMY_BOUNDS.forearmTone.min, ANATOMY_BOUNDS.forearmTone.max),
    };
  }

  // Backward-compatible face section (defaults populated if omitted in M1 v2 JSON)
  let face: FaceParams;
  if (value.face === undefined) {
    face = createDefaultFaceParams(archetype.eyePivotOffset);
  } else {
    if (!isRecord(value.face)) {
      throw new Error('Invalid recipe field "face": expected object');
    }
    const defaultFace = createDefaultFaceParams(archetype.eyePivotOffset);
    let shape: FaceShapeParams;
    if (value.face.shape === undefined) {
      shape = defaultFace.shape;
    } else {
      if (!isRecord(value.face.shape)) {
        throw new Error('Invalid recipe field "face.shape": expected object');
      }
      shape = {
        jawWidth: assertBoundedNumber(
          value.face.shape.jawWidth ?? 0,
          'face.shape.jawWidth',
          FACE_SHAPE_BOUNDS.jawWidth.min,
          FACE_SHAPE_BOUNDS.jawWidth.max,
        ),
        chinLength: assertBoundedNumber(
          value.face.shape.chinLength ?? 0,
          'face.shape.chinLength',
          FACE_SHAPE_BOUNDS.chinLength.min,
          FACE_SHAPE_BOUNDS.chinLength.max,
        ),
        cheekFullness: assertBoundedNumber(
          value.face.shape.cheekFullness ?? 0,
          'face.shape.cheekFullness',
          FACE_SHAPE_BOUNDS.cheekFullness.min,
          FACE_SHAPE_BOUNDS.cheekFullness.max,
        ),
        eyeSize: assertBoundedNumber(
          value.face.shape.eyeSize ?? 0,
          'face.shape.eyeSize',
          FACE_SHAPE_BOUNDS.eyeSize.min,
          FACE_SHAPE_BOUNDS.eyeSize.max,
        ),
        eyeSpacing: assertBoundedNumber(
          value.face.shape.eyeSpacing ?? 0,
          'face.shape.eyeSpacing',
          FACE_SHAPE_BOUNDS.eyeSpacing.min,
          FACE_SHAPE_BOUNDS.eyeSpacing.max,
        ),
        eyeHeight: assertBoundedNumber(
          value.face.shape.eyeHeight ?? 0,
          'face.shape.eyeHeight',
          FACE_SHAPE_BOUNDS.eyeHeight.min,
          FACE_SHAPE_BOUNDS.eyeHeight.max,
        ),
        noseBridge: assertBoundedNumber(
          value.face.shape.noseBridge ?? 0,
          'face.shape.noseBridge',
          FACE_SHAPE_BOUNDS.noseBridge.min,
          FACE_SHAPE_BOUNDS.noseBridge.max,
        ),
        mouthWidth: assertBoundedNumber(
          value.face.shape.mouthWidth ?? 0,
          'face.shape.mouthWidth',
          FACE_SHAPE_BOUNDS.mouthWidth.min,
          FACE_SHAPE_BOUNDS.mouthWidth.max,
        ),
      };
    }

    let eyePivotOffset: Vec3Tuple;
    if (value.face.eyePivotOffset === undefined) {
      eyePivotOffset = defaultFace.eyePivotOffset;
    } else {
      const rawPivot = assertVec3Tuple(value.face.eyePivotOffset, 'face.eyePivotOffset');
      eyePivotOffset = [
        assertBoundedNumber(rawPivot[0], 'face.eyePivotOffset[0]', EYE_PIVOT_BOUNDS.min, EYE_PIVOT_BOUNDS.max),
        assertBoundedNumber(rawPivot[1], 'face.eyePivotOffset[1]', EYE_PIVOT_BOUNDS.min, EYE_PIVOT_BOUNDS.max),
        assertBoundedNumber(rawPivot[2], 'face.eyePivotOffset[2]', EYE_PIVOT_BOUNDS.min, EYE_PIVOT_BOUNDS.max),
      ];
    }

    let eyeGaze: EyeGazeParams;
    if (value.face.eyeGaze === undefined) {
      eyeGaze = defaultFace.eyeGaze;
    } else {
      if (!isRecord(value.face.eyeGaze)) {
        throw new Error('Invalid recipe field "face.eyeGaze": expected object');
      }
      eyeGaze = {
        yaw: assertBoundedNumber(
          value.face.eyeGaze.yaw ?? 0,
          'face.eyeGaze.yaw',
          EYE_GAZE_BOUNDS.yaw.min,
          EYE_GAZE_BOUNDS.yaw.max,
        ),
        pitch: assertBoundedNumber(
          value.face.eyeGaze.pitch ?? 0,
          'face.eyeGaze.pitch',
          EYE_GAZE_BOUNDS.pitch.min,
          EYE_GAZE_BOUNDS.pitch.max,
        ),
      };
    }

    let expression = defaultFace.expression;
    if (value.face.expression !== undefined) {
      if (!isRecord(value.face.expression)) {
        throw new Error('Invalid recipe field "face.expression": expected object');
      }
      const preset = value.face.expression.preset ?? 'none';
      if (
        typeof preset !== 'string' ||
        !EXPRESSION_PREVIEW_PRESETS.includes(preset as ExpressionPreviewName)
      ) {
        throw new Error(`Invalid recipe field "face.expression.preset": got ${String(preset)}`);
      }
      const weight = assertBoundedNumber(
        value.face.expression.weight ?? 1.0,
        'face.expression.weight',
        0,
        1,
      );
      expression = {
        preset: preset as ExpressionPreviewName,
        weight,
      };
    }

    face = { shape, eyePivotOffset, eyeGaze, expression };
  }

  // Backward-compatible hair section (defaults to preset: 'none' if omitted)
  let hair: HairParams;
  if (value.hair === undefined) {
    hair = createDefaultHairParams();
  } else {
    if (!isRecord(value.hair)) {
      throw new Error('Invalid recipe field "hair": expected object');
    }
    const dHair = createDefaultHairParams();
    const preset = value.hair.preset ?? dHair.preset;
    if (typeof preset !== 'string' || !HAIR_PRESETS.includes(preset as HairPresetId)) {
      throw new Error(`Invalid recipe field "hair.preset": got ${String(preset)}`);
    }
    const profile = value.hair.profile ?? dHair.profile;
    if (typeof profile !== 'string' || !HAIR_PROFILES.includes(profile as HairProfileType)) {
      throw new Error(`Invalid recipe field "hair.profile": got ${String(profile)}`);
    }
    const tipMode = value.hair.tipMode ?? dHair.tipMode;
    if (typeof tipMode !== 'string' || !HAIR_TIP_MODES.includes(tipMode as HairTipMode)) {
      throw new Error(`Invalid recipe field "hair.tipMode": got ${String(tipMode)}`);
    }
    const strandCountRaw = value.hair.strandCount ?? dHair.strandCount;
    if (
      typeof strandCountRaw !== 'number' ||
      !Number.isInteger(strandCountRaw) ||
      strandCountRaw < HAIR_BOUNDS.strandCount.min ||
      strandCountRaw > HAIR_BOUNDS.strandCount.max
    ) {
      throw new Error(
        `Invalid recipe field "hair.strandCount": expected integer in [${HAIR_BOUNDS.strandCount.min}, ${HAIR_BOUNDS.strandCount.max}], got ${String(strandCountRaw)}`,
      );
    }
    hair = {
      preset: preset as HairPresetId,
      profile: profile as HairProfileType,
      tipMode: tipMode as HairTipMode,
      length: assertBoundedNumber(
        value.hair.length ?? dHair.length,
        'hair.length',
        HAIR_BOUNDS.length.min,
        HAIR_BOUNDS.length.max,
      ),
      volume: assertBoundedNumber(
        value.hair.volume ?? dHair.volume,
        'hair.volume',
        HAIR_BOUNDS.volume.min,
        HAIR_BOUNDS.volume.max,
      ),
      bangsLength: assertBoundedNumber(
        value.hair.bangsLength ?? dHair.bangsLength,
        'hair.bangsLength',
        HAIR_BOUNDS.bangsLength.min,
        HAIR_BOUNDS.bangsLength.max,
      ),
      strandWidth: assertBoundedNumber(
        value.hair.strandWidth ?? dHair.strandWidth,
        'hair.strandWidth',
        HAIR_BOUNDS.strandWidth.min,
        HAIR_BOUNDS.strandWidth.max,
      ),
      strandCount: strandCountRaw,
      scalpOffset: assertBoundedNumber(
        value.hair.scalpOffset ?? dHair.scalpOffset,
        'hair.scalpOffset',
        HAIR_BOUNDS.scalpOffset.min,
        HAIR_BOUNDS.scalpOffset.max,
      ),
      mirrorSymmetry:
        value.hair.mirrorSymmetry === undefined
          ? dHair.mirrorSymmetry
          : assertBoolean(value.hair.mirrorSymmetry, 'hair.mirrorSymmetry'),
      tieHeight: assertBoundedNumber(
        value.hair.tieHeight ?? dHair.tieHeight,
        'hair.tieHeight',
        HAIR_BOUNDS.tieHeight.min,
        HAIR_BOUNDS.tieHeight.max,
      ),
      tieSpread: assertBoundedNumber(
        value.hair.tieSpread ?? dHair.tieSpread,
        'hair.tieSpread',
        HAIR_BOUNDS.tieSpread.min,
        HAIR_BOUNDS.tieSpread.max,
      ),
      braidSegments: (() => {
        const raw = value.hair.braidSegments ?? dHair.braidSegments;
        if (
          typeof raw !== 'number' ||
          !Number.isInteger(raw) ||
          raw < HAIR_BOUNDS.braidSegments.min ||
          raw > HAIR_BOUNDS.braidSegments.max
        ) {
          throw new Error(
            `Invalid recipe field "hair.braidSegments": expected integer in [${HAIR_BOUNDS.braidSegments.min}, ${HAIR_BOUNDS.braidSegments.max}], got ${String(raw)}`,
          );
        }
        return raw;
      })(),
      bunSize: assertBoundedNumber(
        value.hair.bunSize ?? dHair.bunSize,
        'hair.bunSize',
        HAIR_BOUNDS.bunSize.min,
        HAIR_BOUNDS.bunSize.max,
      ),
      tensionRidges: assertBoundedNumber(
        value.hair.tensionRidges ?? dHair.tensionRidges,
        'hair.tensionRidges',
        HAIR_BOUNDS.tensionRidges.min,
        HAIR_BOUNDS.tensionRidges.max,
      ),
    };
  }

  // Backward-compatible clothing section (defaults to preset: 'none' if omitted)
  let clothing: ClothingParams;
  if (value.clothing === undefined) {
    clothing = createDefaultClothingParams();
  } else {
    if (!isRecord(value.clothing)) {
      throw new Error('Invalid recipe field "clothing": expected object');
    }
    const dc = createDefaultClothingParams();
    const outfitPreset = value.clothing.outfitPreset ?? dc.outfitPreset;
    if (typeof outfitPreset !== 'string' || !OUTFIT_PRESETS.includes(outfitPreset as OutfitPresetId)) {
      throw new Error(`Invalid recipe field "clothing.outfitPreset": got ${String(outfitPreset)}`);
    }
    const top = value.clothing.top ?? dc.top;
    if (typeof top !== 'string' || !TOP_STYLES.includes(top as TopStyle)) {
      throw new Error(`Invalid recipe field "clothing.top": got ${String(top)}`);
    }
    const bottom = value.clothing.bottom ?? dc.bottom;
    if (typeof bottom !== 'string' || !BOTTOM_STYLES.includes(bottom as BottomStyle)) {
      throw new Error(`Invalid recipe field "clothing.bottom": got ${String(bottom)}`);
    }
    const socks = value.clothing.socks ?? dc.socks;
    if (typeof socks !== 'string' || !SOCK_STYLES.includes(socks as SockStyle)) {
      throw new Error(`Invalid recipe field "clothing.socks": got ${String(socks)}`);
    }
    const occlusionMode = value.clothing.occlusionMode ?? dc.occlusionMode;
    if (typeof occlusionMode !== 'string' || !OCCLUSION_MODES.includes(occlusionMode as OcclusionMode)) {
      throw new Error(`Invalid recipe field "clothing.occlusionMode": got ${String(occlusionMode)}`);
    }
    const pleatRaw = value.clothing.pleatCount ?? dc.pleatCount;
    if (
      typeof pleatRaw !== 'number' ||
      !Number.isInteger(pleatRaw) ||
      pleatRaw < CLOTHING_BOUNDS.pleatCount.min ||
      pleatRaw > CLOTHING_BOUNDS.pleatCount.max
    ) {
      throw new Error(
        `Invalid recipe field "clothing.pleatCount": expected integer in [${CLOTHING_BOUNDS.pleatCount.min}, ${CLOTHING_BOUNDS.pleatCount.max}], got ${String(pleatRaw)}`,
      );
    }
    clothing = {
      outfitPreset: outfitPreset as OutfitPresetId,
      top: top as TopStyle,
      bottom: bottom as BottomStyle,
      socks: socks as SockStyle,
      occlusionMode: occlusionMode as OcclusionMode,
      repackUvAtlas:
        value.clothing.repackUvAtlas === undefined
          ? dc.repackUvAtlas
          : assertBoolean(value.clothing.repackUvAtlas, 'clothing.repackUvAtlas'),
      skirtLength: assertBoundedNumber(
        value.clothing.skirtLength ?? dc.skirtLength,
        'clothing.skirtLength',
        CLOTHING_BOUNDS.skirtLength.min,
        CLOTHING_BOUNDS.skirtLength.max,
      ),
      skirtFlare: assertBoundedNumber(
        value.clothing.skirtFlare ?? dc.skirtFlare,
        'clothing.skirtFlare',
        CLOTHING_BOUNDS.skirtFlare.min,
        CLOTHING_BOUNDS.skirtFlare.max,
      ),
      pleatCount: pleatRaw,
      pleatDepth: assertBoundedNumber(
        value.clothing.pleatDepth ?? dc.pleatDepth,
        'clothing.pleatDepth',
        CLOTHING_BOUNDS.pleatDepth.min,
        CLOTHING_BOUNDS.pleatDepth.max,
      ),
      fabricOffset: assertBoundedNumber(
        value.clothing.fabricOffset ?? dc.fabricOffset,
        'clothing.fabricOffset',
        CLOTHING_BOUNDS.fabricOffset.min,
        CLOTHING_BOUNDS.fabricOffset.max,
      ),
      topColor:
        value.clothing.topColor === undefined
          ? dc.topColor
          : assertHexColor(value.clothing.topColor, 'clothing.topColor'),
      bottomColor:
        value.clothing.bottomColor === undefined
          ? dc.bottomColor
          : assertHexColor(value.clothing.bottomColor, 'clothing.bottomColor'),
    };
  }

  // Backward-compatible symmetry, sculpt, subdivLevel
  let symmetry: SymmetrySettings;
  if (value.symmetry === undefined) {
    symmetry = createDefaultSymmetrySettings();
  } else {
    if (!isRecord(value.symmetry)) {
      throw new Error('Invalid recipe field "symmetry": expected object');
    }
    const dSym = createDefaultSymmetrySettings();
    symmetry = {
      body: value.symmetry.body === undefined ? dSym.body : assertBoolean(value.symmetry.body, 'symmetry.body'),
      face: value.symmetry.face === undefined ? dSym.face : assertBoolean(value.symmetry.face, 'symmetry.face'),
      hair: value.symmetry.hair === undefined ? dSym.hair : assertBoolean(value.symmetry.hair, 'symmetry.hair'),
      clothing: value.symmetry.clothing === undefined ? dSym.clothing : assertBoolean(value.symmetry.clothing, 'symmetry.clothing'),
    };
  }

  let sculpt: SculptParams;
  if (value.sculpt === undefined) {
    sculpt = createDefaultSculptParams();
  } else {
    if (!isRecord(value.sculpt) || !Array.isArray(value.sculpt.deltas)) {
      throw new Error('Invalid recipe field "sculpt.deltas": expected array');
    }
    const deltas: SparseSculptDelta[] = [];
    for (let i = 0; i < value.sculpt.deltas.length; i++) {
      const entry = value.sculpt.deltas[i];
      if (
        !Array.isArray(entry) ||
        entry.length !== 4 ||
        !Number.isInteger(entry[0]) ||
        entry[0] < 0 ||
        typeof entry[1] !== 'number' || !Number.isFinite(entry[1]) ||
        typeof entry[2] !== 'number' || !Number.isFinite(entry[2]) ||
        typeof entry[3] !== 'number' || !Number.isFinite(entry[3])
      ) {
        throw new Error(`Invalid sculpt delta entry at index ${i}`);
      }
      deltas.push([entry[0], entry[1], entry[2], entry[3]]);
    }
    sculpt = { deltas };
  }

  let subdivLevel: 0 | 1 | 2 = 0;
  if (value.subdivLevel !== undefined) {
    if (value.subdivLevel !== 0 && value.subdivLevel !== 1 && value.subdivLevel !== 2) {
      throw new Error(`Invalid recipe field "subdivLevel": expected 0 | 1 | 2, got ${String(value.subdivLevel)}`);
    }
    subdivLevel = value.subdivLevel;
  }

  if (!isRecord(value.materials)) {
    throw new Error('Invalid recipe field "materials": expected object');
  }
  const materials: MaterialPalette = {
    skinBase: assertHexColor(value.materials.skinBase, 'materials.skinBase'),
    skinShadow: assertHexColor(value.materials.skinShadow, 'materials.skinShadow'),
    outlineColor: assertHexColor(value.materials.outlineColor, 'materials.outlineColor'),
    eyeColor: assertHexColor(value.materials.eyeColor, 'materials.eyeColor'),
    hairColor:
      value.materials.hairColor === undefined
        ? DEFAULT_ANIME_PALETTE.hairColor
        : assertHexColor(value.materials.hairColor, 'materials.hairColor'),
    lipColor:
      value.materials.lipColor === undefined
        ? DEFAULT_ANIME_PALETTE.lipColor
        : assertHexColor(value.materials.lipColor, 'materials.lipColor'),
    browColor:
      value.materials.browColor === undefined
        ? DEFAULT_ANIME_PALETTE.browColor
        : assertHexColor(value.materials.browColor, 'materials.browColor'),
    rimColor:
      value.materials.rimColor === undefined
        ? DEFAULT_ANIME_PALETTE.rimColor
        : assertHexColor(value.materials.rimColor, 'materials.rimColor'),
    shadeShift:
      value.materials.shadeShift === undefined
        ? DEFAULT_ANIME_PALETTE.shadeShift
        : assertBoundedNumber(
            value.materials.shadeShift,
            'materials.shadeShift',
            MATERIAL_RAMP_BOUNDS.shadeShift.min,
            MATERIAL_RAMP_BOUNDS.shadeShift.max,
          ),
    shadeToony:
      value.materials.shadeToony === undefined
        ? DEFAULT_ANIME_PALETTE.shadeToony
        : assertBoundedNumber(
            value.materials.shadeToony,
            'materials.shadeToony',
            MATERIAL_RAMP_BOUNDS.shadeToony.min,
            MATERIAL_RAMP_BOUNDS.shadeToony.max,
          ),
    rimIntensity:
      value.materials.rimIntensity === undefined
        ? DEFAULT_ANIME_PALETTE.rimIntensity
        : assertBoundedNumber(
            value.materials.rimIntensity,
            'materials.rimIntensity',
            MATERIAL_RAMP_BOUNDS.rimIntensity.min,
            MATERIAL_RAMP_BOUNDS.rimIntensity.max,
          ),
    faceNormalTransfer:
      value.materials.faceNormalTransfer === undefined
        ? DEFAULT_ANIME_PALETTE.faceNormalTransfer
        : assertBoundedNumber(
            value.materials.faceNormalTransfer,
            'materials.faceNormalTransfer',
            MATERIAL_RAMP_BOUNDS.faceNormalTransfer.min,
            MATERIAL_RAMP_BOUNDS.faceNormalTransfer.max,
          ),
  };

  if (!isRecord(value.pose)) {
    throw new Error('Invalid recipe field "pose": expected object');
  }
  const skinningMode = value.pose.skinningMode;
  if (skinningMode !== 'lbs' && skinningMode !== 'dqs') {
    throw new Error(
      `Invalid recipe field "pose.skinningMode": expected "lbs" | "dqs", got ${String(skinningMode)}`,
    );
  }
  const clipName = value.pose.clipName;
  if (clipName !== 'idle' && clipName !== 'wave' && clipName !== 'squat') {
    throw new Error(
      `Invalid recipe field "pose.clipName": expected "idle" | "wave" | "squat", got ${String(clipName)}`,
    );
  }
  const timeSec = value.pose.timeSec;
  if (typeof timeSec !== 'number' || !Number.isFinite(timeSec) || timeSec < 0) {
    throw new Error('Invalid recipe field "pose.timeSec": expected non-negative finite number');
  }
  let ik: PoseIkState = createDefaultPoseIkState();
  if (value.pose.ik !== undefined) {
    if (!isRecord(value.pose.ik)) {
      throw new Error('Invalid recipe field "pose.ik": expected object');
    }
    const dIk = createDefaultPoseIkState();
    ik = {
      enabled: value.pose.ik.enabled === undefined ? dIk.enabled : assertBoolean(value.pose.ik.enabled, 'pose.ik.enabled'),
      handLTarget: value.pose.ik.handLTarget === undefined ? dIk.handLTarget : assertVec3Tuple(value.pose.ik.handLTarget, 'pose.ik.handLTarget'),
      handRTarget: value.pose.ik.handRTarget === undefined ? dIk.handRTarget : assertVec3Tuple(value.pose.ik.handRTarget, 'pose.ik.handRTarget'),
      eyeAimEnabled: value.pose.ik.eyeAimEnabled === undefined ? dIk.eyeAimEnabled : assertBoolean(value.pose.ik.eyeAimEnabled, 'pose.ik.eyeAimEnabled'),
      eyeAimTarget: value.pose.ik.eyeAimTarget === undefined ? dIk.eyeAimTarget : assertVec3Tuple(value.pose.ik.eyeAimTarget, 'pose.ik.eyeAimTarget'),
    };
  }

  const pose: PosePreviewState = {
    enabled: assertBoolean(value.pose.enabled, 'pose.enabled'),
    skinningMode,
    clipName,
    timeSec,
    ik,
  };

  if (!isRecord(value.export)) {
    throw new Error('Invalid recipe field "export": expected object');
  }
  const outlinePacking = value.export.outlinePacking;
  if (outlinePacking !== 'texcoord' && outlinePacking !== 'color0') {
    throw new Error(
      `Invalid recipe field "export.outlinePacking": expected "texcoord" | "color0", got ${String(outlinePacking)}`,
    );
  }
  const exportSettings: ExportSettings = {
    outlinePacking,
    flipOutlineV: assertBoolean(value.export.flipOutlineV, 'export.flipOutlineV'),
    bakeTPose: assertBoolean(value.export.bakeTPose, 'export.bakeTPose'),
    embedControlRigMeta: assertBoolean(
      value.export.embedControlRigMeta,
      'export.embedControlRigMeta',
    ),
    includeSpringBones:
      value.export.includeSpringBones === undefined
        ? true
        : assertBoolean(value.export.includeSpringBones, 'export.includeSpringBones'),
    includeTwistConstraints:
      value.export.includeTwistConstraints === undefined
        ? true
        : assertBoolean(value.export.includeTwistConstraints, 'export.includeTwistConstraints'),
  };

  return {
    schemaVersion: RECIPE_SCHEMA_VERSION,
    archetype,
    proportions,
    anatomy,
    face,
    hair,
    clothing,
    symmetry,
    sculpt,
    subdivLevel,
    materials,
    pose,
    export: exportSettings,
  };
}

export function serializeRecipe(recipe: CharacterRecipe): string {
  const validated = validateRecipe(recipe);
  return JSON.stringify(validated, null, 2);
}

export function deserializeRecipe(json: string): CharacterRecipe {
  let parsed: unknown;
  try {
    parsed = JSON.parse(json);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    throw new Error(`Failed to parse recipe JSON: ${message}`);
  }
  return validateRecipe(parsed);
}

export function recipesEqual(a: CharacterRecipe, b: CharacterRecipe): boolean {
  return (
    a.schemaVersion === b.schemaVersion &&
    a.archetype.id === b.archetype.id &&
    a.archetype.version === b.archetype.version &&
    a.archetype.topologyHash === b.archetype.topologyHash &&
    a.archetype.tagsHash === b.archetype.tagsHash &&
    a.archetype.eyePivotOffset[0] === b.archetype.eyePivotOffset[0] &&
    a.archetype.eyePivotOffset[1] === b.archetype.eyePivotOffset[1] &&
    a.archetype.eyePivotOffset[2] === b.archetype.eyePivotOffset[2] &&
    a.proportions.height === b.proportions.height &&
    a.proportions.legLength === b.proportions.legLength &&
    a.proportions.shoulderWidth === b.proportions.shoulderWidth &&
    a.proportions.hipWidth === b.proportions.hipWidth &&
    a.proportions.headScale === b.proportions.headScale &&
    a.anatomy.bustSize === b.anatomy.bustSize &&
    a.anatomy.bustLift === b.anatomy.bustLift &&
    a.anatomy.bustSpacing === b.anatomy.bustSpacing &&
    a.anatomy.underbustCrease === b.anatomy.underbustCrease &&
    a.anatomy.waistTaper === b.anatomy.waistTaper &&
    a.anatomy.gluteVolume === b.anatomy.gluteVolume &&
    a.anatomy.thighFullness === b.anatomy.thighFullness &&
    a.anatomy.calfDefinition === b.anatomy.calfDefinition &&
    a.anatomy.upperArmTone === b.anatomy.upperArmTone &&
    a.anatomy.forearmTone === b.anatomy.forearmTone &&
    a.symmetry.body === b.symmetry.body &&
    a.symmetry.face === b.symmetry.face &&
    a.symmetry.hair === b.symmetry.hair &&
    a.symmetry.clothing === b.symmetry.clothing &&
    a.subdivLevel === b.subdivLevel &&
    a.sculpt.deltas.length === b.sculpt.deltas.length &&
    a.sculpt.deltas.every((d, i) => {
      const o = b.sculpt.deltas[i];
      return d[0] === o[0] && d[1] === o[1] && d[2] === o[2] && d[3] === o[3];
    }) &&
    (a.pose.ik?.enabled ?? false) === (b.pose.ik?.enabled ?? false) &&
    (a.pose.ik?.eyeAimEnabled ?? false) === (b.pose.ik?.eyeAimEnabled ?? false) &&
    (a.pose.ik?.handLTarget[0] ?? 0) === (b.pose.ik?.handLTarget[0] ?? 0) &&
    (a.pose.ik?.handLTarget[1] ?? 0) === (b.pose.ik?.handLTarget[1] ?? 0) &&
    (a.pose.ik?.handLTarget[2] ?? 0) === (b.pose.ik?.handLTarget[2] ?? 0) &&
    (a.pose.ik?.handRTarget[0] ?? 0) === (b.pose.ik?.handRTarget[0] ?? 0) &&
    (a.pose.ik?.handRTarget[1] ?? 0) === (b.pose.ik?.handRTarget[1] ?? 0) &&
    (a.pose.ik?.handRTarget[2] ?? 0) === (b.pose.ik?.handRTarget[2] ?? 0) &&
    (a.pose.ik?.eyeAimTarget[0] ?? 0) === (b.pose.ik?.eyeAimTarget[0] ?? 0) &&
    (a.pose.ik?.eyeAimTarget[1] ?? 0) === (b.pose.ik?.eyeAimTarget[1] ?? 0) &&
    (a.pose.ik?.eyeAimTarget[2] ?? 0) === (b.pose.ik?.eyeAimTarget[2] ?? 0) &&
    a.face.shape.jawWidth === b.face.shape.jawWidth &&
    a.face.shape.chinLength === b.face.shape.chinLength &&
    a.face.shape.cheekFullness === b.face.shape.cheekFullness &&
    a.face.shape.eyeSize === b.face.shape.eyeSize &&
    a.face.shape.eyeSpacing === b.face.shape.eyeSpacing &&
    a.face.shape.eyeHeight === b.face.shape.eyeHeight &&
    a.face.shape.noseBridge === b.face.shape.noseBridge &&
    a.face.shape.mouthWidth === b.face.shape.mouthWidth &&
    a.face.eyePivotOffset[0] === b.face.eyePivotOffset[0] &&
    a.face.eyePivotOffset[1] === b.face.eyePivotOffset[1] &&
    a.face.eyePivotOffset[2] === b.face.eyePivotOffset[2] &&
    a.face.eyeGaze.yaw === b.face.eyeGaze.yaw &&
    a.face.eyeGaze.pitch === b.face.eyeGaze.pitch &&
    a.face.expression.preset === b.face.expression.preset &&
    a.face.expression.weight === b.face.expression.weight &&
    a.hair.preset === b.hair.preset &&
    a.hair.profile === b.hair.profile &&
    a.hair.tipMode === b.hair.tipMode &&
    a.hair.length === b.hair.length &&
    a.hair.volume === b.hair.volume &&
    a.hair.bangsLength === b.hair.bangsLength &&
    a.hair.strandWidth === b.hair.strandWidth &&
    a.hair.strandCount === b.hair.strandCount &&
    a.hair.scalpOffset === b.hair.scalpOffset &&
    a.hair.mirrorSymmetry === b.hair.mirrorSymmetry &&
    a.hair.tieHeight === b.hair.tieHeight &&
    a.hair.tieSpread === b.hair.tieSpread &&
    a.hair.braidSegments === b.hair.braidSegments &&
    a.hair.bunSize === b.hair.bunSize &&
    a.hair.tensionRidges === b.hair.tensionRidges &&
    a.clothing.outfitPreset === b.clothing.outfitPreset &&
    a.clothing.top === b.clothing.top &&
    a.clothing.bottom === b.clothing.bottom &&
    a.clothing.socks === b.clothing.socks &&
    a.clothing.occlusionMode === b.clothing.occlusionMode &&
    a.clothing.repackUvAtlas === b.clothing.repackUvAtlas &&
    a.clothing.skirtLength === b.clothing.skirtLength &&
    a.clothing.skirtFlare === b.clothing.skirtFlare &&
    a.clothing.pleatCount === b.clothing.pleatCount &&
    a.clothing.pleatDepth === b.clothing.pleatDepth &&
    a.clothing.fabricOffset === b.clothing.fabricOffset &&
    a.clothing.topColor === b.clothing.topColor &&
    a.clothing.bottomColor === b.clothing.bottomColor &&
    a.materials.skinBase === b.materials.skinBase &&
    a.materials.skinShadow === b.materials.skinShadow &&
    a.materials.outlineColor === b.materials.outlineColor &&
    a.materials.eyeColor === b.materials.eyeColor &&
    a.materials.hairColor === b.materials.hairColor &&
    a.materials.lipColor === b.materials.lipColor &&
    a.materials.browColor === b.materials.browColor &&
    a.materials.rimColor === b.materials.rimColor &&
    a.materials.shadeShift === b.materials.shadeShift &&
    a.materials.shadeToony === b.materials.shadeToony &&
    a.materials.rimIntensity === b.materials.rimIntensity &&
    a.materials.faceNormalTransfer === b.materials.faceNormalTransfer &&
    a.pose.enabled === b.pose.enabled &&
    a.pose.skinningMode === b.pose.skinningMode &&
    a.pose.clipName === b.pose.clipName &&
    a.pose.timeSec === b.pose.timeSec &&
    a.export.outlinePacking === b.export.outlinePacking &&
    a.export.flipOutlineV === b.export.flipOutlineV &&
    a.export.bakeTPose === b.export.bakeTPose &&
    a.export.embedControlRigMeta === b.export.embedControlRigMeta &&
    (a.export.includeSpringBones ?? true) === (b.export.includeSpringBones ?? true) &&
    (a.export.includeTwistConstraints ?? true) === (b.export.includeTwistConstraints ?? true)
  );
}

export interface RecipeHistoryEntry {
  label: string;
  before: CharacterRecipe;
  after: CharacterRecipe;
}

interface ActiveDragState {
  label: string;
  before: CharacterRecipe;
}

/**
 * Drag-coalesced undo/redo command stack for CharacterRecipe mutations.
 * Preview updates during pointer-drag do not create undo entries until commitDrag().
 */
export class RecipeHistory {
  private current: CharacterRecipe;
  private undoStack: RecipeHistoryEntry[];
  private redoStack: RecipeHistoryEntry[];
  private activeDrag: ActiveDragState | null;
  private readonly maxEntries: number;

  constructor(initialRecipe: CharacterRecipe, maxEntries = 128) {
    if (!Number.isInteger(maxEntries) || maxEntries < 1) {
      throw new Error(`Invalid maxEntries (${maxEntries}): expected positive integer`);
    }
    this.current = cloneRecipe(validateRecipe(initialRecipe));
    this.undoStack = [];
    this.redoStack = [];
    this.activeDrag = null;
    this.maxEntries = maxEntries;
  }

  getCurrent(): CharacterRecipe {
    return cloneRecipe(this.current);
  }

  isDragging(): boolean {
    return this.activeDrag !== null;
  }

  beginDrag(label: string): void {
    if (this.activeDrag !== null) {
      this.commitDrag();
    }
    this.activeDrag = {
      label,
      before: cloneRecipe(this.current),
    };
  }

  updatePreview(nextRecipe: CharacterRecipe): void {
    this.current = cloneRecipe(nextRecipe);
  }

  commitDrag(): boolean {
    if (this.activeDrag === null) {
      return false;
    }
    const { label, before } = this.activeDrag;
    this.activeDrag = null;

    const after = cloneRecipe(validateRecipe(this.current));
    this.current = cloneRecipe(after);
    if (recipesEqual(before, after)) {
      return false;
    }

    this.pushUndoEntry({ label, before, after });
    return true;
  }

  cancelDrag(): boolean {
    if (this.activeDrag === null) {
      return false;
    }
    this.current = this.activeDrag.before;
    this.activeDrag = null;
    return true;
  }

  applyCommand(label: string, nextRecipe: CharacterRecipe): boolean {
    if (this.activeDrag !== null) {
      this.commitDrag();
    }
    const after = cloneRecipe(validateRecipe(nextRecipe));
    if (recipesEqual(this.current, after)) {
      return false;
    }
    const before = cloneRecipe(this.current);
    this.current = cloneRecipe(after);
    this.pushUndoEntry({ label, before, after });
    return true;
  }

  canUndo(): boolean {
    return this.undoStack.length > 0;
  }

  canRedo(): boolean {
    return this.redoStack.length > 0;
  }

  getUndoCount(): number {
    return this.undoStack.length;
  }

  getRedoCount(): number {
    return this.redoStack.length;
  }

  peekUndoLabel(): string | null {
    return this.undoStack.length > 0
      ? this.undoStack[this.undoStack.length - 1].label
      : null;
  }

  peekRedoLabel(): string | null {
    return this.redoStack.length > 0
      ? this.redoStack[this.redoStack.length - 1].label
      : null;
  }

  undo(): CharacterRecipe | null {
    if (this.activeDrag !== null) {
      this.cancelDrag();
    }
    const entry = this.undoStack.pop();
    if (!entry) {
      return null;
    }
    this.redoStack.push(entry);
    this.current = cloneRecipe(entry.before);
    return cloneRecipe(this.current);
  }

  redo(): CharacterRecipe | null {
    if (this.activeDrag !== null) {
      this.cancelDrag();
    }
    const entry = this.redoStack.pop();
    if (!entry) {
      return null;
    }
    this.undoStack.push(entry);
    this.current = cloneRecipe(entry.after);
    return cloneRecipe(this.current);
  }

  clear(): void {
    this.undoStack = [];
    this.redoStack = [];
    this.activeDrag = null;
  }

  private pushUndoEntry(entry: RecipeHistoryEntry): void {
    this.undoStack.push(entry);
    if (this.undoStack.length > this.maxEntries) {
      this.undoStack.shift();
    }
    this.redoStack = [];
  }
}
