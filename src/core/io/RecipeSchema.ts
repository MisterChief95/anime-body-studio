import {
  HAIR_PRESETS,
  HAIR_PROFILES,
  HAIR_TIP_MODES,
  STANDARD_EXPRESSION_NAMES,
  type CharacterRecipe,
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
  type PosePreviewState,
  type ProportionParams,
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
} as const;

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
    face: createDefaultFaceParams(eyePivotOffset),
    hair: createDefaultHairParams(),
    materials: { ...DEFAULT_ANIME_PALETTE },
    pose: {
      enabled: false,
      skinningMode: 'lbs',
      clipName: 'idle',
      timeSec: 0,
    },
    export: {
      outlinePacking: 'texcoord',
      flipOutlineV: false,
      bakeTPose: false,
      embedControlRigMeta: true,
    },
  };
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
    },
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
    },
    export: {
      outlinePacking: recipe.export.outlinePacking,
      flipOutlineV: recipe.export.flipOutlineV,
      bakeTPose: recipe.export.bakeTPose,
      embedControlRigMeta: recipe.export.embedControlRigMeta,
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
    };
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
  const pose: PosePreviewState = {
    enabled: assertBoolean(value.pose.enabled, 'pose.enabled'),
    skinningMode,
    clipName,
    timeSec,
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
  };

  return {
    schemaVersion: RECIPE_SCHEMA_VERSION,
    archetype,
    proportions,
    face,
    hair,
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
    a.export.embedControlRigMeta === b.export.embedControlRigMeta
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
