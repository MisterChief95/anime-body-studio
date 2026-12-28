import type {
  CharacterRecipe,
  ExportSettings,
  MaterialPalette,
  PosePreviewState,
  ProportionParams,
  Vec3Tuple,
} from '../types.ts';

export const RECIPE_SCHEMA_VERSION = 2 as const;

export const PROPORTION_BOUNDS = {
  height: { min: 0.75, max: 1.25 },
  legLength: { min: 0.75, max: 1.35 },
  shoulderWidth: { min: 0.75, max: 1.30 },
  hipWidth: { min: 0.75, max: 1.35 },
  headScale: { min: 0.80, max: 1.30 },
} as const;

export const DEFAULT_ANIME_PALETTE: MaterialPalette = {
  skinBase: '#FFE6D8',
  skinShadow: '#E6B2A2',
  outlineColor: '#2A1E24',
  eyeColor: '#3B6FD8',
};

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
    materials: {
      skinBase: DEFAULT_ANIME_PALETTE.skinBase,
      skinShadow: DEFAULT_ANIME_PALETTE.skinShadow,
      outlineColor: DEFAULT_ANIME_PALETTE.outlineColor,
      eyeColor: DEFAULT_ANIME_PALETTE.eyeColor,
    },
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
    materials: {
      skinBase: recipe.materials.skinBase,
      skinShadow: recipe.materials.skinShadow,
      outlineColor: recipe.materials.outlineColor,
      eyeColor: recipe.materials.eyeColor,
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

  if (!isRecord(value.materials)) {
    throw new Error('Invalid recipe field "materials": expected object');
  }
  const materials: MaterialPalette = {
    skinBase: assertHexColor(value.materials.skinBase, 'materials.skinBase'),
    skinShadow: assertHexColor(value.materials.skinShadow, 'materials.skinShadow'),
    outlineColor: assertHexColor(value.materials.outlineColor, 'materials.outlineColor'),
    eyeColor: assertHexColor(value.materials.eyeColor, 'materials.eyeColor'),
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
    a.materials.skinBase === b.materials.skinBase &&
    a.materials.skinShadow === b.materials.skinShadow &&
    a.materials.outlineColor === b.materials.outlineColor &&
    a.materials.eyeColor === b.materials.eyeColor &&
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
