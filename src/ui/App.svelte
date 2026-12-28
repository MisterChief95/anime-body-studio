<script lang="ts">
  import { untrack } from 'svelte';
  import {
    BOTTOM_STYLES,
    HAIR_PRESETS,
    HAIR_PROFILES,
    HAIR_TIP_MODES,
    OCCLUSION_MODES,
    OUTFIT_PRESETS,
    SOCK_STYLES,
    TOP_STYLES,
    type AnatomyParams,
    type BottomStyle,
    type CharacterRecipe,
    type ExpressionPreviewName,
    type FaceShapeParams,
    type HairPresetId,
    type HairProfileType,
    type HairTipMode,
    type OcclusionMode,
    type OutfitPresetId,
    type OutlinePackingMode,
    type ProportionParams,
    type SkinningMode,
    type SockStyle,
    type SymmetrySettings,
    type TopStyle,
  } from '../core/types.ts';
  import {
    ANATOMY_BOUNDS,
    CLOTHING_BOUNDS,
    EXPRESSION_PREVIEW_PRESETS,
    EYE_GAZE_BOUNDS,
    EYE_PIVOT_BOUNDS,
    FACE_SHAPE_BOUNDS,
    HAIR_BOUNDS,
    MATERIAL_RAMP_BOUNDS,
    PROPORTION_BOUNDS,
    RecipeHistory,
    applyOutfitPresetToClothing,
    cloneRecipe,
    createDefaultPoseIkState,
    createDefaultRecipe,
    deserializeRecipe,
    rebindRecipeToArchetype,
    serializeRecipe,
  } from '../core/io/RecipeSchema.ts';
  import { DragSessionGuard } from '../renderer/BufferRecycleHelper.ts';
  import {
    WebGPUViewport,
    type ViewportBackend,
  } from '../renderer/WebGPUViewport.ts';
  import type { ShadingMode } from '../renderer/shaders/AnimeToonTSL.ts';
  import { WorkerClient } from './WorkerClient.ts';

  type ProportionKey = keyof ProportionParams;
  type AnatomyKey = keyof AnatomyParams;
  type SymmetryLayer = keyof SymmetrySettings;
  type FaceShapeKey = keyof FaceShapeParams;
  type HairSliderKey =
    | 'length'
    | 'volume'
    | 'bangsLength'
    | 'strandWidth'
    | 'strandCount'
    | 'scalpOffset'
    | 'tieHeight'
    | 'tieSpread'
    | 'braidSegments'
    | 'bunSize'
    | 'tensionRidges';
  type ClothingSliderKey = 'skirtLength' | 'skirtFlare' | 'pleatCount' | 'pleatDepth' | 'fabricOffset';
  type RampKey = 'shadeShift' | 'shadeToony' | 'rimIntensity' | 'faceNormalTransfer';

  const CLOTHING_SLIDERS: Array<{ key: ClothingSliderKey; label: string; min: number; max: number; step: number }> = [
    { key: 'skirtLength', label: 'Skirt Length', min: CLOTHING_BOUNDS.skirtLength.min, max: CLOTHING_BOUNDS.skirtLength.max, step: 0.01 },
    { key: 'skirtFlare', label: 'Skirt Flare', min: CLOTHING_BOUNDS.skirtFlare.min, max: CLOTHING_BOUNDS.skirtFlare.max, step: 0.01 },
    { key: 'pleatCount', label: 'Pleat Count', min: CLOTHING_BOUNDS.pleatCount.min, max: CLOTHING_BOUNDS.pleatCount.max, step: 1 },
    { key: 'pleatDepth', label: 'Pleat Depth', min: CLOTHING_BOUNDS.pleatDepth.min, max: CLOTHING_BOUNDS.pleatDepth.max, step: 0.001 },
    { key: 'fabricOffset', label: 'Fabric Offset', min: CLOTHING_BOUNDS.fabricOffset.min, max: CLOTHING_BOUNDS.fabricOffset.max, step: 0.001 },
  ];
  type ColorKey = 'skinBase' | 'skinShadow' | 'outlineColor' | 'eyeColor' | 'rimColor' | 'hairColor' | 'lipColor' | 'browColor';
  type PoseClip = CharacterRecipe['pose']['clipName'];

  const ANATOMY_SLIDERS: Array<{ key: AnatomyKey; label: string; min: number; max: number }> = [
    { key: 'bustSize', label: 'Bust Size', min: ANATOMY_BOUNDS.bustSize.min, max: ANATOMY_BOUNDS.bustSize.max },
    { key: 'bustLift', label: 'Bust Lift', min: ANATOMY_BOUNDS.bustLift.min, max: ANATOMY_BOUNDS.bustLift.max },
    { key: 'bustSpacing', label: 'Bust Spacing', min: ANATOMY_BOUNDS.bustSpacing.min, max: ANATOMY_BOUNDS.bustSpacing.max },
    { key: 'underbustCrease', label: 'Underbust Crease', min: ANATOMY_BOUNDS.underbustCrease.min, max: ANATOMY_BOUNDS.underbustCrease.max },
    { key: 'waistTaper', label: 'Waist Taper', min: ANATOMY_BOUNDS.waistTaper.min, max: ANATOMY_BOUNDS.waistTaper.max },
    { key: 'gluteVolume', label: 'Glute Volume', min: ANATOMY_BOUNDS.gluteVolume.min, max: ANATOMY_BOUNDS.gluteVolume.max },
    { key: 'thighFullness', label: 'Thigh Fullness', min: ANATOMY_BOUNDS.thighFullness.min, max: ANATOMY_BOUNDS.thighFullness.max },
    { key: 'calfDefinition', label: 'Calf Definition', min: ANATOMY_BOUNDS.calfDefinition.min, max: ANATOMY_BOUNDS.calfDefinition.max },
    { key: 'upperArmTone', label: 'Upper Arm Tone', min: ANATOMY_BOUNDS.upperArmTone.min, max: ANATOMY_BOUNDS.upperArmTone.max },
    { key: 'forearmTone', label: 'Forearm Tone', min: ANATOMY_BOUNDS.forearmTone.min, max: ANATOMY_BOUNDS.forearmTone.max },
  ];

  const SYMMETRY_LAYERS: Array<{ key: SymmetryLayer; label: string }> = [
    { key: 'body', label: 'Body' },
    { key: 'face', label: 'Face' },
    { key: 'hair', label: 'Hair' },
    { key: 'clothing', label: 'Clothing' },
  ];

  const HAIR_SLIDERS: Array<{ key: HairSliderKey; label: string; min: number; max: number; step: number }> = [
    { key: 'length', label: 'Hair Length', min: HAIR_BOUNDS.length.min, max: HAIR_BOUNDS.length.max, step: 0.02 },
    { key: 'volume', label: 'Hair Volume', min: HAIR_BOUNDS.volume.min, max: HAIR_BOUNDS.volume.max, step: 0.02 },
    { key: 'bangsLength', label: 'Bangs Length', min: HAIR_BOUNDS.bangsLength.min, max: HAIR_BOUNDS.bangsLength.max, step: 0.02 },
    { key: 'strandWidth', label: 'Strand Width', min: HAIR_BOUNDS.strandWidth.min, max: HAIR_BOUNDS.strandWidth.max, step: 0.02 },
    { key: 'strandCount', label: 'Strand Count', min: HAIR_BOUNDS.strandCount.min, max: HAIR_BOUNDS.strandCount.max, step: 1 },
    { key: 'scalpOffset', label: 'Scalp Offset', min: HAIR_BOUNDS.scalpOffset.min, max: HAIR_BOUNDS.scalpOffset.max, step: 0.001 },
    { key: 'tieHeight', label: 'Tie Height', min: HAIR_BOUNDS.tieHeight.min, max: HAIR_BOUNDS.tieHeight.max, step: 0.02 },
    { key: 'tieSpread', label: 'Tie Spread', min: HAIR_BOUNDS.tieSpread.min, max: HAIR_BOUNDS.tieSpread.max, step: 0.02 },
    { key: 'braidSegments', label: 'Braid Segments', min: HAIR_BOUNDS.braidSegments.min, max: HAIR_BOUNDS.braidSegments.max, step: 1 },
    { key: 'bunSize', label: 'Bun Size', min: HAIR_BOUNDS.bunSize.min, max: HAIR_BOUNDS.bunSize.max, step: 0.02 },
    { key: 'tensionRidges', label: 'Tension Ridges', min: HAIR_BOUNDS.tensionRidges.min, max: HAIR_BOUNDS.tensionRidges.max, step: 0.02 },
  ];

  const PROPORTION_SLIDERS: Array<{ key: ProportionKey; label: string; min: number; max: number }> = [
    { key: 'height', label: 'Height', min: PROPORTION_BOUNDS.height.min, max: PROPORTION_BOUNDS.height.max },
    { key: 'legLength', label: 'Leg Length', min: PROPORTION_BOUNDS.legLength.min, max: PROPORTION_BOUNDS.legLength.max },
    { key: 'shoulderWidth', label: 'Shoulder Width', min: PROPORTION_BOUNDS.shoulderWidth.min, max: PROPORTION_BOUNDS.shoulderWidth.max },
    { key: 'hipWidth', label: 'Hip Width', min: PROPORTION_BOUNDS.hipWidth.min, max: PROPORTION_BOUNDS.hipWidth.max },
    { key: 'headScale', label: 'Head Scale', min: PROPORTION_BOUNDS.headScale.min, max: PROPORTION_BOUNDS.headScale.max },
  ];

  const FACE_SHAPE_SLIDERS: Array<{ key: FaceShapeKey; label: string; min: number; max: number }> = [
    { key: 'jawWidth', label: 'Jaw Width', min: FACE_SHAPE_BOUNDS.jawWidth.min, max: FACE_SHAPE_BOUNDS.jawWidth.max },
    { key: 'chinLength', label: 'Chin Length', min: FACE_SHAPE_BOUNDS.chinLength.min, max: FACE_SHAPE_BOUNDS.chinLength.max },
    { key: 'cheekFullness', label: 'Cheek Fullness', min: FACE_SHAPE_BOUNDS.cheekFullness.min, max: FACE_SHAPE_BOUNDS.cheekFullness.max },
    { key: 'eyeSize', label: 'Eye Size', min: FACE_SHAPE_BOUNDS.eyeSize.min, max: FACE_SHAPE_BOUNDS.eyeSize.max },
    { key: 'eyeSpacing', label: 'Eye Spacing', min: FACE_SHAPE_BOUNDS.eyeSpacing.min, max: FACE_SHAPE_BOUNDS.eyeSpacing.max },
    { key: 'eyeHeight', label: 'Eye Height', min: FACE_SHAPE_BOUNDS.eyeHeight.min, max: FACE_SHAPE_BOUNDS.eyeHeight.max },
    { key: 'noseBridge', label: 'Nose Bridge', min: FACE_SHAPE_BOUNDS.noseBridge.min, max: FACE_SHAPE_BOUNDS.noseBridge.max },
    { key: 'mouthWidth', label: 'Mouth Width', min: FACE_SHAPE_BOUNDS.mouthWidth.min, max: FACE_SHAPE_BOUNDS.mouthWidth.max },
  ];

  const RAMP_SLIDERS: Array<{ key: RampKey; label: string; min: number; max: number; step: number }> = [
    { key: 'shadeShift', label: 'Shade Shift', min: MATERIAL_RAMP_BOUNDS.shadeShift.min, max: MATERIAL_RAMP_BOUNDS.shadeShift.max, step: 0.01 },
    { key: 'shadeToony', label: 'Shade Toony', min: MATERIAL_RAMP_BOUNDS.shadeToony.min, max: MATERIAL_RAMP_BOUNDS.shadeToony.max, step: 0.01 },
    { key: 'rimIntensity', label: 'Rim Intensity', min: MATERIAL_RAMP_BOUNDS.rimIntensity.min, max: MATERIAL_RAMP_BOUNDS.rimIntensity.max, step: 0.01 },
    { key: 'faceNormalTransfer', label: 'Face Normal Smooth', min: MATERIAL_RAMP_BOUNDS.faceNormalTransfer.min, max: MATERIAL_RAMP_BOUNDS.faceNormalTransfer.max, step: 0.01 },
  ];

  const SHADING_MODES: Array<{ value: ShadingMode; label: string }> = [
    { value: 'toon', label: 'Toon' },
    { value: 'wireframe', label: 'Wireframe' },
    { value: 'outlineNormals', label: 'Outline Normals' },
    { value: 'uvChecker', label: 'UV Checker' },
  ];

  const INITIAL_ARCHETYPE_META = {
    id: 'placeholder_v1',
    version: '1.0.0',
    topologyHash: 'pending',
    tagsHash: 'pending',
    eyePivotOffset: [0, 0, -0.014] as [number, number, number],
  };

  let history = new RecipeHistory(createDefaultRecipe(INITIAL_ARCHETYPE_META));
  let dragGuard = new DragSessionGuard(history);
  let baseArchetypeMeta = { ...INITIAL_ARCHETYPE_META };

  let canvasEl = $state<HTMLCanvasElement | null>(null);
  let recipeFileInput = $state<HTMLInputElement | null>(null);
  let archFileInput = $state<HTMLInputElement | null>(null);

  let recipe = $state<CharacterRecipe>(history.getCurrent());
  let historyTick = $state(0);

  let backendName = $state<ViewportBackend>('WebGL2');
  let vertCount = $state(0);
  let triCount = $state(0);
  let evalTimeMs = $state(0);

  let statusMessage = $state('No base mesh loaded — drop .arch.json + .arch.bin or click Load .arch');
  let errorMessage = $state<string | null>(null);
  let hasArchetype = $state(false);
  let loadSeq = 0;
  let committedSeq = 0;
  let isExporting = $state(false);
  let isDragOverViewport = $state(false);

  let shadingMode = $state<ShadingMode>('toon');
  let outlineEnabled = $state(true);
  let outlineThickness = $state(0.005);
  let shaderFlipOutlineV = $state(false);
  let posePlaying = $state(false);

  const canUndo = $derived((void historyTick, history.canUndo()));
  const canRedo = $derived((void historyTick, history.canRedo()));
  const undoLabel = $derived((void historyTick, history.peekUndoLabel()));
  const redoLabel = $derived((void historyTick, history.peekRedoLabel()));

  let viewport: WebGPUViewport | null = null;
  let workerClient: WorkerClient | null = null;

  function applyRecipeCommand(
    label: string,
    nextRecipe: CharacterRecipe,
    opts?: { updateWorker?: boolean },
  ): void {
    if (dragGuard.isDragging()) {
      dragGuard.endDrag();
    }
    const committed = history.applyCommand(label, nextRecipe);
    if (committed) {
      historyTick++;
    }
    recipe = history.getCurrent();
    viewport?.setPalette(recipe.materials);
    viewport?.setClothingColors(recipe.clothing.topColor, recipe.clothing.bottomColor);
    if (opts?.updateWorker !== false) {
      workerClient?.update(recipe);
    }
  }

  function handleUndo(): void {
    // Mid-drag, this would pop the previous command and strand the drag without an undo entry.
    if (dragGuard.isDragging()) return;
    const prev = history.undo();
    if (!prev) return;
    historyTick++;
    recipe = prev;
    viewport?.setPalette(recipe.materials);
    viewport?.setClothingColors(recipe.clothing.topColor, recipe.clothing.bottomColor);
    workerClient?.update(recipe);
  }

  function handleRedo(): void {
    // Mid-drag, this would pop the previous command and strand the drag without an undo entry.
    if (dragGuard.isDragging()) return;
    const next = history.redo();
    if (!next) return;
    historyTick++;
    recipe = next;
    viewport?.setPalette(recipe.materials);
    viewport?.setClothingColors(recipe.clothing.topColor, recipe.clothing.bottomColor);
    workerClient?.update(recipe);
  }

  function handleReset(): void {
    const resetRecipe = createDefaultRecipe(baseArchetypeMeta);
    applyRecipeCommand('Reset recipe', resetRecipe);
    posePlaying = false;
    shaderFlipOutlineV = false;
    viewport?.setFlipOutlineV(false);
    statusMessage = 'Reset recipe to archetype defaults';
  }

  function handleSliderPointerDown(label: string): void {
    dragGuard.startDrag(`Adjust ${label}`);
  }

  function handleProportionInput(
    key: ProportionKey,
    label: string,
    value: number,
  ): void {
    const next = cloneRecipe(recipe);
    next.proportions[key] = value;

    if (dragGuard.isDragging()) {
      dragGuard.moveDrag(next);
      recipe = history.getCurrent();
      workerClient?.update(recipe);
    } else {
      applyRecipeCommand(`Adjust ${label}`, next);
    }
  }

  function handleSliderPointerUp(): void {
    if (dragGuard.endDrag()) {
      historyTick++;
    }
    recipe = history.getCurrent();
  }

  function handleSliderPointerCancel(): void {
    if (dragGuard.cancelDrag()) {
      recipe = history.getCurrent();
      viewport?.setPalette(recipe.materials);
      viewport?.setClothingColors(recipe.clothing.topColor, recipe.clothing.bottomColor);
      workerClient?.update(recipe);
    }
  }

  function handleShadingModeChange(mode: ShadingMode): void {
    shadingMode = mode;
    viewport?.setShadingMode(mode);
  }

  function handleOutlineToggle(checked: boolean): void {
    outlineEnabled = checked;
    viewport?.setOutlineEnabled(checked);
  }

  function handleOutlineThicknessInput(value: number): void {
    outlineThickness = value;
    viewport?.setOutlineThickness(value);
  }

  function handleShaderFlipOutlineV(checked: boolean): void {
    shaderFlipOutlineV = checked;
    viewport?.setFlipOutlineV(checked);
  }

  function handleColorInput(key: ColorKey, hex: string): void {
    viewport?.setPalette({ ...recipe.materials, [key]: hex });
  }

  function handleColorCommit(key: ColorKey, hex: string): void {
    const next = cloneRecipe(history.getCurrent());
    next.materials[key] = hex;
    applyRecipeCommand(`Change ${key}`, next, { updateWorker: false });
  }

  function handleFaceShapeInput(
    key: FaceShapeKey,
    label: string,
    value: number,
  ): void {
    const next = cloneRecipe(recipe);
    next.face.shape[key] = value;
    if (dragGuard.isDragging()) {
      dragGuard.moveDrag(next);
      recipe = history.getCurrent();
      workerClient?.update(recipe);
    } else {
      applyRecipeCommand(`Adjust ${label}`, next);
    }
  }

  function handleEyePivotZInput(value: number): void {
    const next = cloneRecipe(recipe);
    next.face.eyePivotOffset[2] = value;
    if (dragGuard.isDragging()) {
      dragGuard.moveDrag(next);
      recipe = history.getCurrent();
      workerClient?.update(recipe);
    } else {
      applyRecipeCommand('Adjust Eye Pivot Z', next);
    }
  }

  function handleEyeGazeInput(axis: 'yaw' | 'pitch', value: number): void {
    const next = cloneRecipe(recipe);
    next.face.eyeGaze[axis] = value;
    if (dragGuard.isDragging()) {
      dragGuard.moveDrag(next);
      recipe = history.getCurrent();
      workerClient?.update(recipe);
    } else {
      applyRecipeCommand(`Adjust Eye Gaze ${axis}`, next);
    }
  }

  function handleExpressionPresetChange(preset: ExpressionPreviewName): void {
    const next = cloneRecipe(recipe);
    next.face.expression.preset = preset;
    applyRecipeCommand(`Expression (${preset})`, next);
  }

  function handleExpressionWeightInput(value: number): void {
    const next = cloneRecipe(recipe);
    next.face.expression.weight = value;
    if (dragGuard.isDragging()) {
      dragGuard.moveDrag(next);
      recipe = history.getCurrent();
      workerClient?.update(recipe);
    } else {
      applyRecipeCommand('Adjust Expression Weight', next);
    }
  }

  function handleHairPresetChange(preset: HairPresetId): void {
    const next = cloneRecipe(recipe);
    next.hair.preset = preset;
    applyRecipeCommand(`Hair Preset (${preset})`, next);
  }

  function handleHairProfileChange(profile: HairProfileType): void {
    const next = cloneRecipe(recipe);
    next.hair.profile = profile;
    applyRecipeCommand(`Hair Profile (${profile})`, next);
  }

  function handleHairTipModeChange(tipMode: HairTipMode): void {
    const next = cloneRecipe(recipe);
    next.hair.tipMode = tipMode;
    applyRecipeCommand(`Hair Tips (${tipMode})`, next);
  }

  function handleHairMirrorToggle(checked: boolean): void {
    const next = cloneRecipe(recipe);
    next.hair.mirrorSymmetry = checked;
    applyRecipeCommand('Toggle Hair Symmetry', next);
  }

  function handleHairSliderInput(key: HairSliderKey, label: string, value: number): void {
    const next = cloneRecipe(recipe);
    next.hair[key] =
      key === 'strandCount' || key === 'braidSegments' ? Math.round(value) : value;
    if (dragGuard.isDragging()) {
      dragGuard.moveDrag(next);
      recipe = history.getCurrent();
      workerClient?.update(recipe);
    } else {
      applyRecipeCommand(`Adjust ${label}`, next);
    }
  }

  function handleAnatomyInput(key: AnatomyKey, label: string, value: number): void {
    const next = cloneRecipe(recipe);
    next.anatomy[key] = value;
    if (dragGuard.isDragging()) {
      dragGuard.moveDrag(next);
      recipe = history.getCurrent();
      workerClient?.update(recipe);
    } else {
      applyRecipeCommand(`Adjust ${label}`, next);
    }
  }

  function handleSubdivLevelChange(level: 0 | 1): void {
    const next = cloneRecipe(recipe);
    next.subdivLevel = level;
    applyRecipeCommand(`Subdivision Level ${level}`, next);
  }

  function handleSymmetryToggle(layer: SymmetryLayer, checked: boolean): void {
    const next = cloneRecipe(recipe);
    next.symmetry[layer] = checked;
    applyRecipeCommand(`Mirror ${layer}`, next);
  }

  function handleClearSculpt(): void {
    const next = cloneRecipe(recipe);
    next.sculpt.deltas = [];
    applyRecipeCommand('Clear Sculpt Deltas', next);
  }

  function handleIkToggle(checked: boolean): void {
    const next = cloneRecipe(recipe);
    if (!next.pose.ik) next.pose.ik = createDefaultPoseIkState();
    next.pose.ik.enabled = checked;
    if (checked) next.pose.enabled = true;
    applyRecipeCommand('Toggle 2-Bone Arm IK', next);
  }

  function handleIkTargetInput(side: 'handLTarget' | 'handRTarget', axis: 0 | 1 | 2, value: number): void {
    const next = cloneRecipe(recipe);
    if (!next.pose.ik) next.pose.ik = createDefaultPoseIkState();
    next.pose.ik[side][axis] = value;
    if (dragGuard.isDragging()) {
      dragGuard.moveDrag(next);
      recipe = history.getCurrent();
      workerClient?.update(recipe);
    } else {
      applyRecipeCommand(`Adjust ${side}`, next);
    }
  }

  function handleEyeAimToggle(checked: boolean): void {
    const next = cloneRecipe(recipe);
    if (!next.pose.ik) next.pose.ik = createDefaultPoseIkState();
    next.pose.ik.eyeAimEnabled = checked;
    applyRecipeCommand('Toggle Eye Aim', next);
  }

  function handleOutfitPresetChange(preset: OutfitPresetId): void {
    const next = cloneRecipe(recipe);
    next.clothing = applyOutfitPresetToClothing(preset, next.clothing);
    applyRecipeCommand(`Outfit Preset (${preset})`, next);
  }

  function handleClothingSelect<K extends 'top' | 'bottom' | 'socks' | 'occlusionMode'>(
    key: K,
    value: CharacterRecipe['clothing'][K],
  ): void {
    const next = cloneRecipe(recipe);
    next.clothing[key] = value;
    applyRecipeCommand(`Clothing ${key}`, next);
  }

  function handleClothingRepackToggle(checked: boolean): void {
    const next = cloneRecipe(recipe);
    next.clothing.repackUvAtlas = checked;
    applyRecipeCommand('Toggle UV Atlas Repack', next);
  }

  function handleClothingSliderInput(key: ClothingSliderKey, label: string, value: number): void {
    const next = cloneRecipe(recipe);
    next.clothing[key] = key === 'pleatCount' ? Math.round(value) : value;
    if (dragGuard.isDragging()) {
      dragGuard.moveDrag(next);
      recipe = history.getCurrent();
      workerClient?.update(recipe);
    } else {
      applyRecipeCommand(`Adjust ${label}`, next);
    }
  }

  function handleClothingColorInput(key: 'topColor' | 'bottomColor', hex: string): void {
    const nextTop = key === 'topColor' ? hex : recipe.clothing.topColor;
    const nextBottom = key === 'bottomColor' ? hex : recipe.clothing.bottomColor;
    viewport?.setClothingColors(nextTop, nextBottom);
  }

  function handleClothingColorCommit(key: 'topColor' | 'bottomColor', hex: string): void {
    const next = cloneRecipe(history.getCurrent());
    next.clothing[key] = hex;
    applyRecipeCommand(`Clothing ${key}`, next, { updateWorker: false });
  }

  function handleRampInput(key: RampKey, label: string, value: number): void {
    const next = cloneRecipe(recipe);
    next.materials[key] = value;
    if (dragGuard.isDragging()) {
      dragGuard.moveDrag(next);
      recipe = history.getCurrent();
    } else {
      applyRecipeCommand(`Adjust ${label}`, next);
    }
    viewport?.setPalette(recipe.materials);
    if (key === 'faceNormalTransfer') {
      workerClient?.update(recipe);
    }
  }

  async function handleExportVrm(): Promise<void> {
    if (!workerClient || isExporting) return;
    isExporting = true;
    errorMessage = null;
    statusMessage = 'Packing VRM 1.0 (.vrm, forced T-pose bake)...';
    try {
      const vrmBuffer = await workerClient.exportVrm(recipe);
      const blob = new Blob([vrmBuffer], { type: 'application/octet-stream' });
      triggerDownload(blob, `${recipe.archetype.id}.vrm`);
      statusMessage = `Exported ${recipe.archetype.id}.vrm (${(vrmBuffer.byteLength / 1024).toFixed(1)} KB)`;
    } catch (err) {
      errorMessage = err instanceof Error ? err.message : String(err);
      statusMessage = 'Export failed';
    } finally {
      isExporting = false;
    }
  }

  function handlePoseEnabledToggle(checked: boolean): void {
    if (!checked) {
      posePlaying = false;
    }
    const next = cloneRecipe(recipe);
    next.pose.enabled = checked;
    applyRecipeCommand('Toggle Pose Test', next);
  }

  function handleSkinningModeChange(mode: SkinningMode): void {
    const next = cloneRecipe(recipe);
    next.pose.skinningMode = mode;
    applyRecipeCommand(`Skinning Mode (${mode.toUpperCase()})`, next);
  }

  function handlePoseClipChange(clip: PoseClip): void {
    const next = cloneRecipe(recipe);
    next.pose.clipName = clip;
    applyRecipeCommand(`Pose Clip (${clip})`, next);
  }

  function handleTogglePosePlay(): void {
    if (!posePlaying && !recipe.pose.enabled) {
      const next = cloneRecipe(recipe);
      next.pose.enabled = true;
      applyRecipeCommand('Enable Pose Test', next);
    }
    posePlaying = !posePlaying;
  }

  function handleOutlinePackingChange(mode: OutlinePackingMode): void {
    const next = cloneRecipe(recipe);
    next.export.outlinePacking = mode;
    applyRecipeCommand(`Outline Packing (${mode})`, next);
  }

  function handleExportFlagChange(
    key: 'bakeTPose' | 'embedControlRigMeta' | 'flipOutlineV' | 'includeSpringBones' | 'includeTwistConstraints',
    checked: boolean,
    label: string,
  ): void {
    const next = cloneRecipe(recipe);
    next.export[key] = checked;
    applyRecipeCommand(label, next);
  }

  async function handleExportObj(): Promise<void> {
    if (!workerClient || isExporting) return;
    isExporting = true;
    errorMessage = null;
    statusMessage = 'Exporting lossless all-quad .obj...';
    try {
      const objText = await workerClient.exportObj(recipe);
      const blob = new Blob([objText], { type: 'text/plain;charset=utf-8' });
      triggerDownload(blob, `${recipe.archetype.id}.obj`);
      statusMessage = `Exported ${recipe.archetype.id}.obj (${(objText.length / 1024).toFixed(1)} KB)`;
    } catch (err) {
      errorMessage = err instanceof Error ? err.message : String(err);
      statusMessage = 'Export failed';
    } finally {
      isExporting = false;
    }
  }

  function triggerDownload(blob: Blob, filename: string): void {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function handleSaveRecipe(): void {
    try {
      const json = serializeRecipe(recipe);
      const blob = new Blob([json], { type: 'application/json' });
      triggerDownload(blob, `${recipe.archetype.id}.achr.json`);
      statusMessage = 'Saved recipe (.achr.json)';
      errorMessage = null;
    } catch (err) {
      errorMessage = err instanceof Error ? err.message : String(err);
    }
  }

  async function handleRecipeFileSelected(event: Event): Promise<void> {
    const input = event.currentTarget as HTMLInputElement;
    const file = input.files?.[0];
    input.value = '';
    if (!file) return;

    try {
      const text = await file.text();
      const loaded = deserializeRecipe(text);
      if (hasArchetype && loaded.archetype.topologyHash !== baseArchetypeMeta.topologyHash) {
        const dropped = loaded.sculpt.deltas.length;
        rebindRecipeToArchetype(loaded, baseArchetypeMeta);
        statusMessage = `Loaded "${file.name}" from a different base mesh` +
          (dropped > 0 ? ` (dropped ${dropped} sculpt deltas)` : '');
      } else {
        statusMessage = `Loaded recipe "${file.name}"`;
      }
      errorMessage = null;
      applyRecipeCommand('Load recipe', loaded);
    } catch (err) {
      errorMessage = err instanceof Error ? err.message : String(err);
    }
  }

  async function loadCustomArchetypeFiles(files: FileList | File[]): Promise<void> {
    if (!workerClient) return;
    const seq = ++loadSeq;
    try {
      statusMessage = 'Loading archetype...';
      errorMessage = null;
      const loaded = await workerClient.readArchetypeFiles(files);
      // A newer load started while reading: never hand the worker an older bundle.
      if (seq !== loadSeq) return;
      await workerClient.init(loaded.manifest, loaded.binary, loaded.recipe);
      // The worker accepted this bundle, so commit it unless a newer one already did.
      if (seq < committedSeq) return;
      committedSeq = seq;
      baseArchetypeMeta = {
        id: loaded.manifest.id,
        version: loaded.manifest.version,
        topologyHash: loaded.manifest.topologyHash,
        tagsHash: loaded.manifest.tagsHash,
        eyePivotOffset: [...loaded.manifest.eyePivotOffset],
      };
      history = new RecipeHistory(loaded.recipe);
      dragGuard = new DragSessionGuard(history);
      historyTick++;
      recipe = history.getCurrent();
      posePlaying = false;
      hasArchetype = true;
      viewport?.setPalette(recipe.materials);
      viewport?.setClothingColors(recipe.clothing.topColor, recipe.clothing.bottomColor);
      statusMessage = `Loaded archetype ${loaded.manifest.id}@${loaded.manifest.version}`;
      // Override any slider update sent with the previous recipe while init was in flight.
      workerClient.update(recipe);
    } catch (err) {
      if (seq !== loadSeq) return;
      // Apply any edits skipped while the rejected bundle was in flight.
      workerClient.update(recipe);
      statusMessage = 'Archetype load failed';
      errorMessage = err instanceof Error ? err.message : String(err);
    }
  }

  async function handleArchFileSelected(event: Event): Promise<void> {
    const input = event.currentTarget as HTMLInputElement;
    const files = input.files;
    if (files && files.length > 0) {
      await loadCustomArchetypeFiles(files);
    }
    input.value = '';
  }

  async function handleExportGlb(): Promise<void> {
    if (!workerClient || isExporting) return;
    isExporting = true;
    errorMessage = null;
    statusMessage = 'Packing scale-free .glb...';
    try {
      const glbBuffer = await workerClient.exportGlb(recipe);
      const blob = new Blob([glbBuffer], { type: 'model/gltf-binary' });
      triggerDownload(blob, `${recipe.archetype.id}.glb`);
      statusMessage = `Exported ${recipe.archetype.id}.glb (${(glbBuffer.byteLength / 1024).toFixed(1)} KB)`;
    } catch (err) {
      errorMessage = err instanceof Error ? err.message : String(err);
      statusMessage = 'Export failed';
    } finally {
      isExporting = false;
    }
  }

  function handleViewportDragOver(event: DragEvent): void {
    event.preventDefault();
    isDragOverViewport = true;
  }

  function handleViewportDragLeave(event: DragEvent): void {
    const current = event.currentTarget as HTMLElement | null;
    const related = event.relatedTarget as Node | null;
    if (current && related && current.contains(related)) {
      return;
    }
    isDragOverViewport = false;
  }

  async function handleViewportDrop(event: DragEvent): Promise<void> {
    event.preventDefault();
    isDragOverViewport = false;
    const files = event.dataTransfer?.files;
    if (files && files.length > 0) {
      await loadCustomArchetypeFiles(files);
    }
  }

  $effect(() => {
    const canvas = canvasEl;
    if (!canvas) return;

    let disposed = false;

    const vp = new WebGPUViewport({
      canvas,
      initialPalette: untrack(() => ({ ...recipe.materials })),
      initialOutlineThickness: untrack(() => outlineThickness),
    });
    viewport = vp;

    const client = new WorkerClient({
      onReady: (info) => {
        if (disposed) return;
        hasArchetype = true;
        statusMessage = `Archetype ready (${info.vertCount} verts, ${info.jointCount} joints)`;
        errorMessage = null;
      },
      onSnapshot: (snapshot) => {
        if (disposed) return;
        const recyclePayload = vp.applySnapshot(snapshot);
        client.recycle(recyclePayload);
        vertCount = snapshot.renderVertCount;
        triCount = Math.floor(snapshot.indexCount / 3);
        evalTimeMs = snapshot.evalTimeMs;
      },
      onError: (msg) => {
        if (disposed) return;
        errorMessage = msg;
      },
    });
    workerClient = client;

    void (async () => {
      try {
        const backend = await vp.init();
        if (disposed) return;
        backendName = backend;
        vp.setPalette(untrack(() => recipe.materials));
        vp.setClothingColors(
          untrack(() => recipe.clothing.topColor),
          untrack(() => recipe.clothing.bottomColor),
        );
        vp.setOutlineEnabled(untrack(() => outlineEnabled));
        vp.setOutlineThickness(untrack(() => outlineThickness));
        vp.setShadingMode(untrack(() => shadingMode));
        vp.setFlipOutlineV(untrack(() => shaderFlipOutlineV));
        if (!hasArchetype) {
          statusMessage = `Ready (${backend}) — load an .arch bundle to begin`;
        }
      } catch (err) {
        if (disposed) return;
        errorMessage = err instanceof Error ? err.message : String(err);
      }
    })();

    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === 'TEXTAREA' ||
          (target.tagName === 'INPUT' &&
            (target as HTMLInputElement).type === 'text'))
      ) {
        return;
      }
      if (!(e.ctrlKey || e.metaKey)) return;
      const key = e.key.toLowerCase();
      if (key === 'z' && !e.shiftKey) {
        e.preventDefault();
        handleUndo();
      } else if ((key === 'z' && e.shiftKey) || key === 'y') {
        e.preventDefault();
        handleRedo();
      }
    };

    const onWindowPointerUp = () => {
      if (dragGuard.isDragging()) {
        handleSliderPointerUp();
      }
    };

    const onWindowPointerCancel = () => {
      if (dragGuard.isDragging()) {
        handleSliderPointerCancel();
      }
    };

    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('pointerup', onWindowPointerUp);
    window.addEventListener('pointercancel', onWindowPointerCancel);

    return () => {
      disposed = true;
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('pointerup', onWindowPointerUp);
      window.removeEventListener('pointercancel', onWindowPointerCancel);
      client.dispose();
      vp.dispose();
      if (workerClient === client) workerClient = null;
      if (viewport === vp) viewport = null;
    };
  });

  $effect(() => {
    if (!posePlaying || !recipe.pose.enabled) return;

    let rafId = 0;
    let lastTime = performance.now();
    let playbackTimeSec = untrack(() => recipe.pose.timeSec);

    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - lastTime) / 1000);
      lastTime = now;
      playbackTimeSec = (playbackTimeSec + dt) % 60;
      const current = untrack(() => recipe);
      workerClient?.update({
        ...current,
        pose: { ...current.pose, timeSec: playbackTimeSec },
      });
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  });
</script>

<div class="studio-shell">
  <header class="topbar">
    <div class="topbar-brand">
      <span class="brand-dot"></span>
      <span>Anime Body Studio</span>
    </div>

    <div class="topbar-actions">
      <button
        class="btn"
        disabled={!canUndo}
        title={undoLabel ? `Undo: ${undoLabel} (Ctrl+Z)` : 'Nothing to undo'}
        onclick={handleUndo}
      >
        Undo
      </button>
      <button
        class="btn"
        disabled={!canRedo}
        title={redoLabel ? `Redo: ${redoLabel} (Ctrl+Shift+Z)` : 'Nothing to redo'}
        onclick={handleRedo}
      >
        Redo
      </button>
      <button class="btn" onclick={handleReset}>Reset</button>

      <span class="divider"></span>

      <button class="btn" onclick={handleSaveRecipe}>Save Recipe</button>
      <button class="btn" onclick={() => recipeFileInput?.click()}>
        Load Recipe
      </button>
      <button class="btn" onclick={() => archFileInput?.click()}>
        Load .arch
      </button>
      <button
        class="btn btn-primary"
        disabled={!hasArchetype || isExporting}
        onclick={handleExportGlb}
      >
        {isExporting ? 'Exporting...' : 'Export .glb'}
      </button>
      <button
        class="btn"
        disabled={!hasArchetype || isExporting}
        title="Export VRM 1.0 with forced T-pose bake, expressions, and MToon materials"
        onclick={handleExportVrm}
      >
        Export .vrm
      </button>
      <button
        class="btn"
        disabled={!hasArchetype || isExporting}
        title="Export lossless all-quad Wavefront .obj for DCC editing"
        onclick={handleExportObj}
      >
        Export .obj
      </button>

      <span class="divider"></span>

      <button class="btn" onclick={() => viewport?.resetCamera()}>
        Reset Cam
      </button>

      <div class="telemetry-badge">
        <span class={['backend-pill', backendName === 'WebGPU' && 'webgpu']}>
          {backendName}
        </span>
        <span>{vertCount}v / {triCount}t</span>
        <span>{evalTimeMs.toFixed(1)} ms</span>
      </div>
    </div>

    <input
      bind:this={recipeFileInput}
      class="hidden-input"
      type="file"
      accept=".json,.achr.json"
      onchange={handleRecipeFileSelected}
    />
    <input
      bind:this={archFileInput}
      class="hidden-input"
      type="file"
      multiple
      accept=".json,.bin,.arch.json,.arch.bin"
      onchange={handleArchFileSelected}
    />
  </header>

  <main class="workspace">
    <section
      class="viewport-pane"
      aria-label="3D Character Viewport"
      ondragover={handleViewportDragOver}
      ondragleave={handleViewportDragLeave}
      ondrop={handleViewportDrop}
    >
      <canvas bind:this={canvasEl} class="viewport-canvas"></canvas>

      <div class="viewport-overlay">
        <span class="status-chip">{statusMessage}</span>
        {#if errorMessage}
          <span class="status-chip error">{errorMessage}</span>
        {/if}
      </div>

      {#if !hasArchetype && !isDragOverViewport}
        <div class="drop-overlay">
          No base mesh loaded — drop an .arch.json + .arch.bin bundle here or click Load .arch
        </div>
      {/if}

      {#if isDragOverViewport}
        <div class="drop-overlay">
          Drop .arch.json + .arch.bin to load custom archetype
        </div>
      {/if}
    </section>

    <aside class="inspector">
      <section class="section">
        <div class="section-header">
          <span>Proportions</span>
        </div>
        {#each PROPORTION_SLIDERS as item (item.key)}
          <div class="slider-row">
            <div class="slider-label-row">
              <span>{item.label}</span>
              <span class="slider-value">
                {recipe.proportions[item.key].toFixed(2)}×
              </span>
            </div>
            <input
              type="range"
              min={item.min}
              max={item.max}
              step="0.01"
              value={recipe.proportions[item.key]}
              onpointerdown={() => handleSliderPointerDown(item.label)}
              oninput={(e) =>
                handleProportionInput(
                  item.key,
                  item.label,
                  Number((e.currentTarget as HTMLInputElement).value),
                )}
              onpointerup={handleSliderPointerUp}
              onpointercancel={handleSliderPointerCancel}
              onchange={handleSliderPointerUp}
            />
          </div>
        {/each}
      </section>

      <section class="section">
        <div class="section-header">
          <span>Face & Eyes</span>
        </div>

        {#each FACE_SHAPE_SLIDERS as item (item.key)}
          <div class="slider-row">
            <div class="slider-label-row">
              <span>{item.label}</span>
              <span class="slider-value">
                {recipe.face.shape[item.key].toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min={item.min}
              max={item.max}
              step="0.02"
              value={recipe.face.shape[item.key]}
              onpointerdown={() => handleSliderPointerDown(item.label)}
              oninput={(e) =>
                handleFaceShapeInput(
                  item.key,
                  item.label,
                  Number((e.currentTarget as HTMLInputElement).value),
                )}
              onpointerup={handleSliderPointerUp}
              onpointercancel={handleSliderPointerCancel}
              onchange={handleSliderPointerUp}
            />
          </div>
        {/each}

        <div class="slider-row">
          <div class="slider-label-row">
            <span>Eye Pivot Z (Behind Iris)</span>
            <span class="slider-value">
              {(recipe.face.eyePivotOffset[2] * 1000).toFixed(1)} mm
            </span>
          </div>
          <input
            type="range"
            min={EYE_PIVOT_BOUNDS.min}
            max={EYE_PIVOT_BOUNDS.max}
            step="0.001"
            value={recipe.face.eyePivotOffset[2]}
            onpointerdown={() => handleSliderPointerDown('Eye Pivot Z')}
            oninput={(e) =>
              handleEyePivotZInput(
                Number((e.currentTarget as HTMLInputElement).value),
              )}
            onpointerup={handleSliderPointerUp}
            onpointercancel={handleSliderPointerCancel}
            onchange={handleSliderPointerUp}
          />
        </div>

        <div class="slider-row">
          <div class="slider-label-row">
            <span>Eye Gaze Yaw</span>
            <span class="slider-value">{recipe.face.eyeGaze.yaw.toFixed(0)}°</span>
          </div>
          <input
            type="range"
            min={EYE_GAZE_BOUNDS.yaw.min}
            max={EYE_GAZE_BOUNDS.yaw.max}
            step="1"
            value={recipe.face.eyeGaze.yaw}
            onpointerdown={() => handleSliderPointerDown('Eye Gaze Yaw')}
            oninput={(e) =>
              handleEyeGazeInput(
                'yaw',
                Number((e.currentTarget as HTMLInputElement).value),
              )}
            onpointerup={handleSliderPointerUp}
            onpointercancel={handleSliderPointerCancel}
            onchange={handleSliderPointerUp}
          />
        </div>

        <div class="slider-row">
          <div class="slider-label-row">
            <span>Eye Gaze Pitch</span>
            <span class="slider-value">{recipe.face.eyeGaze.pitch.toFixed(0)}°</span>
          </div>
          <input
            type="range"
            min={EYE_GAZE_BOUNDS.pitch.min}
            max={EYE_GAZE_BOUNDS.pitch.max}
            step="1"
            value={recipe.face.eyeGaze.pitch}
            onpointerdown={() => handleSliderPointerDown('Eye Gaze Pitch')}
            oninput={(e) =>
              handleEyeGazeInput(
                'pitch',
                Number((e.currentTarget as HTMLInputElement).value),
              )}
            onpointerup={handleSliderPointerUp}
            onpointercancel={handleSliderPointerCancel}
            onchange={handleSliderPointerUp}
          />
        </div>

        <div class="control-row">
          <span>Expression</span>
          <select
            value={recipe.face.expression.preset}
            onchange={(e) =>
              handleExpressionPresetChange(
                (e.currentTarget as HTMLSelectElement).value as ExpressionPreviewName,
              )}
          >
            {#each EXPRESSION_PREVIEW_PRESETS as preset (preset)}
              <option value={preset}>{preset}</option>
            {/each}
          </select>
        </div>

        <div class="slider-row">
          <div class="slider-label-row">
            <span>Expression Weight</span>
            <span class="slider-value">
              {recipe.face.expression.weight.toFixed(2)}
            </span>
          </div>
          <input
            type="range"
            min="0"
            max="1"
            step="0.01"
            value={recipe.face.expression.weight}
            onpointerdown={() => handleSliderPointerDown('Expression Weight')}
            oninput={(e) =>
              handleExpressionWeightInput(
                Number((e.currentTarget as HTMLInputElement).value),
              )}
            onpointerup={handleSliderPointerUp}
            onpointercancel={handleSliderPointerCancel}
            onchange={handleSliderPointerUp}
          />
        </div>
      </section>

      <section class="section">
        <div class="section-header">
          <span>Hair</span>
        </div>

        <div class="control-row">
          <span>Preset</span>
          <select
            value={recipe.hair.preset}
            onchange={(e) =>
              handleHairPresetChange(
                (e.currentTarget as HTMLSelectElement).value as HairPresetId,
              )}
          >
            {#each HAIR_PRESETS as preset (preset)}
              <option value={preset}>{preset}</option>
            {/each}
          </select>
        </div>

        <div class="segmented four">
          {#each HAIR_PROFILES as prof (prof)}
            <button
              class={['seg-btn', recipe.hair.profile === prof && 'active']}
              onclick={() => handleHairProfileChange(prof)}
            >
              {prof}
            </button>
          {/each}
        </div>

        <div class="control-row">
          <span>Tips</span>
          <div class="segmented" style="width: 150px">
            {#each HAIR_TIP_MODES as mode (mode)}
              <button
                class={['seg-btn', recipe.hair.tipMode === mode && 'active']}
                onclick={() => handleHairTipModeChange(mode)}
              >
                {mode}
              </button>
            {/each}
          </div>
        </div>

        <div class="control-row">
          <label class="toggle-label">
            <input
              type="checkbox"
              checked={recipe.hair.mirrorSymmetry}
              onchange={(e) =>
                handleHairMirrorToggle(
                  (e.currentTarget as HTMLInputElement).checked,
                )}
            />
            <span>Mirror Hair Symmetry</span>
          </label>
        </div>

        {#each HAIR_SLIDERS as item (item.key)}
          <div class="slider-row">
            <div class="slider-label-row">
              <span>{item.label}</span>
              <span class="slider-value">
                {item.key === 'strandCount' || item.key === 'braidSegments'
                  ? recipe.hair[item.key]
                  : item.key === 'scalpOffset'
                    ? `${(recipe.hair.scalpOffset * 1000).toFixed(1)} mm`
                    : `${recipe.hair[item.key].toFixed(2)}`}
              </span>
            </div>
            <input
              type="range"
              min={item.min}
              max={item.max}
              step={item.step}
              value={recipe.hair[item.key]}
              onpointerdown={() => handleSliderPointerDown(item.label)}
              oninput={(e) =>
                handleHairSliderInput(
                  item.key,
                  item.label,
                  Number((e.currentTarget as HTMLInputElement).value),
                )}
              onpointerup={handleSliderPointerUp}
              onpointercancel={handleSliderPointerCancel}
              onchange={handleSliderPointerUp}
            />
          </div>
        {/each}
      </section>

      <section class="section">
        <div class="section-header">
          <span>Clothing</span>
        </div>

        <div class="control-row">
          <span>Outfit</span>
          <select
            value={recipe.clothing.outfitPreset}
            onchange={(e) =>
              handleOutfitPresetChange(
                (e.currentTarget as HTMLSelectElement).value as OutfitPresetId,
              )}
          >
            {#each OUTFIT_PRESETS as preset (preset)}
              <option value={preset}>{preset}</option>
            {/each}
          </select>
        </div>

        <div class="control-row">
          <span>Top</span>
          <select
            value={recipe.clothing.top}
            onchange={(e) =>
              handleClothingSelect('top', (e.currentTarget as HTMLSelectElement).value as TopStyle)}
          >
            {#each TOP_STYLES as st (st)}
              <option value={st}>{st}</option>
            {/each}
          </select>
        </div>

        <div class="control-row">
          <span>Bottom</span>
          <select
            value={recipe.clothing.bottom}
            onchange={(e) =>
              handleClothingSelect('bottom', (e.currentTarget as HTMLSelectElement).value as BottomStyle)}
          >
            {#each BOTTOM_STYLES as st (st)}
              <option value={st}>{st}</option>
            {/each}
          </select>
        </div>

        <div class="control-row">
          <span>Socks</span>
          <select
            value={recipe.clothing.socks}
            onchange={(e) =>
              handleClothingSelect('socks', (e.currentTarget as HTMLSelectElement).value as SockStyle)}
          >
            {#each SOCK_STYLES as st (st)}
              <option value={st}>{st}</option>
            {/each}
          </select>
        </div>

        <div class="control-row">
          <span>Occlusion</span>
          <div class="segmented" style="width: 170px">
            {#each OCCLUSION_MODES as mode (mode)}
              <button
                class={['seg-btn', recipe.clothing.occlusionMode === mode && 'active']}
                onclick={() => handleClothingSelect('occlusionMode', mode as OcclusionMode)}
              >
                {mode === 'modular_body' ? 'Modular' : 'Baked'}
              </button>
            {/each}
          </div>
        </div>

        <div class="control-row">
          <label class="toggle-label">
            <input
              type="checkbox"
              checked={recipe.clothing.repackUvAtlas}
              onchange={(e) =>
                handleClothingRepackToggle((e.currentTarget as HTMLInputElement).checked)}
            />
            <span>Repack UV Atlas (Skyline)</span>
          </label>
        </div>

        <div class="color-grid">
          <label class="color-item">
            <span>Top Color</span>
            <input
              type="color"
              value={recipe.clothing.topColor}
              oninput={(e) => handleClothingColorInput('topColor', (e.currentTarget as HTMLInputElement).value)}
              onchange={(e) => handleClothingColorCommit('topColor', (e.currentTarget as HTMLInputElement).value)}
            />
          </label>
          <label class="color-item">
            <span>Bottom Color</span>
            <input
              type="color"
              value={recipe.clothing.bottomColor}
              oninput={(e) => handleClothingColorInput('bottomColor', (e.currentTarget as HTMLInputElement).value)}
              onchange={(e) => handleClothingColorCommit('bottomColor', (e.currentTarget as HTMLInputElement).value)}
            />
          </label>
        </div>

        {#each CLOTHING_SLIDERS as item (item.key)}
          <div class="slider-row">
            <div class="slider-label-row">
              <span>{item.label}</span>
              <span class="slider-value">
                {item.key === 'pleatCount'
                  ? recipe.clothing.pleatCount
                  : `${(recipe.clothing[item.key] * 1000).toFixed(0)} mm`}
              </span>
            </div>
            <input
              type="range"
              min={item.min}
              max={item.max}
              step={item.step}
              value={recipe.clothing[item.key]}
              onpointerdown={() => handleSliderPointerDown(item.label)}
              oninput={(e) =>
                handleClothingSliderInput(
                  item.key,
                  item.label,
                  Number((e.currentTarget as HTMLInputElement).value),
                )}
              onpointerup={handleSliderPointerUp}
              onpointercancel={handleSliderPointerCancel}
              onchange={handleSliderPointerUp}
            />
          </div>
        {/each}
      </section>

      <section class="section">
        <div class="section-header">
          <span>Body Anatomy & SubD</span>
        </div>

        {#each ANATOMY_SLIDERS as item (item.key)}
          <div class="slider-row">
            <div class="slider-label-row">
              <span>{item.label}</span>
              <span class="slider-value">
                {recipe.anatomy[item.key].toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min={item.min}
              max={item.max}
              step="0.02"
              value={recipe.anatomy[item.key]}
              onpointerdown={() => handleSliderPointerDown(item.label)}
              oninput={(e) =>
                handleAnatomyInput(
                  item.key,
                  item.label,
                  Number((e.currentTarget as HTMLInputElement).value),
                )}
              onpointerup={handleSliderPointerUp}
              onpointercancel={handleSliderPointerCancel}
              onchange={handleSliderPointerUp}
            />
          </div>
        {/each}

        <div class="control-row">
          <span>SubD Level</span>
          <div class="segmented" style="width: 150px">
            <button
              class={['seg-btn', recipe.subdivLevel === 0 && 'active']}
              onclick={() => handleSubdivLevelChange(0)}
            >
              Base (0)
            </button>
            <button
              class={['seg-btn', recipe.subdivLevel === 1 && 'active']}
              onclick={() => handleSubdivLevelChange(1)}
            >
              SubD 1
            </button>
          </div>
        </div>
      </section>

      <section class="section">
        <div class="section-header">
          <span>Symmetry & Sculpt</span>
          <button
            class="btn"
            disabled={recipe.sculpt.deltas.length === 0}
            onclick={handleClearSculpt}
          >
            Clear ({recipe.sculpt.deltas.length})
          </button>
        </div>

        <div class="color-grid">
          {#each SYMMETRY_LAYERS as layer (layer.key)}
            <label class="toggle-label">
              <input
                type="checkbox"
                checked={recipe.symmetry[layer.key]}
                onchange={(e) =>
                  handleSymmetryToggle(
                    layer.key,
                    (e.currentTarget as HTMLInputElement).checked,
                  )}
              />
              <span>{layer.label}</span>
            </label>
          {/each}
        </div>
      </section>

      <section class="section">
        <div class="section-header">
          <span>Pose Test</span>
          <button class="btn" onclick={handleTogglePosePlay}>
            {posePlaying ? 'Pause' : 'Play'}
          </button>
        </div>

        <div class="control-row">
          <label class="toggle-label">
            <input
              type="checkbox"
              checked={recipe.pose.enabled}
              onchange={(e) =>
                handlePoseEnabledToggle(
                  (e.currentTarget as HTMLInputElement).checked,
                )}
            />
            <span>Enable Pose Preview</span>
          </label>
        </div>

        <div class="control-row">
          <span>Skinning</span>
          <div class="segmented" style="width: 150px">
            <button
              class={['seg-btn', recipe.pose.skinningMode === 'lbs' && 'active']}
              onclick={() => handleSkinningModeChange('lbs')}
            >
              LBS
            </button>
            <button
              class={['seg-btn', recipe.pose.skinningMode === 'dqs' && 'active']}
              onclick={() => handleSkinningModeChange('dqs')}
            >
              DQS
            </button>
          </div>
        </div>

        <div class="control-row">
          <span>Clip</span>
          <select
            value={recipe.pose.clipName}
            onchange={(e) =>
              handlePoseClipChange(
                (e.currentTarget as HTMLSelectElement).value as PoseClip,
              )}
          >
            <option value="idle">idle</option>
            <option value="wave">wave</option>
            <option value="squat">squat</option>
          </select>
        </div>

        <div class="control-row">
          <label class="toggle-label">
            <input
              type="checkbox"
              checked={recipe.pose.ik?.enabled ?? false}
              onchange={(e) =>
                handleIkToggle((e.currentTarget as HTMLInputElement).checked)}
            />
            <span>2-Bone Arm IK</span>
          </label>
          <label class="toggle-label">
            <input
              type="checkbox"
              checked={recipe.pose.ik?.eyeAimEnabled ?? false}
              onchange={(e) =>
                handleEyeAimToggle((e.currentTarget as HTMLInputElement).checked)}
            />
            <span>Eye Aim</span>
          </label>
        </div>

        {#if recipe.pose.ik?.enabled}
          <div class="slider-row">
            <div class="slider-label-row">
              <span>Hand L Target Y</span>
              <span class="slider-value">{recipe.pose.ik.handLTarget[1].toFixed(2)} m</span>
            </div>
            <input
              type="range"
              min="0.6"
              max="1.75"
              step="0.02"
              value={recipe.pose.ik.handLTarget[1]}
              onpointerdown={() => handleSliderPointerDown('Hand L IK Y')}
              oninput={(e) =>
                handleIkTargetInput('handLTarget', 1, Number((e.currentTarget as HTMLInputElement).value))}
              onpointerup={handleSliderPointerUp}
              onpointercancel={handleSliderPointerCancel}
              onchange={handleSliderPointerUp}
            />
          </div>
          <div class="slider-row">
            <div class="slider-label-row">
              <span>Hand R Target Y</span>
              <span class="slider-value">{recipe.pose.ik.handRTarget[1].toFixed(2)} m</span>
            </div>
            <input
              type="range"
              min="0.6"
              max="1.75"
              step="0.02"
              value={recipe.pose.ik.handRTarget[1]}
              onpointerdown={() => handleSliderPointerDown('Hand R IK Y')}
              oninput={(e) =>
                handleIkTargetInput('handRTarget', 1, Number((e.currentTarget as HTMLInputElement).value))}
              onpointerup={handleSliderPointerUp}
              onpointercancel={handleSliderPointerCancel}
              onchange={handleSliderPointerUp}
            />
          </div>
        {/if}
      </section>

      <section class="section">
        <div class="section-header">
          <span>Look & Diagnostics</span>
        </div>

        <div class="segmented four">
          {#each SHADING_MODES as mode (mode.value)}
            <button
              class={['seg-btn', shadingMode === mode.value && 'active']}
              onclick={() => handleShadingModeChange(mode.value)}
            >
              {mode.label}
            </button>
          {/each}
        </div>

        <div class="control-row">
          <label class="toggle-label">
            <input
              type="checkbox"
              checked={outlineEnabled}
              onchange={(e) =>
                handleOutlineToggle(
                  (e.currentTarget as HTMLInputElement).checked,
                )}
            />
            <span>Inverted-Hull Outline</span>
          </label>
        </div>

        <div class="slider-row">
          <div class="slider-label-row">
            <span>Outline Thickness</span>
            <span class="slider-value">
              {(outlineThickness * 1000).toFixed(1)} mm
            </span>
          </div>
          <input
            type="range"
            min="0.001"
            max="0.025"
            step="0.001"
            value={outlineThickness}
            oninput={(e) =>
              handleOutlineThicknessInput(
                Number((e.currentTarget as HTMLInputElement).value),
              )}
          />
        </div>

        <div class="control-row">
          <label class="toggle-label">
            <input
              type="checkbox"
              checked={shaderFlipOutlineV}
              onchange={(e) =>
                handleShaderFlipOutlineV(
                  (e.currentTarget as HTMLInputElement).checked,
                )}
            />
            <span>Flip Outline V (Diagnostic)</span>
          </label>
        </div>

        <div class="color-grid">
          <label class="color-item">
            <span>Skin Base</span>
            <input
              type="color"
              value={recipe.materials.skinBase}
              oninput={(e) =>
                handleColorInput(
                  'skinBase',
                  (e.currentTarget as HTMLInputElement).value,
                )}
              onchange={(e) =>
                handleColorCommit(
                  'skinBase',
                  (e.currentTarget as HTMLInputElement).value,
                )}
            />
          </label>
          <label class="color-item">
            <span>Skin Shadow</span>
            <input
              type="color"
              value={recipe.materials.skinShadow}
              oninput={(e) =>
                handleColorInput(
                  'skinShadow',
                  (e.currentTarget as HTMLInputElement).value,
                )}
              onchange={(e) =>
                handleColorCommit(
                  'skinShadow',
                  (e.currentTarget as HTMLInputElement).value,
                )}
            />
          </label>
          <label class="color-item">
            <span>Outline</span>
            <input
              type="color"
              value={recipe.materials.outlineColor}
              oninput={(e) =>
                handleColorInput(
                  'outlineColor',
                  (e.currentTarget as HTMLInputElement).value,
                )}
              onchange={(e) =>
                handleColorCommit(
                  'outlineColor',
                  (e.currentTarget as HTMLInputElement).value,
                )}
            />
          </label>
          <label class="color-item">
            <span>Eyes</span>
            <input
              type="color"
              value={recipe.materials.eyeColor}
              oninput={(e) =>
                handleColorInput(
                  'eyeColor',
                  (e.currentTarget as HTMLInputElement).value,
                )}
              onchange={(e) =>
                handleColorCommit(
                  'eyeColor',
                  (e.currentTarget as HTMLInputElement).value,
                )}
            />
          </label>
          <label class="color-item">
            <span>Hair</span>
            <input
              type="color"
              value={recipe.materials.hairColor}
              oninput={(e) =>
                handleColorInput(
                  'hairColor',
                  (e.currentTarget as HTMLInputElement).value,
                )}
              onchange={(e) =>
                handleColorCommit(
                  'hairColor',
                  (e.currentTarget as HTMLInputElement).value,
                )}
            />
          </label>
          <label class="color-item">
            <span>Rim</span>
            <input
              type="color"
              value={recipe.materials.rimColor}
              oninput={(e) =>
                handleColorInput(
                  'rimColor',
                  (e.currentTarget as HTMLInputElement).value,
                )}
              onchange={(e) =>
                handleColorCommit(
                  'rimColor',
                  (e.currentTarget as HTMLInputElement).value,
                )}
            />
          </label>
        </div>

        {#each RAMP_SLIDERS as item (item.key)}
          <div class="slider-row">
            <div class="slider-label-row">
              <span>{item.label}</span>
              <span class="slider-value">
                {recipe.materials[item.key].toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min={item.min}
              max={item.max}
              step={item.step}
              value={recipe.materials[item.key]}
              onpointerdown={() => handleSliderPointerDown(item.label)}
              oninput={(e) =>
                handleRampInput(
                  item.key,
                  item.label,
                  Number((e.currentTarget as HTMLInputElement).value),
                )}
              onpointerup={handleSliderPointerUp}
              onpointercancel={handleSliderPointerCancel}
              onchange={handleSliderPointerUp}
            />
          </div>
        {/each}
      </section>

      <section class="section">
        <div class="section-header">
          <span>Export Settings</span>
        </div>

        <div class="slider-row">
          <span>Outline Attribute Packing</span>
          <div class="segmented">
            <button
              class={['seg-btn', recipe.export.outlinePacking === 'texcoord' && 'active']}
              onclick={() => handleOutlinePackingChange('texcoord')}
            >
              TEXCOORD_1/2
            </button>
            <button
              class={['seg-btn', recipe.export.outlinePacking === 'color0' && 'active']}
              onclick={() => handleOutlinePackingChange('color0')}
            >
              COLOR_0
            </button>
          </div>
        </div>

        <div class="control-row">
          <label class="toggle-label">
            <input
              type="checkbox"
              checked={recipe.export.bakeTPose}
              onchange={(e) =>
                handleExportFlagChange(
                  'bakeTPose',
                  (e.currentTarget as HTMLInputElement).checked,
                  'Toggle Bake T-Pose',
                )}
            />
            <span>Bake T-Pose (VRM/Game)</span>
          </label>
        </div>

        <div class="control-row">
          <label class="toggle-label">
            <input
              type="checkbox"
              checked={recipe.export.embedControlRigMeta}
              onchange={(e) =>
                handleExportFlagChange(
                  'embedControlRigMeta',
                  (e.currentTarget as HTMLInputElement).checked,
                  'Toggle controlRigMeta',
                )}
            />
            <span>Embed controlRigMeta</span>
          </label>
        </div>

        <div class="control-row">
          <label class="toggle-label">
            <input
              type="checkbox"
              checked={recipe.export.flipOutlineV}
              onchange={(e) =>
                handleExportFlagChange(
                  'flipOutlineV',
                  (e.currentTarget as HTMLInputElement).checked,
                  'Toggle Export Flip Outline V',
                )}
            />
            <span>Flip Outline V on Export</span>
          </label>
        </div>

        <div class="control-row">
          <label class="toggle-label">
            <input
              type="checkbox"
              checked={recipe.export.includeSpringBones ?? true}
              onchange={(e) =>
                handleExportFlagChange(
                  'includeSpringBones',
                  (e.currentTarget as HTMLInputElement).checked,
                  'Toggle VRM SpringBones',
                )}
            />
            <span>VRM SpringBones (Physics)</span>
          </label>
        </div>

        <div class="control-row">
          <label class="toggle-label">
            <input
              type="checkbox"
              checked={recipe.export.includeTwistConstraints ?? true}
              onchange={(e) =>
                handleExportFlagChange(
                  'includeTwistConstraints',
                  (e.currentTarget as HTMLInputElement).checked,
                  'Toggle VRM Twist Constraints',
                )}
            />
            <span>VRM Twist Roll Drivers</span>
          </label>
        </div>
      </section>

      <div class="meta-foot">
        {recipe.archetype.id}@{recipe.archetype.version} · topo {recipe.archetype.topologyHash}
      </div>
    </aside>
  </main>
</div>
