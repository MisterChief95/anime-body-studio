<script lang="ts">
  import { untrack } from 'svelte';
  import type {
    CharacterRecipe,
    MaterialPalette,
    OutlinePackingMode,
    ProportionParams,
    SkinningMode,
  } from '../core/types.ts';
  import {
    PROPORTION_BOUNDS,
    RecipeHistory,
    cloneRecipe,
    createDefaultRecipe,
    deserializeRecipe,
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
  type PoseClip = CharacterRecipe['pose']['clipName'];

  const PROPORTION_SLIDERS: Array<{ key: ProportionKey; label: string }> = [
    { key: 'height', label: 'Height' },
    { key: 'legLength', label: 'Leg Length' },
    { key: 'shoulderWidth', label: 'Shoulder Width' },
    { key: 'hipWidth', label: 'Hip Width' },
    { key: 'headScale', label: 'Head Scale' },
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

  let statusMessage = $state('Initializing WebGPU viewport & CoreWorker...');
  let errorMessage = $state<string | null>(null);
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

  function applyRecipeCommand(label: string, nextRecipe: CharacterRecipe): void {
    const committed = history.applyCommand(label, nextRecipe);
    if (committed) {
      historyTick++;
    }
    recipe = history.getCurrent();
    viewport?.setPalette(recipe.materials);
    workerClient?.update(recipe);
  }

  function handleUndo(): void {
    const prev = history.undo();
    if (!prev) return;
    historyTick++;
    recipe = prev;
    viewport?.setPalette(recipe.materials);
    workerClient?.update(recipe);
  }

  function handleRedo(): void {
    const next = history.redo();
    if (!next) return;
    historyTick++;
    recipe = next;
    viewport?.setPalette(recipe.materials);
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

  function handleColorInput(key: keyof MaterialPalette, hex: string): void {
    recipe.materials[key] = hex;
    viewport?.setPalette(recipe.materials);
  }

  function handleColorCommit(key: keyof MaterialPalette, hex: string): void {
    const next = cloneRecipe(history.getCurrent());
    next.materials[key] = hex;
    applyRecipeCommand(`Change ${key}`, next);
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
    key: 'bakeTPose' | 'embedControlRigMeta' | 'flipOutlineV',
    checked: boolean,
    label: string,
  ): void {
    const next = cloneRecipe(recipe);
    next.export[key] = checked;
    applyRecipeCommand(label, next);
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
      if (loaded.archetype.topologyHash !== baseArchetypeMeta.topologyHash) {
        statusMessage = `Loaded recipe (warning: topologyHash mismatch ${loaded.archetype.topologyHash})`;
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
    try {
      statusMessage = 'Loading custom archetype...';
      errorMessage = null;
      const loaded = await workerClient.loadArchetypeFromFiles(files);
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
      viewport?.setPalette(recipe.materials);
      statusMessage = `Loaded archetype ${loaded.manifest.id}@${loaded.manifest.version}`;
    } catch (err) {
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
    } finally {
      isExporting = false;
    }
  }

  function handleViewportDragOver(event: DragEvent): void {
    event.preventDefault();
    isDragOverViewport = true;
  }

  function handleViewportDragLeave(): void {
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
        statusMessage = `Archetype ready (${info.vertCount} quads verts, ${info.jointCount} joints)`;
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

        const loaded = await client.loadDefaultArchetype();
        if (disposed) return;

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
        vp.setPalette(recipe.materials);
        vp.setOutlineEnabled(outlineEnabled);
        vp.setOutlineThickness(outlineThickness);
        vp.setShadingMode(shadingMode);
        vp.setFlipOutlineV(shaderFlipOutlineV);
        statusMessage = `Ready (${backend})`;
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

    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - lastTime) / 1000);
      lastTime = now;
      const nextTime = (recipe.pose.timeSec + dt) % 60;
      recipe.pose.timeSec = nextTime;
      workerClient?.update(recipe);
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
        disabled={isExporting}
        onclick={handleExportGlb}
      >
        {isExporting ? 'Exporting...' : 'Export .glb'}
      </button>

      <span class="divider"></span>

      <button class="btn" onclick={() => viewport?.resetCamera()}>
        Reset Cam
      </button>

      <div class="telemetry-badge">
        <span class="backend-pill" class:webgpu={backendName === 'WebGPU'}>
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
      role="region"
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
          {@const bounds = PROPORTION_BOUNDS[item.key]}
          <div class="slider-row">
            <div class="slider-label-row">
              <span>{item.label}</span>
              <span class="slider-value">
                {recipe.proportions[item.key].toFixed(2)}×
              </span>
            </div>
            <input
              type="range"
              min={bounds.min}
              max={bounds.max}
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
              class="seg-btn"
              class:active={recipe.pose.skinningMode === 'lbs'}
              onclick={() => handleSkinningModeChange('lbs')}
            >
              LBS
            </button>
            <button
              class="seg-btn"
              class:active={recipe.pose.skinningMode === 'dqs'}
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
      </section>

      <section class="section">
        <div class="section-header">
          <span>Look & Diagnostics</span>
        </div>

        <div class="segmented four">
          {#each SHADING_MODES as mode (mode.value)}
            <button
              class="seg-btn"
              class:active={shadingMode === mode.value}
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
        </div>
      </section>

      <section class="section">
        <div class="section-header">
          <span>Export Settings</span>
        </div>

        <div class="slider-row">
          <span>Outline Attribute Packing</span>
          <div class="segmented">
            <button
              class="seg-btn"
              class:active={recipe.export.outlinePacking === 'texcoord'}
              onclick={() => handleOutlinePackingChange('texcoord')}
            >
              TEXCOORD_1/2
            </button>
            <button
              class="seg-btn"
              class:active={recipe.export.outlinePacking === 'color0'}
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
      </section>

      <div class="meta-foot">
        {recipe.archetype.id}@{recipe.archetype.version} · topo {recipe.archetype.topologyHash}
      </div>
    </aside>
  </main>
</div>
