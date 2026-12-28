import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import type { RenderSnapshot } from '../src/core/types.ts';
import {
  RecipeHistory,
  cloneRecipe,
  createDefaultRecipe,
} from '../src/core/io/RecipeSchema.ts';
import { octDecode, octEncode } from '../src/core/mesh/Normals.ts';
import {
  DragSessionGuard,
  extractRecyclePayload,
  hasCompleteRecycleBuffers,
  shouldRebuildGeometryTopology,
} from '../src/renderer/BufferRecycleHelper.ts';

function makeDummySnapshot(frameId = 1, topologyRevision = 1, vertCount = 4, indexCount = 6): RenderSnapshot {
  return {
    frameId,
    topologyRevision,
    renderVertCount: vertCount,
    indexCount,
    positions: new Float32Array(vertCount * 3),
    normals: new Float32Array(vertCount * 3),
    tangents: new Float32Array(vertCount * 4),
    uv0: new Float32Array(vertCount * 2),
    outlineOct: new Float32Array(vertCount * 2),
    outlineParams: new Float32Array(vertCount * 2),
    indices: new Uint32Array(indexCount),
    evalTimeMs: 2.5,
  };
}

function makeTestRecipe() {
  return createDefaultRecipe({
    id: 'placeholder_v1',
    version: '1.0.0',
    topologyHash: 'da3863513608a20f',
    tagsHash: 'aed0a4f2e717e49f',
    eyePivotOffset: [0, 0, -0.014],
  });
}

test('extractRecyclePayload returns all 7 unique ArrayBuffers and ignores detached/empty buffers safely', () => {
  assert.equal(extractRecyclePayload(null), null);
  assert.equal(extractRecyclePayload(undefined), null);

  const snap = makeDummySnapshot();
  const payload = extractRecyclePayload(snap);
  assert.ok(payload !== null);
  assert.equal(payload.complete, true);
  assert.equal(payload.transferList.length, 7);
  assert.equal(new Set(payload.transferList).size, 7);
  assert.equal(hasCompleteRecycleBuffers(payload.buffers), true);
  assert.equal(payload.buffers.positions, snap.positions.buffer);
  assert.equal(payload.buffers.normals, snap.normals.buffer);
  assert.equal(payload.buffers.tangents, snap.tangents.buffer);
  assert.equal(payload.buffers.uv0, snap.uv0.buffer);
  assert.equal(payload.buffers.outlineOct, snap.outlineOct.buffer);
  assert.equal(payload.buffers.outlineParams, snap.outlineParams.buffer);
  assert.equal(payload.buffers.indices, snap.indices.buffer);

  // Detach positions.buffer via structuredClone transfer and replace uv0 with 0-length view
  const detachedTarget = snap.positions.buffer;
  structuredClone(detachedTarget, { transfer: [detachedTarget] });
  assert.equal(snap.positions.buffer.byteLength, 0);
  snap.uv0 = new Float32Array(0);

  const partial = extractRecyclePayload(snap);
  assert.ok(partial !== null);
  assert.equal(partial.complete, false);
  assert.equal(partial.transferList.length, 5);
  assert.equal(hasCompleteRecycleBuffers(partial.buffers), false);
  assert.equal(partial.buffers.positions, undefined);
  assert.equal(partial.buffers.uv0, undefined);

  // Deduplicate if two TypedArrays alias the same ArrayBuffer
  const sharedBuf = new ArrayBuffer(64);
  const aliasedSnap = makeDummySnapshot();
  aliasedSnap.positions = new Float32Array(sharedBuf, 0, 8);
  aliasedSnap.normals = new Float32Array(sharedBuf, 32, 8);
  const deduped = extractRecyclePayload(aliasedSnap);
  assert.ok(deduped !== null);
  assert.equal(deduped.complete, true);
  assert.equal(deduped.transferList.length, 6);
  assert.equal(new Set(deduped.transferList).size, 6);
});

test('shouldRebuildGeometryTopology detects topologyRevision, vertCount, or indexCount changes', () => {
  const snap = makeDummySnapshot(1, 3, 12, 18);
  assert.equal(shouldRebuildGeometryTopology(3, 12, 18, snap), false);
  assert.equal(shouldRebuildGeometryTopology(2, 12, 18, snap), true);
  assert.equal(shouldRebuildGeometryTopology(3, 10, 18, snap), true);
  assert.equal(shouldRebuildGeometryTopology(3, 12, 24, snap), true);
});

test('DragSessionGuard + RecipeHistory: 20 moveDrag updates commit strictly 1 undo step', () => {
  const initial = makeTestRecipe();
  const history = new RecipeHistory(initial);
  const guard = new DragSessionGuard(history);

  guard.startDrag('Adjust Height');
  assert.equal(guard.isDragging(), true);
  assert.equal(guard.getActiveLabel(), 'Adjust Height');

  for (let i = 1; i <= 20; i++) {
    const next = cloneRecipe(history.getCurrent());
    next.proportions.height = 1.0 + i * 0.01;
    assert.equal(guard.moveDrag(next), true);
  }

  assert.equal(history.getUndoCount(), 0);
  assert.equal(guard.endDrag(), true);
  assert.equal(guard.isDragging(), false);
  assert.equal(guard.getActiveLabel(), null);
  assert.equal(history.getUndoCount(), 1);
  assert.ok(Math.abs(history.getCurrent().proportions.height - 1.2) < 1e-6);

  // Double endDrag is idempotent
  assert.equal(guard.endDrag(), false);
  assert.equal(history.getUndoCount(), 1);

  const undone = history.undo();
  assert.ok(undone !== null);
  assert.equal(undone.proportions.height, 1.0);

  const redone = history.redo();
  assert.ok(redone !== null);
  assert.ok(Math.abs(redone.proportions.height - 1.2) < 1e-6);
});

test('DragSessionGuard commits 0 undo steps on zero-movement or zero-net-change drags and restores on cancelDrag', () => {
  const initial = makeTestRecipe();
  const history = new RecipeHistory(initial);
  const guard = new DragSessionGuard(history);

  // Case 1: startDrag -> endDrag with zero moveDrag calls
  guard.startDrag('Adjust Height');
  assert.equal(guard.endDrag(), false);
  assert.equal(guard.isDragging(), false);
  assert.equal(history.getUndoCount(), 0);

  // Case 2: moveDrag modifies then returns to exact starting value
  guard.startDrag('Adjust Leg Length');
  const mid = cloneRecipe(history.getCurrent());
  mid.proportions.legLength = 1.25;
  guard.moveDrag(mid);
  const back = cloneRecipe(history.getCurrent());
  back.proportions.legLength = 1.0;
  guard.moveDrag(back);
  assert.equal(guard.endDrag(), false);
  assert.equal(history.getUndoCount(), 0);

  // Case 3: cancelDrag restores pre-drag state cleanly
  guard.startDrag('Adjust Shoulder Width');
  const moved = cloneRecipe(history.getCurrent());
  moved.proportions.shoulderWidth = 1.28;
  guard.moveDrag(moved);
  assert.equal(history.getCurrent().proportions.shoulderWidth, 1.28);

  assert.equal(guard.cancelDrag(), true);
  assert.equal(guard.isDragging(), false);
  assert.equal(history.getCurrent().proportions.shoulderWidth, 1.0);
  assert.equal(history.getUndoCount(), 0);
  assert.equal(guard.cancelDrag(), false);

  // Case 4: stray moveDrag when not dragging is ignored
  assert.equal(guard.moveDrag(moved), false);
  assert.equal(history.getCurrent().proportions.shoulderWidth, 1.0);
});

test('AnimeToonTSL branchless octahedral decode formula matches Normals.ts octDecode across all octants and flipV', () => {
  function shaderBranchlessOctDecode(oxIn: number, oyIn: number, flipV: boolean): [number, number, number] {
    const oyCoord = flipV ? 1.0 - oyIn : oyIn;
    const ox = oxIn * 2.0 - 1.0;
    const oy = oyCoord * 2.0 - 1.0;
    const oz = 1.0 - Math.abs(ox) - Math.abs(oy);
    const fold = Math.min(1.0, Math.max(0.0, -oz));
    const sx = Math.sign(ox) + (1.0 - Math.abs(Math.sign(ox)));
    const sy = Math.sign(oy) + (1.0 - Math.abs(Math.sign(oy)));
    const nx = ox - fold * sx;
    const ny = oy - fold * sy;
    const len = Math.hypot(nx, ny, oz);
    return [nx / len, ny / len, oz / len];
  }

  const samples: Array<[number, number, number]> = [
    [0, 0, 1],
    [0, 0, -1],
    [1, 0, 0],
    [-1, 0, 0],
    [0, 1, 0],
    [0, -1, 0],
    [0.577, 0.577, 0.577],
    [-0.577, 0.577, -0.577],
    [0.577, -0.577, -0.577],
    [-0.4, -0.8, -0.44],
    [0.0, 0.6, -0.8],
    [0.6, 0.0, -0.8],
  ];

  for (const [vx, vy, vz] of samples) {
    const [u, v] = octEncode(vx, vy, vz);
    for (const flip of [false, true]) {
      const vStored = flip ? 1 - v : v;
      const ref = octDecode(u, vStored, flip);
      const gpu = shaderBranchlessOctDecode(u, vStored, flip);
      const err = Math.hypot(ref[0] - gpu[0], ref[1] - gpu[1], ref[2] - gpu[2]);
      assert.ok(err < 1e-6, `Mismatch for (${vx},${vy},${vz}) flip=${flip}: err=${err}`);
    }
  }
});

test('src/renderer/ and src/ui/ TypeScript and Svelte files have valid structure and clean module imports', () => {
  const tsFiles = [
    'src/renderer/BufferRecycleHelper.ts',
    'src/renderer/MeshBridge.ts',
    'src/renderer/WebGPUViewport.ts',
    'src/renderer/shaders/AnimeToonTSL.ts',
    'src/ui/WorkerClient.ts',
    'src/main.ts',
  ];

  const relativeImportRe = /^\s*import\s+(?:type\s+)?(?:[\s\S]*?\s+from\s+)?['"](\.[^'"]+)['"]/gm;

  for (const relPath of tsFiles) {
    const fullPath = resolve(relPath);
    assert.equal(existsSync(fullPath), true, `Missing file: ${relPath}`);
    const source = readFileSync(fullPath, 'utf8');
    assert.ok(source.length > 0, `Empty file: ${relPath}`);

    const fileDir = dirname(fullPath);
    for (const match of source.matchAll(relativeImportRe)) {
      const specifier = match[1];
      const resolvedTarget = resolve(fileDir, specifier);
      assert.equal(
        existsSync(resolvedTarget),
        true,
        `Broken relative import "${specifier}" in ${relPath}`,
      );
    }
  }

  const sveltePath = resolve('src/ui/App.svelte');
  assert.equal(existsSync(sveltePath), true);
  const svelteSource = readFileSync(sveltePath, 'utf8');
  assert.ok(svelteSource.includes('<script lang="ts">'));
  assert.ok(svelteSource.includes('$state'));
  assert.ok(svelteSource.includes('$derived'));
  assert.ok(svelteSource.includes('$effect'));
  assert.equal(/\bon:(click|input|change|pointerdown|pointerup)=/.test(svelteSource), false);

  const svelteDir = dirname(sveltePath);
  for (const match of svelteSource.matchAll(relativeImportRe)) {
    const specifier = match[1];
    const resolvedTarget = resolve(svelteDir, specifier);
    assert.equal(
      existsSync(resolvedTarget),
      true,
      `Broken relative import "${specifier}" in src/ui/App.svelte`,
    );
  }

  const cssPath = resolve('src/ui/styles.css');
  assert.equal(existsSync(cssPath), true);
  assert.ok(readFileSync(cssPath, 'utf8').length > 0);
});
