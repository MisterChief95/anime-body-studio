import test from 'node:test';
import assert from 'node:assert/strict';
import { loadTestArchetypeFixture } from './fixtures/TestArchetypeBuilder.ts';
import { cloneRecipe, createDefaultRecipe, rebindRecipeToArchetype } from '../src/core/io/RecipeSchema.ts';
import { SnapshotBufferPool, WorkerRuntime, getSnapshotTransferList } from '../src/core/pipeline/CoreWorker.ts';
import type { RenderSnapshot, WorkerInMessage } from '../src/core/types.ts';

function recycleSlot(pool: SnapshotBufferPool, verts: number, indices: number): boolean {
  const slot = pool.acquire(verts, indices);
  const [positions, normals, tangents, uv0, outlineOct, outlineParams, idx] = getSnapshotTransferList(
    slot as unknown as RenderSnapshot,
  ) as ArrayBuffer[];
  return pool.recycle({ positions, normals, tangents, uv0, outlineOct, outlineParams, indices: idx });
}

test('buffers from an old topology do not keep the pool full', () => {
  const pool = new SnapshotBufferPool(3);
  const old = [pool.acquire(8, 36), pool.acquire(8, 36), pool.acquire(8, 36)];
  for (const slot of old) {
    const [positions, normals, tangents, uv0, outlineOct, outlineParams, indices] = getSnapshotTransferList(
      slot as unknown as RenderSnapshot,
    ) as ArrayBuffer[];
    assert.ok(pool.recycle({ positions, normals, tangents, uv0, outlineOct, outlineParams, indices }));
  }
  assert.ok(recycleSlot(pool, 16, 72), 'new-size buffers must be accepted');
  const reused = pool.reuseCount;
  pool.acquire(16, 72);
  assert.equal(pool.reuseCount, reused + 1);
});

test('export and init errors carry their request id', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const recipe = createDefaultRecipe(manifest);
  const runtime = new WorkerRuntime();
  const [exportError] = runtime.handleMessage({ type: 'export_glb', recipe, requestId: 7 });
  assert.equal(exportError.type, 'error');
  assert.equal(exportError.type === 'error' && exportError.requestId, 7);

  const init: WorkerInMessage = { type: 'init', manifest, binary: binary.slice(0, 8), recipe, requestId: 8 };
  const [initError] = runtime.handleMessage(init);
  assert.equal(initError.type === 'error' && initError.requestId, 8);
});

test('an init discards an update queued before it', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const recipe = createDefaultRecipe(manifest);
  const runtime = new WorkerRuntime();
  runtime.enqueue({ type: 'update', recipe });
  runtime.enqueue({ type: 'init', manifest, binary, recipe });
  assert.equal(runtime.getPendingUpdateCount(), 0);
});

test('rebinding a recipe drops sculpt deltas and adopts the archetype', () => {
  const { manifest } = loadTestArchetypeFixture();
  const recipe = cloneRecipe(createDefaultRecipe(manifest));
  recipe.sculpt.deltas = [[1, 0.01, 0, 0]];
  const target = { ...recipe.archetype, id: 'other', topologyHash: 'abc' };
  rebindRecipeToArchetype(recipe, target);
  assert.equal(recipe.archetype.id, 'other');
  assert.deepEqual(recipe.sculpt.deltas, []);
});

test('the worker drops a queued update and its timer when an init arrives', async () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const recipe = createDefaultRecipe(manifest);
  const posted: string[] = [];
  const scope = {
    onmessage: null as null | ((ev: { data: WorkerInMessage }) => void),
    postMessage: (msg: { type: string }) => posted.push(msg.type),
  };
  const tick = () => new Promise((resolve) => setTimeout(resolve, 5));
  Object.assign(globalThis, { self: scope });
  try {
    // A query string gives a fresh module instance that wires itself to `self`.
    const specifier: string = '../src/core/pipeline/CoreWorker.ts?onmessage';
    await import(specifier);
    scope.onmessage!({ data: { type: 'init', manifest, binary: binary.slice(0), recipe } });
    await tick();
    posted.length = 0;

    scope.onmessage!({ data: { type: 'update', recipe } });
    scope.onmessage!({ data: { type: 'init', manifest, binary: binary.slice(0), recipe } });
    await tick();
    assert.deepEqual(posted, ['ready', 'snapshot']);
  } finally {
    Reflect.deleteProperty(globalThis, 'self');
  }
});
