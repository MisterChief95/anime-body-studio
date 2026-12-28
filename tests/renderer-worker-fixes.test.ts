import test from 'node:test';
import assert from 'node:assert/strict';
import { loadTestArchetypeFixture } from './fixtures/TestArchetypeBuilder.ts';
import { createDefaultRecipe, cloneRecipe, RecipeHistory } from '../src/core/io/RecipeSchema.ts';
import { DragSessionGuard } from '../src/renderer/BufferRecycleHelper.ts';
import { WorkerRuntime } from '../src/core/pipeline/CoreWorker.ts';

test('DragSessionGuard: resyncs isDragging() when RecipeHistory commits externally mid-drag', () => {
  const { manifest } = loadTestArchetypeFixture();
  const base = createDefaultRecipe({
    id: manifest.id,
    version: manifest.version,
    topologyHash: manifest.topologyHash,
    tagsHash: manifest.tagsHash,
    eyePivotOffset: manifest.eyePivotOffset,
  });
  const history = new RecipeHistory(base);
  const guard = new DragSessionGuard(history);

  guard.startDrag('Adjust Height');
  const mid = cloneRecipe(base);
  mid.proportions.height = 1.05;
  guard.moveDrag(mid);
  assert.equal(guard.isDragging(), true);

  // External command commits while drag is open
  const reset = createDefaultRecipe({
    id: manifest.id,
    version: manifest.version,
    topologyHash: manifest.topologyHash,
    tagsHash: manifest.tagsHash,
    eyePivotOffset: manifest.eyePivotOffset,
  });
  history.applyCommand('Reset', reset);

  // Guard must immediately reflect that no drag is active (never leaving undo/redo blocked)
  assert.equal(guard.isDragging(), false);
  assert.equal(history.canUndo(), true);
});

test('WorkerRuntime: init emits ready + snapshot on success and only error (never ready+error) on failure', () => {
  const { manifest, binary } = loadTestArchetypeFixture();
  const recipe = createDefaultRecipe({
    id: manifest.id,
    version: manifest.version,
    topologyHash: manifest.topologyHash,
    tagsHash: manifest.tagsHash,
    eyePivotOffset: manifest.eyePivotOffset,
  });

  const runtime = new WorkerRuntime();
  runtime.enqueue({ type: 'init', requestId: 42, manifest, binary, recipe });
  const okOut = runtime.flush();
  assert.equal(okOut[0].type, 'ready');
  assert.equal(okOut[1].type, 'snapshot');

  // Pass a malformed recipe that throws during initial evaluate()
  const badRecipe = { ...recipe, proportions: null as unknown as typeof recipe.proportions };
  runtime.enqueue({ type: 'init', requestId: 99, manifest, binary, recipe: badRecipe });
  const errOut = runtime.flush();
  assert.equal(errOut.length, 1);
  assert.equal(errOut[0].type, 'error');
  assert.equal(errOut[0].requestId, 99);
});
