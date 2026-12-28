import type { CharacterRecipe, RenderSnapshot } from '../core/types.ts';
import type { RecipeHistory } from '../core/io/RecipeSchema.ts';

export interface RecycleBufferMap {
  positions: ArrayBuffer;
  normals: ArrayBuffer;
  tangents: ArrayBuffer;
  uv0: ArrayBuffer;
  outlineOct: ArrayBuffer;
  outlineParams: ArrayBuffer;
  indices: ArrayBuffer;
}

export interface RecyclePayload {
  buffers: Partial<RecycleBufferMap>;
  transferList: ArrayBuffer[];
  complete: boolean;
}

const SNAPSHOT_BUFFER_KEYS = [
  'positions',
  'normals',
  'tangents',
  'uv0',
  'outlineOct',
  'outlineParams',
  'indices',
] as const;

export function hasCompleteRecycleBuffers(
  buffers: Partial<RecycleBufferMap>,
): buffers is RecycleBufferMap {
  for (let i = 0; i < SNAPSHOT_BUFFER_KEYS.length; i++) {
    const key = SNAPSHOT_BUFFER_KEYS[i];
    const buf = buffers[key];
    if (!(buf instanceof ArrayBuffer) || buf.byteLength === 0) {
      return false;
    }
  }
  return true;
}

/**
 * Extracts unique, non-detached ArrayBuffers from a superseded RenderSnapshot
 * so MeshBridge / WorkerClient can transfer them back to CoreWorker safely.
 */
export function extractRecyclePayload(
  snapshot: RenderSnapshot | null | undefined,
): RecyclePayload | null {
  if (!snapshot) {
    return null;
  }

  const buffers: Partial<RecycleBufferMap> = {};
  const transferList: ArrayBuffer[] = [];
  const seen = new Set<ArrayBuffer>();
  let validCount = 0;

  for (let i = 0; i < SNAPSHOT_BUFFER_KEYS.length; i++) {
    const key = SNAPSHOT_BUFFER_KEYS[i];
    const view = snapshot[key];
    if (
      view &&
      view.byteLength > 0 &&
      view.buffer instanceof ArrayBuffer &&
      view.buffer.byteLength > 0
    ) {
      buffers[key] = view.buffer;
      validCount++;
      if (!seen.has(view.buffer)) {
        seen.add(view.buffer);
        transferList.push(view.buffer);
      }
    }
  }

  return {
    buffers,
    transferList,
    complete: validCount === SNAPSHOT_BUFFER_KEYS.length,
  };
}

/**
 * Pure check deciding whether MeshBridge must rebuild BufferAttributes
 * or can fast-swap backing TypedArrays in place.
 */
export function shouldRebuildGeometryTopology(
  prevTopologyRevision: number,
  prevVertCount: number,
  prevIndexCount: number,
  snapshot: RenderSnapshot,
): boolean {
  return (
    prevTopologyRevision !== snapshot.topologyRevision ||
    prevVertCount !== snapshot.renderVertCount ||
    prevIndexCount !== snapshot.indexCount
  );
}

/**
 * Coordinates pointer-drag UI lifecycles with RecipeHistory, guaranteeing
 * strictly one undo entry per drag even on zero-movement or duplicate endDrag calls.
 */
export class DragSessionGuard {
  private readonly history: RecipeHistory;
  private active = false;
  private activeLabel: string | null = null;
  private hasMoved = false;

  constructor(history: RecipeHistory) {
    this.history = history;
  }

  isDragging(): boolean {
    if (this.active && !this.history.isDragging()) {
      this.active = false;
      this.activeLabel = null;
      this.hasMoved = false;
    }
    return this.active;
  }

  getActiveLabel(): string | null {
    return this.activeLabel;
  }

  startDrag(label: string): void {
    if (this.active) {
      this.endDrag();
    }
    this.active = true;
    this.activeLabel = label;
    this.hasMoved = false;
    this.history.beginDrag(label);
  }

  moveDrag(nextRecipe: CharacterRecipe): boolean {
    if (!this.active) {
      return false;
    }
    this.hasMoved = true;
    this.history.updatePreview(nextRecipe);
    return true;
  }

  endDrag(): boolean {
    if (!this.active) {
      return false;
    }
    const moved = this.hasMoved;
    this.active = false;
    this.activeLabel = null;
    this.hasMoved = false;

    if (!moved) {
      this.history.cancelDrag();
      return false;
    }
    return this.history.commitDrag();
  }

  cancelDrag(): boolean {
    if (!this.active) {
      return false;
    }
    this.active = false;
    this.activeLabel = null;
    this.hasMoved = false;
    return this.history.cancelDrag();
  }
}
