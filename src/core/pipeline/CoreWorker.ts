import type {
  RenderSnapshot,
  WorkerInMessage,
  WorkerOutMessage,
} from '../types.ts';
import { CharacterStack, type RenderSnapshotBuffers } from './CharacterStack.ts';

export interface RecycleBuffersPayload {
  positions: ArrayBuffer;
  normals: ArrayBuffer;
  tangents: ArrayBuffer;
  uv0: ArrayBuffer;
  outlineOct: ArrayBuffer;
  outlineParams: ArrayBuffer;
  indices: ArrayBuffer;
}

/**
 * Pool of 2-3 reusable RenderSnapshot buffer sets to avoid per-frame
 * TypedArray allocations when transferring snapshots across postMessage.
 */
export class SnapshotBufferPool {
  private readonly maxPoolSize: number;
  private readonly pool: RenderSnapshotBuffers[] = [];
  private _allocCount = 0;
  private _reuseCount = 0;

  constructor(maxPoolSize = 3) {
    if (!Number.isInteger(maxPoolSize) || maxPoolSize < 1) {
      throw new Error(`SnapshotBufferPool: invalid maxPoolSize ${maxPoolSize}`);
    }
    this.maxPoolSize = maxPoolSize;
  }

  get poolSize(): number {
    return this.pool.length;
  }

  get allocCount(): number {
    return this._allocCount;
  }

  get reuseCount(): number {
    return this._reuseCount;
  }

  get maxSize(): number {
    return this.maxPoolSize;
  }

  acquire(vertCount: number, indexCount: number): RenderSnapshotBuffers {
    const posLen = vertCount * 3;
    const tanLen = vertCount * 4;
    const uvLen = vertCount * 2;

    for (let i = this.pool.length - 1; i >= 0; i--) {
      const slot = this.pool[i];
      if (
        slot.positions.buffer.byteLength === 0 ||
        slot.normals.buffer.byteLength === 0 ||
        slot.tangents.buffer.byteLength === 0 ||
        slot.uv0.buffer.byteLength === 0 ||
        slot.outlineOct.buffer.byteLength === 0 ||
        slot.outlineParams.buffer.byteLength === 0 ||
        slot.indices.buffer.byteLength === 0
      ) {
        // Drop stale detached slot
        this.pool.splice(i, 1);
        continue;
      }

      if (
        slot.positions.length === posLen &&
        slot.normals.length === posLen &&
        slot.tangents.length === tanLen &&
        slot.uv0.length === uvLen &&
        slot.outlineOct.length === uvLen &&
        slot.outlineParams.length === uvLen &&
        slot.indices.length === indexCount
      ) {
        this.pool.splice(i, 1);
        this._reuseCount += 1;
        return slot;
      }

      // Sized for an earlier topology: evict it so current-size buffers can be recycled.
      this.pool.splice(i, 1);
    }

    this._allocCount += 1;
    return {
      positions: new Float32Array(posLen),
      normals: new Float32Array(posLen),
      tangents: new Float32Array(tanLen),
      uv0: new Float32Array(uvLen),
      outlineOct: new Float32Array(uvLen),
      outlineParams: new Float32Array(uvLen),
      indices: new Uint32Array(indexCount),
    };
  }

  recycle(buffers: RecycleBuffersPayload): boolean {
    if (this.pool.length >= this.maxPoolSize) {
      return false;
    }

    const {
      positions,
      normals,
      tangents,
      uv0,
      outlineOct,
      outlineParams,
      indices,
    } = buffers;

    if (
      positions.byteLength === 0 ||
      normals.byteLength !== positions.byteLength ||
      positions.byteLength % 12 !== 0
    ) {
      return false;
    }

    const vertCount = positions.byteLength / 12;
    if (
      tangents.byteLength !== vertCount * 16 ||
      uv0.byteLength !== vertCount * 8 ||
      outlineOct.byteLength !== vertCount * 8 ||
      outlineParams.byteLength !== vertCount * 8 ||
      indices.byteLength === 0 ||
      indices.byteLength % 4 !== 0
    ) {
      return false;
    }

    this.pool.push({
      positions: new Float32Array(positions),
      normals: new Float32Array(normals),
      tangents: new Float32Array(tangents),
      uv0: new Float32Array(uv0),
      outlineOct: new Float32Array(outlineOct),
      outlineParams: new Float32Array(outlineParams),
      indices: new Uint32Array(indices),
    });
    return true;
  }

  clear(): void {
    this.pool.length = 0;
  }
}

export function getSnapshotTransferList(snapshot: RenderSnapshot): Transferable[] {
  return [
    snapshot.positions.buffer,
    snapshot.normals.buffer,
    snapshot.tangents.buffer,
    snapshot.uv0.buffer,
    snapshot.outlineOct.buffer,
    snapshot.outlineParams.buffer,
    snapshot.indices.buffer,
  ];
}

export function getWorkerOutTransferList(msg: WorkerOutMessage): Transferable[] {
  if (msg.type === 'snapshot') {
    return getSnapshotTransferList(msg.snapshot);
  }
  if (msg.type === 'glb_ready') {
    return [msg.glb];
  }
  if (msg.type === 'vrm_ready') {
    return [msg.vrm];
  }
  return [];
}

/**
 * Pure, testable controller for CoreWorker with latest-slider-message coalescing
 * and buffer pool recycling.
 */
export class WorkerRuntime {
  readonly stack: CharacterStack;
  readonly pool: SnapshotBufferPool;

  private pendingRecycles: RecycleBuffersPayload[] = [];
  private initQueue: Extract<WorkerInMessage, { type: 'init' }>[] = [];
  private exportQueue: Extract<WorkerInMessage, { type: 'export_glb' }>[] = [];
  private exportVrmQueue: Extract<WorkerInMessage, { type: 'export_vrm' }>[] = [];
  private exportObjQueue: Extract<WorkerInMessage, { type: 'export_obj' }>[] = [];
  private pendingUpdate: Extract<WorkerInMessage, { type: 'update' }> | null = null;

  constructor(maxPoolSize = 3) {
    this.stack = new CharacterStack();
    this.pool = new SnapshotBufferPool(maxPoolSize);
  }

  /** An update queued before an init belongs to the previous archetype. */
  discardPendingUpdate(): void {
    this.pendingUpdate = null;
  }

  getPendingUpdateCount(): number {
    return this.pendingUpdate !== null ? 1 : 0;
  }

  enqueue(msg: WorkerInMessage): void {
    switch (msg.type) {
      case 'recycle':
        this.pendingRecycles.push(msg.buffers);
        break;
      case 'init':
        this.initQueue.push(msg);
        this.discardPendingUpdate();
        break;
      case 'update':
        // Latest-slider-message coalescing: overwrite any pending update
        this.pendingUpdate = msg;
        break;
      case 'export_glb':
        this.exportQueue.push(msg);
        break;
      case 'export_vrm':
        this.exportVrmQueue.push(msg);
        break;
      case 'export_obj':
        this.exportObjQueue.push(msg);
        break;
    }
  }

  flush(): WorkerOutMessage[] {
    const out: WorkerOutMessage[] = [];

    // 1. Return recycled buffers to pool before acquiring new slots
    if (this.pendingRecycles.length > 0) {
      const recycles = this.pendingRecycles;
      this.pendingRecycles = [];
      for (let i = 0; i < recycles.length; i++) {
        this.pool.recycle(recycles[i]);
      }
    }

    // 2. Process init messages first
    if (this.initQueue.length > 0) {
      const inits = this.initQueue;
      this.initQueue = [];
      for (let i = 0; i < inits.length; i++) {
        const msg = inits[i];
        try {
          const bundle = this.stack.loadArchetype(msg.manifest, msg.binary);
          this.pool.clear();
          const table = this.stack.getRenderVertexTable();
          let initialSnapshot: RenderSnapshot | null = null;
          if (table) {
            const counts = this.stack.getSnapshotCountsForRecipe(msg.recipe);
            const slot = this.pool.acquire(
              counts.renderVertCount,
              counts.indexCount,
            );
            initialSnapshot = this.stack.evaluate(msg.recipe, slot);
          }
          out.push({
            type: 'ready',
            requestId: msg.requestId,
            vertCount: bundle.mesh.vertCount,
            faceCount: bundle.mesh.faceCount,
            jointCount: bundle.joints.length,
            topologyHash: bundle.manifest.topologyHash,
            tagsHash: bundle.manifest.tagsHash,
          });
          if (initialSnapshot) {
            out.push({ type: 'snapshot', snapshot: initialSnapshot });
          }
        } catch (err) {
          out.push({
            type: 'error',
            requestId: msg.requestId,
            message: err instanceof Error ? err.message : String(err),
          });
        }
      }
    }

    // 3. Evaluate at most ONE coalesced latest slider update
    if (this.pendingUpdate !== null) {
      const updateMsg = this.pendingUpdate;
      this.pendingUpdate = null;
      try {
        const table = this.stack.getRenderVertexTable();
        if (!table) {
          throw new Error('WorkerRuntime: received update before init');
        }
        const counts = this.stack.getSnapshotCountsForRecipe(updateMsg.recipe);
        const slot = this.pool.acquire(
          counts.renderVertCount,
          counts.indexCount,
        );
        const snapshot = this.stack.evaluate(updateMsg.recipe, slot);
        out.push({ type: 'snapshot', snapshot });
      } catch (err) {
        out.push({
          type: 'error',
          message: err instanceof Error ? err.message : String(err),
        });
      }
    }

    // 4. Process GLB export requests
    if (this.exportQueue.length > 0) {
      const exports = this.exportQueue;
      this.exportQueue = [];
      for (let i = 0; i < exports.length; i++) {
        const msg = exports[i];
        try {
          const glb = this.stack.exportGlb(msg.recipe, true);
          out.push({ type: 'glb_ready', requestId: msg.requestId, glb });
        } catch (err) {
          out.push({
            type: 'error',
            requestId: msg.requestId,
            message: err instanceof Error ? err.message : String(err),
          });
        }
      }
    }

    // 5. Process VRM export requests
    if (this.exportVrmQueue.length > 0) {
      const vrmExports = this.exportVrmQueue;
      this.exportVrmQueue = [];
      for (let i = 0; i < vrmExports.length; i++) {
        const msg = vrmExports[i];
        try {
          const vrm = this.stack.exportVrm(msg.recipe);
          out.push({ type: 'vrm_ready', requestId: msg.requestId, vrm });
        } catch (err) {
          out.push({
            type: 'error',
            requestId: msg.requestId,
            message: err instanceof Error ? err.message : String(err),
          });
        }
      }
    }

    // 6. Process Quad OBJ export requests
    if (this.exportObjQueue.length > 0) {
      const objExports = this.exportObjQueue;
      this.exportObjQueue = [];
      for (let i = 0; i < objExports.length; i++) {
        const msg = objExports[i];
        try {
          const objText = this.stack.exportQuadObj(msg.recipe);
          out.push({ type: 'obj_ready', requestId: msg.requestId, objText });
        } catch (err) {
          out.push({
            type: 'error',
            requestId: msg.requestId,
            message: err instanceof Error ? err.message : String(err),
          });
        }
      }
    }

    return out;
  }

  handleMessage(msg: WorkerInMessage): WorkerOutMessage[] {
    this.enqueue(msg);
    return this.flush();
  }
}

interface WorkerGlobalLike {
  onmessage: ((ev: { data: WorkerInMessage }) => void) | null;
  postMessage(message: WorkerOutMessage, transfer?: Transferable[]): void;
}

const workerGlobal: WorkerGlobalLike | null =
  typeof self !== 'undefined' &&
  typeof (self as unknown as { postMessage?: unknown }).postMessage === 'function' &&
  typeof (self as unknown as { document?: unknown }).document === 'undefined'
    ? (self as unknown as WorkerGlobalLike)
    : null;

if (workerGlobal !== null) {
  const runtime = new WorkerRuntime(3);
  let flushTimer: ReturnType<typeof setTimeout> | null = null;

  const runFlush = (): void => {
    if (flushTimer !== null) clearTimeout(flushTimer);
    flushTimer = null;
    const messages = runtime.flush();
    for (let i = 0; i < messages.length; i++) {
      const outMsg = messages[i];
      const transfer = getWorkerOutTransferList(outMsg);
      if (transfer.length > 0) {
        workerGlobal.postMessage(outMsg, transfer);
      } else {
        workerGlobal.postMessage(outMsg);
      }
    }
  };

  workerGlobal.onmessage = (ev: { data: WorkerInMessage }): void => {
    // Finish work queued ahead of an init (e.g. exports) against the old archetype.
    if (ev.data.type === 'init') {
      runtime.discardPendingUpdate();
      runFlush();
    }
    runtime.enqueue(ev.data);
    if (flushTimer === null) {
      // A timer task (not a microtask) lets already-queued messages arrive first,
      // so a burst of slider updates coalesces into one evaluation.
      flushTimer = setTimeout(runFlush, 0);
    }
  };
}
