import type {
  ArchetypeManifest,
  CharacterRecipe,
  RenderSnapshot,
  WorkerInMessage,
  WorkerOutMessage,
} from '../core/types.ts';
import { cloneRecipe, createDefaultRecipe } from '../core/io/RecipeSchema.ts';
import {
  hasCompleteRecycleBuffers,
  type RecyclePayload,
} from '../renderer/BufferRecycleHelper.ts';

export type ReadyEvent = Extract<WorkerOutMessage, { type: 'ready' }>;

export interface WorkerClientCallbacks {
  onReady?: (info: ReadyEvent) => void;
  onSnapshot?: (snapshot: RenderSnapshot) => void;
  onError?: (message: string) => void;
}

export interface LoadedArchetypeResult {
  manifest: ArchetypeManifest;
  binary: ArrayBuffer;
  recipe: CharacterRecipe;
}

interface PendingExport {
  resolve: (glb: ArrayBuffer) => void;
  reject: (err: Error) => void;
}

interface PendingInit {
  resolve: () => void;
  reject: (err: Error) => void;
}

interface PendingTextExport {
  resolve: (text: string) => void;
  reject: (err: Error) => void;
}

export class WorkerClient {
  private readonly worker: Worker;
  private readonly callbacks: WorkerClientCallbacks;
  private readonly pendingExports = new Map<number, PendingExport>();
  private readonly pendingTextExports = new Map<number, PendingTextExport>();
  private readonly pendingInits = new Map<number, PendingInit>();
  private nextRequestId = 1;
  private hasBundle = false;
  private disposed = false;

  constructor(callbacks: WorkerClientCallbacks = {}) {
    this.callbacks = callbacks;
    this.worker = new Worker(
      new URL('../core/pipeline/CoreWorker.ts', import.meta.url),
      { type: 'module' },
    );

    this.worker.onmessage = (event: MessageEvent<WorkerOutMessage>) => {
      this.handleMessage(event.data);
    };
    this.worker.onerror = (event: ErrorEvent) => {
      const msg = event.message || 'CoreWorker crashed';
      this.rejectPendingExports(new Error(msg));
      this.callbacks.onError?.(msg);
    };
    this.worker.onmessageerror = () => {
      const msg = 'CoreWorker message deserialization failed';
      this.rejectPendingExports(new Error(msg));
      this.callbacks.onError?.(msg);
    };
  }

  /** Reads and parses a bundle. Does not touch the worker; pass the result to `init`. */
  async readArchetypeFiles(
    filesInput: FileList | File[],
  ): Promise<LoadedArchetypeResult> {
    const files = Array.from(filesInput);
    const jsonFile = files.find((f) => f.name.toLowerCase().endsWith('.json'));
    const binFile = files.find((f) => f.name.toLowerCase().endsWith('.bin'));

    if (!jsonFile || !binFile) {
      throw new Error(
        'Please provide both an .arch.json manifest and an .arch.bin binary file.',
      );
    }

    const [manifestText, binary] = await Promise.all([
      jsonFile.text(),
      binFile.arrayBuffer(),
    ]);
    const manifest = JSON.parse(manifestText) as ArchetypeManifest;
    if (
      manifest.formatVersion !== 1 ||
      typeof manifest.id !== 'string' ||
      typeof manifest.topologyHash !== 'string'
    ) {
      throw new Error(`Invalid archetype manifest in "${jsonFile.name}"`);
    }

    const recipe = createDefaultRecipe({
      id: manifest.id,
      version: manifest.version,
      topologyHash: manifest.topologyHash,
      tagsHash: manifest.tagsHash,
      eyePivotOffset: manifest.eyePivotOffset,
    });

    return { manifest, binary, recipe };
  }

  init(
    manifest: ArchetypeManifest,
    binary: ArrayBuffer,
    recipe: CharacterRecipe,
  ): Promise<void> {
    if (this.disposed) {
      return Promise.reject(new Error('WorkerClient has been disposed'));
    }
    const requestId = this.nextRequestId++;
    const msg: WorkerInMessage = {
      type: 'init',
      manifest,
      binary,
      recipe: cloneRecipe(recipe),
      requestId,
    };
    return new Promise<void>((resolve, reject) => {
      this.pendingInits.set(requestId, { resolve, reject });
      this.worker.postMessage(msg, [binary]);
    });
  }

  update(recipe: CharacterRecipe): void {
    if (this.disposed) return;
    // Nothing to evaluate before a first load. While an init is in flight the recipe
    // still belongs to the old archetype; App sends a fresh update once it settles.
    if (!this.hasBundle || this.pendingInits.size > 0) return;
    const msg: WorkerInMessage = {
      type: 'update',
      recipe: cloneRecipe(recipe),
    };
    this.worker.postMessage(msg);
  }

  recycle(payload: RecyclePayload | null | undefined): void {
    if (this.disposed || !payload || payload.transferList.length === 0) {
      return;
    }
    if (!hasCompleteRecycleBuffers(payload.buffers)) {
      return;
    }
    const msg: WorkerInMessage = {
      type: 'recycle',
      buffers: payload.buffers,
    };
    this.worker.postMessage(msg, payload.transferList);
  }

  exportGlb(recipe: CharacterRecipe): Promise<ArrayBuffer> {
    if (this.disposed) {
      return Promise.reject(new Error('WorkerClient has been disposed'));
    }
    const requestId = this.nextRequestId++;
    const msg: WorkerInMessage = {
      type: 'export_glb',
      recipe: cloneRecipe(recipe),
      requestId,
    };
    return new Promise<ArrayBuffer>((resolve, reject) => {
      this.pendingExports.set(requestId, { resolve, reject });
      this.worker.postMessage(msg);
    });
  }

  exportVrm(recipe: CharacterRecipe): Promise<ArrayBuffer> {
    if (this.disposed) {
      return Promise.reject(new Error('WorkerClient has been disposed'));
    }
    const requestId = this.nextRequestId++;
    const msg: WorkerInMessage = {
      type: 'export_vrm',
      recipe: cloneRecipe(recipe),
      requestId,
    };
    return new Promise<ArrayBuffer>((resolve, reject) => {
      this.pendingExports.set(requestId, { resolve, reject });
      this.worker.postMessage(msg);
    });
  }

  exportObj(recipe: CharacterRecipe): Promise<string> {
    if (this.disposed) {
      return Promise.reject(new Error('WorkerClient has been disposed'));
    }
    const requestId = this.nextRequestId++;
    const msg: WorkerInMessage = {
      type: 'export_obj',
      recipe: cloneRecipe(recipe),
      requestId,
    };
    return new Promise<string>((resolve, reject) => {
      this.pendingTextExports.set(requestId, { resolve, reject });
      this.worker.postMessage(msg);
    });
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.rejectPendingExports(new Error('WorkerClient disposed'));
    this.worker.terminate();
  }

  private handleMessage(msg: WorkerOutMessage): void {
    if (this.disposed) return;
    switch (msg.type) {
      case 'ready':
        this.hasBundle = true;
        if (msg.requestId !== undefined) {
          this.pendingInits.get(msg.requestId)?.resolve();
          this.pendingInits.delete(msg.requestId);
        }
        this.callbacks.onReady?.(msg);
        break;
      case 'snapshot':
        this.callbacks.onSnapshot?.(msg.snapshot);
        break;
      case 'glb_ready': {
        const pending = this.pendingExports.get(msg.requestId);
        if (pending) {
          this.pendingExports.delete(msg.requestId);
          pending.resolve(msg.glb);
        }
        break;
      }
      case 'vrm_ready': {
        const pending = this.pendingExports.get(msg.requestId);
        if (pending) {
          this.pendingExports.delete(msg.requestId);
          pending.resolve(msg.vrm);
        }
        break;
      }
      case 'obj_ready': {
        const pending = this.pendingTextExports.get(msg.requestId);
        if (pending) {
          this.pendingTextExports.delete(msg.requestId);
          pending.resolve(msg.objText);
        }
        break;
      }
      case 'error': {
        // A request-scoped error goes to its caller only; others are just reported.
        const id = msg.requestId;
        const pending =
          id === undefined
            ? undefined
            : (this.pendingInits.get(id) ??
              this.pendingExports.get(id) ??
              this.pendingTextExports.get(id));
        if (id !== undefined && pending) {
          this.pendingInits.delete(id);
          this.pendingExports.delete(id);
          this.pendingTextExports.delete(id);
          pending.reject(new Error(msg.message));
        } else {
          this.callbacks.onError?.(msg.message);
        }
        break;
      }
    }
  }

  private rejectPendingExports(error: Error): void {
    for (const pending of this.pendingInits.values()) {
      pending.reject(error);
    }
    this.pendingInits.clear();
    for (const pending of this.pendingExports.values()) {
      pending.reject(error);
    }
    this.pendingExports.clear();
    for (const pending of this.pendingTextExports.values()) {
      pending.reject(error);
    }
    this.pendingTextExports.clear();
  }
}
