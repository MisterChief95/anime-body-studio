import { BufferAttribute, BufferGeometry } from 'three/webgpu';
import { MaterialSlot, type RenderSnapshot } from '../core/types.ts';
import {
  extractRecyclePayload,
  shouldRebuildGeometryTopology,
  type RecyclePayload,
} from './BufferRecycleHelper.ts';

export interface MeshStats {
  vertCount: number;
  triCount: number;
  frameId: number;
  evalTimeMs: number;
}

/**
 * Bridges CoreWorker RenderSnapshot TypedArrays into a shared Three.js BufferGeometry.
 * Keeps the currently displayed snapshot's buffers bound to BufferAttributes for GPU upload
 * and returns the superseded previous snapshot's buffers for zero-copy worker recycling.
 */
export class MeshBridge {
  /** Replaced (not mutated) on topology rebuild; meshes must re-read it after applySnapshot. */
  geometry: BufferGeometry;

  private topologyRevision = -1;
  private vertCount = -1;
  private indexCount = -1;
  private currentSnapshot: RenderSnapshot | null = null;

  private posAttr: BufferAttribute | null = null;
  private normAttr: BufferAttribute | null = null;
  private tanAttr: BufferAttribute | null = null;
  private uv0Attr: BufferAttribute | null = null;
  private uv1Attr: BufferAttribute | null = null;
  private uv2Attr: BufferAttribute | null = null;
  private matSlotAttr: BufferAttribute | null = null;
  private indexAttr: BufferAttribute | null = null;

  constructor() {
    this.geometry = new BufferGeometry();
  }

  applySnapshot(snapshot: RenderSnapshot): RecyclePayload | null {
    const previous = this.currentSnapshot;

    const needsRebuild =
      shouldRebuildGeometryTopology(
        this.topologyRevision,
        this.vertCount,
        this.indexCount,
        snapshot,
      ) ||
      this.posAttr === null ||
      this.normAttr === null ||
      this.tanAttr === null ||
      this.uv0Attr === null ||
      this.uv1Attr === null ||
      this.uv2Attr === null ||
      this.indexAttr === null ||
      this.posAttr.array.length !== snapshot.positions.length ||
      this.indexAttr.array.length !== snapshot.indices.length;

    const matSlots =
      snapshot.materialSlots && snapshot.materialSlots.length === snapshot.renderVertCount
        ? snapshot.materialSlots
        : new Float32Array(snapshot.renderVertCount).fill(MaterialSlot.Body);

    if (
      needsRebuild ||
      this.posAttr === null ||
      this.normAttr === null ||
      this.tanAttr === null ||
      this.uv0Attr === null ||
      this.uv1Attr === null ||
      this.uv2Attr === null ||
      this.matSlotAttr === null ||
      this.indexAttr === null
    ) {
      this.posAttr = new BufferAttribute(snapshot.positions, 3);
      this.normAttr = new BufferAttribute(snapshot.normals, 3);
      this.tanAttr = new BufferAttribute(snapshot.tangents, 4);
      this.uv0Attr = new BufferAttribute(snapshot.uv0, 2);
      this.uv1Attr = new BufferAttribute(snapshot.outlineOct, 2);
      this.uv2Attr = new BufferAttribute(snapshot.outlineParams, 2);
      this.matSlotAttr = new BufferAttribute(matSlots, 1);
      this.indexAttr = new BufferAttribute(snapshot.indices, 1);

      // Three's renderer caches attributes per (object, geometry.id), so swapping
      // attributes on an existing geometry keeps drawing the old topology.
      this.geometry.dispose();
      this.geometry = new BufferGeometry();
      this.geometry.setAttribute('position', this.posAttr);
      this.geometry.setAttribute('normal', this.normAttr);
      this.geometry.setAttribute('tangent', this.tanAttr);
      this.geometry.setAttribute('uv', this.uv0Attr);
      this.geometry.setAttribute('uv1', this.uv1Attr);
      this.geometry.setAttribute('uv2', this.uv2Attr);
      this.geometry.setAttribute('matSlot', this.matSlotAttr);
      this.geometry.setIndex(this.indexAttr);

      this.topologyRevision = snapshot.topologyRevision;
      this.vertCount = snapshot.renderVertCount;
      this.indexCount = snapshot.indexCount;
    } else {
      // Fast in-place array swap: keeps existing GPU buffer bindings & uploads new data
      this.posAttr.array = snapshot.positions;
      this.posAttr.needsUpdate = true;

      this.normAttr.array = snapshot.normals;
      this.normAttr.needsUpdate = true;

      this.tanAttr.array = snapshot.tangents;
      this.tanAttr.needsUpdate = true;

      this.uv0Attr.array = snapshot.uv0;
      this.uv0Attr.needsUpdate = true;

      this.uv1Attr.array = snapshot.outlineOct;
      this.uv1Attr.needsUpdate = true;

      this.uv2Attr.array = snapshot.outlineParams;
      this.uv2Attr.needsUpdate = true;

      this.matSlotAttr.array = matSlots;
      this.matSlotAttr.needsUpdate = true;

      // Keep index buffer reference updated for recycling without forcing redundant GPU/wireframe rebuilds
      this.indexAttr.array = snapshot.indices;
    }

    this.geometry.computeBoundingBox();
    this.geometry.computeBoundingSphere();
    this.currentSnapshot = snapshot;

    return extractRecyclePayload(previous);
  }

  getStats(): MeshStats {
    return {
      vertCount: Math.max(0, this.vertCount),
      triCount: Math.max(0, Math.floor(this.indexCount / 3)),
      frameId: this.currentSnapshot?.frameId ?? -1,
      evalTimeMs: this.currentSnapshot?.evalTimeMs ?? 0,
    };
  }

  dispose(): RecyclePayload | null {
    const remaining = extractRecyclePayload(this.currentSnapshot);
    this.currentSnapshot = null;
    this.posAttr = null;
    this.normAttr = null;
    this.tanAttr = null;
    this.uv0Attr = null;
    this.uv1Attr = null;
    this.uv2Attr = null;
    this.matSlotAttr = null;
    this.indexAttr = null;
    this.geometry.dispose();
    return remaining;
  }
}
