import type {
  ArchetypeBundle,
  ArchetypeManifest,
  CharacterRecipe,
  ProportionParams,
  QuadMesh,
  RenderSnapshot,
  RenderVertexTable,
} from '../types.ts';
import { buildControlRigMeta, loadArchetype } from '../archetypes/ArchetypeLoader.ts';
import { buildRenderVertexTable } from '../mesh/RenderVertexTable.ts';
import { triangulateQuadMesh } from '../mesh/Triangulate.ts';
import { computeRenderGeometryAttributes } from '../mesh/Normals.ts';
import { createProceduralTestAnimation, packGlb, type GlbMorphTargetInput } from '../io/GltfPacker.ts';
import { applyProportionsAndBake, type BakedCharacterRest } from '../rig/Skeleton.ts';
import { evaluateTestPose, skinMeshDqs, skinMeshLbs } from '../rig/Skinning.ts';

export interface RenderSnapshotBuffers {
  positions: Float32Array;
  normals: Float32Array;
  tangents: Float32Array;
  uv0: Float32Array;
  outlineOct: Float32Array;
  outlineParams: Float32Array;
  indices: Uint32Array;
}

interface BakedRestCacheKey {
  height: number;
  legLength: number;
  shoulderWidth: number;
  hipWidth: number;
  headScale: number;
  bakeTPose: boolean;
}

function sameBakeKey(
  a: BakedRestCacheKey | null,
  p: ProportionParams,
  bakeTPose: boolean,
): boolean {
  if (a === null) return false;
  return (
    a.height === p.height &&
    a.legLength === p.legLength &&
    a.shoulderWidth === p.shoulderWidth &&
    a.hipWidth === p.hipWidth &&
    a.headScale === p.headScale &&
    a.bakeTPose === bakeTPose
  );
}

/**
 * Deterministic dirty-stage character evaluator & GLB exporter.
 * Caches RenderVertexTable, triangulated indices, and proportion-baked rest state.
 */
export class CharacterStack {
  private bundle: ArchetypeBundle | null = null;
  private renderTable: RenderVertexTable | null = null;
  private baseIndices: Uint32Array | null = null;
  private renderBoneIndices: Uint16Array | null = null;
  private renderBoneWeights: Float32Array | null = null;

  private topologyRevision = 0;
  private frameId = 0;

  private bakedKey: BakedRestCacheKey | null = null;
  private bakedRest: BakedCharacterRest | null = null;

  private posedPosScratch: Float32Array | null = null;
  private posedNormScratch: Float32Array | null = null;
  private posedWorldScratch: Float32Array | null = null;

  loadArchetype(manifest: ArchetypeManifest, binary: ArrayBuffer): ArchetypeBundle {
    const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
    const table = buildRenderVertexTable(bundle.mesh);
    const indices = triangulateQuadMesh(bundle.mesh, table);

    const rvCount = table.renderVertCount;
    const renderBoneIndices = new Uint16Array(rvCount * 4);
    const renderBoneWeights = new Float32Array(rvCount * 4);
    for (let rv = 0; rv < rvCount; rv++) {
      const mv = table.renderToMeshVert[rv];
      const srcBase = mv * 4;
      const dstBase = rv * 4;
      renderBoneIndices[dstBase] = bundle.mesh.boneIndices[srcBase];
      renderBoneIndices[dstBase + 1] = bundle.mesh.boneIndices[srcBase + 1];
      renderBoneIndices[dstBase + 2] = bundle.mesh.boneIndices[srcBase + 2];
      renderBoneIndices[dstBase + 3] = bundle.mesh.boneIndices[srcBase + 3];
      renderBoneWeights[dstBase] = bundle.mesh.boneWeights[srcBase];
      renderBoneWeights[dstBase + 1] = bundle.mesh.boneWeights[srcBase + 1];
      renderBoneWeights[dstBase + 2] = bundle.mesh.boneWeights[srcBase + 2];
      renderBoneWeights[dstBase + 3] = bundle.mesh.boneWeights[srcBase + 3];
    }

    this.bundle = bundle;
    this.renderTable = table;
    this.baseIndices = indices;
    this.renderBoneIndices = renderBoneIndices;
    this.renderBoneWeights = renderBoneWeights;
    this.topologyRevision += 1;

    this.bakedKey = null;
    this.bakedRest = null;
    this.posedPosScratch = new Float32Array(bundle.mesh.vertCount * 3);
    this.posedNormScratch = new Float32Array(bundle.mesh.vertCount * 3);
    this.posedWorldScratch = new Float32Array(bundle.joints.length * 16);

    return bundle;
  }

  getBundle(): ArchetypeBundle | null {
    return this.bundle;
  }

  getRenderVertexTable(): RenderVertexTable | null {
    return this.renderTable;
  }

  getTopologyRevision(): number {
    return this.topologyRevision;
  }

  getIndexCount(): number {
    return this.baseIndices ? this.baseIndices.length : 0;
  }

  getLastBakedRest(): BakedCharacterRest | null {
    return this.bakedRest;
  }

  private ensureBakedRest(recipe: CharacterRecipe): BakedCharacterRest {
    if (!this.bundle) {
      throw new Error('CharacterStack: no archetype loaded (call loadArchetype first)');
    }
    const { proportions, export: exp } = recipe;
    if (!sameBakeKey(this.bakedKey, proportions, exp.bakeTPose) || !this.bakedRest) {
      this.bakedRest = applyProportionsAndBake(this.bundle, proportions, exp.bakeTPose);
      this.bakedKey = {
        height: proportions.height,
        legLength: proportions.legLength,
        shoulderWidth: proportions.shoulderWidth,
        hipWidth: proportions.hipWidth,
        headScale: proportions.headScale,
        bakeTPose: exp.bakeTPose,
      };
    }
    return this.bakedRest;
  }

  evaluate(recipe: CharacterRecipe, recycledSlot?: RenderSnapshotBuffers): RenderSnapshot {
    const t0 = performance.now();

    if (!this.bundle || !this.renderTable || !this.baseIndices) {
      throw new Error('CharacterStack: no archetype loaded (call loadArchetype first)');
    }

    const baked = this.ensureBakedRest(recipe);
    const table = this.renderTable;
    const baseIndices = this.baseIndices;
    const rvCount = table.renderVertCount;
    const indexCount = baseIndices.length;

    let activeMesh: QuadMesh = baked.mesh;

    if (recipe.pose.enabled) {
      const posedPos = this.posedPosScratch ?? new Float32Array(baked.mesh.vertCount * 3);
      const posedNorm = this.posedNormScratch ?? new Float32Array(baked.mesh.vertCount * 3);
      const posedWorld = this.posedWorldScratch ?? new Float32Array(baked.joints.length * 16);
      this.posedPosScratch = posedPos;
      this.posedNormScratch = posedNorm;
      this.posedWorldScratch = posedWorld;

      evaluateTestPose(baked.joints, recipe.pose.clipName, recipe.pose.timeSec, posedWorld);

      if (recipe.pose.skinningMode === 'dqs') {
        skinMeshDqs(
          baked.mesh.pos,
          baked.mesh.normal,
          baked.mesh.boneIndices,
          baked.mesh.boneWeights,
          baked.joints,
          posedWorld,
          posedPos,
          posedNorm,
        );
      } else {
        skinMeshLbs(
          baked.mesh.pos,
          baked.mesh.normal,
          baked.mesh.boneIndices,
          baked.mesh.boneWeights,
          baked.joints,
          posedWorld,
          posedPos,
          posedNorm,
        );
      }

      activeMesh = {
        ...baked.mesh,
        pos: posedPos,
        normal: posedNorm,
      };
    }

    const attrs = computeRenderGeometryAttributes(
      activeMesh,
      table,
      baseIndices,
      recipe.export.flipOutlineV,
    );

    let positions = attrs.positions;
    let normals = attrs.normals;
    let tangents = attrs.tangents;
    let uv0 = attrs.uv0;
    let outlineOct = attrs.outlineOct;
    let outlineParams = attrs.outlineParams;
    let indices: Uint32Array;

    if (
      recycledSlot &&
      recycledSlot.positions.length === rvCount * 3 &&
      recycledSlot.normals.length === rvCount * 3 &&
      recycledSlot.tangents.length === rvCount * 4 &&
      recycledSlot.uv0.length === rvCount * 2 &&
      recycledSlot.outlineOct.length === rvCount * 2 &&
      recycledSlot.outlineParams.length === rvCount * 2 &&
      recycledSlot.indices.length === indexCount
    ) {
      recycledSlot.positions.set(attrs.positions);
      recycledSlot.normals.set(attrs.normals);
      recycledSlot.tangents.set(attrs.tangents);
      recycledSlot.uv0.set(attrs.uv0);
      recycledSlot.outlineOct.set(attrs.outlineOct);
      recycledSlot.outlineParams.set(attrs.outlineParams);
      recycledSlot.indices.set(baseIndices);

      positions = recycledSlot.positions;
      normals = recycledSlot.normals;
      tangents = recycledSlot.tangents;
      uv0 = recycledSlot.uv0;
      outlineOct = recycledSlot.outlineOct;
      outlineParams = recycledSlot.outlineParams;
      indices = recycledSlot.indices;
    } else {
      indices = new Uint32Array(baseIndices);
    }

    this.frameId += 1;
    const evalTimeMs = performance.now() - t0;

    return {
      frameId: this.frameId,
      topologyRevision: this.topologyRevision,
      renderVertCount: rvCount,
      indexCount,
      positions,
      normals,
      tangents,
      uv0,
      outlineOct,
      outlineParams,
      indices,
      evalTimeMs,
    };
  }

  exportGlb(recipe: CharacterRecipe, includeTestAnimation = true): ArrayBuffer {
    if (
      !this.bundle ||
      !this.renderTable ||
      !this.baseIndices ||
      !this.renderBoneIndices ||
      !this.renderBoneWeights
    ) {
      throw new Error('CharacterStack: no archetype loaded (call loadArchetype first)');
    }

    const baked = this.ensureBakedRest(recipe);
    const table = this.renderTable;
    const rvCount = table.renderVertCount;

    // GltfPacker applies recipe.export.flipOutlineV directly, so compute unflipped tangent-space oct normals here.
    const attrs = computeRenderGeometryAttributes(
      baked.mesh,
      table,
      this.baseIndices,
      false,
    );

    const splitMorphs: GlbMorphTargetInput[] = baked.morphs.map((m) => {
      const positionDeltas = new Float32Array(rvCount * 3);
      for (let rv = 0; rv < rvCount; rv++) {
        const mv = table.renderToMeshVert[rv];
        const mOff = mv * 3;
        const rOff = rv * 3;
        positionDeltas[rOff] = m.deltas[mOff];
        positionDeltas[rOff + 1] = m.deltas[mOff + 1];
        positionDeltas[rOff + 2] = m.deltas[mOff + 2];
      }
      return { name: m.name, positionDeltas };
    });

    const controlRigMeta = recipe.export.embedControlRigMeta
      ? buildControlRigMeta(this.bundle.manifest, baked.joints)
      : undefined;

    const testAnimation = includeTestAnimation
      ? createProceduralTestAnimation(
          baked.joints,
          recipe.pose.clipName === 'idle' ? 'idle' : 'wave',
        )
      : undefined;

    return packGlb({
      meshName: `${this.bundle.manifest.id}_Body`,
      positions: attrs.positions,
      normals: attrs.normals,
      tangents: attrs.tangents,
      uv0: attrs.uv0,
      outlineOct: attrs.outlineOct,
      outlineParams: attrs.outlineParams,
      indices: this.baseIndices,
      renderBoneIndices: this.renderBoneIndices,
      renderBoneWeights: this.renderBoneWeights,
      joints: baked.joints,
      morphs: splitMorphs,
      materials: recipe.materials,
      exportSettings: recipe.export,
      controlRigMeta,
      testAnimation,
    });
  }
}
