import type {
  AnatomyParams,
  ArchetypeBundle,
  ArchetypeManifest,
  CharacterRecipe,
  FaceShapeParams,
  HairParams,
  ProportionParams,
  QuadMesh,
  RenderSnapshot,
  RenderVertexTable,
  SparseSculptDelta,
  Vec3Tuple,
} from '../types.ts';
import { buildControlRigMeta, loadArchetype } from '../archetypes/ArchetypeLoader.ts';
import {
  adaptMorphsTangentSpace,
  applyExpressionPreview,
  applyEyeGaze,
  applyFaceShapeDeformation,
  computeEyePivots,
  ensureStandardExpressionMorphs,
} from '../face/FaceMorphs.ts';
import { generateBasicHair, type HairGeometryOutput } from '../hair/HairBuilder.ts';
import { applyLimbAnatomy } from '../mesh/LimbAnatomy.ts';
import { faceOf } from '../mesh/QuadMesh.ts';
import { buildRenderVertexTable } from '../mesh/RenderVertexTable.ts';
import { applySculptField } from '../mesh/SculptField.ts';
import { subdivideMorphTargets, subdivideQuadMesh } from '../mesh/Subdiv.ts';
import { triangulateQuadMesh } from '../mesh/Triangulate.ts';
import { computeRenderGeometryAttributes, computeVertexNormals } from '../mesh/Normals.ts';
import { createProceduralTestAnimation, packGlb, type GlbMorphTargetInput } from '../io/GltfPacker.ts';
import { packVrm, type VrmMetaInput } from '../io/VrmPacker.ts';
import { applyArmTwoBoneIkToPose, solveEyeAim } from '../rig/IK.ts';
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

interface BakedTopologyCache {
  table: RenderVertexTable;
  indices: Uint32Array;
  triangleMaterials: Uint8Array;
  renderMaterialSlots: Float32Array;
  renderBoneIndices: Uint16Array;
  renderBoneWeights: Float32Array;
}

interface BakedRestCacheKey {
  height: number;
  legLength: number;
  shoulderWidth: number;
  hipWidth: number;
  headScale: number;
  jawWidth: number;
  chinLength: number;
  cheekFullness: number;
  eyeSize: number;
  eyeSpacing: number;
  eyeHeight: number;
  noseBridge: number;
  mouthWidth: number;
  bustSize: number;
  bustLift: number;
  bustSpacing: number;
  underbustCrease: number;
  waistTaper: number;
  gluteVolume: number;
  thighFullness: number;
  calfDefinition: number;
  upperArmTone: number;
  forearmTone: number;
  mirrorBody: boolean;
  subdivLevel: 0 | 1 | 2;
  sculptSig: string;
  bakeTPose: boolean;
}

function getSculptSignature(deltas: readonly SparseSculptDelta[]): string {
  if (deltas.length === 0) return '';
  let hash = 2166136261;
  for (let i = 0; i < deltas.length; i++) {
    const d = deltas[i];
    hash ^= d[0];
    hash = Math.imul(hash, 16777619);
    hash ^= Math.round(d[1] * 1e5);
    hash = Math.imul(hash, 16777619);
    hash ^= Math.round(d[2] * 1e5);
    hash = Math.imul(hash, 16777619);
    hash ^= Math.round(d[3] * 1e5);
    hash = Math.imul(hash, 16777619);
  }
  return `${deltas.length}:${hash >>> 0}`;
}

function sameBakeKey(
  a: BakedRestCacheKey | null,
  p: ProportionParams,
  an: AnatomyParams,
  f: FaceShapeParams,
  mirrorBody: boolean,
  subdivLevel: 0 | 1 | 2,
  sculptSig: string,
  bakeTPose: boolean,
): boolean {
  if (a === null) return false;
  return (
    a.height === p.height &&
    a.legLength === p.legLength &&
    a.shoulderWidth === p.shoulderWidth &&
    a.hipWidth === p.hipWidth &&
    a.headScale === p.headScale &&
    a.jawWidth === f.jawWidth &&
    a.chinLength === f.chinLength &&
    a.cheekFullness === f.cheekFullness &&
    a.eyeSize === f.eyeSize &&
    a.eyeSpacing === f.eyeSpacing &&
    a.eyeHeight === f.eyeHeight &&
    a.noseBridge === f.noseBridge &&
    a.mouthWidth === f.mouthWidth &&
    a.bustSize === an.bustSize &&
    a.bustLift === an.bustLift &&
    a.bustSpacing === an.bustSpacing &&
    a.underbustCrease === an.underbustCrease &&
    a.waistTaper === an.waistTaper &&
    a.gluteVolume === an.gluteVolume &&
    a.thighFullness === an.thighFullness &&
    a.calfDefinition === an.calfDefinition &&
    a.upperArmTone === an.upperArmTone &&
    a.forearmTone === an.forearmTone &&
    a.mirrorBody === mirrorBody &&
    a.subdivLevel === subdivLevel &&
    a.sculptSig === sculptSig &&
    a.bakeTPose === bakeTPose
  );
}

function sameHairParams(a: HairParams | null, b: HairParams): boolean {
  if (a === null) return false;
  return (
    a.preset === b.preset &&
    a.profile === b.profile &&
    a.tipMode === b.tipMode &&
    a.length === b.length &&
    a.volume === b.volume &&
    a.bangsLength === b.bangsLength &&
    a.strandWidth === b.strandWidth &&
    a.strandCount === b.strandCount &&
    a.scalpOffset === b.scalpOffset &&
    a.mirrorSymmetry === b.mirrorSymmetry
  );
}

function getHairTopologySignature(h: HairParams): string {
  return `${h.preset}|${h.profile}|${h.tipMode}|${h.strandCount}|${h.mirrorSymmetry ? 1 : 0}`;
}

function cloneHairParams(h: HairParams): HairParams {
  return {
    preset: h.preset,
    profile: h.profile,
    tipMode: h.tipMode,
    length: h.length,
    volume: h.volume,
    bangsLength: h.bangsLength,
    strandWidth: h.strandWidth,
    strandCount: h.strandCount,
    scalpOffset: h.scalpOffset,
    mirrorSymmetry: h.mirrorSymmetry,
  };
}

/**
 * Deterministic dirty-stage character evaluator & GLB/VRM exporter.
 * Caches RenderVertexTable, triangulated indices, proportion/face-baked rest state, and hair geometry.
 */
export class CharacterStack {
  private bundle: ArchetypeBundle | null = null;
  private renderTable: RenderVertexTable | null = null;
  private baseIndices: Uint32Array | null = null;
  private triangleMaterials: Uint8Array | null = null;
  private renderMaterialSlots: Float32Array | null = null;
  private renderBoneIndices: Uint16Array | null = null;
  private renderBoneWeights: Float32Array | null = null;

  private topologyRevision = 0;
  private lastHairTopoSig = '';
  private lastSubdivLevel: 0 | 1 | 2 = 0;
  private frameId = 0;

  private bakedKey: BakedRestCacheKey | null = null;
  private bakedRest: BakedCharacterRest | null = null;
  private bakedTopo: BakedTopologyCache | null = null;
  private vrmBakedKey: BakedRestCacheKey | null = null;
  private vrmBakedRest: BakedCharacterRest | null = null;
  private vrmBakedTopo: BakedTopologyCache | null = null;

  private hairCacheBakedKey: BakedRestCacheKey | null = null;
  private hairCacheParams: HairParams | null = null;
  private hairCacheFlipV = false;
  private hairCache: HairGeometryOutput | null = null;

  private vrmHairCacheBakedKey: BakedRestCacheKey | null = null;
  private vrmHairCacheParams: HairParams | null = null;
  private vrmHairCache: HairGeometryOutput | null = null;

  private hairPosedPosScratch: Float32Array | null = null;
  private hairPosedNormScratch: Float32Array | null = null;

  private workPosScratch: Float32Array | null = null;
  private workNormScratch: Float32Array | null = null;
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
    const renderMaterialSlots = new Float32Array(rvCount);
    for (let rv = 0; rv < rvCount; rv++) {
      const mv = table.renderToMeshVert[rv];
      const he = table.renderToHe[rv];
      renderMaterialSlots[rv] = bundle.mesh.faceMaterial[faceOf(he)];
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

    // Triangulate emits exactly 2 triangles per quad in face order [0..faceCount-1].
    const triCount = Math.floor(indices.length / 3);
    const triangleMaterials = new Uint8Array(triCount);
    for (let t = 0; t < triCount; t++) {
      const faceIdx = t >>> 1;
      triangleMaterials[t] =
        faceIdx < bundle.mesh.faceCount ? bundle.mesh.faceMaterial[faceIdx] : 0;
    }

    this.bundle = bundle;
    this.renderTable = table;
    this.baseIndices = indices;
    this.triangleMaterials = triangleMaterials;
    this.renderMaterialSlots = renderMaterialSlots;
    this.renderBoneIndices = renderBoneIndices;
    this.renderBoneWeights = renderBoneWeights;
    this.topologyRevision += 1;
    this.lastHairTopoSig = '';
    this.lastSubdivLevel = 0;

    this.bakedKey = null;
    this.bakedRest = null;
    this.bakedTopo = null;
    this.vrmBakedKey = null;
    this.vrmBakedRest = null;
    this.vrmBakedTopo = null;
    this.hairCacheBakedKey = null;
    this.hairCacheParams = null;
    this.hairCache = null;
    this.vrmHairCacheBakedKey = null;
    this.vrmHairCacheParams = null;
    this.vrmHairCache = null;
    this.hairPosedPosScratch = null;
    this.hairPosedNormScratch = null;
    this.workPosScratch = new Float32Array(bundle.mesh.vertCount * 3);
    this.workNormScratch = new Float32Array(bundle.mesh.vertCount * 3);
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

  private buildTopoCacheForMesh(mesh: QuadMesh): BakedTopologyCache {
    const table = buildRenderVertexTable(mesh);
    const indices = triangulateQuadMesh(mesh, table);
    const rvCount = table.renderVertCount;
    const renderBoneIndices = new Uint16Array(rvCount * 4);
    const renderBoneWeights = new Float32Array(rvCount * 4);
    const renderMaterialSlots = new Float32Array(rvCount);
    for (let rv = 0; rv < rvCount; rv++) {
      const mv = table.renderToMeshVert[rv];
      const he = table.renderToHe[rv];
      renderMaterialSlots[rv] = mesh.faceMaterial[faceOf(he)];
      const srcBase = mv * 4;
      const dstBase = rv * 4;
      renderBoneIndices[dstBase] = mesh.boneIndices[srcBase];
      renderBoneIndices[dstBase + 1] = mesh.boneIndices[srcBase + 1];
      renderBoneIndices[dstBase + 2] = mesh.boneIndices[srcBase + 2];
      renderBoneIndices[dstBase + 3] = mesh.boneIndices[srcBase + 3];
      renderBoneWeights[dstBase] = mesh.boneWeights[srcBase];
      renderBoneWeights[dstBase + 1] = mesh.boneWeights[srcBase + 1];
      renderBoneWeights[dstBase + 2] = mesh.boneWeights[srcBase + 2];
      renderBoneWeights[dstBase + 3] = mesh.boneWeights[srcBase + 3];
    }
    const triCount = Math.floor(indices.length / 3);
    const triangleMaterials = new Uint8Array(triCount);
    for (let t = 0; t < triCount; t++) {
      const faceIdx = t >>> 1;
      triangleMaterials[t] = faceIdx < mesh.faceCount ? mesh.faceMaterial[faceIdx] : 0;
    }
    return {
      table,
      indices,
      triangleMaterials,
      renderMaterialSlots,
      renderBoneIndices,
      renderBoneWeights,
    };
  }

  private getBaseTopoCache(): BakedTopologyCache {
    return {
      table: this.renderTable!,
      indices: this.baseIndices!,
      triangleMaterials: this.triangleMaterials!,
      renderMaterialSlots: this.renderMaterialSlots!,
      renderBoneIndices: this.renderBoneIndices!,
      renderBoneWeights: this.renderBoneWeights!,
    };
  }

  private buildBakedKey(recipe: CharacterRecipe, bakeTPose: boolean): BakedRestCacheKey {
    const { proportions: p, anatomy: an, face, symmetry, subdivLevel, sculpt } = recipe;
    const f = face.shape;
    return {
      height: p.height,
      legLength: p.legLength,
      shoulderWidth: p.shoulderWidth,
      hipWidth: p.hipWidth,
      headScale: p.headScale,
      jawWidth: f.jawWidth,
      chinLength: f.chinLength,
      cheekFullness: f.cheekFullness,
      eyeSize: f.eyeSize,
      eyeSpacing: f.eyeSpacing,
      eyeHeight: f.eyeHeight,
      noseBridge: f.noseBridge,
      mouthWidth: f.mouthWidth,
      bustSize: an.bustSize,
      bustLift: an.bustLift,
      bustSpacing: an.bustSpacing,
      underbustCrease: an.underbustCrease,
      waistTaper: an.waistTaper,
      gluteVolume: an.gluteVolume,
      thighFullness: an.thighFullness,
      calfDefinition: an.calfDefinition,
      upperArmTone: an.upperArmTone,
      forearmTone: an.forearmTone,
      mirrorBody: symmetry.body,
      subdivLevel,
      sculptSig: getSculptSignature(sculpt.deltas),
      bakeTPose,
    };
  }

  private computeBakedRestAndTopo(
    recipe: CharacterRecipe,
    bakeTPose: boolean,
  ): { rest: BakedCharacterRest; topo: BakedTopologyCache } {
    if (!this.bundle) {
      throw new Error('CharacterStack: no archetype loaded (call loadArchetype first)');
    }
    const baked = applyProportionsAndBake(this.bundle, recipe.proportions, bakeTPose);
    applyLimbAnatomy(baked.mesh, baked.joints, recipe.anatomy, recipe.symmetry.body);
    applyFaceShapeDeformation(baked.mesh, baked.joints, recipe.face.shape);
    applySculptField(baked.mesh, recipe.sculpt, recipe.symmetry.body);
    const adaptedMorphs = adaptMorphsTangentSpace(this.bundle.mesh, baked.mesh, this.bundle.morphs);
    const standardMorphs = ensureStandardExpressionMorphs(baked.mesh, baked.joints, adaptedMorphs);

    if (recipe.subdivLevel > 0) {
      const subMesh = subdivideQuadMesh(baked.mesh, recipe.subdivLevel);
      const subMorphs = subdivideMorphTargets(baked.mesh, recipe.subdivLevel, standardMorphs);
      return {
        rest: { mesh: subMesh, joints: baked.joints, morphs: subMorphs },
        topo: this.buildTopoCacheForMesh(subMesh),
      };
    }

    return {
      rest: { mesh: baked.mesh, joints: baked.joints, morphs: standardMorphs },
      topo: this.getBaseTopoCache(),
    };
  }

  private ensureBakedState(
    recipe: CharacterRecipe,
    forceBakeTPose = false,
  ): { rest: BakedCharacterRest; topo: BakedTopologyCache } {
    if (!this.bundle) {
      throw new Error('CharacterStack: no archetype loaded (call loadArchetype first)');
    }
    const sculptSig = getSculptSignature(recipe.sculpt.deltas);
    const bakeTPose = forceBakeTPose || recipe.export.bakeTPose;
    if (forceBakeTPose && !recipe.export.bakeTPose) {
      if (
        !sameBakeKey(
          this.vrmBakedKey,
          recipe.proportions,
          recipe.anatomy,
          recipe.face.shape,
          recipe.symmetry.body,
          recipe.subdivLevel,
          sculptSig,
          true,
        ) ||
        !this.vrmBakedRest ||
        !this.vrmBakedTopo
      ) {
        const res = this.computeBakedRestAndTopo(recipe, true);
        this.vrmBakedRest = res.rest;
        this.vrmBakedTopo = res.topo;
        this.vrmBakedKey = this.buildBakedKey(recipe, true);
      }
      return { rest: this.vrmBakedRest, topo: this.vrmBakedTopo };
    }

    if (
      !sameBakeKey(
        this.bakedKey,
        recipe.proportions,
        recipe.anatomy,
        recipe.face.shape,
        recipe.symmetry.body,
        recipe.subdivLevel,
        sculptSig,
        bakeTPose,
      ) ||
      !this.bakedRest ||
      !this.bakedTopo
    ) {
      const res = this.computeBakedRestAndTopo(recipe, bakeTPose);
      this.bakedRest = res.rest;
      this.bakedTopo = res.topo;
      this.bakedKey = this.buildBakedKey(recipe, bakeTPose);
    }
    return { rest: this.bakedRest, topo: this.bakedTopo };
  }

  private ensureHair(
    recipe: CharacterRecipe,
    baked: BakedCharacterRest,
    forceBakeTPose: boolean,
    flipOutlineV: boolean,
  ): HairGeometryOutput | null {
    if (recipe.hair.preset === 'none') {
      return null;
    }

    const sculptSig = getSculptSignature(recipe.sculpt.deltas);
    if (forceBakeTPose && !recipe.export.bakeTPose) {
      const bakedMatches =
        this.vrmHairCacheBakedKey !== null &&
        sameBakeKey(
          this.vrmHairCacheBakedKey,
          recipe.proportions,
          recipe.anatomy,
          recipe.face.shape,
          recipe.symmetry.body,
          recipe.subdivLevel,
          sculptSig,
          true,
        );
      if (bakedMatches && sameHairParams(this.vrmHairCacheParams, recipe.hair)) {
        return this.vrmHairCache;
      }
      this.vrmHairCache = generateBasicHair(baked.mesh, baked.joints, recipe.hair, false);
      this.vrmHairCacheBakedKey = this.buildBakedKey(recipe, true);
      this.vrmHairCacheParams = cloneHairParams(recipe.hair);
      return this.vrmHairCache;
    }

    const bakedMatches =
      this.hairCacheBakedKey !== null &&
      sameBakeKey(
        this.hairCacheBakedKey,
        recipe.proportions,
        recipe.anatomy,
        recipe.face.shape,
        recipe.symmetry.body,
        recipe.subdivLevel,
        sculptSig,
        recipe.export.bakeTPose,
      );
    if (
      bakedMatches &&
      sameHairParams(this.hairCacheParams, recipe.hair) &&
      this.hairCacheFlipV === flipOutlineV
    ) {
      return this.hairCache;
    }
    this.hairCache = generateBasicHair(baked.mesh, baked.joints, recipe.hair, flipOutlineV);
    this.hairCacheBakedKey = this.buildBakedKey(recipe, recipe.export.bakeTPose);
    this.hairCacheParams = cloneHairParams(recipe.hair);
    this.hairCacheFlipV = flipOutlineV;
    return this.hairCache;
  }

  /**
   * Computes exact merged (body + hair) vertex and index counts for a recipe
   * so `CoreWorker` can acquire the right-sized buffer slot before calling `evaluate()`.
   */
  getSnapshotCountsForRecipe(recipe: CharacterRecipe): { renderVertCount: number; indexCount: number } {
    if (!this.bundle || !this.renderTable || !this.baseIndices) {
      return { renderVertCount: 0, indexCount: 0 };
    }
    const { rest: baked, topo } = this.ensureBakedState(recipe);
    const hair = this.ensureHair(recipe, baked, false, recipe.export.flipOutlineV);
    return {
      renderVertCount: topo.table.renderVertCount + (hair ? hair.vertCount : 0),
      indexCount: topo.indices.length + (hair ? hair.indexCount : 0),
    };
  }

  evaluate(recipe: CharacterRecipe, recycledSlot?: RenderSnapshotBuffers): RenderSnapshot {
    const t0 = performance.now();

    if (!this.bundle || !this.renderTable || !this.baseIndices) {
      throw new Error('CharacterStack: no archetype loaded (call loadArchetype first)');
    }

    const hairSig = getHairTopologySignature(recipe.hair);
    if (this.lastHairTopoSig !== hairSig || this.lastSubdivLevel !== recipe.subdivLevel) {
      this.lastHairTopoSig = hairSig;
      this.lastSubdivLevel = recipe.subdivLevel;
      this.topologyRevision += 1;
    }

    const { rest: baked, topo } = this.ensureBakedState(recipe);
    const hair = this.ensureHair(recipe, baked, false, recipe.export.flipOutlineV);
    const table = topo.table;
    const baseIndices = topo.indices;
    const bodyRvCount = table.renderVertCount;
    const bodyIndexCount = baseIndices.length;
    const hairVertCount = hair ? hair.vertCount : 0;
    const hairIndexCount = hair ? hair.indexCount : 0;
    const rvCount = bodyRvCount + hairVertCount;
    const indexCount = bodyIndexCount + hairIndexCount;

    let activeMesh: QuadMesh = baked.mesh;
    const hasExpr =
      recipe.face.expression.preset !== 'none' && recipe.face.expression.weight > 0;
    const effectiveGaze = recipe.pose.ik?.eyeAimEnabled
      ? solveEyeAim(
          baked.joints.find((j) => /^head$/i.test(j.name))?.restWorldPos ?? [0, 1.52, 0],
          [0, 0.14, 0.08],
          recipe.pose.ik.eyeAimTarget,
        )
      : recipe.face.eyeGaze;
    const hasGaze =
      Math.abs(effectiveGaze.yaw) >= 1e-5 ||
      Math.abs(effectiveGaze.pitch) >= 1e-5;

    if (hasExpr || hasGaze) {
      if (!this.workPosScratch || this.workPosScratch.length !== baked.mesh.vertCount * 3) {
        this.workPosScratch = new Float32Array(baked.mesh.vertCount * 3);
        this.workNormScratch = new Float32Array(baked.mesh.vertCount * 3);
      }
      const workPos = this.workPosScratch;
      const workNorm = this.workNormScratch!;
      workPos.set(baked.mesh.pos);
      workNorm.set(baked.mesh.normal);

      const exprChanged = hasExpr
        ? applyExpressionPreview(workPos, baked.morphs, recipe.face.expression)
        : false;
      const gazeChanged = hasGaze
        ? applyEyeGaze(workPos, baked.mesh, baked.joints, recipe.face.eyePivotOffset, effectiveGaze)
        : false;

      if (exprChanged || gazeChanged) {
        activeMesh = {
          ...baked.mesh,
          pos: workPos,
          normal: workNorm,
        };
        computeVertexNormals(activeMesh);
      }
    }

    let posedWorldForHair: Float32Array | null = null;
    if (recipe.pose.enabled) {
      if (!this.posedPosScratch || this.posedPosScratch.length !== baked.mesh.vertCount * 3) {
        this.posedPosScratch = new Float32Array(baked.mesh.vertCount * 3);
        this.posedNormScratch = new Float32Array(baked.mesh.vertCount * 3);
      }
      const posedPos = this.posedPosScratch;
      const posedNorm = this.posedNormScratch!;
      const posedWorld = this.posedWorldScratch ?? new Float32Array(baked.joints.length * 16);
      this.posedWorldScratch = posedWorld;

      evaluateTestPose(baked.joints, recipe.pose.clipName, recipe.pose.timeSec, posedWorld);
      if (recipe.pose.ik?.enabled) {
        applyArmTwoBoneIkToPose(baked.joints, posedWorld, 'L', recipe.pose.ik.handLTarget);
        applyArmTwoBoneIkToPose(baked.joints, posedWorld, 'R', recipe.pose.ik.handRTarget);
      }
      posedWorldForHair = posedWorld;

      if (recipe.pose.skinningMode === 'dqs') {
        skinMeshDqs(
          activeMesh.pos,
          activeMesh.normal,
          baked.mesh.boneIndices,
          baked.mesh.boneWeights,
          baked.joints,
          posedWorld,
          posedPos,
          posedNorm,
        );
      } else {
        skinMeshLbs(
          activeMesh.pos,
          activeMesh.normal,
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
      recipe.materials.faceNormalTransfer,
    );

    let hairPos: Float32Array | null = null;
    let hairNorm: Float32Array | null = null;
    if (hair) {
      if (posedWorldForHair) {
        if (!this.hairPosedPosScratch || this.hairPosedPosScratch.length !== hair.vertCount * 3) {
          this.hairPosedPosScratch = new Float32Array(hair.vertCount * 3);
          this.hairPosedNormScratch = new Float32Array(hair.vertCount * 3);
        }
        hairPos = this.hairPosedPosScratch;
        hairNorm = this.hairPosedNormScratch!;
        if (recipe.pose.skinningMode === 'dqs') {
          skinMeshDqs(
            hair.positions,
            hair.normals,
            hair.boneIndices,
            hair.boneWeights,
            baked.joints,
            posedWorldForHair,
            hairPos,
            hairNorm,
          );
        } else {
          skinMeshLbs(
            hair.positions,
            hair.normals,
            hair.boneIndices,
            hair.boneWeights,
            baked.joints,
            posedWorldForHair,
            hairPos,
            hairNorm,
          );
        }
      } else {
        hairPos = hair.positions;
        hairNorm = hair.normals;
      }
    }

    const canUseRecycled =
      recycledSlot &&
      recycledSlot.positions.length === rvCount * 3 &&
      recycledSlot.normals.length === rvCount * 3 &&
      recycledSlot.tangents.length === rvCount * 4 &&
      recycledSlot.uv0.length === rvCount * 2 &&
      recycledSlot.outlineOct.length === rvCount * 2 &&
      recycledSlot.outlineParams.length === rvCount * 2 &&
      recycledSlot.indices.length === indexCount;

    const positions = canUseRecycled ? recycledSlot.positions : new Float32Array(rvCount * 3);
    const normals = canUseRecycled ? recycledSlot.normals : new Float32Array(rvCount * 3);
    const tangents = canUseRecycled ? recycledSlot.tangents : new Float32Array(rvCount * 4);
    const uv0 = canUseRecycled ? recycledSlot.uv0 : new Float32Array(rvCount * 2);
    const outlineOct = canUseRecycled ? recycledSlot.outlineOct : new Float32Array(rvCount * 2);
    const outlineParams = canUseRecycled ? recycledSlot.outlineParams : new Float32Array(rvCount * 2);
    const indices = canUseRecycled ? recycledSlot.indices : new Uint32Array(indexCount);

    positions.set(attrs.positions, 0);
    normals.set(attrs.normals, 0);
    tangents.set(attrs.tangents, 0);
    uv0.set(attrs.uv0, 0);
    outlineOct.set(attrs.outlineOct, 0);
    outlineParams.set(attrs.outlineParams, 0);
    indices.set(baseIndices, 0);

    const materialSlots = new Float32Array(rvCount);
    materialSlots.set(topo.renderMaterialSlots, 0);
    if (hair) {
      materialSlots.set(hair.materialSlots, bodyRvCount);
    }

    if (hair && hairPos && hairNorm) {
      positions.set(hairPos, bodyRvCount * 3);
      normals.set(hairNorm, bodyRvCount * 3);
      tangents.set(hair.tangents, bodyRvCount * 4);
      uv0.set(hair.uv0, bodyRvCount * 2);
      outlineOct.set(hair.outlineOct, bodyRvCount * 2);
      outlineParams.set(hair.outlineParams, bodyRvCount * 2);
      for (let i = 0; i < hairIndexCount; i++) {
        indices[bodyIndexCount + i] = hair.indices[i] + bodyRvCount;
      }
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
      materialSlots,
    };
  }

  private buildSplitMorphs(
    baked: BakedCharacterRest,
    topo: BakedTopologyCache,
    extraZeroVerts = 0,
  ): GlbMorphTargetInput[] {
    const table = topo.table;
    const bodyRvCount = table.renderVertCount;
    const totalRvCount = bodyRvCount + extraZeroVerts;
    return baked.morphs.map((m) => {
      const positionDeltas = new Float32Array(totalRvCount * 3);
      for (let rv = 0; rv < bodyRvCount; rv++) {
        const mv = table.renderToMeshVert[rv];
        const mOff = mv * 3;
        const rOff = rv * 3;
        positionDeltas[rOff] = m.deltas[mOff];
        positionDeltas[rOff + 1] = m.deltas[mOff + 1];
        positionDeltas[rOff + 2] = m.deltas[mOff + 2];
      }
      return { name: m.name, positionDeltas };
    });
  }

  private mergeBodyAndHairForExport(
    bodyAttrs: ReturnType<typeof computeRenderGeometryAttributes>,
    topo: BakedTopologyCache,
    hair: HairGeometryOutput | null,
  ) {
    const bodyRvCount = topo.table.renderVertCount;
    const bodyIdxCount = topo.indices.length;
    if (!hair) {
      return {
        positions: bodyAttrs.positions,
        normals: bodyAttrs.normals,
        tangents: bodyAttrs.tangents,
        uv0: bodyAttrs.uv0,
        outlineOct: bodyAttrs.outlineOct,
        outlineParams: bodyAttrs.outlineParams,
        indices: topo.indices,
        boneIndices: topo.renderBoneIndices,
        boneWeights: topo.renderBoneWeights,
        triangleMaterials: topo.triangleMaterials,
        extraVerts: 0,
      };
    }

    const totalRv = bodyRvCount + hair.vertCount;
    const totalIdx = bodyIdxCount + hair.indexCount;
    const positions = new Float32Array(totalRv * 3);
    positions.set(bodyAttrs.positions, 0);
    positions.set(hair.positions, bodyRvCount * 3);

    const normals = new Float32Array(totalRv * 3);
    normals.set(bodyAttrs.normals, 0);
    normals.set(hair.normals, bodyRvCount * 3);

    const tangents = new Float32Array(totalRv * 4);
    tangents.set(bodyAttrs.tangents, 0);
    tangents.set(hair.tangents, bodyRvCount * 4);

    const uv0 = new Float32Array(totalRv * 2);
    uv0.set(bodyAttrs.uv0, 0);
    uv0.set(hair.uv0, bodyRvCount * 2);

    const outlineOct = new Float32Array(totalRv * 2);
    outlineOct.set(bodyAttrs.outlineOct, 0);
    outlineOct.set(hair.outlineOct, bodyRvCount * 2);

    const outlineParams = new Float32Array(totalRv * 2);
    outlineParams.set(bodyAttrs.outlineParams, 0);
    outlineParams.set(hair.outlineParams, bodyRvCount * 2);

    const indices = new Uint32Array(totalIdx);
    indices.set(topo.indices, 0);
    for (let i = 0; i < hair.indexCount; i++) {
      indices[bodyIdxCount + i] = hair.indices[i] + bodyRvCount;
    }

    const boneIndices = new Uint16Array(totalRv * 4);
    boneIndices.set(topo.renderBoneIndices, 0);
    boneIndices.set(hair.boneIndices, bodyRvCount * 4);

    const boneWeights = new Float32Array(totalRv * 4);
    boneWeights.set(topo.renderBoneWeights, 0);
    boneWeights.set(hair.boneWeights, bodyRvCount * 4);

    const bodyTris = Math.floor(bodyIdxCount / 3);
    const hairTris = Math.floor(hair.indexCount / 3);
    const triangleMaterials = new Uint8Array(bodyTris + hairTris);
    triangleMaterials.set(topo.triangleMaterials, 0);
    triangleMaterials.set(hair.triangleMaterials, bodyTris);

    return {
      positions,
      normals,
      tangents,
      uv0,
      outlineOct,
      outlineParams,
      indices,
      boneIndices,
      boneWeights,
      triangleMaterials,
      extraVerts: hair.vertCount,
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

    const { rest: baked, topo } = this.ensureBakedState(recipe);
    const hair = this.ensureHair(recipe, baked, false, false);

    // GltfPacker applies recipe.export.flipOutlineV directly, so compute unflipped tangent-space oct normals here.
    const bodyAttrs = computeRenderGeometryAttributes(
      baked.mesh,
      topo.table,
      topo.indices,
      false,
      recipe.materials.faceNormalTransfer,
    );

    const merged = this.mergeBodyAndHairForExport(bodyAttrs, topo, hair);
    const splitMorphs = this.buildSplitMorphs(baked, topo, merged.extraVerts);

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
      positions: merged.positions,
      normals: merged.normals,
      tangents: merged.tangents,
      uv0: merged.uv0,
      outlineOct: merged.outlineOct,
      outlineParams: merged.outlineParams,
      indices: merged.indices,
      renderBoneIndices: merged.boneIndices,
      renderBoneWeights: merged.boneWeights,
      joints: baked.joints,
      morphs: splitMorphs,
      materials: recipe.materials,
      exportSettings: recipe.export,
      controlRigMeta,
      testAnimation,
    });
  }

  /**
   * Exports a VRM 1.0 (`.vrm`) binary. Always forces A->T pose baking per the VRM 1.0 spec
   * without mutating `recipe.export.bakeTPose`.
   */
  exportVrm(recipe: CharacterRecipe, vrmMeta?: VrmMetaInput): ArrayBuffer {
    if (
      !this.bundle ||
      !this.renderTable ||
      !this.baseIndices ||
      !this.renderBoneIndices ||
      !this.renderBoneWeights
    ) {
      throw new Error('CharacterStack: no archetype loaded (call loadArchetype first)');
    }

    const { rest: baked, topo } = this.ensureBakedState(recipe, true);
    const hair = this.ensureHair(recipe, baked, true, false);

    const bodyAttrs = computeRenderGeometryAttributes(
      baked.mesh,
      topo.table,
      topo.indices,
      false,
      recipe.materials.faceNormalTransfer,
    );

    const merged = this.mergeBodyAndHairForExport(bodyAttrs, topo, hair);
    const splitMorphs = this.buildSplitMorphs(baked, topo, merged.extraVerts);

    const controlRigMeta = recipe.export.embedControlRigMeta
      ? buildControlRigMeta(this.bundle.manifest, baked.joints)
      : undefined;

    const pivots = computeEyePivots(baked.mesh, baked.joints, recipe.face.eyePivotOffset);
    const headJoint = baked.joints.find((j) => /^head$/i.test(j.name));
    const headWorld = headJoint ? headJoint.restWorldPos : [0, 1.52, 0];
    const eyeLookAtOffset: Vec3Tuple = [
      0,
      0.5 * (pivots.leftPivot[1] + pivots.rightPivot[1]) - headWorld[1],
      0.5 * (pivots.leftPivot[2] + pivots.rightPivot[2]) - headWorld[2],
    ];

    return packVrm({
      meshName: `${this.bundle.manifest.id}_Body`,
      positions: merged.positions,
      normals: merged.normals,
      tangents: merged.tangents,
      uv0: merged.uv0,
      outlineOct: merged.outlineOct,
      outlineParams: merged.outlineParams,
      indices: merged.indices,
      triangleMaterials: merged.triangleMaterials,
      renderBoneIndices: merged.boneIndices,
      renderBoneWeights: merged.boneWeights,
      joints: baked.joints,
      morphs: splitMorphs,
      materials: recipe.materials,
      exportSettings: {
        ...recipe.export,
        bakeTPose: true,
      },
      controlRigMeta,
      eyeLookAtOffset,
      vrmMeta,
    });
  }
}
