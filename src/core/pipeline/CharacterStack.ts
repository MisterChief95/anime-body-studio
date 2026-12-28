import type {
  AnatomyParams,
  ArchetypeBundle,
  ArchetypeManifest,
  CharacterRecipe,
  ClothingParams,
  FaceShapeParams,
  HairBoneChainDef,
  HairParams,
  JointDef,
  ProportionParams,
  QuadMesh,
  RenderSnapshot,
  RenderVertexTable,
  SparseSculptDelta,
  Vec3Tuple,
} from '../types.ts';
import { mat4Multiply } from '../math/mat4.ts';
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
import { generateClothing, type ClothingGeometryOutput } from '../clothing/ClothingBuilder.ts';
import { cullOccludedBodyFaces, type OcclusionCullResult } from '../clothing/OcclusionCuller.ts';
import { packUvAtlasSkyline, remapUvsIntoRect, type UvIslandRect } from '../clothing/UvAtlasPacker.ts';
import { applyLimbAnatomy } from '../mesh/LimbAnatomy.ts';
import { faceOf } from '../mesh/QuadMesh.ts';
import { buildRenderVertexTable } from '../mesh/RenderVertexTable.ts';
import { applySculptField } from '../mesh/SculptField.ts';
import { subdivideQuadMeshAndMorphs } from '../mesh/Subdiv.ts';
import { triangulateQuadMesh } from '../mesh/Triangulate.ts';
import { computeRenderGeometryAttributes, computeVertexNormals } from '../mesh/Normals.ts';
import { createProceduralTestAnimation, packGlb, type GlbMorphTargetInput } from '../io/GltfPacker.ts';
import { exportQuadObj, type QuadObjLayerInput } from '../io/QuadObjExporter.ts';
import { buildGltfMaterialGroups, packVrm, type VrmMetaInput } from '../io/VrmPacker.ts';
import { applyArmTwoBoneIkToPose, solveEyeAim } from '../rig/IK.ts';
import { bindSecondaryRigWeights, synthesizeExportRigProfile } from '../rig/RigProfile.ts';
import { worldVecToRestLocal } from '../rig/RestFrames.ts';
import { applyProportionsAndBake, bakeTPoseInPlace, type BakedCharacterRest } from '../rig/Skeleton.ts';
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
    a.mirrorSymmetry === b.mirrorSymmetry &&
    a.tieHeight === b.tieHeight &&
    a.tieSpread === b.tieSpread &&
    a.braidSegments === b.braidSegments &&
    a.bunSize === b.bunSize &&
    a.tensionRidges === b.tensionRidges
  );
}

function getHairTopologySignature(h: HairParams): string {
  return `${h.preset}|${h.profile}|${h.tipMode}|${h.strandCount}|${h.mirrorSymmetry ? 1 : 0}|${h.braidSegments}`;
}

function getClothingTopologySignature(c: ClothingParams): string {
  return `${c.top}|${c.bottom}|${c.socks}|${c.occlusionMode}|${c.repackUvAtlas ? 1 : 0}|${c.pleatCount}`;
}

function sameClothingParams(a: ClothingParams | null, b: ClothingParams): boolean {
  if (a === null) return false;
  return (
    a.outfitPreset === b.outfitPreset &&
    a.top === b.top &&
    a.bottom === b.bottom &&
    a.socks === b.socks &&
    a.occlusionMode === b.occlusionMode &&
    a.repackUvAtlas === b.repackUvAtlas &&
    a.skirtLength === b.skirtLength &&
    a.skirtFlare === b.skirtFlare &&
    a.pleatCount === b.pleatCount &&
    a.pleatDepth === b.pleatDepth &&
    a.fabricOffset === b.fabricOffset
  );
}

function skinTangentsLbs(
  restTangents: Float32Array,
  posedNormals: Float32Array,
  boneIndices: Uint16Array,
  boneWeights: Float32Array,
  joints: readonly JointDef[],
  posedWorldMats: Float32Array,
  outTangents: Float32Array,
): void {
  const jointCount = joints.length;
  const skinMats = new Float32Array(jointCount * 16);
  for (let j = 0; j < jointCount; j++) {
    mat4Multiply(
      posedWorldMats.subarray(j * 16, j * 16 + 16),
      joints[j].inverseBindMatrix,
      skinMats.subarray(j * 16, j * 16 + 16),
    );
  }
  const vertCount = Math.floor(restTangents.length / 4);
  for (let v = 0; v < vertCount; v++) {
    const t4 = v * 4;
    const n3 = v * 3;
    const tx0 = restTangents[t4];
    const ty0 = restTangents[t4 + 1];
    const tz0 = restTangents[t4 + 2];
    const tw = restTangents[t4 + 3];
    let r00 = 0, r10 = 0, r20 = 0;
    let r01 = 0, r11 = 0, r21 = 0;
    let r02 = 0, r12 = 0, r22 = 0;
    let wSum = 0;
    for (let k = 0; k < 4; k++) {
      const w = boneWeights[t4 + k];
      if (w <= 0) continue;
      const ji = boneIndices[t4 + k];
      if (ji >= jointCount) continue;
      wSum += w;
      const sOff = ji * 16;
      r00 += skinMats[sOff] * w; r10 += skinMats[sOff + 1] * w; r20 += skinMats[sOff + 2] * w;
      r01 += skinMats[sOff + 4] * w; r11 += skinMats[sOff + 5] * w; r21 += skinMats[sOff + 6] * w;
      r02 += skinMats[sOff + 8] * w; r12 += skinMats[sOff + 9] * w; r22 += skinMats[sOff + 10] * w;
    }
    let tx = tx0, ty = ty0, tz = tz0;
    if (wSum > 1e-6) {
      const invW = 1 / wSum;
      tx = (r00 * tx0 + r01 * ty0 + r02 * tz0) * invW;
      ty = (r10 * tx0 + r11 * ty0 + r12 * tz0) * invW;
      tz = (r20 * tx0 + r21 * ty0 + r22 * tz0) * invW;
    }
    const nx = posedNormals[n3];
    const ny = posedNormals[n3 + 1];
    const nz = posedNormals[n3 + 2];
    const ndt = nx * tx + ny * ty + nz * tz;
    tx -= nx * ndt;
    ty -= ny * ndt;
    tz -= nz * ndt;
    const len = Math.hypot(tx, ty, tz);
    if (len > 1e-6) {
      outTangents[t4] = tx / len;
      outTangents[t4 + 1] = ty / len;
      outTangents[t4 + 2] = tz / len;
    } else {
      const ux = Math.abs(ny) < 0.99 ? 0 : 1;
      const uy = Math.abs(ny) < 0.99 ? 1 : 0;
      const fx = uy * nz;
      const fy = -ux * nz;
      const fz = ux * ny - uy * nx;
      const fLen = Math.hypot(fx, fy, fz) || 1;
      outTangents[t4] = fx / fLen;
      outTangents[t4 + 1] = fy / fLen;
      outTangents[t4 + 2] = fz / fLen;
    }
    outTangents[t4 + 3] = tw;
  }
}

function cloneClothingParams(c: ClothingParams): ClothingParams {
  return { ...c };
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
    tieHeight: h.tieHeight,
    tieSpread: h.tieSpread,
    braidSegments: h.braidSegments,
    bunSize: h.bunSize,
    tensionRidges: h.tensionRidges,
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
  private lastClothingTopoSig = '';
  private lastSubdivLevel: 0 | 1 | 2 = 0;
  private lastRenderVertCount = 0;
  private lastIndexCount = 0;
  private frameId = 0;

  private occlusionCacheTopo: BakedTopologyCache | null = null;
  private occlusionCacheCloth: ClothingGeometryOutput | null = null;
  private occlusionCacheMode: string = '';
  private occlusionCacheResult: OcclusionCullResult | null = null;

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
  private hairPosedTanScratch: Float32Array | null = null;

  private clothCacheBakedKey: BakedRestCacheKey | null = null;
  private clothCacheParams: ClothingParams | null = null;
  private clothCacheFlipV = false;
  private clothCache: ClothingGeometryOutput | null = null;

  private vrmClothCacheBakedKey: BakedRestCacheKey | null = null;
  private vrmClothCacheParams: ClothingParams | null = null;
  private vrmClothCache: ClothingGeometryOutput | null = null;

  private clothPosedPosScratch: Float32Array | null = null;
  private clothPosedNormScratch: Float32Array | null = null;
  private clothPosedTanScratch: Float32Array | null = null;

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
    this.lastClothingTopoSig = '';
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
    this.clothCacheBakedKey = null;
    this.clothCacheParams = null;
    this.clothCache = null;
    this.vrmClothCacheBakedKey = null;
    this.vrmClothCacheParams = null;
    this.vrmClothCache = null;
    this.clothPosedPosScratch = null;
    this.clothPosedNormScratch = null;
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

  getLastHairBoneChains(): HairBoneChainDef[] {
    return this.hairCache ? this.hairCache.boneChains : [];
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
    // Apply proportions, anatomy, face shape, and sculpt deltas in bind pose FIRST,
    // then bake A->T pose so A-pose sculpt deltas rotate cleanly with the arms/hands.
    const baked = applyProportionsAndBake(this.bundle, recipe.proportions, false);
    applyLimbAnatomy(baked.mesh, baked.joints, recipe.anatomy, recipe.symmetry.body);
    applyFaceShapeDeformation(baked.mesh, baked.joints, recipe.face.shape);
    applySculptField(baked.mesh, recipe.sculpt, recipe.symmetry.body);
    const adaptedMorphs = adaptMorphsTangentSpace(this.bundle.mesh, baked.mesh, this.bundle.morphs);
    const standardMorphs = ensureStandardExpressionMorphs(baked.mesh, baked.joints, adaptedMorphs);

    if (bakeTPose && this.bundle.manifest.bindPose === 'a_pose') {
      bakeTPoseInPlace(baked.mesh, baked.joints, standardMorphs, this.bundle.manifest.bindPose);
    }

    if (recipe.subdivLevel > 0) {
      const sub = subdivideQuadMeshAndMorphs(baked.mesh, recipe.subdivLevel, standardMorphs);
      return {
        rest: { mesh: sub.mesh, joints: baked.joints, morphs: sub.morphs },
        topo: this.buildTopoCacheForMesh(sub.mesh),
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

  private ensureClothing(
    recipe: CharacterRecipe,
    baked: BakedCharacterRest,
    forceBakeTPose: boolean,
    flipOutlineV: boolean,
  ): ClothingGeometryOutput | null {
    if (
      recipe.clothing.top === 'none' &&
      recipe.clothing.bottom === 'none' &&
      recipe.clothing.socks === 'none'
    ) {
      return null;
    }

    const sculptSig = getSculptSignature(recipe.sculpt.deltas);
    if (forceBakeTPose && !recipe.export.bakeTPose) {
      const bakedMatches =
        this.vrmClothCacheBakedKey !== null &&
        sameBakeKey(
          this.vrmClothCacheBakedKey,
          recipe.proportions,
          recipe.anatomy,
          recipe.face.shape,
          recipe.symmetry.body,
          recipe.subdivLevel,
          sculptSig,
          true,
        );
      if (bakedMatches && sameClothingParams(this.vrmClothCacheParams, recipe.clothing)) {
        return this.vrmClothCache;
      }
      this.vrmClothCache = generateClothing(baked.mesh, baked.joints, recipe.clothing, false);
      this.vrmClothCacheBakedKey = this.buildBakedKey(recipe, true);
      this.vrmClothCacheParams = cloneClothingParams(recipe.clothing);
      return this.vrmClothCache;
    }

    const bakedMatches =
      this.clothCacheBakedKey !== null &&
      sameBakeKey(
        this.clothCacheBakedKey,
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
      sameClothingParams(this.clothCacheParams, recipe.clothing) &&
      this.clothCacheFlipV === flipOutlineV
    ) {
      return this.clothCache;
    }
    this.clothCache = generateClothing(baked.mesh, baked.joints, recipe.clothing, flipOutlineV);
    this.clothCacheBakedKey = this.buildBakedKey(recipe, recipe.export.bakeTPose);
    this.clothCacheParams = cloneClothingParams(recipe.clothing);
    this.clothCacheFlipV = flipOutlineV;
    return this.clothCache;
  }

  private applySkylineAtlasIfEnabled(
    enabled: boolean,
    bodyUv: Float32Array,
    hairUv: Float32Array | null,
    clothUv: Float32Array | null,
  ): void {
    if (!enabled) return;
    const islands: UvIslandRect[] = [{ id: 'body', width: 1.0, height: 1.0 }];
    if (hairUv) islands.push({ id: 'hair', width: 0.65, height: 0.65 });
    if (clothUv) islands.push({ id: 'clothing', width: 0.85, height: 0.85 });
    if (islands.length <= 1) return;

    const packed = packUvAtlasSkyline(islands, 0.015);
    const byId = new Map(packed.placements.map((p) => [p.id, p]));
    const bRect = byId.get('body');
    if (bRect) remapUvsIntoRect(bodyUv, bRect);
    if (hairUv) {
      const hRect = byId.get('hair');
      if (hRect) remapUvsIntoRect(hairUv, hRect);
    }
    if (clothUv) {
      const cRect = byId.get('clothing');
      if (cRect) remapUvsIntoRect(clothUv, cRect);
    }
  }

  private ensureOcclusionCull(
    baked: BakedCharacterRest,
    topo: BakedTopologyCache,
    clothing: ClothingGeometryOutput | null,
    occlusionMode: ClothingParams['occlusionMode'],
  ): OcclusionCullResult {
    if (
      this.occlusionCacheResult &&
      this.occlusionCacheTopo === topo &&
      this.occlusionCacheCloth === clothing &&
      this.occlusionCacheMode === occlusionMode
    ) {
      return this.occlusionCacheResult;
    }
    const result = cullOccludedBodyFaces(
      baked.mesh,
      topo.indices,
      topo.triangleMaterials,
      clothing ? clothing.coveredBodyFaces : [],
      occlusionMode,
    );
    this.occlusionCacheTopo = topo;
    this.occlusionCacheCloth = clothing;
    this.occlusionCacheMode = occlusionMode;
    this.occlusionCacheResult = result;
    return result;
  }

  /**
   * Computes exact merged (culled body + hair + clothing) vertex and index counts
   * so `CoreWorker` can acquire the right-sized buffer slot before calling `evaluate()`.
   */
  getSnapshotCountsForRecipe(recipe: CharacterRecipe): { renderVertCount: number; indexCount: number } {
    if (!this.bundle || !this.renderTable || !this.baseIndices) {
      return { renderVertCount: 0, indexCount: 0 };
    }
    const { rest: baked, topo } = this.ensureBakedState(recipe);
    // Keep viewport buffers unflipped; diagnostic V-flip is applied solely by AnimeToonTSL shader uniform.
    const hair = this.ensureHair(recipe, baked, false, false);
    const clothing = this.ensureClothing(recipe, baked, false, false);
    const cull = this.ensureOcclusionCull(baked, topo, clothing, recipe.clothing.occlusionMode);
    return {
      renderVertCount:
        topo.table.renderVertCount +
        (hair ? hair.vertCount : 0) +
        (clothing ? clothing.vertCount : 0),
      indexCount:
        cull.filteredIndices.length +
        (hair ? hair.indexCount : 0) +
        (clothing ? clothing.indexCount : 0),
    };
  }

  evaluate(recipe: CharacterRecipe, recycledSlot?: RenderSnapshotBuffers): RenderSnapshot {
    const t0 = performance.now();

    if (!this.bundle || !this.renderTable || !this.baseIndices) {
      throw new Error('CharacterStack: no archetype loaded (call loadArchetype first)');
    }

    const { rest: baked, topo } = this.ensureBakedState(recipe);
    // Keep viewport buffers unflipped; diagnostic V-flip is applied solely by AnimeToonTSL shader uniform.
    const hair = this.ensureHair(recipe, baked, false, false);
    const clothing = this.ensureClothing(recipe, baked, false, false);
    const cull = this.ensureOcclusionCull(baked, topo, clothing, recipe.clothing.occlusionMode);
    const table = topo.table;
    const baseIndices = cull.filteredIndices;

    const nextRvCount =
      table.renderVertCount +
      (hair ? hair.vertCount : 0) +
      (clothing ? clothing.vertCount : 0);
    const nextIndexCount =
      baseIndices.length +
      (hair ? hair.indexCount : 0) +
      (clothing ? clothing.indexCount : 0);

    const hairSig = getHairTopologySignature(recipe.hair);
    const clothSig = getClothingTopologySignature(recipe.clothing);
    if (
      this.lastHairTopoSig !== hairSig ||
      this.lastClothingTopoSig !== clothSig ||
      this.lastSubdivLevel !== recipe.subdivLevel ||
      this.lastRenderVertCount !== nextRvCount ||
      this.lastIndexCount !== nextIndexCount
    ) {
      this.lastHairTopoSig = hairSig;
      this.lastClothingTopoSig = clothSig;
      this.lastSubdivLevel = recipe.subdivLevel;
      this.lastRenderVertCount = nextRvCount;
      this.lastIndexCount = nextIndexCount;
      this.topologyRevision += 1;
    }
    const bodyRvCount = table.renderVertCount;
    const bodyIndexCount = baseIndices.length;
    const hairVertCount = hair ? hair.vertCount : 0;
    const hairIndexCount = hair ? hair.indexCount : 0;
    const clothVertCount = clothing ? clothing.vertCount : 0;
    const clothIndexCount = clothing ? clothing.indexCount : 0;
    const rvCount = bodyRvCount + hairVertCount + clothVertCount;
    const indexCount = bodyIndexCount + hairIndexCount + clothIndexCount;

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
      false,
      recipe.materials.faceNormalTransfer,
    );

    let hairPos: Float32Array | null = null;
    let hairNorm: Float32Array | null = null;
    let hairTan: Float32Array | null = null;
    if (hair) {
      if (posedWorldForHair) {
        if (!this.hairPosedPosScratch || this.hairPosedPosScratch.length !== hair.vertCount * 3) {
          this.hairPosedPosScratch = new Float32Array(hair.vertCount * 3);
          this.hairPosedNormScratch = new Float32Array(hair.vertCount * 3);
          this.hairPosedTanScratch = new Float32Array(hair.vertCount * 4);
        }
        hairPos = this.hairPosedPosScratch;
        hairNorm = this.hairPosedNormScratch!;
        hairTan = this.hairPosedTanScratch!;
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
        skinTangentsLbs(
          hair.tangents,
          hairNorm,
          hair.boneIndices,
          hair.boneWeights,
          baked.joints,
          posedWorldForHair,
          hairTan,
        );
      } else {
        hairPos = hair.positions;
        hairNorm = hair.normals;
        hairTan = hair.tangents;
      }
    }

    let clothPos: Float32Array | null = null;
    let clothNorm: Float32Array | null = null;
    let clothTan: Float32Array | null = null;
    if (clothing) {
      if (posedWorldForHair) {
        if (!this.clothPosedPosScratch || this.clothPosedPosScratch.length !== clothing.vertCount * 3) {
          this.clothPosedPosScratch = new Float32Array(clothing.vertCount * 3);
          this.clothPosedNormScratch = new Float32Array(clothing.vertCount * 3);
          this.clothPosedTanScratch = new Float32Array(clothing.vertCount * 4);
        }
        clothPos = this.clothPosedPosScratch;
        clothNorm = this.clothPosedNormScratch!;
        clothTan = this.clothPosedTanScratch!;
        if (recipe.pose.skinningMode === 'dqs') {
          skinMeshDqs(
            clothing.positions,
            clothing.normals,
            clothing.boneIndices,
            clothing.boneWeights,
            baked.joints,
            posedWorldForHair,
            clothPos,
            clothNorm,
          );
        } else {
          skinMeshLbs(
            clothing.positions,
            clothing.normals,
            clothing.boneIndices,
            clothing.boneWeights,
            baked.joints,
            posedWorldForHair,
            clothPos,
            clothNorm,
          );
        }
        skinTangentsLbs(
          clothing.tangents,
          clothNorm,
          clothing.boneIndices,
          clothing.boneWeights,
          baked.joints,
          posedWorldForHair,
          clothTan,
        );
      } else {
        clothPos = clothing.positions;
        clothNorm = clothing.normals;
        clothTan = clothing.tangents;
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
    let vertCursor = bodyRvCount;
    let idxCursor = bodyIndexCount;

    if (hair && hairPos && hairNorm && hairTan) {
      positions.set(hairPos, vertCursor * 3);
      normals.set(hairNorm, vertCursor * 3);
      tangents.set(hairTan, vertCursor * 4);
      uv0.set(hair.uv0, vertCursor * 2);
      outlineOct.set(hair.outlineOct, vertCursor * 2);
      outlineParams.set(hair.outlineParams, vertCursor * 2);
      materialSlots.set(hair.materialSlots, vertCursor);
      for (let i = 0; i < hairIndexCount; i++) {
        indices[idxCursor + i] = hair.indices[i] + vertCursor;
      }
      vertCursor += hairVertCount;
      idxCursor += hairIndexCount;
    }

    if (clothing && clothPos && clothNorm && clothTan) {
      positions.set(clothPos, vertCursor * 3);
      normals.set(clothNorm, vertCursor * 3);
      tangents.set(clothTan, vertCursor * 4);
      uv0.set(clothing.uv0, vertCursor * 2);
      outlineOct.set(clothing.outlineOct, vertCursor * 2);
      outlineParams.set(clothing.outlineParams, vertCursor * 2);
      materialSlots.set(clothing.materialSlots, vertCursor);
      for (let i = 0; i < clothIndexCount; i++) {
        indices[idxCursor + i] = clothing.indices[i] + vertCursor;
      }
    }

    if (recipe.clothing.repackUvAtlas) {
      const bodyUvView = uv0.subarray(0, bodyRvCount * 2);
      const hairUvView = hair ? uv0.subarray(bodyRvCount * 2, (bodyRvCount + hairVertCount) * 2) : null;
      const clothUvView = clothing
        ? uv0.subarray((bodyRvCount + hairVertCount) * 2, rvCount * 2)
        : null;
      this.applySkylineAtlasIfEnabled(true, bodyUvView, hairUvView, clothUvView);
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

  private buildExportRigMeta(recipe: CharacterRecipe, baked: BakedCharacterRest, bakeTPose: boolean) {
    const manifest = this.bundle!.manifest;
    // bakeTPoseInPlace only changes the pose when the rig carries A-to-T rotations.
    const posedAsT = bakeTPose && baked.joints.some((j) => j.aToTRot !== undefined);
    return buildControlRigMeta(manifest, baked.joints, {
      bindPose: posedAsT ? 't_pose' : manifest.bindPose,
      eyePivotOffset: recipe.face.eyePivotOffset,
      morphNames: baked.morphs.map((m) => m.name),
    });
  }

  private mergeLayersForExport(
    bodyAttrs: ReturnType<typeof computeRenderGeometryAttributes>,
    bakedMesh: QuadMesh,
    topo: BakedTopologyCache,
    hair: HairGeometryOutput | null,
    clothing: ClothingGeometryOutput | null,
    recipe: CharacterRecipe,
  ) {
    const cull = cullOccludedBodyFaces(
      bakedMesh,
      topo.indices,
      topo.triangleMaterials,
      clothing ? clothing.coveredBodyFaces : [],
      recipe.clothing.occlusionMode,
    );
    const bodyRvCount = topo.table.renderVertCount;
    const bodyIdxCount = cull.filteredIndices.length;
    const bodyTris = Math.floor(bodyIdxCount / 3);
    const hairVertCount = hair ? hair.vertCount : 0;
    const hairIdxCount = hair ? hair.indexCount : 0;
    const clothVertCount = clothing ? clothing.vertCount : 0;
    const clothIdxCount = clothing ? clothing.indexCount : 0;

    if (!hair && !clothing && cull.culledFaceCount === 0) {
      return {
        positions: bodyAttrs.positions,
        normals: bodyAttrs.normals,
        tangents: bodyAttrs.tangents,
        uv0: bodyAttrs.uv0,
        outlineOct: bodyAttrs.outlineOct,
        outlineParams: bodyAttrs.outlineParams,
        indices: topo.indices,
        // Copies: VRM export rebinds these in place, and the originals are cached.
        boneIndices: topo.renderBoneIndices.slice(),
        boneWeights: topo.renderBoneWeights.slice(),
        triangleMaterials: topo.triangleMaterials,
        extraVerts: 0,
      };
    }

    const totalRv = bodyRvCount + hairVertCount + clothVertCount;
    const totalIdx = bodyIdxCount + hairIdxCount + clothIdxCount;
    const totalTris =
      bodyTris +
      (hair ? hair.triangleMaterials.length : 0) +
      (clothing ? clothing.triangleMaterials.length : 0);

    const positions = new Float32Array(totalRv * 3);
    const normals = new Float32Array(totalRv * 3);
    const tangents = new Float32Array(totalRv * 4);
    const uv0 = new Float32Array(totalRv * 2);
    const outlineOct = new Float32Array(totalRv * 2);
    const outlineParams = new Float32Array(totalRv * 2);
    const indices = new Uint32Array(totalIdx);
    const boneIndices = new Uint16Array(totalRv * 4);
    const boneWeights = new Float32Array(totalRv * 4);
    const triangleMaterials = new Uint8Array(totalTris);

    positions.set(bodyAttrs.positions, 0);
    normals.set(bodyAttrs.normals, 0);
    tangents.set(bodyAttrs.tangents, 0);
    uv0.set(bodyAttrs.uv0, 0);
    outlineOct.set(bodyAttrs.outlineOct, 0);
    outlineParams.set(bodyAttrs.outlineParams, 0);
    indices.set(cull.filteredIndices, 0);
    boneIndices.set(topo.renderBoneIndices, 0);
    boneWeights.set(topo.renderBoneWeights, 0);
    triangleMaterials.set(cull.filteredTriMaterials, 0);

    let vCur = bodyRvCount;
    let iCur = bodyIdxCount;
    let tCur = bodyTris;

    if (hair) {
      positions.set(hair.positions, vCur * 3);
      normals.set(hair.normals, vCur * 3);
      tangents.set(hair.tangents, vCur * 4);
      uv0.set(hair.uv0, vCur * 2);
      outlineOct.set(hair.outlineOct, vCur * 2);
      outlineParams.set(hair.outlineParams, vCur * 2);
      boneIndices.set(hair.boneIndices, vCur * 4);
      boneWeights.set(hair.boneWeights, vCur * 4);
      triangleMaterials.set(hair.triangleMaterials, tCur);
      for (let i = 0; i < hairIdxCount; i++) {
        indices[iCur + i] = hair.indices[i] + vCur;
      }
      vCur += hairVertCount;
      iCur += hairIdxCount;
      tCur += hair.triangleMaterials.length;
    }

    if (clothing) {
      positions.set(clothing.positions, vCur * 3);
      normals.set(clothing.normals, vCur * 3);
      tangents.set(clothing.tangents, vCur * 4);
      uv0.set(clothing.uv0, vCur * 2);
      outlineOct.set(clothing.outlineOct, vCur * 2);
      outlineParams.set(clothing.outlineParams, vCur * 2);
      boneIndices.set(clothing.boneIndices, vCur * 4);
      boneWeights.set(clothing.boneWeights, vCur * 4);
      triangleMaterials.set(clothing.triangleMaterials, tCur);
      for (let i = 0; i < clothIdxCount; i++) {
        indices[iCur + i] = clothing.indices[i] + vCur;
      }
    }

    if (recipe.clothing.repackUvAtlas) {
      const bodyUvView = uv0.subarray(0, bodyRvCount * 2);
      const hairUvView = hair ? uv0.subarray(bodyRvCount * 2, (bodyRvCount + hairVertCount) * 2) : null;
      const clothUvView = clothing
        ? uv0.subarray((bodyRvCount + hairVertCount) * 2, totalRv * 2)
        : null;
      this.applySkylineAtlasIfEnabled(true, bodyUvView, hairUvView, clothUvView);
    }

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
      extraVerts: hairVertCount + clothVertCount,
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
    const clothing = this.ensureClothing(recipe, baked, false, false);

    // GltfPacker applies recipe.export.flipOutlineV directly, so compute unflipped tangent-space oct normals here.
    const bodyAttrs = computeRenderGeometryAttributes(
      baked.mesh,
      topo.table,
      topo.indices,
      false,
      recipe.materials.faceNormalTransfer,
    );

    const merged = this.mergeLayersForExport(bodyAttrs, baked.mesh, topo, hair, clothing, recipe);
    const splitMorphs = this.buildSplitMorphs(baked, topo, merged.extraVerts);

    const controlRigMeta = recipe.export.embedControlRigMeta
      ? this.buildExportRigMeta(recipe, baked, recipe.export.bakeTPose)
      : undefined;

    const testAnimation = includeTestAnimation
      ? createProceduralTestAnimation(
          baked.joints,
          recipe.pose.clipName === 'idle' ? 'idle' : 'wave',
        )
      : undefined;

    const { materialDefs, primitiveGroups } = buildGltfMaterialGroups(
      merged.indices,
      merged.triangleMaterials,
      recipe.materials,
      {
        topColor: recipe.clothing.topColor,
        bottomColor: recipe.clothing.bottomColor,
      },
    );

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
      materialDefs,
      primitiveGroups,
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
    const clothing = this.ensureClothing(recipe, baked, true, false);

    const bodyAttrs = computeRenderGeometryAttributes(
      baked.mesh,
      topo.table,
      topo.indices,
      false,
      recipe.materials.faceNormalTransfer,
    );

    const merged = this.mergeLayersForExport(bodyAttrs, baked.mesh, topo, hair, clothing, recipe);
    const splitMorphs = this.buildSplitMorphs(baked, topo, merged.extraVerts);

    const controlRigMeta = recipe.export.embedControlRigMeta
      ? this.buildExportRigMeta(recipe, baked, true)
      : undefined;

    const pivots = computeEyePivots(baked.mesh, baked.joints, recipe.face.eyePivotOffset);
    const headJoint = baked.joints.find((j) => /^head$/i.test(j.name));
    const headWorld = headJoint ? headJoint.restWorldPos : [0, 1.52, 0];
    const eyeLookAtOffset: Vec3Tuple = [
      0,
      0.5 * (pivots.leftPivot[1] + pivots.rightPivot[1]) - headWorld[1],
      0.5 * (pivots.leftPivot[2] + pivots.rightPivot[2]) - headWorld[2],
    ];

    const hasSkirt =
      recipe.clothing.bottom === 'pleated_skirt' ||
      recipe.clothing.bottom === 'flare_skirt';
    const rigProfile = synthesizeExportRigProfile({
      baseMesh: baked.mesh,
      baseJoints: baked.joints,
      eyePivotOffset: recipe.face.eyePivotOffset,
      hairBoneChains: hair ? hair.boneChains : [],
      hasSkirt,
      skirtLength: recipe.clothing.skirtLength,
      includeSpringBones: recipe.export.includeSpringBones ?? true,
      includeTwistConstraints: recipe.export.includeTwistConstraints ?? true,
    });

    const hairVertCount = hair ? hair.vertCount : 0;
    const clothVertCount = clothing ? clothing.vertCount : 0;
    bindSecondaryRigWeights({
      bodyMesh: baked.mesh,
      bodyTable: topo.table,
      positions: merged.positions,
      boneIndices: merged.boneIndices,
      boneWeights: merged.boneWeights,
      rigProfile,
      hairStartVert: topo.table.renderVertCount,
      hairVertCount,
      clothStartVert: topo.table.renderVertCount + hairVertCount,
      clothVertCount,
      clothMaterialSlots: clothing ? clothing.materialSlots : undefined,
    });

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
      joints: rigProfile.joints,
      morphs: splitMorphs,
      materials: recipe.materials,
      exportSettings: {
        ...recipe.export,
        bakeTPose: true,
      },
      controlRigMeta,
      // VRM wants this in the head bone's local frame.
      eyeLookAtOffset: worldVecToRestLocal(
        baked.joints,
        headJoint ? baked.joints.indexOf(headJoint) : -1,
        eyeLookAtOffset,
      ),
      clothingColors: {
        topColor: recipe.clothing.topColor,
        bottomColor: recipe.clothing.bottomColor,
      },
      rigProfile,
      vrmMeta,
    });
  }

  /**
   * Exports a lossless all-quad Wavefront `.obj` for DCC round-trips (Blender/Maya/ZBrush).
   */
  exportQuadObj(recipe: CharacterRecipe): string {
    if (!this.bundle || !this.renderTable || !this.baseIndices) {
      throw new Error('CharacterStack: no archetype loaded (call loadArchetype first)');
    }
    const { rest: baked, topo } = this.ensureBakedState(recipe);
    const hair = this.ensureHair(recipe, baked, false, false);
    const clothing = this.ensureClothing(recipe, baked, false, false);
    const cull = cullOccludedBodyFaces(
      baked.mesh,
      topo.indices,
      topo.triangleMaterials,
      clothing ? clothing.coveredBodyFaces : [],
      recipe.clothing.occlusionMode,
    );

    const extraLayers: QuadObjLayerInput[] = [];
    if (hair) {
      const extraTris = hair.extraTris.length > 0 ? hair.extraTris : undefined;
      extraLayers.push({
        name: `${this.bundle.manifest.id}_Hair`,
        materialName: 'AnimeHair',
        positions: hair.positions,
        normals: hair.normals,
        uv0: hair.uv0,
        quads: hair.quads,
        extraTris,
      });
    }
    if (clothing) {
      extraLayers.push({
        name: `${this.bundle.manifest.id}_Clothing`,
        materialName: 'AnimeClothing',
        positions: clothing.positions,
        normals: clothing.normals,
        uv0: clothing.uv0,
        quads: clothing.quads,
        materialSlots: clothing.materialSlots,
      });
    }

    return exportQuadObj({
      characterName: this.bundle.manifest.id,
      bodyMesh: baked.mesh,
      keptBodyFaceMask: cull.keptBodyFaceMask,
      extraLayers,
    });
  }
}
