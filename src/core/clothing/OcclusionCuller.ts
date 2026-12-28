import type { OcclusionMode, QuadMesh } from '../types.ts';

export interface OcclusionCullResult {
  culledFaceCount: number;
  keptFaceCount: number;
  keptBodyFaceMask: Uint8Array;
  filteredIndices: Uint32Array;
  filteredTriMaterials: Uint8Array;
}

/**
 * Culls body quads hidden beneath opaque fitted garments in `'baked_outfit'` mode,
 * while strictly preserving a 1-ring opening margin around every exposed skin vertex
 * so collars, sleeves, waistbands, and ankles never show gaps.
 */
export function cullOccludedBodyFaces(
  bodyMesh: QuadMesh,
  bodyIndices: Uint32Array,
  bodyTriMaterials: Uint8Array,
  coveredFaceSets: readonly Uint32Array[],
  mode: OcclusionMode,
): OcclusionCullResult {
  const faceCount = bodyMesh.faceCount;
  const keptMask = new Uint8Array(faceCount).fill(1);

  if (mode !== 'baked_outfit' || coveredFaceSets.length === 0) {
    return {
      culledFaceCount: 0,
      keptFaceCount: faceCount,
      keptBodyFaceMask: keptMask,
      filteredIndices: bodyIndices,
      filteredTriMaterials: bodyTriMaterials,
    };
  }

  // 1. Mark candidate covered faces
  const covered = new Uint8Array(faceCount);
  for (const set of coveredFaceSets) {
    for (let i = 0; i < set.length; i++) {
      const f = set[i];
      if (f < faceCount) covered[f] = 1;
    }
  }

  // 2. Mark all vertices touched by ANY uncovered face (opening border protection)
  const exposedVert = new Uint8Array(bodyMesh.vertCount);
  for (let f = 0; f < faceCount; f++) {
    if (covered[f]) continue;
    const b = f * 4;
    exposedVert[bodyMesh.heVert[b]] = 1;
    exposedVert[bodyMesh.heVert[b + 1]] = 1;
    exposedVert[bodyMesh.heVert[b + 2]] = 1;
    exposedVert[bodyMesh.heVert[b + 3]] = 1;
  }

  // 3. Cull only covered faces with zero exposed opening vertices
  let culled = 0;
  let kept = 0;
  for (let f = 0; f < faceCount; f++) {
    if (!covered[f]) {
      kept += 1;
      continue;
    }
    const b = f * 4;
    const touchesOpening =
      exposedVert[bodyMesh.heVert[b]] === 1 ||
      exposedVert[bodyMesh.heVert[b + 1]] === 1 ||
      exposedVert[bodyMesh.heVert[b + 2]] === 1 ||
      exposedVert[bodyMesh.heVert[b + 3]] === 1;
    if (touchesOpening) {
      keptMask[f] = 1;
      kept += 1;
    } else {
      keptMask[f] = 0;
      culled += 1;
    }
  }

  if (culled === 0) {
    return {
      culledFaceCount: 0,
      keptFaceCount: faceCount,
      keptBodyFaceMask: keptMask,
      filteredIndices: bodyIndices,
      filteredTriMaterials: bodyTriMaterials,
    };
  }

  // Triangulate emits exactly 2 triangles per quad in face order [2*f, 2*f+1]
  const filteredIndices = new Uint32Array(kept * 6);
  const filteredTriMaterials = new Uint8Array(kept * 2);
  let outTri = 0;
  for (let f = 0; f < faceCount; f++) {
    if (!keptMask[f]) continue;
    const srcTri = f * 2;
    const srcIdx = srcTri * 3;
    const dstIdx = outTri * 3;
    filteredIndices[dstIdx] = bodyIndices[srcIdx];
    filteredIndices[dstIdx + 1] = bodyIndices[srcIdx + 1];
    filteredIndices[dstIdx + 2] = bodyIndices[srcIdx + 2];
    filteredIndices[dstIdx + 3] = bodyIndices[srcIdx + 3];
    filteredIndices[dstIdx + 4] = bodyIndices[srcIdx + 4];
    filteredIndices[dstIdx + 5] = bodyIndices[srcIdx + 5];
    filteredTriMaterials[outTri] = bodyTriMaterials[srcTri];
    filteredTriMaterials[outTri + 1] = bodyTriMaterials[srcTri + 1];
    outTri += 2;
  }

  return {
    culledFaceCount: culled,
    keptFaceCount: kept,
    keptBodyFaceMask: keptMask,
    filteredIndices,
    filteredTriMaterials,
  };
}
