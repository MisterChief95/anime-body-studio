import {
  VertFlag,
  type AnatomyParams,
  type ArchetypeBundle,
  type MorphTargetDef,
  type ProportionParams,
  type QuadMesh,
} from '../types.ts';
import { applyProportionsAndBake } from '../rig/Skeleton.ts';
import { applyLimbAnatomy } from './LimbAnatomy.ts';
import { computeVertexNormals } from './Normals.ts';
import { buildQuadMesh, DEFAULT_SYMMETRY_EPS, nextHe } from './QuadMesh.ts';
import { verifyMeshSymmetry } from './Symmetry.ts';

const CREASE_THRESHOLD = Math.fround(0.5);

function mergeTop4BoneWeights(
  mesh: QuadMesh,
  vertList: readonly number[],
): { indices: [number, number, number, number]; weights: [number, number, number, number] } {
  const accum = new Map<number, number>();
  const scale = 1 / Math.max(1, vertList.length);
  for (const v of vertList) {
    const o = v * 4;
    for (let k = 0; k < 4; k++) {
      const w = mesh.boneWeights[o + k];
      if (w <= 0) continue;
      const j = mesh.boneIndices[o + k];
      accum.set(j, (accum.get(j) ?? 0) + w * scale);
    }
  }
  const sorted = Array.from(accum.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, 4);
  if (sorted.length === 0) {
    return { indices: [0, 0, 0, 0], weights: [1, 0, 0, 0] };
  }
  let sum = 0;
  for (const [, w] of sorted) sum += w;
  const indices: [number, number, number, number] = [0, 0, 0, 0];
  const weights: [number, number, number, number] = [0, 0, 0, 0];
  for (let i = 0; i < sorted.length; i++) {
    indices[i] = sorted[i][0];
    weights[i] = sorted[i][1] / (sum || 1);
  }
  return { indices, weights };
}

interface SubdivEdge {
  u: number;
  v: number;
  he0: number;
  he1: number; // -1 if boundary
  crease: number;
  flags: number;
  vertIdx: number;
}

function collectEdges(mesh: QuadMesh): { edges: SubdivEdge[]; heToEdge: Int32Array } {
  const heCount = mesh.faceCount * 4;
  const heToEdge = new Int32Array(heCount).fill(-1);
  const edges: SubdivEdge[] = [];
  const keyMap = new Map<number, number>();
  const stride = mesh.vertCount + 1;

  for (let h = 0; h < heCount; h++) {
    if (heToEdge[h] !== -1) continue;
    const u = mesh.heVert[h];
    const v = mesh.heVert[nextHe(h)];
    const a = u < v ? u : v;
    const b = u < v ? v : u;
    const key = a * stride + b;
    let eIdx = keyMap.get(key);
    if (eIdx === undefined) {
      const twin = mesh.heTwin[h];
      const crease = twin >= 0 ? Math.max(mesh.heCrease[h], mesh.heCrease[twin]) : 1.0;
      const flags = twin >= 0 ? (mesh.heFlags[h] | mesh.heFlags[twin]) : mesh.heFlags[h];
      eIdx = edges.length;
      edges.push({
        u: a,
        v: b,
        he0: h,
        he1: twin,
        crease,
        flags,
        vertIdx: -1,
      });
      keyMap.set(key, eIdx);
      heToEdge[h] = eIdx;
      if (twin >= 0) heToEdge[twin] = eIdx;
    } else {
      heToEdge[h] = eIdx;
    }
  }

  return { edges, heToEdge };
}

/**
 * Applies 1 iteration of creased Catmull-Clark all-quad subdivision.
 * Vertex ordering is deterministic: `[0..vertCount-1]` original verts,
 * `[vertCount..vertCount+faceCount-1]` face points,
 * `[vertCount+faceCount..]` edge points.
 */
export function subdivideQuadMeshOnce(mesh: QuadMesh): QuadMesh {
  const { vertCount, faceCount, pos } = mesh;
  const { edges, heToEdge } = collectEdges(mesh);
  const edgeCount = edges.length;

  const newVertCount = vertCount + faceCount + edgeCount;
  const newFaceCount = faceCount * 4;

  const newPos = new Float32Array(newVertCount * 3);
  const newBoneIndices = new Uint16Array(newVertCount * 4);
  const newBoneWeights = new Float32Array(newVertCount * 4);
  const newVertZone = new Uint8Array(newVertCount);
  const newVertFlags = new Uint8Array(newVertCount);
  const newOutlineWidth = new Float32Array(newVertCount);
  const newFaceNormalBlend = new Float32Array(newVertCount);

  // 1. Face points
  const facePointStart = vertCount;
  for (let f = 0; f < faceCount; f++) {
    const b = f * 4;
    const v0 = mesh.heVert[b];
    const v1 = mesh.heVert[b + 1];
    const v2 = mesh.heVert[b + 2];
    const v3 = mesh.heVert[b + 3];
    const fv = facePointStart + f;
    const fo = fv * 3;
    newPos[fo] = 0.25 * (pos[v0 * 3] + pos[v1 * 3] + pos[v2 * 3] + pos[v3 * 3]);
    newPos[fo + 1] = 0.25 * (pos[v0 * 3 + 1] + pos[v1 * 3 + 1] + pos[v2 * 3 + 1] + pos[v3 * 3 + 1]);
    newPos[fo + 2] = 0.25 * (pos[v0 * 3 + 2] + pos[v1 * 3 + 2] + pos[v2 * 3 + 2] + pos[v3 * 3 + 2]);

    const bw = mergeTop4BoneWeights(mesh, [v0, v1, v2, v3]);
    newBoneIndices.set(bw.indices, fv * 4);
    newBoneWeights.set(bw.weights, fv * 4);
    newVertZone[fv] = mesh.faceZone[f];
    const allCenter =
      Math.abs(newPos[fo]) < 1e-5 &&
      (mesh.mirrorVert[v0] === v0 || mesh.mirrorVert[v1] === v1 || mesh.mirrorVert[v2] === v2 || mesh.mirrorVert[v3] === v3);
    if (allCenter) {
      newPos[fo] = 0;
      newVertFlags[fv] = VertFlag.Centerline;
    }
    newOutlineWidth[fv] = 0.25 * (mesh.outlineWidth[v0] + mesh.outlineWidth[v1] + mesh.outlineWidth[v2] + mesh.outlineWidth[v3]);
    newFaceNormalBlend[fv] = 0.25 * (mesh.faceNormalBlend[v0] + mesh.faceNormalBlend[v1] + mesh.faceNormalBlend[v2] + mesh.faceNormalBlend[v3]);
  }

  // 2. Edge points
  const edgePointStart = vertCount + faceCount;
  for (let eIdx = 0; eIdx < edgeCount; eIdx++) {
    const e = edges[eIdx];
    const ev = edgePointStart + eIdx;
    e.vertIdx = ev;
    const eo = ev * 3;
    const u = e.u;
    const v = e.v;

    if (e.he1 < 0 || e.crease > CREASE_THRESHOLD) {
      newPos[eo] = 0.5 * (pos[u * 3] + pos[v * 3]);
      newPos[eo + 1] = 0.5 * (pos[u * 3 + 1] + pos[v * 3 + 1]);
      newPos[eo + 2] = 0.5 * (pos[u * 3 + 2] + pos[v * 3 + 2]);
    } else {
      const f0 = facePointStart + (e.he0 >>> 2);
      const f1 = facePointStart + (e.he1 >>> 2);
      newPos[eo] = 0.25 * (pos[u * 3] + pos[v * 3] + newPos[f0 * 3] + newPos[f1 * 3]);
      newPos[eo + 1] = 0.25 * (pos[u * 3 + 1] + pos[v * 3 + 1] + newPos[f0 * 3 + 1] + newPos[f1 * 3 + 1]);
      newPos[eo + 2] = 0.25 * (pos[u * 3 + 2] + pos[v * 3 + 2] + newPos[f0 * 3 + 2] + newPos[f1 * 3 + 2]);
    }

    const bw = mergeTop4BoneWeights(mesh, [u, v]);
    newBoneIndices.set(bw.indices, ev * 4);
    newBoneWeights.set(bw.weights, ev * 4);
    newVertZone[ev] = mesh.vertZone[u];

    const uCenter = mesh.mirrorVert[u] === u || (mesh.vertFlags[u] & VertFlag.Centerline) !== 0;
    const vCenter = mesh.mirrorVert[v] === v || (mesh.vertFlags[v] & VertFlag.Centerline) !== 0;
    if (uCenter && vCenter) {
      newPos[eo] = 0;
      newVertFlags[ev] = VertFlag.Centerline;
    } else if (e.he1 < 0) {
      newVertFlags[ev] = VertFlag.Boundary;
    }
    if ((mesh.vertFlags[u] & VertFlag.JointCluster) !== 0 && (mesh.vertFlags[v] & VertFlag.JointCluster) !== 0) {
      newVertFlags[ev] |= VertFlag.JointCluster;
    }

    newOutlineWidth[ev] = 0.5 * (mesh.outlineWidth[u] + mesh.outlineWidth[v]);
    newFaceNormalBlend[ev] = 0.5 * (mesh.faceNormalBlend[u] + mesh.faceNormalBlend[v]);
  }

  // 3. Updated original vertices
  const faceSumX = new Float32Array(vertCount);
  const faceSumY = new Float32Array(vertCount);
  const faceSumZ = new Float32Array(vertCount);
  const faceValence = new Uint32Array(vertCount);
  for (let f = 0; f < faceCount; f++) {
    const fv = facePointStart + f;
    const fx = newPos[fv * 3];
    const fy = newPos[fv * 3 + 1];
    const fz = newPos[fv * 3 + 2];
    const b = f * 4;
    for (let s = 0; s < 4; s++) {
      const v = mesh.heVert[b + s];
      faceSumX[v] += fx;
      faceSumY[v] += fy;
      faceSumZ[v] += fz;
      faceValence[v] += 1;
    }
  }

  const edgeSumX = new Float32Array(vertCount);
  const edgeSumY = new Float32Array(vertCount);
  const edgeSumZ = new Float32Array(vertCount);
  const edgeValence = new Uint32Array(vertCount);
  const creaseNeighbors: number[][] = Array.from({ length: vertCount }, () => []);
  const isBoundaryVert = new Uint8Array(vertCount);

  for (const e of edges) {
    const mx = 0.5 * (pos[e.u * 3] + pos[e.v * 3]);
    const my = 0.5 * (pos[e.u * 3 + 1] + pos[e.v * 3 + 1]);
    const mz = 0.5 * (pos[e.u * 3 + 2] + pos[e.v * 3 + 2]);
    edgeSumX[e.u] += mx; edgeSumY[e.u] += my; edgeSumZ[e.u] += mz; edgeValence[e.u] += 1;
    edgeSumX[e.v] += mx; edgeSumY[e.v] += my; edgeSumZ[e.v] += mz; edgeValence[e.v] += 1;

    if (e.he1 < 0) {
      isBoundaryVert[e.u] = 1;
      isBoundaryVert[e.v] = 1;
      creaseNeighbors[e.u].push(e.v);
      creaseNeighbors[e.v].push(e.u);
    } else if (e.crease > CREASE_THRESHOLD) {
      creaseNeighbors[e.u].push(e.v);
      creaseNeighbors[e.v].push(e.u);
    }
  }

  for (let v = 0; v < vertCount; v++) {
    const vo = v * 3;
    const isCenter = mesh.mirrorVert[v] === v || (mesh.vertFlags[v] & VertFlag.Centerline) !== 0;
    const sharp = creaseNeighbors[v];

    if (isBoundaryVert[v] || sharp.length >= 2) {
      if (sharp.length === 2) {
        const a = sharp[0] * 3;
        const b = sharp[1] * 3;
        newPos[vo] = 0.75 * pos[vo] + 0.125 * (pos[a] + pos[b]);
        newPos[vo + 1] = 0.75 * pos[vo + 1] + 0.125 * (pos[a + 1] + pos[b + 1]);
        newPos[vo + 2] = 0.75 * pos[vo + 2] + 0.125 * (pos[a + 2] + pos[b + 2]);
      } else {
        // Corner vertex (>= 3 sharp edges) stays pinned
        newPos[vo] = pos[vo];
        newPos[vo + 1] = pos[vo + 1];
        newPos[vo + 2] = pos[vo + 2];
      }
    } else {
      const n = faceValence[v];
      if (n >= 3 && edgeValence[v] === n) {
        const invN = 1 / n;
        const fx = faceSumX[v] * invN;
        const fy = faceSumY[v] * invN;
        const fz = faceSumZ[v] * invN;
        const rx = edgeSumX[v] * invN;
        const ry = edgeSumY[v] * invN;
        const rz = edgeSumZ[v] * invN;
        newPos[vo] = (fx + 2 * rx + (n - 3) * pos[vo]) * invN;
        newPos[vo + 1] = (fy + 2 * ry + (n - 3) * pos[vo + 1]) * invN;
        newPos[vo + 2] = (fz + 2 * rz + (n - 3) * pos[vo + 2]) * invN;
      } else {
        newPos[vo] = pos[vo];
        newPos[vo + 1] = pos[vo + 1];
        newPos[vo + 2] = pos[vo + 2];
      }
    }

    if (isCenter) {
      newPos[vo] = 0;
    }

    newBoneIndices.set(mesh.boneIndices.subarray(v * 4, v * 4 + 4), v * 4);
    newBoneWeights.set(mesh.boneWeights.subarray(v * 4, v * 4 + 4), v * 4);
    newVertZone[v] = mesh.vertZone[v];
    newVertFlags[v] = mesh.vertFlags[v];
    newOutlineWidth[v] = mesh.outlineWidth[v];
    newFaceNormalBlend[v] = mesh.faceNormalBlend[v];
  }

  // 4. Child quads (4 per parent quad, exact CCW winding)
  const newQuads = new Uint32Array(newFaceCount * 4);
  const newCornerUvs = new Float32Array(newFaceCount * 8);
  const newFaceZone = new Uint8Array(newFaceCount);
  const newFaceMaterial = new Uint8Array(newFaceCount);
  const newFaceParentBase = new Uint32Array(newFaceCount);
  const newHeCrease = new Float32Array(newFaceCount * 4);
  const newHeFlags = new Uint8Array(newFaceCount * 4);

  for (let f = 0; f < faceCount; f++) {
    const b = f * 4;
    const v = [mesh.heVert[b], mesh.heVert[b + 1], mesh.heVert[b + 2], mesh.heVert[b + 3]];
    const eIdx = [heToEdge[b], heToEdge[b + 1], heToEdge[b + 2], heToEdge[b + 3]];
    const ev = [edges[eIdx[0]].vertIdx, edges[eIdx[1]].vertIdx, edges[eIdx[2]].vertIdx, edges[eIdx[3]].vertIdx];
    const fv = facePointStart + f;

    const uvU = [mesh.heUv[b * 2], mesh.heUv[(b + 1) * 2], mesh.heUv[(b + 2) * 2], mesh.heUv[(b + 3) * 2]];
    const uvV = [mesh.heUv[b * 2 + 1], mesh.heUv[(b + 1) * 2 + 1], mesh.heUv[(b + 2) * 2 + 1], mesh.heUv[(b + 3) * 2 + 1]];
    const eUvU = [
      0.5 * (uvU[0] + uvU[1]),
      0.5 * (uvU[1] + uvU[2]),
      0.5 * (uvU[2] + uvU[3]),
      0.5 * (uvU[3] + uvU[0]),
    ];
    const eUvV = [
      0.5 * (uvV[0] + uvV[1]),
      0.5 * (uvV[1] + uvV[2]),
      0.5 * (uvV[2] + uvV[3]),
      0.5 * (uvV[3] + uvV[0]),
    ];
    const fUvU = 0.25 * (uvU[0] + uvU[1] + uvU[2] + uvU[3]);
    const fUvV = 0.25 * (uvV[0] + uvV[1] + uvV[2] + uvV[3]);

    for (let s = 0; s < 4; s++) {
      const prevS = (s + 3) & 3;
      const cf = f * 4 + s;
      const cb = cf * 4;

      newQuads[cb] = v[s];
      newQuads[cb + 1] = ev[s];
      newQuads[cb + 2] = fv;
      newQuads[cb + 3] = ev[prevS];

      newCornerUvs[cb * 2] = uvU[s];
      newCornerUvs[cb * 2 + 1] = uvV[s];
      newCornerUvs[(cb + 1) * 2] = eUvU[s];
      newCornerUvs[(cb + 1) * 2 + 1] = eUvV[s];
      newCornerUvs[(cb + 2) * 2] = fUvU;
      newCornerUvs[(cb + 2) * 2 + 1] = fUvV;
      newCornerUvs[(cb + 3) * 2] = eUvU[prevS];
      newCornerUvs[(cb + 3) * 2 + 1] = eUvV[prevS];

      newFaceZone[cf] = mesh.faceZone[f];
      newFaceMaterial[cf] = mesh.faceMaterial[f];
      newFaceParentBase[cf] = mesh.faceParentBase[f];

      const cCurr = mesh.heCrease[b + s] > CREASE_THRESHOLD ? mesh.heCrease[b + s] : Math.max(0, mesh.heCrease[b + s] - 0.25);
      const cPrev = mesh.heCrease[b + prevS] > CREASE_THRESHOLD ? mesh.heCrease[b + prevS] : Math.max(0, mesh.heCrease[b + prevS] - 0.25);
      newHeCrease[cb] = cCurr;
      newHeCrease[cb + 1] = 0;
      newHeCrease[cb + 2] = 0;
      newHeCrease[cb + 3] = cPrev;

      newHeFlags[cb] = mesh.heFlags[b + s];
      newHeFlags[cb + 1] = 0;
      newHeFlags[cb + 2] = 0;
      newHeFlags[cb + 3] = mesh.heFlags[b + prevS];
    }
  }

  const subMesh = buildQuadMesh({
    positions: newPos,
    quads: newQuads,
    cornerUvs: newCornerUvs,
    boneIndices: newBoneIndices,
    boneWeights: newBoneWeights,
    vertZone: newVertZone,
    vertFlags: newVertFlags,
    faceZone: newFaceZone,
    faceMaterial: newFaceMaterial,
    heCrease: newHeCrease,
    heFlags: newHeFlags,
    outlineWidth: newOutlineWidth,
    faceNormalBlend: newFaceNormalBlend,
    faceParentBase: newFaceParentBase,
    symmetryEps: DEFAULT_SYMMETRY_EPS,
  });
  computeVertexNormals(subMesh);
  return subMesh;
}

export function subdivideQuadMesh(mesh: QuadMesh, level: 0 | 1 | 2): QuadMesh {
  let current = mesh;
  for (let i = 0; i < level; i++) {
    current = subdivideQuadMeshOnce(current);
  }
  return current;
}

function subdivideMorphsOnce(
  curMesh: QuadMesh,
  edges: readonly SubdivEdge[],
  morphs: readonly MorphTargetDef[],
): MorphTargetDef[] {
  const vCount = curMesh.vertCount;
  const fCount = curMesh.faceCount;
  const eCount = edges.length;
  const nextVCount = vCount + fCount + eCount;

  return morphs.map((m) => {
    const out = new Float32Array(nextVCount * 3);
    out.set(m.deltas.subarray(0, vCount * 3), 0);

    for (let f = 0; f < fCount; f++) {
      const b = f * 4;
      const v0 = curMesh.heVert[b];
      const v1 = curMesh.heVert[b + 1];
      const v2 = curMesh.heVert[b + 2];
      const v3 = curMesh.heVert[b + 3];
      const fo = (vCount + f) * 3;
      for (let k = 0; k < 3; k++) {
        out[fo + k] =
          0.25 *
          (m.deltas[v0 * 3 + k] +
            m.deltas[v1 * 3 + k] +
            m.deltas[v2 * 3 + k] +
            m.deltas[v3 * 3 + k]);
      }
    }

    for (let eIdx = 0; eIdx < eCount; eIdx++) {
      const e = edges[eIdx];
      const eo = (vCount + fCount + eIdx) * 3;
      for (let k = 0; k < 3; k++) {
        out[eo + k] = 0.5 * (m.deltas[e.u * 3 + k] + m.deltas[e.v * 3 + k]);
      }
    }

    return { name: m.name, deltas: out };
  });
}

/**
 * Single-pass Catmull-Clark subdivision of both mesh and morph targets so
 * intermediate subdivided meshes are built strictly once.
 */
export function subdivideQuadMeshAndMorphs(
  baseMesh: QuadMesh,
  level: 0 | 1 | 2,
  morphs: readonly MorphTargetDef[],
): { mesh: QuadMesh; morphs: MorphTargetDef[] } {
  if (level === 0) {
    return {
      mesh: baseMesh,
      morphs: morphs.map((m) => ({ name: m.name, deltas: new Float32Array(m.deltas) })),
    };
  }
  let curMesh = baseMesh;
  let curMorphs: MorphTargetDef[] = morphs.map((m) => ({
    name: m.name,
    deltas: new Float32Array(m.deltas),
  }));
  for (let l = 0; l < level; l++) {
    const { edges } = collectEdges(curMesh);
    curMorphs = subdivideMorphsOnce(curMesh, edges, curMorphs);
    curMesh = subdivideQuadMeshOnce(curMesh);
  }
  return { mesh: curMesh, morphs: curMorphs };
}

/**
 * Linearly subdivides morph target deltas to match Catmull-Clark subdivided vertex ordering.
 */
export function subdivideMorphTargets(
  baseMesh: QuadMesh,
  level: 0 | 1 | 2,
  morphs: readonly MorphTargetDef[],
): MorphTargetDef[] {
  return subdivideQuadMeshAndMorphs(baseMesh, level, morphs).morphs;
}

export interface SilhouetteGateReport {
  maxEdgeAspectRatio: number;
  minQuadArea: number;
  invertedQuadCount: number;
  symmetryOk: boolean;
  passed: boolean;
}

/**
 * Fixed-Mesh Silhouette Validation Gate: stress-tests extreme proportions + anatomy
 * on the base cage to verify non-degeneracy, symmetry, and quad health before opting into TopologyRefine.
 */
export function evaluateFixedMeshSilhouetteGate(
  bundle: ArchetypeBundle,
  extremeProportions: ProportionParams,
  extremeAnatomy: AnatomyParams,
): SilhouetteGateReport {
  const baked = applyProportionsAndBake(bundle, extremeProportions, false);
  applyLimbAnatomy(baked.mesh, baked.joints, extremeAnatomy, true);
  const sym = verifyMeshSymmetry(baked.mesh, Math.fround(5e-4));

  let maxAspect = 0;
  let minArea = Infinity;
  let inverted = 0;

  const { pos, heVert, faceCount } = baked.mesh;
  for (let f = 0; f < faceCount; f++) {
    const b = f * 4;
    const v0 = heVert[b];
    const v1 = heVert[b + 1];
    const v2 = heVert[b + 2];
    const v3 = heVert[b + 3];

    const lens = [
      Math.hypot(pos[v1 * 3] - pos[v0 * 3], pos[v1 * 3 + 1] - pos[v0 * 3 + 1], pos[v1 * 3 + 2] - pos[v0 * 3 + 2]),
      Math.hypot(pos[v2 * 3] - pos[v1 * 3], pos[v2 * 3 + 1] - pos[v1 * 3 + 1], pos[v2 * 3 + 2] - pos[v1 * 3 + 2]),
      Math.hypot(pos[v3 * 3] - pos[v2 * 3], pos[v3 * 3 + 1] - pos[v2 * 3 + 1], pos[v3 * 3 + 2] - pos[v2 * 3 + 2]),
      Math.hypot(pos[v0 * 3] - pos[v3 * 3], pos[v0 * 3 + 1] - pos[v3 * 3 + 1], pos[v0 * 3 + 2] - pos[v3 * 3 + 2]),
    ];
    const minL = Math.max(1e-6, Math.min(...lens));
    const maxL = Math.max(...lens);
    const aspect = maxL / minL;
    if (aspect > maxAspect) maxAspect = aspect;

    // Area via diagonals cross product
    const e02x = pos[v2 * 3] - pos[v0 * 3];
    const e02y = pos[v2 * 3 + 1] - pos[v0 * 3 + 1];
    const e02z = pos[v2 * 3 + 2] - pos[v0 * 3 + 2];
    const e13x = pos[v3 * 3] - pos[v1 * 3];
    const e13y = pos[v3 * 3 + 1] - pos[v1 * 3 + 1];
    const e13z = pos[v3 * 3 + 2] - pos[v1 * 3 + 2];
    const cx = e02y * e13z - e02z * e13y;
    const cy = e02z * e13x - e02x * e13z;
    const cz = e02x * e13y - e02y * e13x;
    const area = 0.5 * Math.hypot(cx, cy, cz);
    if (area < minArea) minArea = area;
    if (!Number.isFinite(area) || area < 1e-8) inverted += 1;
  }

  return {
    maxEdgeAspectRatio: maxAspect,
    minQuadArea: minArea,
    invertedQuadCount: inverted,
    symmetryOk: sym.ok,
    passed: inverted === 0 && sym.ok && Number.isFinite(maxAspect) && maxAspect < 25,
  };
}
