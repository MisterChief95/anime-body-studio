import type { QuadMesh } from '../types.ts';

export const DEFAULT_SYMMETRY_EPS = Math.fround(1e-4);
const WEIGHT_SUM_EPS = Math.fround(1e-4);
const WEIGHT_NEG_EPS = Math.fround(1e-6);

// ============================================================================
// Implicit-Slot All-Quad Half-Edge Navigation
// ============================================================================

export const faceOf = (he: number): number => he >>> 2;
export const slotOf = (he: number): number => he & 3;
export const nextHe = (he: number): number => (he & ~3) | ((he + 1) & 3);
export const prevHe = (he: number): number => (he & ~3) | ((he + 3) & 3);
export const oppHe = (he: number): number => (he & ~3) | ((he + 2) & 3);

export interface BuildQuadMeshInput {
  positions: Float32Array;
  quads: Uint32Array;
  cornerUvs: Float32Array;
  boneIndices: Uint16Array;
  boneWeights: Float32Array;
  vertZone: Uint8Array;
  vertFlags: Uint8Array;
  faceZone: Uint8Array;
  faceMaterial: Uint8Array;
  heCrease: Float32Array;
  heFlags: Uint8Array;
  outlineWidth: Float32Array;
  faceNormalBlend: Float32Array;
  faceParentBase?: Uint32Array;
  symmetryEps?: number;
}

export interface QuadMeshValidationResult {
  ok: boolean;
  errors: string[];
}

export function buildQuadMesh(input: BuildQuadMeshInput): QuadMesh {
  if (input.positions.length % 3 !== 0) {
    throw new Error(`positions length (${input.positions.length}) must be a multiple of 3`);
  }
  if (input.quads.length % 4 !== 0) {
    throw new Error(`quads length (${input.quads.length}) must be a multiple of 4`);
  }

  const vertCount = input.positions.length / 3;
  const faceCount = input.quads.length / 4;
  const heCount = faceCount * 4;

  const pos = new Float32Array(input.positions);
  const normal = new Float32Array(vertCount * 3);
  const vertHe = new Int32Array(vertCount).fill(-1);

  const baseFaceId = new Uint32Array(vertCount);
  const baseU = new Float32Array(vertCount);
  const baseV = new Float32Array(vertCount);
  const hasBaseFace = new Uint8Array(vertCount);

  const boneIndices = new Uint16Array(input.boneIndices);
  const boneWeights = new Float32Array(input.boneWeights);
  // Normalize per-vertex bone weights cleanly
  for (let v = 0; v < vertCount; v++) {
    const off = v * 4;
    const w0 = boneWeights[off];
    const w1 = boneWeights[off + 1];
    const w2 = boneWeights[off + 2];
    const w3 = boneWeights[off + 3];
    const sum = w0 + w1 + w2 + w3;
    if (sum > Math.fround(1e-8)) {
      const inv = 1 / sum;
      boneWeights[off] = w0 * inv;
      boneWeights[off + 1] = w1 * inv;
      boneWeights[off + 2] = w2 * inv;
      boneWeights[off + 3] = w3 * inv;
    } else {
      boneWeights[off] = 1;
      boneWeights[off + 1] = 0;
      boneWeights[off + 2] = 0;
      boneWeights[off + 3] = 0;
    }
  }

  const mirrorVert = new Int32Array(vertCount).fill(-1);
  const vertZone = new Uint8Array(input.vertZone);
  const vertFlags = new Uint8Array(input.vertFlags);
  const outlineWidth = new Float32Array(input.outlineWidth);
  const faceNormalBlend = new Float32Array(input.faceNormalBlend);

  const heVert = new Uint32Array(heCount);
  const heTwin = new Int32Array(heCount).fill(-1);
  const heUv = new Float32Array(input.cornerUvs);
  const heCrease = new Float32Array(input.heCrease);
  const heFlags = new Uint8Array(input.heFlags);

  const faceZone = new Uint8Array(input.faceZone);
  const faceMaterial = new Uint8Array(input.faceMaterial);
  const faceParentBase = input.faceParentBase
    ? new Uint32Array(input.faceParentBase)
    : new Uint32Array(faceCount);
  if (!input.faceParentBase) {
    for (let f = 0; f < faceCount; f++) {
      faceParentBase[f] = f;
    }
  }

  // Populate heVert and baseFaceId/baseU/baseV (lowest incident quad)
  for (let f = 0; f < faceCount; f++) {
    const fBase = f * 4;
    for (let c = 0; c < 4; c++) {
      const h = fBase + c;
      const v = input.quads[h];
      heVert[h] = v;

      if (v < vertCount && hasBaseFace[v] === 0) {
        hasBaseFace[v] = 1;
        baseFaceId[v] = f;
        // Canonical quad corner coordinates: (0,0), (1,0), (1,1), (0,1)
        baseU[v] = c === 1 || c === 2 ? 1 : 0;
        baseV[v] = c === 2 || c === 3 ? 1 : 0;
      }
    }
  }

  // Build half-edge twins using directed edge keys (u -> v)
  // Stride > vertCount fits safely in IEEE-754 integer range up to 67M verts
  const edgeStride = vertCount + 1;
  const unpairedEdges = new Map<number, number>();
  const allDirectedEdges = new Map<number, number>();

  for (let h = 0; h < heCount; h++) {
    const u = heVert[h];
    const v = heVert[nextHe(h)];
    const dirKey = u * edgeStride + v;
    if (!allDirectedEdges.has(dirKey)) {
      allDirectedEdges.set(dirKey, h);
    }

    const oppKey = v * edgeStride + u;
    const match = unpairedEdges.get(oppKey);
    if (match !== undefined) {
      unpairedEdges.delete(oppKey);
      heTwin[h] = match;
      heTwin[match] = h;
    } else if (!unpairedEdges.has(dirKey)) {
      unpairedEdges.set(dirKey, h);
    }
  }

  // Populate vertHe, preferring a boundary outgoing half-edge (heTwin[h] === -1)
  for (let h = 0; h < heCount; h++) {
    const v = heVert[h];
    if (v >= vertCount) continue;
    if (vertHe[v] === -1) {
      vertHe[v] = h;
    } else if (heTwin[h] === -1 && heTwin[vertHe[v]] !== -1) {
      vertHe[v] = h;
    }
  }

  // Compute unambiguous mirrorVert
  const symEps = Math.fround(input.symmetryEps ?? DEFAULT_SYMMETRY_EPS);
  const symEpsSq = symEps * symEps;
  const nonCenter: number[] = [];

  for (let v = 0; v < vertCount; v++) {
    const x = pos[v * 3];
    if (Math.abs(x) < symEps) {
      mirrorVert[v] = v;
    } else {
      nonCenter.push(v);
    }
  }

  // Find mutual closest X-mirrored partner for off-centerline vertices via deterministic O(N) spatial hash
  const bestPartner = new Int32Array(vertCount).fill(-1);
  const cellSize = Math.max(symEps, 1e-4);
  const invCellSize = 1 / cellSize;
  const GRID_BIAS = 1048576n; // supports coords in ~[-104m, +104m] at 1e-4m cellSize
  const GRID_SHIFT = 21n;
  const cellKey = (cx: number, cy: number, cz: number): bigint =>
    ((BigInt(cx) + GRID_BIAS) << (GRID_SHIFT * 2n)) |
    ((BigInt(cy) + GRID_BIAS) << GRID_SHIFT) |
    (BigInt(cz) + GRID_BIAS);

  const grid = new Map<bigint, number[]>();
  for (let i = 0; i < nonCenter.length; i++) {
    const u = nonCenter[i];
    const key = cellKey(
      Math.floor(pos[u * 3] * invCellSize),
      Math.floor(pos[u * 3 + 1] * invCellSize),
      Math.floor(pos[u * 3 + 2] * invCellSize),
    );
    let bucket = grid.get(key);
    if (!bucket) {
      bucket = [];
      grid.set(key, bucket);
    }
    bucket.push(u);
  }

  for (let i = 0; i < nonCenter.length; i++) {
    const v = nonCenter[i];
    const vx = pos[v * 3];
    const vy = pos[v * 3 + 1];
    const vz = pos[v * 3 + 2];

    const tx = Math.floor(-vx * invCellSize);
    const ty = Math.floor(vy * invCellSize);
    const tz = Math.floor(vz * invCellSize);

    let bestU = -1;
    let bestDistSq = symEpsSq * 3 + 1;

    for (let ox = -1; ox <= 1; ox++) {
      for (let oy = -1; oy <= 1; oy++) {
        for (let oz = -1; oz <= 1; oz++) {
          const bucket = grid.get(cellKey(tx + ox, ty + oy, tz + oz));
          if (!bucket) continue;
          for (let b = 0; b < bucket.length; b++) {
            const u = bucket[b];
            if (u === v) continue;
            const dx = pos[u * 3] + vx;
            if (Math.abs(dx) >= symEps) continue;
            const dy = pos[u * 3 + 1] - vy;
            if (Math.abs(dy) >= symEps) continue;
            const dz = pos[u * 3 + 2] - vz;
            if (Math.abs(dz) >= symEps) continue;

            const d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < bestDistSq || (d2 === bestDistSq && u < bestU)) {
              bestDistSq = d2;
              bestU = u;
            }
          }
        }
      }
    }

    bestPartner[v] = bestU;
  }

  for (let i = 0; i < nonCenter.length; i++) {
    const v = nonCenter[i];
    const u = bestPartner[v];
    if (u >= 0 && u !== v && bestPartner[u] === v) {
      mirrorVert[v] = u;
    }
  }

  // Compute mirrorBaseHe enforcing winding-reversal invariant:
  //   heVert[mirrorBaseHe[h]] === mirrorVert[heVert[nextHe(h)]]
  const mirrorBaseHe = new Int32Array(heCount).fill(-1);
  for (let h = 0; h < heCount; h++) {
    const v0 = heVert[h];
    const v1 = heVert[nextHe(h)];
    const v2 = heVert[oppHe(h)];
    const v3 = heVert[prevHe(h)];

    const mv0 = v0 < vertCount ? mirrorVert[v0] : -1;
    const mv1 = v1 < vertCount ? mirrorVert[v1] : -1;
    const mv2 = v2 < vertCount ? mirrorVert[v2] : -1;
    const mv3 = v3 < vertCount ? mirrorVert[v3] : -1;

    if (mv0 < 0 || mv1 < 0 || mv2 < 0 || mv3 < 0) {
      continue;
    }

    const mh = allDirectedEdges.get(mv1 * edgeStride + mv0);
    if (
      mh !== undefined &&
      heVert[oppHe(mh)] === mv3 &&
      heVert[prevHe(mh)] === mv2
    ) {
      mirrorBaseHe[h] = mh;
    }
  }

  return {
    vertCount,
    faceCount,
    pos,
    normal,
    vertHe,
    baseFaceId,
    baseU,
    baseV,
    boneIndices,
    boneWeights,
    mirrorVert,
    vertZone,
    vertFlags,
    outlineWidth,
    faceNormalBlend,
    heVert,
    heTwin,
    heUv,
    heCrease,
    heFlags,
    faceZone,
    faceMaterial,
    faceParentBase,
    mirrorBaseHe,
  };
}

/**
 * Walks an edge ring across opposite quad edges:
 * forward via `heTwin[oppHe(cur)]`, and on hitting boundary `-1`,
 * backward from `heTwin[startHe]` so open quad strips are completely traversed
 * in continuous order from boundary to boundary.
 */
export function walkEdgeRing(mesh: QuadMesh, startHe: number): number[] {
  const heCount = mesh.heVert.length;
  if (startHe < 0 || startHe >= heCount) {
    return [];
  }

  const forward: number[] = [];
  const seen = new Set<number>();

  let cur = startHe;
  let closed = false;
  while (cur !== -1) {
    if (seen.has(cur)) {
      if (cur === startHe) closed = true;
      break;
    }
    seen.add(cur);
    forward.push(cur);
    const opp = oppHe(cur);
    cur = mesh.heTwin[opp];
  }

  if (closed) {
    return forward;
  }

  const backward: number[] = [];
  let backTwin = mesh.heTwin[startHe];
  while (backTwin !== -1) {
    const entry = oppHe(backTwin);
    if (seen.has(entry)) {
      break;
    }
    seen.add(entry);
    backward.push(entry);
    backTwin = mesh.heTwin[entry];
  }

  if (backward.length === 0) {
    return forward;
  }
  backward.reverse();
  return backward.concat(forward);
}

/**
 * Walks the 1-ring of outgoing half-edges around `vertId` using `vertHe`
 * and `heTwin[prevHe(he)]`, handling boundary vertices cleanly.
 */
export function walkVertexOneRing(mesh: QuadMesh, vertId: number): number[] {
  if (vertId < 0 || vertId >= mesh.vertCount) {
    return [];
  }
  const start = mesh.vertHe[vertId];
  if (start < 0 || start >= mesh.heVert.length) {
    return [];
  }

  const forward: number[] = [];
  const seen = new Set<number>();

  let cur = start;
  let closed = false;
  while (cur !== -1) {
    if (seen.has(cur)) {
      if (cur === start) closed = true;
      break;
    }
    seen.add(cur);
    forward.push(cur);
    cur = mesh.heTwin[prevHe(cur)];
  }

  if (closed) {
    return forward;
  }

  // Handle boundary/open fan if start was not already on the boundary
  const backward: number[] = [];
  let twinCur = mesh.heTwin[start];
  while (twinCur !== -1) {
    const prevOut = nextHe(twinCur);
    if (seen.has(prevOut)) {
      break;
    }
    seen.add(prevOut);
    backward.push(prevOut);
    twinCur = mesh.heTwin[prevOut];
  }

  if (backward.length === 0) {
    return forward;
  }
  backward.reverse();
  return backward.concat(forward);
}

/**
 * Validates all structural, manifold, skinning, and symmetry invariants on a QuadMesh.
 */
export function validateQuadMeshInvariants(
  mesh: QuadMesh,
  symmetryEps = DEFAULT_SYMMETRY_EPS,
): QuadMeshValidationResult {
  const errors: string[] = [];
  const { vertCount, faceCount } = mesh;
  const heCount = faceCount * 4;
  const symEps = Math.fround(symmetryEps);

  // 1. Array lengths
  if (mesh.pos.length !== vertCount * 3) errors.push(`pos.length mismatch`);
  if (mesh.normal.length !== vertCount * 3) errors.push(`normal.length mismatch`);
  if (mesh.vertHe.length !== vertCount) errors.push(`vertHe.length mismatch`);
  if (mesh.baseFaceId.length !== vertCount) errors.push(`baseFaceId.length mismatch`);
  if (mesh.baseU.length !== vertCount) errors.push(`baseU.length mismatch`);
  if (mesh.baseV.length !== vertCount) errors.push(`baseV.length mismatch`);
  if (mesh.boneIndices.length !== vertCount * 4) errors.push(`boneIndices.length mismatch`);
  if (mesh.boneWeights.length !== vertCount * 4) errors.push(`boneWeights.length mismatch`);
  if (mesh.mirrorVert.length !== vertCount) errors.push(`mirrorVert.length mismatch`);
  if (mesh.vertZone.length !== vertCount) errors.push(`vertZone.length mismatch`);
  if (mesh.vertFlags.length !== vertCount) errors.push(`vertFlags.length mismatch`);
  if (mesh.outlineWidth.length !== vertCount) errors.push(`outlineWidth.length mismatch`);
  if (mesh.faceNormalBlend.length !== vertCount) errors.push(`faceNormalBlend.length mismatch`);

  if (mesh.heVert.length !== heCount) errors.push(`heVert.length mismatch`);
  if (mesh.heTwin.length !== heCount) errors.push(`heTwin.length mismatch`);
  if (mesh.heUv.length !== heCount * 2) errors.push(`heUv.length mismatch`);
  if (mesh.heCrease.length !== heCount) errors.push(`heCrease.length mismatch`);
  if (mesh.heFlags.length !== heCount) errors.push(`heFlags.length mismatch`);
  if (mesh.faceZone.length !== faceCount) errors.push(`faceZone.length mismatch`);
  if (mesh.faceMaterial.length !== faceCount) errors.push(`faceMaterial.length mismatch`);
  if (mesh.faceParentBase.length !== faceCount) errors.push(`faceParentBase.length mismatch`);

  // 2. Quad corner validity & twin involution
  for (let f = 0; f < faceCount; f++) {
    const b = f * 4;
    const v0 = mesh.heVert[b];
    const v1 = mesh.heVert[b + 1];
    const v2 = mesh.heVert[b + 2];
    const v3 = mesh.heVert[b + 3];
    if (
      v0 >= vertCount ||
      v1 >= vertCount ||
      v2 >= vertCount ||
      v3 >= vertCount
    ) {
      errors.push(`face ${f} has out-of-range vertex index`);
    }
    if (v0 === v1 || v0 === v2 || v0 === v3 || v1 === v2 || v1 === v3 || v2 === v3) {
      errors.push(`face ${f} has duplicate vertex corners`);
    }
  }

  for (let h = 0; h < heCount; h++) {
    const t = mesh.heTwin[h];
    if (t === -1) continue;
    if (t < 0 || t >= heCount) {
      errors.push(`heTwin[${h}] = ${t} out of range`);
      continue;
    }
    if (mesh.heTwin[t] !== h) {
      errors.push(`twin involution failed at half-edge ${h}: heTwin[heTwin[${h}]] = ${mesh.heTwin[t]}`);
    }
    if (
      mesh.heVert[t] !== mesh.heVert[nextHe(h)] ||
      mesh.heVert[nextHe(t)] !== mesh.heVert[h]
    ) {
      errors.push(`heTwin[${h}] = ${t} endpoint mismatch`);
    }
  }

  // 3. Valid vertHe & normalized bone weights & unambiguous mirrorVert
  for (let v = 0; v < vertCount; v++) {
    const vh = mesh.vertHe[v];
    if (vh !== -1) {
      if (vh < 0 || vh >= heCount) {
        errors.push(`vertHe[${v}] = ${vh} out of range`);
      } else if (mesh.heVert[vh] !== v) {
        errors.push(`vertHe[${v}] = ${vh} originates at ${mesh.heVert[vh]}`);
      }
    }

    const wOff = v * 4;
    let wSum = 0;
    for (let k = 0; k < 4; k++) {
      const w = mesh.boneWeights[wOff + k];
      if (!Number.isFinite(w) || w < -WEIGHT_NEG_EPS) {
        errors.push(`boneWeights[${v}][${k}] invalid: ${w}`);
      }
      wSum += w;
    }
    if (Math.abs(wSum - 1) > WEIGHT_SUM_EPS) {
      errors.push(`boneWeights[${v}] sum = ${wSum} (expected 1.0)`);
    }

    const mv = mesh.mirrorVert[v];
    const x = mesh.pos[v * 3];
    const isCenter = Math.abs(x) < symEps;
    if (mv === -1) {
      if (isCenter) {
        errors.push(`centerline vertex ${v} (x=${x}) has mirrorVert = -1; expected ${v}`);
      }
    } else if (mv < 0 || mv >= vertCount) {
      errors.push(`mirrorVert[${v}] = ${mv} out of range`);
    } else if (mv === v) {
      if (!isCenter) {
        errors.push(`off-centerline vertex ${v} (x=${x}) has mirrorVert = ${v}`);
      }
    } else {
      if (isCenter) {
        errors.push(`centerline vertex ${v} (x=${x}) has mirrorVert = ${mv} instead of ${v}`);
      }
      if (mesh.mirrorVert[mv] !== v) {
        errors.push(`mirrorVert involution failed: mirrorVert[${v}]=${mv}, mirrorVert[${mv}]=${mesh.mirrorVert[mv]}`);
      }
      const mx = mesh.pos[mv * 3];
      const dy = mesh.pos[mv * 3 + 1] - mesh.pos[v * 3 + 1];
      const dz = mesh.pos[mv * 3 + 2] - mesh.pos[v * 3 + 2];
      if (
        Math.abs(mx + x) >= symEps ||
        Math.abs(dy) >= symEps ||
        Math.abs(dz) >= symEps
      ) {
        errors.push(`mirrorVert[${v}]=${mv} coordinates not mirrored within eps=${symEps}`);
      }
    }
  }

  // 4. Winding-reversal invariant on mirrorBaseHe
  const mirrorLen = mesh.mirrorBaseHe.length;
  for (let h = 0; h < mirrorLen; h++) {
    const mh = mesh.mirrorBaseHe[h];
    if (mh === -1) continue;
    if (mh < 0 || mh >= mirrorLen) {
      errors.push(`mirrorBaseHe[${h}] = ${mh} out of range`);
      continue;
    }
    if (h >= heCount || mh >= heCount) continue;

    const lhs = mesh.heVert[mh];
    const rhs = mesh.mirrorVert[mesh.heVert[nextHe(h)]];
    if (lhs !== rhs) {
      errors.push(
        `mirrorBaseHe winding-reversal failed at he ${h}: heVert[mirrorBaseHe[${h}]]=${lhs} !== mirrorVert[heVert[nextHe(${h})]]=${rhs}`,
      );
    }
    if (mesh.mirrorBaseHe[mh] !== h) {
      errors.push(`mirrorBaseHe involution failed at ${h}: mirrorBaseHe[${mh}]=${mesh.mirrorBaseHe[mh]}`);
    }
  }

  return { ok: errors.length === 0, errors };
}
