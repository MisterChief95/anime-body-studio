import { MaterialSlot, ZoneId, type QuadMesh, type RenderVertexTable } from '../types.ts';
import { faceOf, nextHe } from './QuadMesh.ts';
import { HARD_CREASE_THRESHOLD } from './RenderVertexTable.ts';

const NORMAL_EPS = Math.fround(1e-12);
const TANGENT_DET_EPS = Math.fround(1e-12);
const TANGENT_LEN_EPS = Math.fround(1e-10);

export interface RenderGeometryAttributes {
  positions: Float32Array;
  normals: Float32Array;
  tangents: Float32Array;
  uv0: Float32Array;
  outlineOct: Float32Array;
  outlineParams: Float32Array;
}

/**
 * Computes area-weighted smooth vertex normals into `mesh.normal`.
 */
export function computeVertexNormals(mesh: QuadMesh): Float32Array {
  const { vertCount, faceCount, pos, normal, heVert } = mesh;
  normal.fill(0);

  for (let f = 0; f < faceCount; f++) {
    const b = f * 4;
    const v0 = heVert[b];
    const v1 = heVert[b + 1];
    const v2 = heVert[b + 2];
    const v3 = heVert[b + 3];

    const p0 = v0 * 3;
    const p1 = v1 * 3;
    const p2 = v2 * 3;
    const p3 = v3 * 3;

    // Quad diagonal cross product (p2 - p0) x (p3 - p1) = 2 * area-weighted normal
    const e02x = pos[p2] - pos[p0];
    const e02y = pos[p2 + 1] - pos[p0 + 1];
    const e02z = pos[p2 + 2] - pos[p0 + 2];

    const e13x = pos[p3] - pos[p1];
    const e13y = pos[p3 + 1] - pos[p1 + 1];
    const e13z = pos[p3 + 2] - pos[p1 + 2];

    const nx = e02y * e13z - e02z * e13y;
    const ny = e02z * e13x - e02x * e13z;
    const nz = e02x * e13y - e02y * e13x;

    normal[p0] += nx; normal[p0 + 1] += ny; normal[p0 + 2] += nz;
    normal[p1] += nx; normal[p1 + 1] += ny; normal[p1 + 2] += nz;
    normal[p2] += nx; normal[p2 + 1] += ny; normal[p2 + 2] += nz;
    normal[p3] += nx; normal[p3 + 1] += ny; normal[p3 + 2] += nz;
  }

  for (let v = 0; v < vertCount; v++) {
    const off = v * 3;
    const x = normal[off];
    const y = normal[off + 1];
    const z = normal[off + 2];
    const len = Math.hypot(x, y, z);
    if (len > NORMAL_EPS) {
      const inv = 1 / len;
      normal[off] = x * inv;
      normal[off + 1] = y * inv;
      normal[off + 2] = z * inv;
    } else {
      normal[off] = 0;
      normal[off + 1] = 1;
      normal[off + 2] = 0;
    }
  }

  return normal;
}

/**
 * Octahedral-encodes a unit 3D vector into [0, 1]^2.
 */
export function octEncode(nx: number, ny: number, nz: number): [number, number] {
  const len = Math.hypot(nx, ny, nz);
  let x = len > NORMAL_EPS ? nx / len : 0;
  let y = len > NORMAL_EPS ? ny / len : 0;
  const z = len > NORMAL_EPS ? nz / len : 1;

  const invL1 = 1 / (Math.abs(x) + Math.abs(y) + Math.abs(z) || 1);
  let ox = x * invL1;
  let oy = y * invL1;

  if (z < 0) {
    const prevX = ox;
    const prevY = oy;
    ox = (1 - Math.abs(prevY)) * (prevX >= 0 ? 1 : -1);
    oy = (1 - Math.abs(prevX)) * (prevY >= 0 ? 1 : -1);
  }

  const u = Math.min(1, Math.max(0, ox * 0.5 + 0.5));
  const v = Math.min(1, Math.max(0, oy * 0.5 + 0.5));
  return [u, v];
}

/**
 * Decodes an octahedral [0, 1]^2 vector back to a unit 3D vector.
 * When `flipV` is true, inverts `oy` (`1 - oy`) before decoding.
 */
export function octDecode(
  ox: number,
  oy: number,
  flipV = false,
): [number, number, number] {
  const vCoord = flipV ? 1 - oy : oy;
  let x = ox * 2 - 1;
  let y = vCoord * 2 - 1;
  const z = 1 - Math.abs(x) - Math.abs(y);

  if (z < 0) {
    const prevX = x;
    const prevY = y;
    x = (1 - Math.abs(prevY)) * (prevX >= 0 ? 1 : -1);
    y = (1 - Math.abs(prevX)) * (prevY >= 0 ? 1 : -1);
  }

  const len = Math.hypot(x, y, z);
  if (len <= NORMAL_EPS) {
    return [0, 0, 1];
  }
  const inv = 1 / len;
  return [x * inv, y * inv, z * inv];
}

/**
 * Computes flat render vertex geometry attributes:
 * - positions, uv0, outlineParams [outlineWidth, aoBias]
 * - shading normals (continuous across UV seams, split across hard creases)
 * - glTF-compliant tangents [tx, ty, tz, handednessW]
 * - smoothed per-meshVert outline normals transformed into each renderVert's
 *   tangent space (T, B, N) and oct-encoded into outlineOct (TEXCOORD_1).
 */
export function computeRenderGeometryAttributes(
  mesh: QuadMesh,
  table: RenderVertexTable,
  indices: Uint32Array,
  flipOutlineV: boolean,
  faceNormalTransferStrength = 0,
): RenderGeometryAttributes {
  const { vertCount, faceCount, pos, heVert, heTwin, heUv, heCrease, outlineWidth } = mesh;
  const rvCount = table.renderVertCount;
  const heCount = faceCount * 4;

  // 1. Per-meshVert smooth outline normals (averaged across UV seams and creases)
  const smoothOutlineNormals = computeVertexNormals(mesh);

  // 2. Per-face area-weighted normals (for hard-crease shading split)
  const faceNormals = new Float32Array(faceCount * 3);
  for (let f = 0; f < faceCount; f++) {
    const b = f * 4;
    const p0 = heVert[b] * 3;
    const p1 = heVert[b + 1] * 3;
    const p2 = heVert[b + 2] * 3;
    const p3 = heVert[b + 3] * 3;

    const e02x = pos[p2] - pos[p0];
    const e02y = pos[p2 + 1] - pos[p0 + 1];
    const e02z = pos[p2 + 2] - pos[p0 + 2];

    const e13x = pos[p3] - pos[p1];
    const e13y = pos[p3 + 1] - pos[p1 + 1];
    const e13z = pos[p3 + 2] - pos[p1 + 2];

    const fOff = f * 3;
    faceNormals[fOff] = e02y * e13z - e02z * e13y;
    faceNormals[fOff + 1] = e02z * e13x - e02x * e13z;
    faceNormals[fOff + 2] = e02x * e13y - e02y * e13x;
  }

  const positions = new Float32Array(rvCount * 3);
  const normals = new Float32Array(rvCount * 3);
  const tangents = new Float32Array(rvCount * 4);
  const uv0 = new Float32Array(rvCount * 2);
  const outlineOct = new Float32Array(rvCount * 2);
  const outlineParams = new Float32Array(rvCount * 2);

  // Copy positions, uv0, outlineParams
  for (let rv = 0; rv < rvCount; rv++) {
    const mv = table.renderToMeshVert[rv];
    const he = table.renderToHe[rv];
    const pSrc = mv * 3;
    const pDst = rv * 3;
    positions[pDst] = pos[pSrc];
    positions[pDst + 1] = pos[pSrc + 1];
    positions[pDst + 2] = pos[pSrc + 2];

    const uvSrc = he * 2;
    const uvDst = rv * 2;
    uv0[uvDst] = heUv[uvSrc];
    uv0[uvDst + 1] = heUv[uvSrc + 1];

    outlineParams[uvDst] = outlineWidth[mv];
    outlineParams[uvDst + 1] = 0; // aoBias default 0.0
  }

  // 3. Compute shading normals per renderVert:
  //    Merge across UV seams, split ONLY across hard creases (heCrease > 0.5).
  const cornersByVert: number[][] = Array.from({ length: vertCount }, () => []);
  const vertHasCrease = new Uint8Array(vertCount);
  for (let h = 0; h < heCount; h++) {
    const v = heVert[h];
    if (v < vertCount) {
      cornersByVert[v].push(h);
      if (heCrease[h] > HARD_CREASE_THRESHOLD) {
        vertHasCrease[v] = 1;
        const vn = heVert[nextHe(h)];
        if (vn < vertCount) vertHasCrease[vn] = 1;
      } else {
        const t = heTwin[h];
        if (t !== -1) {
          const m1 = mesh.faceMaterial[faceOf(h)];
          const m2 = mesh.faceMaterial[faceOf(t)];
          if (
            m1 !== m2 &&
            (m1 === MaterialSlot.MouthInterior || m2 === MaterialSlot.MouthInterior)
          ) {
            vertHasCrease[v] = 1;
            const vn = heVert[nextHe(h)];
            if (vn < vertCount) vertHasCrease[vn] = 1;
          }
        }
      }
    }
  }

  // Map each halfEdge -> crease-group normal if vertex has hard creases
  const cornerNormals = new Float32Array(heCount * 3);
  for (let v = 0; v < vertCount; v++) {
    const corners = cornersByVert[v];
    if (corners.length === 0) continue;

    if (vertHasCrease[v] === 0) {
      const nx = smoothOutlineNormals[v * 3];
      const ny = smoothOutlineNormals[v * 3 + 1];
      const nz = smoothOutlineNormals[v * 3 + 2];
      for (let i = 0; i < corners.length; i++) {
        const cOff = corners[i] * 3;
        cornerNormals[cOff] = nx;
        cornerNormals[cOff + 1] = ny;
        cornerNormals[cOff + 2] = nz;
      }
      continue;
    }

    const k = corners.length;
    const localIdx = new Map<number, number>();
    const parent = new Int32Array(k);
    for (let i = 0; i < k; i++) {
      localIdx.set(corners[i], i);
      parent[i] = i;
    }
    const find = (x: number): number => {
      let r = x;
      while (parent[r] !== r) r = parent[r];
      let c = x;
      while (parent[c] !== r) {
        const p = parent[c];
        parent[c] = r;
        c = p;
      }
      return r;
    };

    for (let i = 0; i < k; i++) {
      const h1 = corners[i];
      const t = heTwin[h1];
      if (t === -1) continue;
      if (heCrease[h1] > HARD_CREASE_THRESHOLD || heCrease[t] > HARD_CREASE_THRESHOLD) {
        continue;
      }
      const m1 = mesh.faceMaterial[faceOf(h1)];
      const m2 = mesh.faceMaterial[faceOf(t)];
      // Never average outward skin/lip normals with inward mouth cavity or floating eye features
      if (m1 !== m2 && (m1 === MaterialSlot.MouthInterior || m2 === MaterialSlot.MouthInterior)) {
        continue;
      }
      const h2 = nextHe(t);
      const j = localIdx.get(h2);
      if (j !== undefined) {
        const ra = find(i);
        const rb = find(j);
        if (ra !== rb) parent[rb] = ra;
      }
    }

    const sumX = new Float32Array(k);
    const sumY = new Float32Array(k);
    const sumZ = new Float32Array(k);
    for (let i = 0; i < k; i++) {
      const r = find(i);
      const fOff = faceOf(corners[i]) * 3;
      sumX[r] += faceNormals[fOff];
      sumY[r] += faceNormals[fOff + 1];
      sumZ[r] += faceNormals[fOff + 2];
    }

    for (let i = 0; i < k; i++) {
      const r = find(i);
      let nx = sumX[r];
      let ny = sumY[r];
      let nz = sumZ[r];
      const len = Math.hypot(nx, ny, nz);
      if (len > NORMAL_EPS) {
        const inv = 1 / len;
        nx *= inv; ny *= inv; nz *= inv;
      } else {
        nx = smoothOutlineNormals[v * 3];
        ny = smoothOutlineNormals[v * 3 + 1];
        nz = smoothOutlineNormals[v * 3 + 2];
      }
      const cOff = corners[i] * 3;
      cornerNormals[cOff] = nx;
      cornerNormals[cOff + 1] = ny;
      cornerNormals[cOff + 2] = nz;
    }
  }

  for (let rv = 0; rv < rvCount; rv++) {
    const he = table.renderToHe[rv];
    const cOff = he * 3;
    const rOff = rv * 3;
    normals[rOff] = cornerNormals[cOff];
    normals[rOff + 1] = cornerNormals[cOff + 1];
    normals[rOff + 2] = cornerNormals[cOff + 2];
  }

  // 3b. Optional anime spherical face-normal transfer for clean cel shadow terminators
  const clampedTransfer = Math.min(1, Math.max(0, faceNormalTransferStrength));
  if (clampedTransfer > 0) {
    let fMinX = Infinity;
    let fMaxX = -Infinity;
    let fMinY = Infinity;
    let fMaxY = -Infinity;
    let fMinZ = Infinity;
    let fMaxZ = -Infinity;
    let foundFace = false;

    for (let v = 0; v < vertCount; v++) {
      const z = mesh.vertZone[v];
      if (
        mesh.faceNormalBlend[v] > 0 ||
        z === ZoneId.FaceMask ||
        z === ZoneId.Head
      ) {
        const o = v * 3;
        const px = pos[o];
        const py = pos[o + 1];
        const pz = pos[o + 2];
        if (px < fMinX) fMinX = px;
        if (px > fMaxX) fMaxX = px;
        if (py < fMinY) fMinY = py;
        if (py > fMaxY) fMaxY = py;
        if (pz < fMinZ) fMinZ = pz;
        if (pz > fMaxZ) fMaxZ = pz;
        foundFace = true;
      }
    }

    if (foundFace) {
      const cx = 0.5 * (fMinX + fMaxX);
      const cy = 0.5 * (fMinY + fMaxY);
      const radius = Math.max(
        0.04,
        0.5 * Math.hypot(fMaxX - fMinX, fMaxY - fMinY, fMaxZ - fMinZ) * 0.58,
      );
      // Offset sphere center slightly behind (-Z) to produce smooth anime face shadow wraps
      const cz = 0.5 * (fMinZ + fMaxZ) - radius * 0.25;

      for (let rv = 0; rv < rvCount; rv++) {
        const mv = table.renderToMeshVert[rv];
        const he = table.renderToHe[rv];
        const zone = mesh.vertZone[mv];
        const mat = mesh.faceMaterial[faceOf(he)];
        const rawBlend =
          mesh.faceNormalBlend[mv] > 0
            ? mesh.faceNormalBlend[mv]
            : zone === ZoneId.FaceMask && mat === MaterialSlot.Face
              ? 1.0
              : 0;
        const w = Math.min(1, Math.max(0, rawBlend * clampedTransfer));
        if (w <= 0) continue;

        const rOff = rv * 3;
        const sx = positions[rOff] - cx;
        const sy = positions[rOff + 1] - cy;
        const sz = positions[rOff + 2] - cz;
        const sLen = Math.hypot(sx, sy, sz);
        if (sLen <= NORMAL_EPS) continue;

        const invS = 1 / sLen;
        const bx = normals[rOff] * (1 - w) + sx * invS * w;
        const by = normals[rOff + 1] * (1 - w) + sy * invS * w;
        const bz = normals[rOff + 2] * (1 - w) + sz * invS * w;
        const bLen = Math.hypot(bx, by, bz);
        if (bLen > NORMAL_EPS) {
          const invB = 1 / bLen;
          normals[rOff] = bx * invB;
          normals[rOff + 1] = by * invB;
          normals[rOff + 2] = bz * invB;
        }
      }
    }
  }

  // 4. Compute tangent frames (T, B, N) per renderVert
  const tan1 = new Float32Array(rvCount * 3);
  const tan2 = new Float32Array(rvCount * 3);

  for (let i = 0; i + 2 < indices.length; i += 3) {
    const i0 = indices[i];
    const i1 = indices[i + 1];
    const i2 = indices[i + 2];

    const p0 = i0 * 3;
    const p1 = i1 * 3;
    const p2 = i2 * 3;

    const dp1x = positions[p1] - positions[p0];
    const dp1y = positions[p1 + 1] - positions[p0 + 1];
    const dp1z = positions[p1 + 2] - positions[p0 + 2];

    const dp2x = positions[p2] - positions[p0];
    const dp2y = positions[p2 + 1] - positions[p0 + 1];
    const dp2z = positions[p2 + 2] - positions[p0 + 2];

    const u0 = i0 * 2;
    const u1 = i1 * 2;
    const u2 = i2 * 2;

    const du1 = uv0[u1] - uv0[u0];
    const dv1 = uv0[u1 + 1] - uv0[u0 + 1];
    const du2 = uv0[u2] - uv0[u0];
    const dv2 = uv0[u2 + 1] - uv0[u0 + 1];

    const det = du1 * dv2 - dv1 * du2;
    if (Math.abs(det) <= TANGENT_DET_EPS) continue;

    // Weight by world-space triangle area to prevent degenerate sliver dominance
    const cx = dp1y * dp2z - dp1z * dp2y;
    const cy = dp1z * dp2x - dp1x * dp2z;
    const cz = dp1x * dp2y - dp1y * dp2x;
    const weight = Math.hypot(cx, cy, cz);
    if (weight <= NORMAL_EPS) continue;

    const rawFactor = weight / det;
    const factor = Math.max(-1e4, Math.min(1e4, rawFactor));
    const tx = (dp1x * dv2 - dp2x * dv1) * factor;
    const ty = (dp1y * dv2 - dp2y * dv1) * factor;
    const tz = (dp1z * dv2 - dp2z * dv1) * factor;

    const bx = (dp2x * du1 - dp1x * du2) * factor;
    const by = (dp2y * du1 - dp1y * du2) * factor;
    const bz = (dp2z * du1 - dp1z * du2) * factor;

    tan1[p0] += tx; tan1[p0 + 1] += ty; tan1[p0 + 2] += tz;
    tan1[p1] += tx; tan1[p1 + 1] += ty; tan1[p1 + 2] += tz;
    tan1[p2] += tx; tan1[p2 + 1] += ty; tan1[p2 + 2] += tz;

    tan2[p0] += bx; tan2[p0 + 1] += by; tan2[p0 + 2] += bz;
    tan2[p1] += bx; tan2[p1 + 1] += by; tan2[p1 + 2] += bz;
    tan2[p2] += bx; tan2[p2 + 1] += by; tan2[p2 + 2] += bz;
  }

  for (let rv = 0; rv < rvCount; rv++) {
    const r3 = rv * 3;
    const r4 = rv * 4;
    const nx = normals[r3];
    const ny = normals[r3 + 1];
    const nz = normals[r3 + 2];

    const t1x = tan1[r3];
    const t1y = tan1[r3 + 1];
    const t1z = tan1[r3 + 2];

    // Gram-Schmidt orthogonalize T against N
    const nDotT = nx * t1x + ny * t1y + nz * t1z;
    let tx = t1x - nx * nDotT;
    let ty = t1y - ny * nDotT;
    let tz = t1z - nz * nDotT;
    let tLen = Math.hypot(tx, ty, tz);

    let w = 1;
    if (tLen > TANGENT_LEN_EPS) {
      const inv = 1 / tLen;
      tx *= inv;
      ty *= inv;
      tz *= inv;

      // Handedness w = sign(dot(cross(N, T), tan2))
      const bRefX = ny * tz - nz * ty;
      const bRefY = nz * tx - nx * tz;
      const bRefZ = nx * ty - ny * tx;
      const hand = bRefX * tan2[r3] + bRefY * tan2[r3 + 1] + bRefZ * tan2[r3 + 2];
      w = hand < 0 ? -1 : 1;
    } else {
      // Orthonormal fallback basis if UVs are degenerate
      const ux = Math.abs(ny) < Math.fround(0.999) ? 0 : 1;
      const uy = Math.abs(ny) < Math.fround(0.999) ? 1 : 0;
      const uz = 0;
      tx = uy * nz - uz * ny;
      ty = uz * nx - ux * nz;
      tz = ux * ny - uy * nx;
      tLen = Math.hypot(tx, ty, tz);
      if (tLen > NORMAL_EPS) {
        const inv = 1 / tLen;
        tx *= inv;
        ty *= inv;
        tz *= inv;
      } else {
        tx = 1; ty = 0; tz = 0;
      }
      w = 1;
    }

    tangents[r4] = tx;
    tangents[r4 + 1] = ty;
    tangents[r4 + 2] = tz;
    tangents[r4 + 3] = w;

    // 5. Transform smoothed per-meshVert outline normal into (T, B, N) tangent space
    const mv = table.renderToMeshVert[rv];
    const m3 = mv * 3;
    const oxW = smoothOutlineNormals[m3];
    const oyW = smoothOutlineNormals[m3 + 1];
    const ozW = smoothOutlineNormals[m3 + 2];

    const bx = (ny * tz - nz * ty) * w;
    const by = (nz * tx - nx * tz) * w;
    const bz = (nx * ty - ny * tx) * w;

    const tsX = oxW * tx + oyW * ty + ozW * tz;
    const tsY = oxW * bx + oyW * by + ozW * bz;
    const tsZ = oxW * nx + oyW * ny + ozW * nz;

    const [octX, octY] = octEncode(tsX, tsY, tsZ);
    const uvDst = rv * 2;
    outlineOct[uvDst] = octX;
    outlineOct[uvDst + 1] = flipOutlineV ? 1 - octY : octY;
  }

  return {
    positions,
    normals,
    tangents,
    uv0,
    outlineOct,
    outlineParams,
  };
}
