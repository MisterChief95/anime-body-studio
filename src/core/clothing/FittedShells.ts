import { chooseQuadDiagonals } from '../mesh/Triangulate.ts';
import {
  VertFlag,
  type QuadMesh,
} from '../types.ts';
import { octEncode } from '../mesh/Normals.ts';

export interface FittedShellSpec {
  name: string;
  layerIndex: number;
  zones: readonly number[];
  yMin?: number;
  yMax?: number;
  offsetMeters: number;
  materialSlot: number;
  outlineScale?: number;
}

export interface GarmentMeshPart {
  name: string;
  layerIndex: number;
  materialSlot: number;
  /** Indices of `bodyMesh` quads covered by this fitted shell (empty for lofted garments). */
  coveredBodyFaces: Uint32Array;
  vertCount: number;
  indexCount: number;
  quadCount: number;
  positions: Float32Array;
  normals: Float32Array;
  tangents: Float32Array;
  uv0: Float32Array;
  outlineOct: Float32Array;
  outlineParams: Float32Array;
  indices: Uint32Array;
  quads: Uint32Array;
  boneIndices: Uint16Array;
  boneWeights: Float32Array;
  materialSlots: Float32Array;
  triangleMaterials: Uint8Array;
}

/**
 * Shared helper computing smooth vertex normals, UV-aligned tangents, and
 * tangent-space oct-encoded outline normals for a garment part.
 */
export function finalizeGarmentPart(params: {
  name: string;
  layerIndex: number;
  materialSlot: number;
  coveredBodyFaces: Uint32Array;
  positions: Float32Array;
  uv0: Float32Array;
  outlineWidths: Float32Array;
  indices: Uint32Array;
  quads: Uint32Array;
  boneIndices: Uint16Array;
  boneWeights: Float32Array;
  flipOutlineV: boolean;
}): GarmentMeshPart {
  const {
    name,
    layerIndex,
    materialSlot,
    coveredBodyFaces,
    positions,
    uv0,
    outlineWidths,
    indices,
    quads,
    boneIndices,
    boneWeights,
    flipOutlineV,
  } = params;

  const vertCount = Math.floor(positions.length / 3);
  const normals = new Float32Array(vertCount * 3);
  const tangents = new Float32Array(vertCount * 4);
  const outlineOct = new Float32Array(vertCount * 2);
  const outlineParams = new Float32Array(vertCount * 2);
  const materialSlots = new Float32Array(vertCount).fill(materialSlot);
  const triangleMaterials = new Uint8Array(Math.floor(indices.length / 3)).fill(materialSlot);

  for (let i = 0; i + 2 < indices.length; i += 3) {
    const i0 = indices[i];
    const i1 = indices[i + 1];
    const i2 = indices[i + 2];
    const p0 = i0 * 3;
    const p1 = i1 * 3;
    const p2 = i2 * 3;
    const e1x = positions[p1] - positions[p0];
    const e1y = positions[p1 + 1] - positions[p0 + 1];
    const e1z = positions[p1 + 2] - positions[p0 + 2];
    const e2x = positions[p2] - positions[p0];
    const e2y = positions[p2 + 1] - positions[p0 + 1];
    const e2z = positions[p2 + 2] - positions[p0 + 2];
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;

    normals[p0] += nx; normals[p0 + 1] += ny; normals[p0 + 2] += nz;
    normals[p1] += nx; normals[p1 + 1] += ny; normals[p1 + 2] += nz;
    normals[p2] += nx; normals[p2 + 1] += ny; normals[p2 + 2] += nz;
  }

  // Accumulate welded smooth outline normals across coincident seam vertices
  const smoothOutline = new Float32Array(vertCount * 3);
  const posGroups = new Map<string, number[]>();
  for (let v = 0; v < vertCount; v++) {
    const o = v * 3;
    const key = `${Math.round(positions[o] * 1e5)},${Math.round(positions[o + 1] * 1e5)},${Math.round(positions[o + 2] * 1e5)}`;
    let list = posGroups.get(key);
    if (!list) {
      list = [];
      posGroups.set(key, list);
    }
    list.push(v);
  }
  for (const group of posGroups.values()) {
    let sx = 0;
    let sy = 0;
    let sz = 0;
    for (let i = 0; i < group.length; i++) {
      const o = group[i] * 3;
      sx += normals[o];
      sy += normals[o + 1];
      sz += normals[o + 2];
    }
    const sLen = Math.hypot(sx, sy, sz);
    if (sLen > 1e-8) {
      sx /= sLen;
      sy /= sLen;
      sz /= sLen;
    } else {
      sx = 0;
      sy = 1;
      sz = 0;
    }
    for (let i = 0; i < group.length; i++) {
      const o = group[i] * 3;
      smoothOutline[o] = sx;
      smoothOutline[o + 1] = sy;
      smoothOutline[o + 2] = sz;
    }
  }

  for (let v = 0; v < vertCount; v++) {
    const o = v * 3;
    const len = Math.hypot(normals[o], normals[o + 1], normals[o + 2]);
    if (len > 1e-8) {
      const inv = 1 / len;
      normals[o] *= inv;
      normals[o + 1] *= inv;
      normals[o + 2] *= inv;
    } else {
      normals[o] = 0;
      normals[o + 1] = 1;
      normals[o + 2] = 0;
    }
  }

  const tan1 = new Float32Array(vertCount * 3);
  const tan2 = new Float32Array(vertCount * 3);

  for (let i = 0; i + 2 < indices.length; i += 3) {
    const i0 = indices[i];
    const i1 = indices[i + 1];
    const i2 = indices[i + 2];
    const p0 = i0 * 3;
    const p1 = i1 * 3;
    const p2 = i2 * 3;
    const u0 = i0 * 2;
    const u1 = i1 * 2;
    const u2 = i2 * 2;

    const dp1x = positions[p1] - positions[p0];
    const dp1y = positions[p1 + 1] - positions[p0 + 1];
    const dp1z = positions[p1 + 2] - positions[p0 + 2];
    const dp2x = positions[p2] - positions[p0];
    const dp2y = positions[p2 + 1] - positions[p0 + 1];
    const dp2z = positions[p2 + 2] - positions[p0 + 2];

    const du1 = uv0[u1] - uv0[u0];
    const dv1 = uv0[u1 + 1] - uv0[u0 + 1];
    const du2 = uv0[u2] - uv0[u0];
    const dv2 = uv0[u2 + 1] - uv0[u0 + 1];
    const det = du1 * dv2 - dv1 * du2;
    if (Math.abs(det) < 1e-10) continue;

    const inv = 1 / det;
    const tx = (dp1x * dv2 - dp2x * dv1) * inv;
    const ty = (dp1y * dv2 - dp2y * dv1) * inv;
    const tz = (dp1z * dv2 - dp2z * dv1) * inv;
    const bx = (dp2x * du1 - dp1x * du2) * inv;
    const by = (dp2y * du1 - dp1y * du2) * inv;
    const bz = (dp2z * du1 - dp1z * du2) * inv;

    tan1[p0] += tx; tan1[p0 + 1] += ty; tan1[p0 + 2] += tz;
    tan1[p1] += tx; tan1[p1 + 1] += ty; tan1[p1 + 2] += tz;
    tan1[p2] += tx; tan1[p2 + 1] += ty; tan1[p2 + 2] += tz;
    tan2[p0] += bx; tan2[p0 + 1] += by; tan2[p0 + 2] += bz;
    tan2[p1] += bx; tan2[p1 + 1] += by; tan2[p1 + 2] += bz;
    tan2[p2] += bx; tan2[p2 + 1] += by; tan2[p2 + 2] += bz;
  }

  for (let v = 0; v < vertCount; v++) {
    const r3 = v * 3;
    const r4 = v * 4;
    const nx = normals[r3];
    const ny = normals[r3 + 1];
    const nz = normals[r3 + 2];

    const t1x = tan1[r3];
    const t1y = tan1[r3 + 1];
    const t1z = tan1[r3 + 2];
    const ndt = nx * t1x + ny * t1y + nz * t1z;
    let tx = t1x - nx * ndt;
    let ty = t1y - ny * ndt;
    let tz = t1z - nz * ndt;
    let tLen = Math.hypot(tx, ty, tz);
    let w = 1;

    if (tLen > 1e-8) {
      tx /= tLen;
      ty /= tLen;
      tz /= tLen;
      const bRefX = ny * tz - nz * ty;
      const bRefY = nz * tx - nx * tz;
      const bRefZ = nx * ty - ny * tx;
      w = bRefX * tan2[r3] + bRefY * tan2[r3 + 1] + bRefZ * tan2[r3 + 2] < 0 ? -1 : 1;
    } else {
      const ux = Math.abs(ny) < 0.99 ? 0 : 1;
      const uy = Math.abs(ny) < 0.99 ? 1 : 0;
      tx = uy * nz;
      ty = -ux * nz;
      tz = ux * ny - uy * nx;
      tLen = Math.hypot(tx, ty, tz) || 1;
      tx /= tLen;
      ty /= tLen;
      tz /= tLen;
    }

    tangents[r4] = tx;
    tangents[r4 + 1] = ty;
    tangents[r4 + 2] = tz;
    tangents[r4 + 3] = w;

    // Project welded smooth outline normal into this split vertex's (T, B, N) tangent frame
    const bx = (ny * tz - nz * ty) * w;
    const by = (nz * tx - nx * tz) * w;
    const bz = (nx * ty - ny * tx) * w;
    const snx = smoothOutline[r3];
    const sny = smoothOutline[r3 + 1];
    const snz = smoothOutline[r3 + 2];
    const otx = snx * tx + sny * ty + snz * tz;
    const oty = snx * bx + sny * by + snz * bz;
    const otz = snx * nx + sny * ny + snz * nz;

    const [octX, octY] = octEncode(otx, oty, otz);
    const uvDst = v * 2;
    outlineOct[uvDst] = octX;
    outlineOct[uvDst + 1] = flipOutlineV ? 1 - octY : octY;
    outlineParams[uvDst] = outlineWidths[v];
    outlineParams[uvDst + 1] = 0;
  }

  return {
    name,
    layerIndex,
    materialSlot,
    coveredBodyFaces,
    vertCount,
    indexCount: indices.length,
    quadCount: Math.floor(quads.length / 4),
    positions,
    normals,
    tangents,
    uv0,
    outlineOct,
    outlineParams,
    indices,
    quads,
    boneIndices,
    boneWeights,
    materialSlots,
    triangleMaterials,
  };
}

/**
 * Extracts a body-offset fitted all-quad garment shell inheriting exact topology,
 * corner UVs, and normalized 4-bone skin weights from `bodyMesh`.
 */
export function buildFittedShell(
  bodyMesh: QuadMesh,
  spec: FittedShellSpec,
  flipOutlineV: boolean,
): GarmentMeshPart | null {
  const zoneSet = new Set<number>(spec.zones);
  const totalOffset = spec.offsetMeters + spec.layerIndex * 0.0035;
  const outlineScale = spec.outlineScale ?? 1.0;

  const selectedFaces: number[] = [];
  for (let f = 0; f < bodyMesh.faceCount; f++) {
    if (!zoneSet.has(bodyMesh.faceZone[f])) continue;
    const b = f * 4;
    if (spec.yMin !== undefined || spec.yMax !== undefined) {
      const cy =
        0.25 *
        (bodyMesh.pos[bodyMesh.heVert[b] * 3 + 1] +
          bodyMesh.pos[bodyMesh.heVert[b + 1] * 3 + 1] +
          bodyMesh.pos[bodyMesh.heVert[b + 2] * 3 + 1] +
          bodyMesh.pos[bodyMesh.heVert[b + 3] * 3 + 1]);
      if (spec.yMin !== undefined && cy < spec.yMin) continue;
      if (spec.yMax !== undefined && cy > spec.yMax) continue;
    }
    selectedFaces.push(f);
  }

  if (selectedFaces.length === 0) return null;

  const positions: number[] = [];
  const uv0: number[] = [];
  const outlineWidths: number[] = [];
  const boneIndices: number[] = [];
  const boneWeights: number[] = [];
  const quads: number[] = [];
  const indices: number[] = [];

  // Key per (meshVert, quantized UV) so UV seams stay cleanly split on garments
  const vertMap = new Map<string, number>();

  const diagonals = chooseQuadDiagonals(bodyMesh);

  for (const f of selectedFaces) {
    const b = f * 4;
    const cornerVerts: number[] = [];
    for (let s = 0; s < 4; s++) {
      const h = b + s;
      const mv = bodyMesh.heVert[h];
      const u = bodyMesh.heUv[h * 2];
      const v = bodyMesh.heUv[h * 2 + 1];
      const key = `${mv}:${Math.round(u * 10000)}:${Math.round(v * 10000)}`;
      let gv = vertMap.get(key);
      if (gv === undefined) {
        gv = positions.length / 3;
        const o = mv * 3;
        const isCenter =
          bodyMesh.mirrorVert[mv] === mv ||
          (bodyMesh.vertFlags[mv] & VertFlag.Centerline) !== 0;
        const px = isCenter ? 0 : bodyMesh.pos[o] + bodyMesh.normal[o] * totalOffset;
        const py = bodyMesh.pos[o + 1] + bodyMesh.normal[o + 1] * totalOffset;
        const pz = bodyMesh.pos[o + 2] + bodyMesh.normal[o + 2] * totalOffset;
        positions.push(px, py, pz);
        uv0.push(u, v);
        outlineWidths.push(bodyMesh.outlineWidth[mv] * outlineScale);
        boneIndices.push(
          bodyMesh.boneIndices[mv * 4],
          bodyMesh.boneIndices[mv * 4 + 1],
          bodyMesh.boneIndices[mv * 4 + 2],
          bodyMesh.boneIndices[mv * 4 + 3],
        );
        boneWeights.push(
          bodyMesh.boneWeights[mv * 4],
          bodyMesh.boneWeights[mv * 4 + 1],
          bodyMesh.boneWeights[mv * 4 + 2],
          bodyMesh.boneWeights[mv * 4 + 3],
        );
        vertMap.set(key, gv);
      }
      cornerVerts.push(gv);
    }

    quads.push(cornerVerts[0], cornerVerts[1], cornerVerts[2], cornerVerts[3]);
    // Same diagonal as the body underneath, so shells stay mirrored and don't poke through.
    const d = diagonals[f];
    indices.push(
      cornerVerts[d], cornerVerts[d + 1], cornerVerts[d + 2],
      cornerVerts[d], cornerVerts[d + 2], cornerVerts[(d + 3) % 4],
    );
  }

  return finalizeGarmentPart({
    name: spec.name,
    layerIndex: spec.layerIndex,
    materialSlot: spec.materialSlot,
    coveredBodyFaces: new Uint32Array(selectedFaces),
    positions: new Float32Array(positions),
    uv0: new Float32Array(uv0),
    outlineWidths: new Float32Array(outlineWidths),
    indices: new Uint32Array(indices),
    quads: new Uint32Array(quads),
    boneIndices: new Uint16Array(boneIndices),
    boneWeights: new Float32Array(boneWeights),
    flipOutlineV,
  });
}
