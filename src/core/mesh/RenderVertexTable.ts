import type { QuadMesh, RenderVertexTable } from '../types.ts';
import { faceOf, nextHe } from './QuadMesh.ts';

export const UV_SEAM_TOLERANCE = Math.fround(1e-5);
export const HARD_CREASE_THRESHOLD = Math.fround(0.5);

/**
 * Splits QuadMesh corners into flat GPU/glTF render vertices wherever
 * incident corners differ in UV coordinates (> 1e-5), cross a hard crease (> 0.5),
 * or belong to different material slots.
 * Produces one deterministic RenderVertexTable shared across viewport, morphs, and exporters.
 */
export function buildRenderVertexTable(mesh: QuadMesh): RenderVertexTable {
  const { vertCount, faceCount } = mesh;
  const heCount = faceCount * 4;

  // Collect incident half-edges per meshVert in deterministic ascending order
  const cornersByVert: number[][] = Array.from({ length: vertCount }, () => []);
  for (let h = 0; h < heCount; h++) {
    const v = mesh.heVert[h];
    if (v < vertCount) {
      cornersByVert[v].push(h);
    }
  }

  const heToRenderVert = new Uint32Array(heCount);
  const renderToMeshVertList: number[] = [];
  const renderToHeList: number[] = [];

  for (let v = 0; v < vertCount; v++) {
    const corners = cornersByVert[v];
    const k = corners.length;
    if (k === 0) continue;

    if (k === 1) {
      const rv = renderToMeshVertList.length;
      const h = corners[0];
      renderToMeshVertList.push(v);
      renderToHeList.push(h);
      heToRenderVert[h] = rv;
      continue;
    }

    const localIndex = new Map<number, number>();
    const parent = new Int32Array(k);
    const minHe = new Uint32Array(k);
    for (let i = 0; i < k; i++) {
      localIndex.set(corners[i], i);
      parent[i] = i;
      minHe[i] = corners[i];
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

    const union = (a: number, b: number): void => {
      const ra = find(a);
      const rb = find(b);
      if (ra === rb) return;

      // Guard against transitive UV drift and cross-material merging
      const ha = minHe[ra];
      const hb = minHe[rb];
      if (mesh.faceMaterial[faceOf(ha)] !== mesh.faceMaterial[faceOf(hb)]) {
        return;
      }
      const du = Math.abs(mesh.heUv[ha * 2] - mesh.heUv[hb * 2]);
      const dv = Math.abs(mesh.heUv[ha * 2 + 1] - mesh.heUv[hb * 2 + 1]);
      if (du > UV_SEAM_TOLERANCE || dv > UV_SEAM_TOLERANCE) {
        return;
      }

      if (ra < rb) {
        parent[rb] = ra;
        if (minHe[rb] < minHe[ra]) minHe[ra] = minHe[rb];
      } else {
        parent[ra] = rb;
        if (minHe[ra] < minHe[rb]) minHe[rb] = minHe[ra];
      }
    };

    for (let i = 0; i < k; i++) {
      const h1 = corners[i];
      const t = mesh.heTwin[h1];
      if (t === -1) continue;

      // Do not merge across hard creases or material boundaries
      if (
        mesh.heCrease[h1] > HARD_CREASE_THRESHOLD ||
        mesh.heCrease[t] > HARD_CREASE_THRESHOLD
      ) {
        continue;
      }

      const h2 = nextHe(t);
      if (mesh.faceMaterial[faceOf(h1)] !== mesh.faceMaterial[faceOf(h2)]) {
        continue;
      }
      const j = localIndex.get(h2);
      if (j === undefined) continue;

      const du = Math.abs(mesh.heUv[h1 * 2] - mesh.heUv[h2 * 2]);
      const dv = Math.abs(mesh.heUv[h1 * 2 + 1] - mesh.heUv[h2 * 2 + 1]);
      if (du <= UV_SEAM_TOLERANCE && dv <= UV_SEAM_TOLERANCE) {
        union(i, j);
      }
    }

    const rootToRv = new Map<number, number>();
    for (let i = 0; i < k; i++) {
      const root = find(i);
      let rv = rootToRv.get(root);
      if (rv === undefined) {
        rv = renderToMeshVertList.length;
        rootToRv.set(root, rv);
        renderToMeshVertList.push(v);
        renderToHeList.push(minHe[root]);
      }
      heToRenderVert[corners[i]] = rv;
    }
  }

  return {
    renderVertCount: renderToMeshVertList.length,
    renderToMeshVert: new Uint32Array(renderToMeshVertList),
    renderToHe: new Uint32Array(renderToHeList),
    heToRenderVert,
  };
}
