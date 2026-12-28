import type { QuadMesh, RenderVertexTable } from '../types.ts';
import { faceOf, slotOf } from './QuadMesh.ts';

const DIAG_TIE_EPS = Math.fround(1e-5);

/**
 * Picks each quad's diagonal (0 => 0-2, 1 => 1-3): shortest / least-creased, mirrored
 * identically across `mirrorBaseHe` so left/right silhouettes match.
 */
export function chooseQuadDiagonals(mesh: QuadMesh): Uint8Array {
  const { faceCount, pos, heVert, heCrease, mirrorBaseHe } = mesh;
  const choices = new Uint8Array(faceCount);
  const hasMirrorMap = mirrorBaseHe.length >= faceCount * 4;

  for (let f = 0; f < faceCount; f++) {
    const h0 = f * 4;
    const h1 = h0 + 1;
    const h2 = h0 + 2;
    const h3 = h0 + 3;

    let choice = 0;
    let mirroredFromPartner = false;

    if (hasMirrorMap) {
      const mh0 = mirrorBaseHe[h0];
      const mh1 = mirrorBaseHe[h1];
      const mh2 = mirrorBaseHe[h2];
      const mh3 = mirrorBaseHe[h3];
      if (mh0 >= 0 && mh1 >= 0 && mh2 >= 0 && mh3 >= 0) {
        const mf = faceOf(mh0);
        if (
          mf < f &&
          faceOf(mh1) === mf &&
          faceOf(mh2) === mf &&
          faceOf(mh3) === mf
        ) {
          // Flip diagonal parity if mh3 maps to an odd slot in mf
          choice = choices[mf] ^ (slotOf(mh3) & 1);
          mirroredFromPartner = true;
        }
      }
    }

    if (!mirroredFromPartner) {
      const v0 = heVert[h0] * 3;
      const v1 = heVert[h1] * 3;
      const v2 = heVert[h2] * 3;
      const v3 = heVert[h3] * 3;

      const len02 = Math.hypot(
        pos[v2] - pos[v0],
        pos[v2 + 1] - pos[v0 + 1],
        pos[v2 + 2] - pos[v0 + 2],
      );
      const len13 = Math.hypot(
        pos[v3] - pos[v1],
        pos[v3 + 1] - pos[v1 + 1],
        pos[v3 + 2] - pos[v1 + 2],
      );

      if (Math.abs(len02 - len13) > DIAG_TIE_EPS) {
        choice = len02 <= len13 ? 0 : 1;
      } else {
        // Tie-break by least-creased corner diagonal
        const c0 = Math.min(heCrease[h0], heCrease[h3]);
        const c2 = Math.min(heCrease[h1], heCrease[h2]);
        const c1 = Math.min(heCrease[h0], heCrease[h1]);
        const c3 = Math.min(heCrease[h2], heCrease[h3]);
        const crease02 = c0 + c2;
        const crease13 = c1 + c3;
        choice = crease02 <= crease13 ? 0 : 1;
      }
    }

    choices[f] = choice;
  }

  return choices;
}

/**
 * Deterministically triangulates an all-quad mesh using the shared RenderVertexTable,
 * with diagonals from `chooseQuadDiagonals`.
 */
export function triangulateQuadMesh(
  mesh: QuadMesh,
  table: RenderVertexTable,
): Uint32Array {
  const { faceCount } = mesh;
  const { heToRenderVert } = table;

  const indices = new Uint32Array(faceCount * 6);
  const choices = chooseQuadDiagonals(mesh);

  for (let f = 0; f < faceCount; f++) {
    const h0 = f * 4;
    const h1 = h0 + 1;
    const h2 = h0 + 2;
    const h3 = h0 + 3;

    const r0 = heToRenderVert[h0];
    const r1 = heToRenderVert[h1];
    const r2 = heToRenderVert[h2];
    const r3 = heToRenderVert[h3];

    const out = f * 6;
    if (choices[f] === 0) {
      indices[out] = r0;
      indices[out + 1] = r1;
      indices[out + 2] = r2;
      indices[out + 3] = r0;
      indices[out + 4] = r2;
      indices[out + 5] = r3;
    } else {
      indices[out] = r1;
      indices[out + 1] = r2;
      indices[out + 2] = r3;
      indices[out + 3] = r1;
      indices[out + 4] = r3;
      indices[out + 5] = r0;
    }
  }

  return indices;
}
