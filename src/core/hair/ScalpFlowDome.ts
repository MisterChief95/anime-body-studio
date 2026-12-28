import type { Vec3Tuple } from '../types.ts';
import type { HeadFaceBounds } from '../face/FaceMorphs.ts';

export interface ScalpAttractor {
  pos: Vec3Tuple;
  weight?: number;
}

export interface HairAppendTarget {
  addVert(
    pos: Vec3Tuple,
    u: number,
    v: number,
    outlineW: number,
    j0: number,
    w0: number,
    j1?: number,
    w1?: number,
  ): number;
  addQuad(a: number, b: number, c: number, d: number): void;
  addTri(a: number, b: number, c: number): void;
}

/**
 * Generates a pulled-back all-quad scalp dome with flow-aligned UVs and radial
 * tension ridges converging smoothly toward 1..N ponytail/twintail/bun attractors.
 * Leaves the front face uncovered and strictly clamps centerline `x = 0`.
 */
export function appendPulledBackScalpDome(
  target: HairAppendTarget,
  bounds: HeadFaceBounds,
  headJointIdx: number,
  scalpOffset: number,
  attractors: readonly ScalpAttractor[],
  tensionRidges: number,
): void {
  const rx = bounds.halfWidth * 1.03 + scalpOffset;
  const ry = bounds.height * 0.56 + scalpOffset;
  const rz = bounds.depth * 0.52 + scalpOffset;
  const cx = 0;
  const cy = bounds.centerY + bounds.height * 0.04;
  const cz = bounds.centerZ;

  const latSegs = 6;
  const lonSegs = 16; // Even for exact X-symmetry
  const grid: number[][] = [];

  for (let i = 0; i <= latSegs; i++) {
    const phiT = i / latSegs; // 0 = lower rim, 1 = crown ring
    const phi = -0.35 + phiT * 1.82; // Covers back/sides/top, stops below crown pole
    const cosPhi = Math.cos(phi);
    const sinPhi = Math.sin(phi);
    const row: number[] = [];

    for (let j = 0; j < lonSegs; j++) {
      const theta = (j / lonSegs) * Math.PI * 2; // 0 = +Z front, PI = -Z back
      const sinT = Math.sin(theta);
      const cosT = Math.cos(theta);

      // Push hairline higher on the front (+Z) so FaceMask and Eyes remain cleanly exposed
      const frontFactor = Math.max(0, cosT);
      const yLift = (1 - phiT) * frontFactor * bounds.height * 0.24;

      let px = cx + rx * cosPhi * sinT;
      let py = cy + ry * sinPhi + yLift;
      let pz = cz + rz * cosPhi * cosT;

      // Exact centerline clamp
      const isCenter = j === 0 || j === lonSegs / 2;
      if (isCenter) px = 0;

      // Outward surface normal
      let nx = sinT * cosPhi;
      let ny = sinPhi;
      let nz = cosT * cosPhi;
      const nLen = Math.hypot(nx, ny, nz) || 1;
      nx /= nLen;
      ny /= nLen;
      nz /= nLen;

      // Continuous branch-cut-free flow UV in [0, 1] (no wraparound seam on the dome)
      let flowU = 0.5 + 0.5 * sinT;
      let flowV = phiT;
      if (attractors.length > 0) {
        let bestDist = Infinity;
        let bestA = attractors[0].pos;
        for (const a of attractors) {
          const w = a.weight ?? 1.0;
          const d = Math.hypot(px - a.pos[0], py - a.pos[1], pz - a.pos[2]) / Math.max(1e-4, w);
          if (d < bestDist) {
            bestDist = d;
            bestA = a.pos;
          }
        }
        const fx = bestA[0] - px;
        const fy = bestA[1] - py;
        const fz = bestA[2] - pz;
        const maxD = Math.max(0.08, bounds.height * 1.15);
        flowV = Math.min(1, Math.max(0, 1 - bestDist / maxD));
        const fHoriz = Math.hypot(fx, fz + fy * 0.25) || 1;
        flowU = 0.5 + 0.5 * (fx / fHoriz);

        if (tensionRidges > 0) {
          const ridge =
            tensionRidges *
            0.0028 *
            Math.cos(flowU * 24 * Math.PI) *
            Math.sin(flowV * Math.PI);
          px += nx * ridge;
          py += ny * ridge;
          pz += nz * ridge;
          if (isCenter) px = 0;
        }
      }

      // Top-left UV origin: the hairline / far end of the flow sits at the bottom.
      row.push(target.addVert([px, py, pz], flowU, 1 - flowV, 0.85, headJointIdx, 1.0));
    }
    grid.push(row);
  }

  for (let i = 0; i < latSegs; i++) {
    const r0 = grid[i];
    const r1 = grid[i + 1];
    for (let j = 0; j < lonSegs; j++) {
      const jn = (j + 1) % lonSegs;
      target.addQuad(r0[j], r0[jn], r1[jn], r1[j]);
    }
  }

  // Close crown pole cleanly with an all-quad fan sharing a centerline apex vertex
  const top = grid[latSegs];
  const crownTop = target.addVert(
    [0, cy + ry, cz - rz * 0.06],
    0.5,
    0.0,
    0.85,
    headJointIdx,
    1.0,
  );
  for (let k = 0; k < lonSegs; k += 2) {
    const i0 = k;
    const i1 = (k + 1) % lonSegs;
    const i2 = (k + 2) % lonSegs;
    target.addQuad(top[i0], top[i1], top[i2], crownTop);
  }
}
