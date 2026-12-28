import {
  VertFlag,
  type QuadMesh,
  type SparseSculptDelta,
} from '../types.ts';
import { computeVertexNormals } from './Normals.ts';

export interface SymmetryCheckResult {
  ok: boolean;
  maxError: number;
  worstVert: number;
}

/**
 * Strictly clamps every centerline vertex (`mirrorVert[v] === v` or `VertFlag.Centerline`)
 * onto the `x = 0` plane.
 */
export function clampCenterline(mesh: QuadMesh): void {
  for (let v = 0; v < mesh.vertCount; v++) {
    if (mesh.mirrorVert[v] === v || (mesh.vertFlags[v] & VertFlag.Centerline) !== 0) {
      mesh.pos[v * 3] = 0;
    }
  }
}

/**
 * Symmetrizes `mesh.pos` across `mesh.mirrorVert` (`x > 0` = Left, `x < 0` = Right),
 * strictly clamps centerline to `x = 0`, and recomputes vertex normals.
 */
export function symmetrizePositions(
  mesh: QuadMesh,
  direction: 'LtoR' | 'RtoL' | 'average',
): void {
  const visited = new Uint8Array(mesh.vertCount);

  for (let v = 0; v < mesh.vertCount; v++) {
    if (visited[v]) continue;
    const mv = mesh.mirrorVert[v];
    if (mv === v || (mesh.vertFlags[v] & VertFlag.Centerline) !== 0) {
      mesh.pos[v * 3] = 0;
      visited[v] = 1;
      continue;
    }
    if (mv < 0) {
      visited[v] = 1;
      continue;
    }

    const vo = v * 3;
    const mo = mv * 3;
    const vIsLeft = mesh.pos[vo] >= mesh.pos[mo];
    const lOff = vIsLeft ? vo : mo;
    const rOff = vIsLeft ? mo : vo;

    if (direction === 'LtoR') {
      const lx = Math.max(0, mesh.pos[lOff]);
      mesh.pos[lOff] = lx;
      mesh.pos[rOff] = -lx;
      mesh.pos[rOff + 1] = mesh.pos[lOff + 1];
      mesh.pos[rOff + 2] = mesh.pos[lOff + 2];
    } else if (direction === 'RtoL') {
      const rx = Math.min(0, mesh.pos[rOff]);
      mesh.pos[rOff] = rx;
      mesh.pos[lOff] = -rx;
      mesh.pos[lOff + 1] = mesh.pos[rOff + 1];
      mesh.pos[lOff + 2] = mesh.pos[rOff + 2];
    } else {
      const avgX = 0.5 * (Math.abs(mesh.pos[lOff]) + Math.abs(mesh.pos[rOff]));
      const avgY = 0.5 * (mesh.pos[lOff + 1] + mesh.pos[rOff + 1]);
      const avgZ = 0.5 * (mesh.pos[lOff + 2] + mesh.pos[rOff + 2]);
      mesh.pos[lOff] = avgX;
      mesh.pos[lOff + 1] = avgY;
      mesh.pos[lOff + 2] = avgZ;
      mesh.pos[rOff] = -avgX;
      mesh.pos[rOff + 1] = avgY;
      mesh.pos[rOff + 2] = avgZ;
    }

    visited[v] = 1;
    visited[mv] = 1;
  }

  clampCenterline(mesh);
  computeVertexNormals(mesh);
}

/**
 * Mirrors sparse per-vertex sculpt deltas across `mesh.mirrorVert` (`[-dx, dy, dz]`)
 * with single-application centerline handling (`dx = 0`).
 */
export function symmetrizeSculptDeltas(
  mesh: QuadMesh,
  deltas: readonly SparseSculptDelta[],
  direction: 'LtoR' | 'RtoL',
): SparseSculptDelta[] {
  const map = new Map<number, [number, number, number]>();
  for (const [v, dx, dy, dz] of deltas) {
    if (v < 0 || v >= mesh.vertCount) continue;
    map.set(v, [dx, dy, dz]);
  }

  const out = new Map<number, [number, number, number]>();
  for (let v = 0; v < mesh.vertCount; v++) {
    const mv = mesh.mirrorVert[v];
    const isCenter = mv === v || (mesh.vertFlags[v] & VertFlag.Centerline) !== 0;
    if (isCenter) {
      const d = map.get(v);
      if (d && (Math.abs(d[1]) >= 1e-6 || Math.abs(d[2]) >= 1e-6)) {
        out.set(v, [0, d[1], d[2]]);
      }
      continue;
    }

    const isLeft = mesh.pos[v * 3] > 0;
    if ((direction === 'LtoR' && isLeft) || (direction === 'RtoL' && !isLeft)) {
      const d = map.get(v);
      if (d && Math.hypot(d[0], d[1], d[2]) >= 1e-6) {
        out.set(v, [d[0], d[1], d[2]]);
        if (mv >= 0) {
          out.set(mv, [-d[0], d[1], d[2]]);
        }
      }
    }
  }

  const result: SparseSculptDelta[] = [];
  for (const [v, [dx, dy, dz]] of out.entries()) {
    result.push([v, Math.fround(dx), Math.fround(dy), Math.fround(dz)]);
  }
  result.sort((a, b) => a[0] - b[0]);
  return result;
}

/**
 * Verifies centerline `x = 0` and exact X-reflection across all matched `mirrorVert` pairs.
 */
export function verifyMeshSymmetry(
  mesh: QuadMesh,
  eps = Math.fround(1e-4),
): SymmetryCheckResult {
  let maxError = 0;
  let worstVert = -1;

  for (let v = 0; v < mesh.vertCount; v++) {
    const mv = mesh.mirrorVert[v];
    const vo = v * 3;
    if (mv === v || (mesh.vertFlags[v] & VertFlag.Centerline) !== 0) {
      const err = Math.abs(mesh.pos[vo]);
      if (err > maxError) {
        maxError = err;
        worstVert = v;
      }
      continue;
    }
    if (mv < 0 || mv < v) continue;

    const mo = mv * 3;
    const ex = Math.abs(mesh.pos[vo] + mesh.pos[mo]);
    const ey = Math.abs(mesh.pos[vo + 1] - mesh.pos[mo + 1]);
    const ez = Math.abs(mesh.pos[vo + 2] - mesh.pos[mo + 2]);
    const err = Math.max(ex, ey, ez);
    if (err > maxError) {
      maxError = err;
      worstVert = v;
    }
  }

  return {
    ok: maxError <= eps,
    maxError,
    worstVert,
  };
}
