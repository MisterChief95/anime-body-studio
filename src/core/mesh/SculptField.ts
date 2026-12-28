import {
  VertFlag,
  type QuadMesh,
  type SculptBrushMode,
  type SculptParams,
  type SparseSculptDelta,
  type Vec3Tuple,
} from '../types.ts';
import { computeVertexNormals } from './Normals.ts';
import { nextHe } from './QuadMesh.ts';
import { clampCenterline, symmetrizePositions } from './Symmetry.ts';

const DELTA_EPS = Math.fround(1e-6);

export interface SculptStrokeInput {
  center: Vec3Tuple;
  direction: Vec3Tuple;
  radius: number;
  strength: number;
  mode: SculptBrushMode;
  mirrorX: boolean;
}

function buildOneRingNeighbors(mesh: QuadMesh): number[][] {
  const adj: Set<number>[] = Array.from({ length: mesh.vertCount }, () => new Set<number>());
  for (let f = 0; f < mesh.faceCount; f++) {
    const b = f * 4;
    for (let s = 0; s < 4; s++) {
      const h = b + s;
      const u = mesh.heVert[h];
      const v = mesh.heVert[nextHe(h)];
      adj[u].add(v);
      adj[v].add(u);
    }
  }
  return adj.map((s) => Array.from(s));
}

function smoothFalloff(dist: number, radius: number): number {
  if (radius <= 1e-6 || dist >= radius) return 0;
  const u = dist / radius;
  const t = 1 - u * u;
  return t * t;
}

/**
 * Applies a single local per-vertex sculpt brush stroke onto sparse deltas.
 * Centerline vertices (`mirrorVert[v] === v`) are stamped strictly ONCE with `dx = 0`.
 */
export function applySculptBrushStroke(
  mesh: QuadMesh,
  currentDeltas: readonly SparseSculptDelta[],
  stroke: SculptStrokeInput,
): SparseSculptDelta[] {
  const map = new Map<number, [number, number, number]>();
  for (const [v, dx, dy, dz] of currentDeltas) {
    if (v >= 0 && v < mesh.vertCount) {
      map.set(v, [dx, dy, dz]);
    }
  }

  const dLen = Math.hypot(stroke.direction[0], stroke.direction[1], stroke.direction[2]) || 1;
  const dirX = stroke.direction[0] / dLen;
  const dirY = stroke.direction[1] / dLen;
  const dirZ = stroke.direction[2] / dLen;

  const neighbors = stroke.mode === 'smooth' ? buildOneRingNeighbors(mesh) : null;

  const applyPass = (
    cx: number,
    cy: number,
    cz: number,
    dxDir: number,
    dyDir: number,
    dzDir: number,
    skipCenterline: boolean,
  ): void => {
    for (let v = 0; v < mesh.vertCount; v++) {
      const mv = mesh.mirrorVert[v];
      const isCenter = mv === v || (mesh.vertFlags[v] & VertFlag.Centerline) !== 0;
      if (isCenter && skipCenterline) continue;

      const o = v * 3;
      const px = mesh.pos[o];
      const py = mesh.pos[o + 1];
      const pz = mesh.pos[o + 2];
      const d = Math.hypot(px - cx, py - cy, pz - cz);
      const w = smoothFalloff(d, stroke.radius);
      if (w <= 0) continue;

      let addX = 0;
      let addY = 0;
      let addZ = 0;

      switch (stroke.mode) {
        case 'inflate': {
          addX = mesh.normal[o] * w * stroke.strength;
          addY = mesh.normal[o + 1] * w * stroke.strength;
          addZ = mesh.normal[o + 2] * w * stroke.strength;
          break;
        }
        case 'grab': {
          addX = dxDir * w * stroke.strength;
          addY = dyDir * w * stroke.strength;
          addZ = dzDir * w * stroke.strength;
          break;
        }
        case 'smooth': {
          const ring = neighbors![v];
          if (ring.length > 0) {
            let ax = 0;
            let ay = 0;
            let az = 0;
            for (const n of ring) {
              ax += mesh.pos[n * 3];
              ay += mesh.pos[n * 3 + 1];
              az += mesh.pos[n * 3 + 2];
            }
            const inv = 1 / ring.length;
            const pull = Math.min(1, Math.max(0, w * Math.abs(stroke.strength) * 10));
            addX = (ax * inv - px) * pull;
            addY = (ay * inv - py) * pull;
            addZ = (az * inv - pz) * pull;
          }
          break;
        }
        case 'flatten': {
          const signedDist =
            (px - cx) * dxDir +
            (py - cy) * dyDir +
            (pz - cz) * dzDir;
          const factor = -signedDist * Math.min(1, w * Math.abs(stroke.strength) * 12);
          addX = dxDir * factor;
          addY = dyDir * factor;
          addZ = dzDir * factor;
          break;
        }
      }

      if (isCenter) {
        addX = 0;
      }

      const prev = map.get(v) ?? [0, 0, 0];
      map.set(v, [prev[0] + addX, prev[1] + addY, prev[2] + addZ]);
    }
  };

  applyPass(stroke.center[0], stroke.center[1], stroke.center[2], dirX, dirY, dirZ, false);
  if (stroke.mirrorX) {
    applyPass(-stroke.center[0], stroke.center[1], stroke.center[2], -dirX, dirY, dirZ, true);
  }

  const out: SparseSculptDelta[] = [];
  for (const [v, [dx, dy, dz]] of map.entries()) {
    if (Math.hypot(dx, dy, dz) < DELTA_EPS) continue;
    out.push([v, Math.fround(dx), Math.fround(dy), Math.fround(dz)]);
  }
  out.sort((a, b) => a[0] - b[0]);
  return out;
}

/**
 * Applies stored sparse per-vertex sculpt displacements onto `mesh.pos`,
 * clamps centerline `x = 0`, optionally enforces symmetry, and recomputes normals.
 */
export function applySculptField(
  mesh: QuadMesh,
  sculpt: SculptParams,
  mirrorBody = true,
): void {
  if (sculpt.deltas.length === 0) {
    return;
  }

  for (const [v, dx, dy, dz] of sculpt.deltas) {
    if (v < 0 || v >= mesh.vertCount) continue;
    const o = v * 3;
    const isCenter =
      mesh.mirrorVert[v] === v || (mesh.vertFlags[v] & VertFlag.Centerline) !== 0;
    mesh.pos[o] = isCenter ? 0 : Math.fround(mesh.pos[o] + dx);
    mesh.pos[o + 1] = Math.fround(mesh.pos[o + 1] + dy);
    mesh.pos[o + 2] = Math.fround(mesh.pos[o + 2] + dz);
  }

  clampCenterline(mesh);
  if (mirrorBody) {
    symmetrizePositions(mesh, 'average');
  } else {
    computeVertexNormals(mesh);
  }
}
