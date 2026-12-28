import type { Vec3Tuple } from '../types.ts';

const EPS = Math.fround(1e-8);

export interface BishopFrame {
  pos: Vec3Tuple;
  tangent: Vec3Tuple;
  normal: Vec3Tuple;
  binormal: Vec3Tuple;
  t: number;
}

function vSub(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function vDot(a: Vec3Tuple, b: Vec3Tuple): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function vCross(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function vNorm(v: Vec3Tuple, fallback: Vec3Tuple = [0, 1, 0]): Vec3Tuple {
  const len = Math.hypot(v[0], v[1], v[2]);
  if (len <= EPS) return [fallback[0], fallback[1], fallback[2]];
  const inv = 1 / len;
  return [v[0] * inv, v[1] * inv, v[2] * inv];
}

function rotateAroundAxis(v: Vec3Tuple, axis: Vec3Tuple, angle: number): Vec3Tuple {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const axv = vCross(axis, v);
  const ad = vDot(axis, v);
  return [
    v[0] * c + axv[0] * s + axis[0] * ad * (1 - c),
    v[1] * c + axv[1] * s + axis[1] * ad * (1 - c),
    v[2] * c + axv[2] * s + axis[2] * ad * (1 - c),
  ];
}

/**
 * Evaluates a smooth Catmull-Rom spline through `controlPoints` using endpoint
 * clamping, returning `segments + 1` evenly-parameterized 3D points.
 */
export function sampleCatmullRom(
  controlPoints: readonly Vec3Tuple[],
  segments: number,
): Vec3Tuple[] {
  const n = controlPoints.length;
  if (n === 0) return [];
  if (n === 1 || segments <= 0) {
    return [[controlPoints[0][0], controlPoints[0][1], controlPoints[0][2]]];
  }
  if (n === 2) {
    const out: Vec3Tuple[] = [];
    for (let i = 0; i <= segments; i++) {
      const t = i / segments;
      out.push([
        controlPoints[0][0] + (controlPoints[1][0] - controlPoints[0][0]) * t,
        controlPoints[0][1] + (controlPoints[1][1] - controlPoints[0][1]) * t,
        controlPoints[0][2] + (controlPoints[1][2] - controlPoints[0][2]) * t,
      ]);
    }
    return out;
  }

  const maxSpan = n - 1;
  const out: Vec3Tuple[] = [];
  for (let i = 0; i <= segments; i++) {
    const u = (i / segments) * maxSpan;
    const span = Math.min(maxSpan - 1, Math.floor(u));
    const t = u - span;
    const t2 = t * t;
    const t3 = t2 * t;

    const p0 = controlPoints[Math.max(0, span - 1)];
    const p1 = controlPoints[span];
    const p2 = controlPoints[Math.min(n - 1, span + 1)];
    const p3 = controlPoints[Math.min(n - 1, span + 2)];

    const x =
      0.5 *
      (2 * p1[0] +
        (-p0[0] + p2[0]) * t +
        (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 +
        (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3);
    const y =
      0.5 *
      (2 * p1[1] +
        (-p0[1] + p2[1]) * t +
        (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 +
        (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3);
    const z =
      0.5 *
      (2 * p1[2] +
        (-p0[2] + p2[2]) * t +
        (2 * p0[2] - 5 * p1[2] + 4 * p2[2] - p3[2]) * t2 +
        (-p0[2] + 3 * p1[2] - 3 * p2[2] + p3[2]) * t3);

    out.push([x, y, z]);
  }
  return out;
}

/**
 * Builds twist-free Bishop (rotation-minimizing / parallel-transport) orthonormal
 * frames along a sampled 3D curve. Zero gimbal flips over vertical arches.
 */
export function buildBishopFrames(
  points: readonly Vec3Tuple[],
  initialNormalHint: Vec3Tuple = [0, 0, 1],
): BishopFrame[] {
  const count = points.length;
  if (count === 0) return [];
  if (count === 1) {
    const tangent: Vec3Tuple = [0, -1, 0];
    let n = vNorm(initialNormalHint, [0, 0, 1]);
    const dt = vDot(n, tangent);
    n = vNorm([n[0] - tangent[0] * dt, n[1] - tangent[1] * dt, n[2] - tangent[2] * dt], [0, 0, 1]);
    const binormal = vNorm(vCross(tangent, n), [1, 0, 0]);
    return [{ pos: [points[0][0], points[0][1], points[0][2]], tangent, normal: n, binormal, t: 0 }];
  }

  const tangents: Vec3Tuple[] = new Array(count);
  for (let i = 0; i < count; i++) {
    const prev = points[Math.max(0, i - 1)];
    const next = points[Math.min(count - 1, i + 1)];
    tangents[i] = vNorm(vSub(next, prev), [0, -1, 0]);
  }

  const frames: BishopFrame[] = new Array(count);

  // Initial orthonormal frame using Gram-Schmidt on initialNormalHint
  const t0 = tangents[0];
  let hint = vNorm(initialNormalHint, [0, 0, 1]);
  if (Math.abs(vDot(hint, t0)) > 0.96) {
    hint = Math.abs(t0[0]) < 0.9 ? [1, 0, 0] : [0, 0, 1];
  }
  const d0 = vDot(hint, t0);
  const n0 = vNorm([hint[0] - t0[0] * d0, hint[1] - t0[1] * d0, hint[2] - t0[2] * d0], [0, 0, 1]);
  const b0 = vNorm(vCross(t0, n0), [1, 0, 0]);

  frames[0] = {
    pos: [points[0][0], points[0][1], points[0][2]],
    tangent: t0,
    normal: n0,
    binormal: b0,
    t: 0,
  };

  for (let i = 1; i < count; i++) {
    const tPrev = frames[i - 1].tangent;
    const tCurr = tangents[i];
    let nCurr = frames[i - 1].normal;

    const axisRaw = vCross(tPrev, tCurr);
    const axisLen = Math.hypot(axisRaw[0], axisRaw[1], axisRaw[2]);
    const cosA = Math.min(1, Math.max(-1, vDot(tPrev, tCurr)));

    if (axisLen > 1e-6) {
      const axis: Vec3Tuple = [axisRaw[0] / axisLen, axisRaw[1] / axisLen, axisRaw[2] / axisLen];
      const angle = Math.acos(cosA);
      nCurr = rotateAroundAxis(nCurr, axis, angle);
    }

    // Re-orthogonalize against tCurr to eliminate numerical drift
    const proj = vDot(nCurr, tCurr);
    nCurr = vNorm(
      [nCurr[0] - tCurr[0] * proj, nCurr[1] - tCurr[1] * proj, nCurr[2] - tCurr[2] * proj],
      frames[i - 1].normal,
    );
    const bCurr = vNorm(vCross(tCurr, nCurr), frames[i - 1].binormal);

    frames[i] = {
      pos: [points[i][0], points[i][1], points[i][2]],
      tangent: tCurr,
      normal: nCurr,
      binormal: bCurr,
      t: i / (count - 1),
    };
  }

  return frames;
}
