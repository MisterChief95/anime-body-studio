import type { MutableVec, VecLike } from './vec.ts';

const DQ_EPS = Math.fround(1e-12);
const SLERP_DOT_THRESHOLD = Math.fround(0.9995);

// ============================================================================
// Quaternion [x, y, z, w]
// ============================================================================

export function quatIdentity(out?: Float32Array): Float32Array {
  const q = out ?? new Float32Array(4);
  q[0] = 0;
  q[1] = 0;
  q[2] = 0;
  q[3] = 1;
  return q;
}

export function quatFromAxisAngle(
  axis: VecLike,
  angleRad: number,
  out?: Float32Array,
): Float32Array {
  const q = out ?? new Float32Array(4);
  const len = Math.hypot(axis[0], axis[1], axis[2]);
  if (len <= DQ_EPS) {
    q[0] = 0;
    q[1] = 0;
    q[2] = 0;
    q[3] = 1;
    return q;
  }
  const half = angleRad * 0.5;
  const s = Math.sin(half) / len;
  q[0] = axis[0] * s;
  q[1] = axis[1] * s;
  q[2] = axis[2] * s;
  q[3] = Math.cos(half);
  return q;
}

export function quatMultiply(
  a: VecLike,
  b: VecLike,
  out?: Float32Array,
): Float32Array {
  const q = out ?? new Float32Array(4);
  const ax = a[0], ay = a[1], az = a[2], aw = a[3];
  const bx = b[0], by = b[1], bz = b[2], bw = b[3];

  q[0] = aw * bx + ax * bw + ay * bz - az * by;
  q[1] = aw * by - ax * bz + ay * bw + az * bx;
  q[2] = aw * bz + ax * by - ay * bx + az * bw;
  q[3] = aw * bw - ax * bx - ay * by - az * bz;
  return q;
}

export function quatNormalize(a: VecLike, out?: Float32Array): Float32Array {
  const q = out ?? new Float32Array(4);
  const len = Math.hypot(a[0], a[1], a[2], a[3]);
  if (len > DQ_EPS) {
    const inv = 1 / len;
    q[0] = a[0] * inv;
    q[1] = a[1] * inv;
    q[2] = a[2] * inv;
    q[3] = a[3] * inv;
  } else {
    q[0] = 0;
    q[1] = 0;
    q[2] = 0;
    q[3] = 1;
  }
  return q;
}

export function quatConjugate(a: VecLike, out?: Float32Array): Float32Array {
  const q = out ?? new Float32Array(4);
  q[0] = -a[0];
  q[1] = -a[1];
  q[2] = -a[2];
  q[3] = a[3];
  return q;
}

export function quatSlerp(
  a: VecLike,
  b: VecLike,
  t: number,
  out?: Float32Array,
): Float32Array {
  const q = out ?? new Float32Array(4);

  let ax = a[0], ay = a[1], az = a[2], aw = a[3];
  const aLen = Math.hypot(ax, ay, az, aw);
  if (aLen > DQ_EPS) {
    const inv = 1 / aLen;
    ax *= inv; ay *= inv; az *= inv; aw *= inv;
  } else {
    ax = 0; ay = 0; az = 0; aw = 1;
  }

  let bx = b[0], by = b[1], bz = b[2], bw = b[3];
  const bLen = Math.hypot(bx, by, bz, bw);
  if (bLen > DQ_EPS) {
    const inv = 1 / bLen;
    bx *= inv; by *= inv; bz *= inv; bw *= inv;
  } else {
    bx = 0; by = 0; bz = 0; bw = 1;
  }

  let dot = ax * bx + ay * by + az * bz + aw * bw;
  if (dot < 0) {
    dot = -dot;
    bx = -bx;
    by = -by;
    bz = -bz;
    bw = -bw;
  }

  if (dot > SLERP_DOT_THRESHOLD) {
    q[0] = ax + (bx - ax) * t;
    q[1] = ay + (by - ay) * t;
    q[2] = az + (bz - az) * t;
    q[3] = aw + (bw - aw) * t;
    return quatNormalize(q, q);
  }

  const clampedDot = Math.min(1, Math.max(-1, dot));
  const theta0 = Math.acos(clampedDot);
  const sinTheta0 = Math.sin(theta0);
  const theta = theta0 * t;
  const sinTheta = Math.sin(theta);

  const s0 = Math.cos(theta) - (clampedDot * sinTheta) / sinTheta0;
  const s1 = sinTheta / sinTheta0;

  q[0] = s0 * ax + s1 * bx;
  q[1] = s0 * ay + s1 * by;
  q[2] = s0 * az + s1 * bz;
  q[3] = s0 * aw + s1 * bw;
  return q;
}

export function quatRotateVec3(
  q: VecLike,
  v: VecLike,
  out?: MutableVec,
): Float32Array {
  // Assumes q is unit quaternion (or normalizes defensively)
  let qx = q[0], qy = q[1], qz = q[2], qw = q[3];
  const qLen = Math.hypot(qx, qy, qz, qw);
  if (qLen > DQ_EPS) {
    const inv = 1 / qLen;
    qx *= inv; qy *= inv; qz *= inv; qw *= inv;
  } else {
    qx = 0; qy = 0; qz = 0; qw = 1;
  }

  const vx = v[0], vy = v[1], vz = v[2];
  // t = 2 * cross(q.xyz, v)
  const tx = 2 * (qy * vz - qz * vy);
  const ty = 2 * (qz * vx - qx * vz);
  const tz = 2 * (qx * vy - qy * vx);

  // v' = v + qw * t + cross(q.xyz, t)
  const rx = vx + qw * tx + (qy * tz - qz * ty);
  const ry = vy + qw * ty + (qz * tx - qx * tz);
  const rz = vz + qw * tz + (qx * ty - qy * tx);

  if (out) {
    out[0] = rx;
    out[1] = ry;
    out[2] = rz;
    return out instanceof Float32Array ? out : new Float32Array([rx, ry, rz]);
  }
  return new Float32Array([rx, ry, rz]);
}

// ============================================================================
// Rigid Dual Quaternion [rx, ry, rz, rw, dx, dy, dz, dw]
// ============================================================================

export function dqFromRotTrans(
  rot: VecLike,
  trans: VecLike,
  out?: Float32Array,
): Float32Array {
  const dq = out ?? new Float32Array(8);

  let rx = rot[0], ry = rot[1], rz = rot[2], rw = rot[3];
  const rLen = Math.hypot(rx, ry, rz, rw);
  if (rLen > DQ_EPS) {
    const inv = 1 / rLen;
    rx *= inv; ry *= inv; rz *= inv; rw *= inv;
  } else {
    rx = 0; ry = 0; rz = 0; rw = 1;
  }

  const tx = trans[0], ty = trans[1], tz = trans[2];

  dq[0] = rx;
  dq[1] = ry;
  dq[2] = rz;
  dq[3] = rw;

  // qd = 0.5 * (tx, ty, tz, 0) * qr
  dq[4] = 0.5 * (tx * rw + ty * rz - tz * ry);
  dq[5] = 0.5 * (-tx * rz + ty * rw + tz * rx);
  dq[6] = 0.5 * (tx * ry - ty * rx + tz * rw);
  dq[7] = 0.5 * (-tx * rx - ty * ry - tz * rz);

  return dq;
}

export function dqNormalize(dq: VecLike, out?: Float32Array): Float32Array {
  const res = out ?? new Float32Array(8);
  const rx = dq[0], ry = dq[1], rz = dq[2], rw = dq[3];
  const rLen = Math.hypot(rx, ry, rz, rw);
  if (rLen <= DQ_EPS) {
    res[0] = 0; res[1] = 0; res[2] = 0; res[3] = 1;
    res[4] = 0; res[5] = 0; res[6] = 0; res[7] = 0;
    return res;
  }
  const inv = 1 / rLen;
  const nrx = rx * inv;
  const nry = ry * inv;
  const nrz = rz * inv;
  const nrw = rw * inv;

  let ndx = dq[4] * inv;
  let ndy = dq[5] * inv;
  let ndz = dq[6] * inv;
  let ndw = dq[7] * inv;

  // Enforce Plucker orthogonality dot(qr, qd) = 0 for strictly rigid DQs
  const dot = nrx * ndx + nry * ndy + nrz * ndz + nrw * ndw;
  ndx -= dot * nrx;
  ndy -= dot * nry;
  ndz -= dot * nrz;
  ndw -= dot * nrw;

  res[0] = nrx;
  res[1] = nry;
  res[2] = nrz;
  res[3] = nrw;
  res[4] = ndx;
  res[5] = ndy;
  res[6] = ndz;
  res[7] = ndw;
  return res;
}

/**
 * Blends 4 rigid dual quaternions from a packed palette (jointCount * 8)
 * with hemisphere shortest-path alignment and unit rigid normalization.
 */
export function blendDqs4(
  dqPalette: Float32Array,
  boneIndices: ArrayLike<number>,
  boneWeights: ArrayLike<number>,
  vertIndex = 0,
  out?: Float32Array,
): Float32Array {
  const res = out ?? new Float32Array(8);
  const vOff = vertIndex * 4;

  let sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0;
  let sum4 = 0, sum5 = 0, sum6 = 0, sum7 = 0;

  let ref0 = 0, ref1 = 0, ref2 = 0, ref3 = 1;
  let hasRef = false;

  for (let i = 0; i < 4; i++) {
    const w = boneWeights[vOff + i];
    if (w <= 0) continue;

    const dOff = boneIndices[vOff + i] * 8;
    const r0 = dqPalette[dOff];
    const r1 = dqPalette[dOff + 1];
    const r2 = dqPalette[dOff + 2];
    const r3 = dqPalette[dOff + 3];

    let signedW = w;
    if (!hasRef) {
      ref0 = r0;
      ref1 = r1;
      ref2 = r2;
      ref3 = r3;
      hasRef = true;
    } else if (ref0 * r0 + ref1 * r1 + ref2 * r2 + ref3 * r3 < 0) {
      signedW = -w;
    }

    sum0 += r0 * signedW;
    sum1 += r1 * signedW;
    sum2 += r2 * signedW;
    sum3 += r3 * signedW;
    sum4 += dqPalette[dOff + 4] * signedW;
    sum5 += dqPalette[dOff + 5] * signedW;
    sum6 += dqPalette[dOff + 6] * signedW;
    sum7 += dqPalette[dOff + 7] * signedW;
  }

  if (!hasRef) {
    res[0] = 0; res[1] = 0; res[2] = 0; res[3] = 1;
    res[4] = 0; res[5] = 0; res[6] = 0; res[7] = 0;
    return res;
  }

  res[0] = sum0; res[1] = sum1; res[2] = sum2; res[3] = sum3;
  res[4] = sum4; res[5] = sum5; res[6] = sum6; res[7] = sum7;
  return dqNormalize(res, res);
}

/**
 * Transforms a 3D point by a rigid dual quaternion [rx, ry, rz, rw, dx, dy, dz, dw].
 */
export function transformPointDqs(
  dq: VecLike,
  v: VecLike,
  out?: MutableVec,
): Float32Array {
  // Normalize defensively
  let rx = dq[0], ry = dq[1], rz = dq[2], rw = dq[3];
  let dx = dq[4], dy = dq[5], dz = dq[6], dw = dq[7];

  const rLen = Math.hypot(rx, ry, rz, rw);
  if (rLen > DQ_EPS) {
    const inv = 1 / rLen;
    rx *= inv; ry *= inv; rz *= inv; rw *= inv;
    dx *= inv; dy *= inv; dz *= inv; dw *= inv;
  } else {
    rx = 0; ry = 0; rz = 0; rw = 1;
    dx = 0; dy = 0; dz = 0; dw = 0;
  }

  const vx = v[0], vy = v[1], vz = v[2];
  // Rotate v by qr
  const crx = 2 * (ry * vz - rz * vy);
  const cry = 2 * (rz * vx - rx * vz);
  const crz = 2 * (rx * vy - ry * vx);

  const rotX = vx + rw * crx + (ry * crz - rz * cry);
  const rotY = vy + rw * cry + (rz * crx - rx * crz);
  const rotZ = vz + rw * crz + (rx * cry - ry * crx);

  // Recover translation t = 2 * qd * qr^*
  const tx = 2 * (-dw * rx + dx * rw - dy * rz + dz * ry);
  const ty = 2 * (-dw * ry + dx * rz + dy * rw - dz * rx);
  const tz = 2 * (-dw * rz - dx * ry + dy * rx + dz * rw);

  const px = rotX + tx;
  const py = rotY + ty;
  const pz = rotZ + tz;

  if (out) {
    out[0] = px;
    out[1] = py;
    out[2] = pz;
    return out instanceof Float32Array ? out : new Float32Array([px, py, pz]);
  }
  return new Float32Array([px, py, pz]);
}
