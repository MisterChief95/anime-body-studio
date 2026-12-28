import type { JointDef } from '../types.ts';
import type { MutableVec, VecLike } from './vec.ts';

const MAT4_EPS = Math.fround(1e-12);

export function mat4Identity(out?: Float32Array): Float32Array {
  const m = out ?? new Float32Array(16);
  m[0] = 1;
  m[1] = 0;
  m[2] = 0;
  m[3] = 0;
  m[4] = 0;
  m[5] = 1;
  m[6] = 0;
  m[7] = 0;
  m[8] = 0;
  m[9] = 0;
  m[10] = 1;
  m[11] = 0;
  m[12] = 0;
  m[13] = 0;
  m[14] = 0;
  m[15] = 1;
  return m;
}

export function mat4Clone(src: ArrayLike<number>, out?: Float32Array): Float32Array {
  const m = out ?? new Float32Array(16);
  for (let i = 0; i < 16; i++) {
    m[i] = src[i];
  }
  return m;
}

export function mat4FromTranslationRotationScale(
  translation: VecLike,
  rotation: VecLike,
  scale: VecLike,
  out?: Float32Array,
): Float32Array {
  const m = out ?? new Float32Array(16);

  // Normalize quaternion to guarantee pure rotation before scaling
  let qx = rotation[0];
  let qy = rotation[1];
  let qz = rotation[2];
  let qw = rotation[3];
  const qLen = Math.hypot(qx, qy, qz, qw);
  if (qLen > MAT4_EPS) {
    const inv = 1 / qLen;
    qx *= inv;
    qy *= inv;
    qz *= inv;
    qw *= inv;
  } else {
    qx = 0;
    qy = 0;
    qz = 0;
    qw = 1;
  }

  const x2 = qx + qx;
  const y2 = qy + qy;
  const z2 = qz + qz;
  const xx = qx * x2;
  const xy = qx * y2;
  const xz = qx * z2;
  const yy = qy * y2;
  const yz = qy * z2;
  const zz = qz * z2;
  const wx = qw * x2;
  const wy = qw * y2;
  const wz = qw * z2;

  const sx = scale[0];
  const sy = scale[1];
  const sz = scale[2];

  m[0] = (1 - (yy + zz)) * sx;
  m[1] = (xy + wz) * sx;
  m[2] = (xz - wy) * sx;
  m[3] = 0;

  m[4] = (xy - wz) * sy;
  m[5] = (1 - (xx + zz)) * sy;
  m[6] = (yz + wx) * sy;
  m[7] = 0;

  m[8] = (xz + wy) * sz;
  m[9] = (yz - wx) * sz;
  m[10] = (1 - (xx + yy)) * sz;
  m[11] = 0;

  m[12] = translation[0];
  m[13] = translation[1];
  m[14] = translation[2];
  m[15] = 1;

  return m;
}

export function mat4Multiply(
  a: ArrayLike<number>,
  b: ArrayLike<number>,
  out?: Float32Array,
): Float32Array {
  const m = out ?? new Float32Array(16);

  const a00 = a[0], a10 = a[1], a20 = a[2], a30 = a[3];
  const a01 = a[4], a11 = a[5], a21 = a[6], a31 = a[7];
  const a02 = a[8], a12 = a[9], a22 = a[10], a32 = a[11];
  const a03 = a[12], a13 = a[13], a23 = a[14], a33 = a[15];

  let b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
  m[0] = a00 * b0 + a01 * b1 + a02 * b2 + a03 * b3;
  m[1] = a10 * b0 + a11 * b1 + a12 * b2 + a13 * b3;
  m[2] = a20 * b0 + a21 * b1 + a22 * b2 + a23 * b3;
  m[3] = a30 * b0 + a31 * b1 + a32 * b2 + a33 * b3;

  b0 = b[4]; b1 = b[5]; b2 = b[6]; b3 = b[7];
  m[4] = a00 * b0 + a01 * b1 + a02 * b2 + a03 * b3;
  m[5] = a10 * b0 + a11 * b1 + a12 * b2 + a13 * b3;
  m[6] = a20 * b0 + a21 * b1 + a22 * b2 + a23 * b3;
  m[7] = a30 * b0 + a31 * b1 + a32 * b2 + a33 * b3;

  b0 = b[8]; b1 = b[9]; b2 = b[10]; b3 = b[11];
  m[8] = a00 * b0 + a01 * b1 + a02 * b2 + a03 * b3;
  m[9] = a10 * b0 + a11 * b1 + a12 * b2 + a13 * b3;
  m[10] = a20 * b0 + a21 * b1 + a22 * b2 + a23 * b3;
  m[11] = a30 * b0 + a31 * b1 + a32 * b2 + a33 * b3;

  b0 = b[12]; b1 = b[13]; b2 = b[14]; b3 = b[15];
  m[12] = a00 * b0 + a01 * b1 + a02 * b2 + a03 * b3;
  m[13] = a10 * b0 + a11 * b1 + a12 * b2 + a13 * b3;
  m[14] = a20 * b0 + a21 * b1 + a22 * b2 + a23 * b3;
  m[15] = a30 * b0 + a31 * b1 + a32 * b2 + a33 * b3;

  return m;
}

export function mat4Invert(a: ArrayLike<number>, out?: Float32Array): Float32Array | null {
  const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3];
  const a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
  const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11];
  const a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];

  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;

  const det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) <= MAT4_EPS) {
    return null;
  }

  const invDet = 1 / det;
  const m = out ?? new Float32Array(16);

  m[0] = (a11 * b11 - a12 * b10 + a13 * b09) * invDet;
  m[1] = (a02 * b10 - a01 * b11 - a03 * b09) * invDet;
  m[2] = (a31 * b05 - a32 * b04 + a33 * b03) * invDet;
  m[3] = (a22 * b04 - a21 * b05 - a23 * b03) * invDet;

  m[4] = (a12 * b08 - a10 * b11 - a13 * b07) * invDet;
  m[5] = (a00 * b11 - a02 * b08 + a03 * b07) * invDet;
  m[6] = (a32 * b02 - a30 * b05 - a33 * b01) * invDet;
  m[7] = (a20 * b05 - a22 * b02 + a23 * b01) * invDet;

  m[8] = (a10 * b10 - a11 * b08 + a13 * b06) * invDet;
  m[9] = (a01 * b08 - a00 * b10 - a03 * b06) * invDet;
  m[10] = (a30 * b04 - a31 * b02 + a33 * b00) * invDet;
  m[11] = (a21 * b02 - a20 * b04 - a23 * b00) * invDet;

  m[12] = (a11 * b07 - a10 * b09 - a12 * b06) * invDet;
  m[13] = (a00 * b09 - a01 * b07 + a02 * b06) * invDet;
  m[14] = (a31 * b01 - a30 * b03 - a32 * b00) * invDet;
  m[15] = (a20 * b03 - a21 * b01 + a22 * b00) * invDet;

  return m;
}

export function mat4TransformPoint(
  m: ArrayLike<number>,
  v: VecLike,
  out?: MutableVec,
): Float32Array {
  const x = v[0];
  const y = v[1];
  const z = v[2];
  const w = m[3] * x + m[7] * y + m[11] * z + m[15];
  const invW = Math.abs(w) > MAT4_EPS && w !== 1 ? 1 / w : 1;

  const rx = (m[0] * x + m[4] * y + m[8] * z + m[12]) * invW;
  const ry = (m[1] * x + m[5] * y + m[9] * z + m[13]) * invW;
  const rz = (m[2] * x + m[6] * y + m[10] * z + m[14]) * invW;

  if (out) {
    out[0] = rx;
    out[1] = ry;
    out[2] = rz;
    return out instanceof Float32Array ? out : new Float32Array([rx, ry, rz]);
  }
  return new Float32Array([rx, ry, rz]);
}

export function mat4TransformDirection(
  m: ArrayLike<number>,
  v: VecLike,
  out?: MutableVec,
): Float32Array {
  const x = v[0];
  const y = v[1];
  const z = v[2];

  const rx = m[0] * x + m[4] * y + m[8] * z;
  const ry = m[1] * x + m[5] * y + m[9] * z;
  const rz = m[2] * x + m[6] * y + m[10] * z;

  if (out) {
    out[0] = rx;
    out[1] = ry;
    out[2] = rz;
    return out instanceof Float32Array ? out : new Float32Array([rx, ry, rz]);
  }
  return new Float32Array([rx, ry, rz]);
}

const UNIT_SCALE: readonly [number, number, number] = [1, 1, 1];

/**
 * Composes packed column-major world matrices (joints.length * 16)
 * using strictly unit [1, 1, 1] local scales.
 */
export function composeWorldMatrices(
  joints: readonly JointDef[],
  outWorldMatrices?: Float32Array,
): Float32Array {
  const n = joints.length;
  const needed = n * 16;
  const world = outWorldMatrices && outWorldMatrices.length >= needed
    ? outWorldMatrices
    : new Float32Array(needed);

  const local = new Float32Array(16);
  const visited = new Uint8Array(n); // 0 = unvisited, 1 = visiting, 2 = done

  const computeJoint = (idx: number): void => {
    if (visited[idx] === 2) return;
    if (visited[idx] === 1) {
      throw new Error(`Cycle detected in joint hierarchy at index ${idx}`);
    }
    visited[idx] = 1;

    const j = joints[idx];
    const p = j.parentIndex;
    if (p >= 0) {
      if (p >= n) {
        throw new Error(`Invalid parentIndex ${p} on joint ${idx} (${j.name})`);
      }
      computeJoint(p);
    }

    mat4FromTranslationRotationScale(j.restLocalPos, j.restLocalRot, UNIT_SCALE, local);
    const dst = world.subarray(idx * 16, idx * 16 + 16);
    if (p >= 0) {
      const parentWorld = world.subarray(p * 16, p * 16 + 16);
      mat4Multiply(parentWorld, local, dst);
    } else {
      dst.set(local);
    }

    visited[idx] = 2;
  };

  for (let i = 0; i < n; i++) {
    computeJoint(i);
  }

  return world;
}

/**
 * Computes packed column-major inverse bind matrices (joints.length * 16),
 * ensuring strictly unit scale [1, 1, 1] on every world transform before inversion.
 */
export function computeInverseBindMatrices(
  joints: readonly JointDef[],
  outIBMs?: Float32Array,
): Float32Array {
  const n = joints.length;
  const needed = n * 16;
  const ibms = outIBMs && outIBMs.length >= needed ? outIBMs : new Float32Array(needed);
  const worlds = composeWorldMatrices(joints);

  for (let i = 0; i < n; i++) {
    const wSlice = worlds.subarray(i * 16, i * 16 + 16);
    const ibmSlice = ibms.subarray(i * 16, i * 16 + 16);
    const inv = mat4Invert(wSlice, ibmSlice);
    if (!inv) {
      throw new Error(`Singular world matrix for joint ${i} (${joints[i].name})`);
    }
  }

  return ibms;
}
