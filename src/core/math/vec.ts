import type { Vec3Tuple } from '../types.ts';

export type Vec2Tuple = [number, number];
export type Vec4Tuple = [number, number, number, number];
export type VecLike = Float32Array | number[] | readonly number[];
export type MutableVec = Float32Array | number[];

export const VEC_EPSILON = Math.fround(1e-6);
export const VEC_ZERO_LEN_EPS = Math.fround(1e-12);

// ============================================================================
// Vec2
// ============================================================================

export function vec2Add(a: VecLike, b: VecLike, out?: MutableVec): Vec2Tuple {
  const x = a[0] + b[0];
  const y = a[1] + b[1];
  if (out) {
    out[0] = x;
    out[1] = y;
  }
  return [x, y];
}

export function vec2Sub(a: VecLike, b: VecLike, out?: MutableVec): Vec2Tuple {
  const x = a[0] - b[0];
  const y = a[1] - b[1];
  if (out) {
    out[0] = x;
    out[1] = y;
  }
  return [x, y];
}

export function vec2Scale(a: VecLike, s: number, out?: MutableVec): Vec2Tuple {
  const x = a[0] * s;
  const y = a[1] * s;
  if (out) {
    out[0] = x;
    out[1] = y;
  }
  return [x, y];
}

export function vec2Dot(a: VecLike, b: VecLike): number {
  return a[0] * b[0] + a[1] * b[1];
}

export function vec2Cross(a: VecLike, b: VecLike): number {
  return a[0] * b[1] - a[1] * b[0];
}

export function vec2LengthSq(a: VecLike): number {
  return a[0] * a[0] + a[1] * a[1];
}

export function vec2Length(a: VecLike): number {
  return Math.hypot(a[0], a[1]);
}

export function vec2Normalize(a: VecLike, out?: MutableVec): Vec2Tuple {
  const len = Math.hypot(a[0], a[1]);
  const x = len > VEC_ZERO_LEN_EPS ? a[0] / len : 0;
  const y = len > VEC_ZERO_LEN_EPS ? a[1] / len : 0;
  if (out) {
    out[0] = x;
    out[1] = y;
  }
  return [x, y];
}

export function vec2Lerp(a: VecLike, b: VecLike, t: number, out?: MutableVec): Vec2Tuple {
  const x = a[0] + (b[0] - a[0]) * t;
  const y = a[1] + (b[1] - a[1]) * t;
  if (out) {
    out[0] = x;
    out[1] = y;
  }
  return [x, y];
}

// ============================================================================
// Vec3
// ============================================================================

export function vec3Add(a: VecLike, b: VecLike, out?: MutableVec): Vec3Tuple {
  const x = a[0] + b[0];
  const y = a[1] + b[1];
  const z = a[2] + b[2];
  if (out) {
    out[0] = x;
    out[1] = y;
    out[2] = z;
  }
  return [x, y, z];
}

export function vec3Sub(a: VecLike, b: VecLike, out?: MutableVec): Vec3Tuple {
  const x = a[0] - b[0];
  const y = a[1] - b[1];
  const z = a[2] - b[2];
  if (out) {
    out[0] = x;
    out[1] = y;
    out[2] = z;
  }
  return [x, y, z];
}

export function vec3Scale(a: VecLike, s: number, out?: MutableVec): Vec3Tuple {
  const x = a[0] * s;
  const y = a[1] * s;
  const z = a[2] * s;
  if (out) {
    out[0] = x;
    out[1] = y;
    out[2] = z;
  }
  return [x, y, z];
}

export function vec3Dot(a: VecLike, b: VecLike): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function vec3Cross(a: VecLike, b: VecLike, out?: MutableVec): Vec3Tuple {
  const ax = a[0];
  const ay = a[1];
  const az = a[2];
  const bx = b[0];
  const by = b[1];
  const bz = b[2];
  const x = ay * bz - az * by;
  const y = az * bx - ax * bz;
  const z = ax * by - ay * bx;
  if (out) {
    out[0] = x;
    out[1] = y;
    out[2] = z;
  }
  return [x, y, z];
}

export function vec3LengthSq(a: VecLike): number {
  return a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
}

export function vec3Length(a: VecLike): number {
  return Math.hypot(a[0], a[1], a[2]);
}

export function vec3Normalize(a: VecLike, out?: MutableVec): Vec3Tuple {
  const len = Math.hypot(a[0], a[1], a[2]);
  const x = len > VEC_ZERO_LEN_EPS ? a[0] / len : 0;
  const y = len > VEC_ZERO_LEN_EPS ? a[1] / len : 0;
  const z = len > VEC_ZERO_LEN_EPS ? a[2] / len : 0;
  if (out) {
    out[0] = x;
    out[1] = y;
    out[2] = z;
  }
  return [x, y, z];
}

export function vec3Lerp(a: VecLike, b: VecLike, t: number, out?: MutableVec): Vec3Tuple {
  const x = a[0] + (b[0] - a[0]) * t;
  const y = a[1] + (b[1] - a[1]) * t;
  const z = a[2] + (b[2] - a[2]) * t;
  if (out) {
    out[0] = x;
    out[1] = y;
    out[2] = z;
  }
  return [x, y, z];
}

export function vec3Distance(a: VecLike, b: VecLike): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

// ============================================================================
// Vec4
// ============================================================================

export function vec4Add(a: VecLike, b: VecLike, out?: MutableVec): Vec4Tuple {
  const x = a[0] + b[0];
  const y = a[1] + b[1];
  const z = a[2] + b[2];
  const w = a[3] + b[3];
  if (out) {
    out[0] = x;
    out[1] = y;
    out[2] = z;
    out[3] = w;
  }
  return [x, y, z, w];
}

export function vec4Sub(a: VecLike, b: VecLike, out?: MutableVec): Vec4Tuple {
  const x = a[0] - b[0];
  const y = a[1] - b[1];
  const z = a[2] - b[2];
  const w = a[3] - b[3];
  if (out) {
    out[0] = x;
    out[1] = y;
    out[2] = z;
    out[3] = w;
  }
  return [x, y, z, w];
}

export function vec4Scale(a: VecLike, s: number, out?: MutableVec): Vec4Tuple {
  const x = a[0] * s;
  const y = a[1] * s;
  const z = a[2] * s;
  const w = a[3] * s;
  if (out) {
    out[0] = x;
    out[1] = y;
    out[2] = z;
    out[3] = w;
  }
  return [x, y, z, w];
}

export function vec4Dot(a: VecLike, b: VecLike): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

export function vec4LengthSq(a: VecLike): number {
  return a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
}

export function vec4Length(a: VecLike): number {
  return Math.hypot(a[0], a[1], a[2], a[3]);
}

export function vec4Normalize(a: VecLike, out?: MutableVec): Vec4Tuple {
  const len = Math.hypot(a[0], a[1], a[2], a[3]);
  const x = len > VEC_ZERO_LEN_EPS ? a[0] / len : 0;
  const y = len > VEC_ZERO_LEN_EPS ? a[1] / len : 0;
  const z = len > VEC_ZERO_LEN_EPS ? a[2] / len : 0;
  const w = len > VEC_ZERO_LEN_EPS ? a[3] / len : 0;
  if (out) {
    out[0] = x;
    out[1] = y;
    out[2] = z;
    out[3] = w;
  }
  return [x, y, z, w];
}

export function vec4Lerp(a: VecLike, b: VecLike, t: number, out?: MutableVec): Vec4Tuple {
  const x = a[0] + (b[0] - a[0]) * t;
  const y = a[1] + (b[1] - a[1]) * t;
  const z = a[2] + (b[2] - a[2]) * t;
  const w = a[3] + (b[3] - a[3]) * t;
  if (out) {
    out[0] = x;
    out[1] = y;
    out[2] = z;
    out[3] = w;
  }
  return [x, y, z, w];
}

// ============================================================================
// Packed Float32Array Index Helpers (Zero-Allocation Hot Paths)
// ============================================================================

export function getVec2(buf: Float32Array, index: number): Vec2Tuple {
  const off = index * 2;
  return [buf[off], buf[off + 1]];
}

export function setVec2(buf: Float32Array, index: number, x: number, y: number): void {
  const off = index * 2;
  buf[off] = x;
  buf[off + 1] = y;
}

export function getVec3(buf: Float32Array, index: number): Vec3Tuple {
  const off = index * 3;
  return [buf[off], buf[off + 1], buf[off + 2]];
}

export function setVec3(buf: Float32Array, index: number, x: number, y: number, z: number): void {
  const off = index * 3;
  buf[off] = x;
  buf[off + 1] = y;
  buf[off + 2] = z;
}

export function addVec3At(
  out: Float32Array,
  outIdx: number,
  a: Float32Array,
  aIdx: number,
  b: Float32Array,
  bIdx: number,
): void {
  const o = outIdx * 3;
  const ao = aIdx * 3;
  const bo = bIdx * 3;
  out[o] = a[ao] + b[bo];
  out[o + 1] = a[ao + 1] + b[bo + 1];
  out[o + 2] = a[ao + 2] + b[bo + 2];
}

export function subVec3At(
  out: Float32Array,
  outIdx: number,
  a: Float32Array,
  aIdx: number,
  b: Float32Array,
  bIdx: number,
): void {
  const o = outIdx * 3;
  const ao = aIdx * 3;
  const bo = bIdx * 3;
  out[o] = a[ao] - b[bo];
  out[o + 1] = a[ao + 1] - b[bo + 1];
  out[o + 2] = a[ao + 2] - b[bo + 2];
}

export function normalizeVec3At(buf: Float32Array, index: number): boolean {
  const off = index * 3;
  const x = buf[off];
  const y = buf[off + 1];
  const z = buf[off + 2];
  const len = Math.hypot(x, y, z);
  if (len > VEC_ZERO_LEN_EPS) {
    const inv = 1 / len;
    buf[off] = x * inv;
    buf[off + 1] = y * inv;
    buf[off + 2] = z * inv;
    return true;
  }
  buf[off] = 0;
  buf[off + 1] = 0;
  buf[off + 2] = 0;
  return false;
}

export function getVec4(buf: Float32Array, index: number): Vec4Tuple {
  const off = index * 4;
  return [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]];
}

export function setVec4(
  buf: Float32Array,
  index: number,
  x: number,
  y: number,
  z: number,
  w: number,
): void {
  const off = index * 4;
  buf[off] = x;
  buf[off + 1] = y;
  buf[off + 2] = z;
  buf[off + 3] = w;
}
