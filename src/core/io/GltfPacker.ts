import { worldDeltaToRestLocal } from '../rig/RestFrames.ts';
import { findJointByPriority } from '../rig/JointLookup.ts';
import type {
  ControlRigMeta,
  ExportSettings,
  JointDef,
  MaterialPalette,
  Vec3Tuple,
} from '../types.ts';

export const GLB_MAGIC = 0x46546c67 as const; // 'glTF'
export const GLB_VERSION = 2 as const;
export const GLB_CHUNK_JSON = 0x4e4f534a as const; // 'JSON'
export const GLB_CHUNK_BIN = 0x004e4942 as const; // 'BIN\0'

export const GLTF_COMPONENT_TYPE = {
  BYTE: 5120,
  UNSIGNED_BYTE: 5121,
  SHORT: 5122,
  UNSIGNED_SHORT: 5123,
  UNSIGNED_INT: 5125,
  FLOAT: 5126,
} as const;

export const GLTF_TARGET = {
  ARRAY_BUFFER: 34962,
  ELEMENT_ARRAY_BUFFER: 34963,
} as const;

export type GlbAccessorType = 'SCALAR' | 'VEC2' | 'VEC3' | 'VEC4' | 'MAT4';

export interface GlbMorphTargetInput {
  name: string;
  /** Render-split position deltas (length = renderVertCount * 3) */
  positionDeltas: Float32Array;
  /** Optional render-split normal deltas (length = renderVertCount * 3) */
  normalDeltas?: Float32Array;
}

export interface GlbAnimationChannelInput {
  /** Target joint index into input.joints */
  jointIndex: number;
  path: 'translation' | 'rotation';
  /** Strictly increasing keyframe timestamps in seconds (>= 0) */
  times: Float32Array;
  /** Keyframe values: 3 floats/key for 'translation', 4 floats/key [x,y,z,w] for 'rotation' */
  values: Float32Array;
  interpolation?: 'LINEAR' | 'STEP';
}

export interface GlbAnimationInput {
  name: string;
  channels: GlbAnimationChannelInput[];
}

export interface GlbPrimitiveGroupInput {
  materialIndex: number;
  indices: Uint32Array | Uint16Array;
}

export interface GlbExportInput {
  meshName?: string;
  positions: Float32Array;
  normals: Float32Array;
  tangents: Float32Array;
  uv0: Float32Array;
  outlineOct: Float32Array;
  outlineParams: Float32Array;
  indices: Uint32Array | Uint16Array;
  renderBoneIndices: Uint16Array;
  renderBoneWeights: Float32Array;
  joints: JointDef[];
  morphs?: GlbMorphTargetInput[];
  materials: MaterialPalette;
  exportSettings: ExportSettings;
  controlRigMeta?: ControlRigMeta;
  testAnimation?: GlbAnimationInput;
  /** Optional multi-material primitive split sharing the single vertex stream. */
  primitiveGroups?: GlbPrimitiveGroupInput[];
  /** Optional pre-built glTF material definitions (used by VrmPacker MToon export). */
  materialDefs?: Record<string, unknown>[];
}

export interface BuiltGlbDocument {
  gltfJson: Record<string, unknown>;
  binBytes: Uint8Array;
  armatureNodeIndex: number;
  meshNodeIndex: number;
  skinJointNodeIndices: number[];
  morphNames: string[];
}

/**
 * Encodes a 3D unit vector into [0, 1]^2 octahedral coordinates.
 */
export function encodeOctNormal(nx: number, ny: number, nz: number): [number, number] {
  const len = Math.hypot(nx, ny, nz) || 1;
  const x = nx / len;
  const y = ny / len;
  const z = nz / len;
  const invL1 = 1 / (Math.abs(x) + Math.abs(y) + Math.abs(z) || 1);
  let ox = x * invL1;
  let oy = y * invL1;
  if (z < 0) {
    const oldX = ox;
    ox = (1 - Math.abs(oy)) * (oldX >= 0 ? 1 : -1);
    oy = (1 - Math.abs(oldX)) * (oy >= 0 ? 1 : -1);
  }
  return [ox * 0.5 + 0.5, oy * 0.5 + 0.5];
}

/**
 * Decodes [0, 1]^2 octahedral coordinates back to a unit 3D vector.
 */
export function decodeOctNormal(octX: number, octY: number): Vec3Tuple {
  let x = octX * 2 - 1;
  let y = octY * 2 - 1;
  const z = 1 - Math.abs(x) - Math.abs(y);
  if (z < 0) {
    const oldX = x;
    x = (1 - Math.abs(y)) * (oldX >= 0 ? 1 : -1);
    y = (1 - Math.abs(oldX)) * (y >= 0 ? 1 : -1);
  }
  const len = Math.hypot(x, y, z) || 1;
  return [x / len, y / len, z / len];
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function srgbChannelToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

export function parseHexToLinearRgba(hex: string): [number, number, number, number] {
  const clean = hex.startsWith('#') ? hex.slice(1) : hex;
  let r = 1;
  let g = 1;
  let b = 1;
  let a = 1;

  if (clean.length === 3) {
    r = parseInt(clean[0] + clean[0], 16) / 255;
    g = parseInt(clean[1] + clean[1], 16) / 255;
    b = parseInt(clean[2] + clean[2], 16) / 255;
  } else if (clean.length === 6 || clean.length === 8) {
    r = parseInt(clean.slice(0, 2), 16) / 255;
    g = parseInt(clean.slice(2, 4), 16) / 255;
    b = parseInt(clean.slice(4, 6), 16) / 255;
    if (clean.length === 8) {
      a = parseInt(clean.slice(6, 8), 16) / 255;
    }
  } else {
    throw new Error(`Invalid hex color "${hex}"`);
  }

  if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b) || !Number.isFinite(a)) {
    throw new Error(`Invalid hex color "${hex}"`);
  }

  return [
    srgbChannelToLinear(r),
    srgbChannelToLinear(g),
    srgbChannelToLinear(b),
    a,
  ];
}

function assertAllFinite(arr: ArrayLike<number>, label: string): void {
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i])) {
      throw new Error(`Non-finite value in ${label} at index ${i}: ${arr[i]}`);
    }
  }
}

function normalizeQuatTuple(q: readonly [number, number, number, number]): [number, number, number, number] {
  const len = Math.hypot(q[0], q[1], q[2], q[3]);
  if (!Number.isFinite(len) || len < 1e-8) {
    return [0, 0, 0, 1];
  }
  const inv = 1 / len;
  return [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv];
}

function quatMultiply(
  a: readonly [number, number, number, number],
  b: readonly [number, number, number, number],
): [number, number, number, number] {
  const ax = a[0];
  const ay = a[1];
  const az = a[2];
  const aw = a[3];
  const bx = b[0];
  const by = b[1];
  const bz = b[2];
  const bw = b[3];
  return normalizeQuatTuple([
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ]);
}

function quatFromAxisAngle(
  ax: number,
  ay: number,
  az: number,
  radians: number,
): [number, number, number, number] {
  const half = radians * 0.5;
  const s = Math.sin(half);
  const len = Math.hypot(ax, ay, az) || 1;
  return [
    (ax / len) * s,
    (ay / len) * s,
    (az / len) * s,
    Math.cos(half),
  ];
}

/**
 * Generates a 2.0-second looping procedural animation clip on skeleton joints
 * so exported .glb files play an immediate animation in any glTF viewer or engine.
 */
export function createProceduralTestAnimation(
  joints: JointDef[],
  clipName: 'idle' | 'wave' = 'wave',
): GlbAnimationInput {
  if (joints.length === 0) {
    throw new Error('Cannot create test animation for empty joint list');
  }

  const times = new Float32Array([0.0, 0.5, 1.0, 1.5, 2.0]);
  const channels: GlbAnimationChannelInput[] = [];

  const findJoint = (fallbackIdx: number, ...patterns: RegExp[]): number => {
    const idx = findJointByPriority(joints, ...patterns);
    if (idx >= 0) return idx;
    return Math.min(fallbackIdx, joints.length - 1);
  };

  if (clipName === 'idle') {
    const spineIdx = findJoint(0, /spine|chest|torso/i, /hips|pelvis/i, /root/i);
    const j = joints[spineIdx];
    const baseRot = normalizeQuatTuple(j.restLocalRot);
    const angles = [0, 0.04, 0, -0.04, 0];
    const values = new Float32Array(times.length * 4);
    for (let k = 0; k < times.length; k++) {
      const delta = worldDeltaToRestLocal(joints, spineIdx, quatFromAxisAngle(1, 0, 0, angles[k]));
      const q = quatMultiply(baseRot, delta);
      values.set(q, k * 4);
    }
    channels.push({
      jointIndex: spineIdx,
      path: 'rotation',
      times,
      values,
      interpolation: 'LINEAR',
    });
    return { name: 'idle_2s', channels };
  }

  // Wave clip: animate shoulder/upper arm + optional forearm/elbow
  const armIdx = findJoint(
    Math.min(1, joints.length - 1),
    /upper_?arm_?l/i,
    /upperarm/i,
    /^arm_?l/i,
    /shoulder_?l/i,
  );
  const armJoint = joints[armIdx];
  const armBase = normalizeQuatTuple(armJoint.restLocalRot);
  const armAngles = [0, 0.45, 0.75, 0.45, 0];
  const armValues = new Float32Array(times.length * 4);
  for (let k = 0; k < times.length; k++) {
    const delta = worldDeltaToRestLocal(joints, armIdx, quatFromAxisAngle(0, 0, 1, armAngles[k]));
    const q = quatMultiply(armBase, delta);
    armValues.set(q, k * 4);
  }
  channels.push({
    jointIndex: armIdx,
    path: 'rotation',
    times,
    values: armValues,
    interpolation: 'LINEAR',
  });

  const forearmIdx = joints.findIndex((j, idx) => idx !== armIdx && /forearm_?l|elbow_?l|lower_?arm/i.test(j.name));
  const secondaryIdx = forearmIdx >= 0 ? forearmIdx : joints.length > 2 ? 2 : -1;
  if (secondaryIdx >= 0 && secondaryIdx !== armIdx) {
    const secBase = normalizeQuatTuple(joints[secondaryIdx].restLocalRot);
    const secAngles = [0, -0.25, 0.35, -0.25, 0];
    const secValues = new Float32Array(times.length * 4);
    for (let k = 0; k < times.length; k++) {
      const delta = worldDeltaToRestLocal(joints, secondaryIdx, quatFromAxisAngle(0, 1, 0, secAngles[k]));
      const q = quatMultiply(secBase, delta);
      secValues.set(q, k * 4);
    }
    channels.push({
      jointIndex: secondaryIdx,
      path: 'rotation',
      times,
      values: secValues,
      interpolation: 'LINEAR',
    });
  }

  return { name: 'wave_2s', channels };
}

class BinaryChunkWriter {
  private buf: Uint8Array;
  private view: DataView;
  private length: number;

  constructor(initialCapacity = 16384) {
    this.buf = new Uint8Array(initialCapacity);
    this.view = new DataView(this.buf.buffer);
    this.length = 0;
  }

  align4(): number {
    const rem = this.length & 3;
    if (rem !== 0) {
      const pad = 4 - rem;
      this.ensureCapacity(this.length + pad);
      for (let i = 0; i < pad; i++) {
        this.buf[this.length++] = 0;
      }
    }
    return this.length;
  }

  writeFloat32Array(data: ArrayLike<number>): { byteOffset: number; byteLength: number } {
    const byteOffset = this.align4();
    const byteLength = data.length * 4;
    this.ensureCapacity(byteOffset + byteLength);
    for (let i = 0; i < data.length; i++) {
      this.view.setFloat32(byteOffset + i * 4, data[i], true);
    }
    this.length = byteOffset + byteLength;
    return { byteOffset, byteLength };
  }

  writeUint16Array(data: ArrayLike<number>): { byteOffset: number; byteLength: number } {
    const byteOffset = this.align4();
    const rawByteLength = data.length * 2;
    this.ensureCapacity(byteOffset + rawByteLength);
    for (let i = 0; i < data.length; i++) {
      this.view.setUint16(byteOffset + i * 2, data[i], true);
    }
    this.length = byteOffset + rawByteLength;
    return { byteOffset, byteLength: rawByteLength };
  }

  writeUint32Array(data: ArrayLike<number>): { byteOffset: number; byteLength: number } {
    const byteOffset = this.align4();
    const byteLength = data.length * 4;
    this.ensureCapacity(byteOffset + byteLength);
    for (let i = 0; i < data.length; i++) {
      this.view.setUint32(byteOffset + i * 4, data[i], true);
    }
    this.length = byteOffset + byteLength;
    return { byteOffset, byteLength };
  }

  toPaddedBytes(): Uint8Array {
    this.align4();
    return this.buf.slice(0, this.length);
  }

  private ensureCapacity(required: number): void {
    if (required <= this.buf.byteLength) {
      return;
    }
    let nextCap = this.buf.byteLength;
    while (nextCap < required) {
      nextCap *= 2;
    }
    const next = new Uint8Array(nextCap);
    next.set(this.buf.subarray(0, this.length), 0);
    this.buf = next;
    this.view = new DataView(this.buf.buffer);
  }
}

function computeMinMax(data: ArrayLike<number>, componentCount: number): { min: number[]; max: number[] } {
  const count = Math.floor(data.length / componentCount);
  const min = new Array<number>(componentCount).fill(Infinity);
  const max = new Array<number>(componentCount).fill(-Infinity);
  for (let i = 0; i < count; i++) {
    const base = i * componentCount;
    for (let c = 0; c < componentCount; c++) {
      const v = data[base + c];
      if (v < min[c]) min[c] = v;
      if (v > max[c]) max[c] = v;
    }
  }
  if (count === 0) {
    min.fill(0);
    max.fill(0);
  }
  return { min, max };
}

interface GltfBufferViewJson {
  buffer: number;
  byteOffset: number;
  byteLength: number;
  target?: number;
}

interface GltfAccessorJson {
  bufferView: number;
  byteOffset: number;
  componentType: number;
  count: number;
  type: GlbAccessorType;
  min?: number[];
  max?: number[];
}

interface GltfNodeJson {
  name: string;
  children?: number[];
  translation?: [number, number, number];
  rotation?: [number, number, number, number];
  mesh?: number;
  skin?: number;
  extras?: Record<string, unknown>;
}

/**
 * Builds the glTF 2.0 JSON document and aligned BIN buffer for a skinned character.
 * Shared by `packGlb` and `packVrm`.
 */
export function buildGlbDocument(input: GlbExportInput): BuiltGlbDocument {
  const renderVertCount = Math.floor(input.positions.length / 3);
  if (renderVertCount === 0 || input.positions.length !== renderVertCount * 3) {
    throw new Error('packGlb: positions must have non-zero length divisible by 3');
  }
  if (input.normals.length !== renderVertCount * 3) {
    throw new Error(`packGlb: normals length mismatch (expected ${renderVertCount * 3}, got ${input.normals.length})`);
  }
  if (input.tangents.length !== renderVertCount * 4) {
    throw new Error(`packGlb: tangents length mismatch (expected ${renderVertCount * 4}, got ${input.tangents.length})`);
  }
  if (input.uv0.length !== renderVertCount * 2) {
    throw new Error(`packGlb: uv0 length mismatch (expected ${renderVertCount * 2}, got ${input.uv0.length})`);
  }
  if (input.outlineOct.length !== renderVertCount * 2) {
    throw new Error(`packGlb: outlineOct length mismatch (expected ${renderVertCount * 2}, got ${input.outlineOct.length})`);
  }
  if (input.outlineParams.length !== renderVertCount * 2) {
    throw new Error(`packGlb: outlineParams length mismatch (expected ${renderVertCount * 2}, got ${input.outlineParams.length})`);
  }
  if (input.renderBoneIndices.length !== renderVertCount * 4) {
    throw new Error(`packGlb: renderBoneIndices length mismatch (expected ${renderVertCount * 4}, got ${input.renderBoneIndices.length})`);
  }
  if (input.renderBoneWeights.length !== renderVertCount * 4) {
    throw new Error(`packGlb: renderBoneWeights length mismatch (expected ${renderVertCount * 4}, got ${input.renderBoneWeights.length})`);
  }
  if (input.indices.length === 0 || input.indices.length % 3 !== 0) {
    throw new Error('packGlb: indices must be non-empty and a multiple of 3');
  }
  if (input.joints.length === 0) {
    throw new Error('packGlb: joints array must not be empty');
  }

  assertAllFinite(input.positions, 'positions');
  assertAllFinite(input.normals, 'normals');
  assertAllFinite(input.tangents, 'tangents');
  assertAllFinite(input.uv0, 'uv0');
  assertAllFinite(input.outlineOct, 'outlineOct');
  assertAllFinite(input.outlineParams, 'outlineParams');
  assertAllFinite(input.renderBoneWeights, 'renderBoneWeights');

  // Validate indices & bone indices/weights
  let maxVertexIndex = 0;
  for (let i = 0; i < input.indices.length; i++) {
    const idx = input.indices[i];
    if (!Number.isInteger(idx) || idx < 0 || idx >= renderVertCount) {
      throw new Error(`packGlb: index ${idx} at [${i}] out of range [0, ${renderVertCount - 1}]`);
    }
    if (idx > maxVertexIndex) maxVertexIndex = idx;
  }

  const jointCount = input.joints.length;
  for (let v = 0; v < renderVertCount; v++) {
    const base = v * 4;
    let wSum = 0;
    for (let k = 0; k < 4; k++) {
      const bi = input.renderBoneIndices[base + k];
      const bw = input.renderBoneWeights[base + k];
      if (bi >= jointCount) {
        throw new Error(`packGlb: bone index ${bi} at vertex ${v} exceeds jointCount ${jointCount}`);
      }
      if (bw < -1e-6) {
        throw new Error(`packGlb: negative bone weight ${bw} at vertex ${v}`);
      }
      wSum += bw;
    }
    if (Math.abs(wSum - 1.0) > 1e-3) {
      throw new Error(`packGlb: bone weights at vertex ${v} sum to ${wSum}, expected 1.0`);
    }
  }

  const bin = new BinaryChunkWriter();
  const bufferViews: GltfBufferViewJson[] = [];
  const accessors: GltfAccessorJson[] = [];

  const addFloatAccessor = (
    data: ArrayLike<number>,
    type: GlbAccessorType,
    componentCount: number,
    target?: number,
    includeMinMax = true,
  ): number => {
    const { byteOffset, byteLength } = bin.writeFloat32Array(data);
    const bvIdx = bufferViews.length;
    const bv: GltfBufferViewJson = { buffer: 0, byteOffset, byteLength };
    if (target !== undefined) bv.target = target;
    bufferViews.push(bv);

    const acc: GltfAccessorJson = {
      bufferView: bvIdx,
      byteOffset: 0,
      componentType: GLTF_COMPONENT_TYPE.FLOAT,
      count: Math.floor(data.length / componentCount),
      type,
    };
    if (includeMinMax) {
      const { min, max } = computeMinMax(data, componentCount);
      acc.min = min;
      acc.max = max;
    }
    accessors.push(acc);
    return accessors.length - 1;
  };

  const addUint16Accessor = (
    data: ArrayLike<number>,
    type: GlbAccessorType,
    componentCount: number,
    target?: number,
  ): number => {
    const { byteOffset, byteLength } = bin.writeUint16Array(data);
    const bvIdx = bufferViews.length;
    const bv: GltfBufferViewJson = { buffer: 0, byteOffset, byteLength };
    if (target !== undefined) bv.target = target;
    bufferViews.push(bv);

    const { min, max } = computeMinMax(data, componentCount);
    accessors.push({
      bufferView: bvIdx,
      byteOffset: 0,
      componentType: GLTF_COMPONENT_TYPE.UNSIGNED_SHORT,
      count: Math.floor(data.length / componentCount),
      type,
      min,
      max,
    });
    return accessors.length - 1;
  };

  const addUint32Accessor = (
    data: ArrayLike<number>,
    type: GlbAccessorType,
    componentCount: number,
    target?: number,
  ): number => {
    const { byteOffset, byteLength } = bin.writeUint32Array(data);
    const bvIdx = bufferViews.length;
    const bv: GltfBufferViewJson = { buffer: 0, byteOffset, byteLength };
    if (target !== undefined) bv.target = target;
    bufferViews.push(bv);

    const { min, max } = computeMinMax(data, componentCount);
    accessors.push({
      bufferView: bvIdx,
      byteOffset: 0,
      componentType: GLTF_COMPONENT_TYPE.UNSIGNED_INT,
      count: Math.floor(data.length / componentCount),
      type,
      min,
      max,
    });
    return accessors.length - 1;
  };

  // 1. Core Vertex Attributes
  const posAccessor = addFloatAccessor(input.positions, 'VEC3', 3, GLTF_TARGET.ARRAY_BUFFER, true);
  const normAccessor = addFloatAccessor(input.normals, 'VEC3', 3, GLTF_TARGET.ARRAY_BUFFER, true);
  const tanAccessor = addFloatAccessor(input.tangents, 'VEC4', 4, GLTF_TARGET.ARRAY_BUFFER, true);
  const uv0Accessor = addFloatAccessor(input.uv0, 'VEC2', 2, GLTF_TARGET.ARRAY_BUFFER, true);
  const joints0Accessor = addUint16Accessor(
    input.renderBoneIndices,
    'VEC4',
    4,
    GLTF_TARGET.ARRAY_BUFFER,
  );
  const weights0Accessor = addFloatAccessor(
    input.renderBoneWeights,
    'VEC4',
    4,
    GLTF_TARGET.ARRAY_BUFFER,
    true,
  );

  const attributes: Record<string, number> = {
    POSITION: posAccessor,
    NORMAL: normAccessor,
    TANGENT: tanAccessor,
    TEXCOORD_0: uv0Accessor,
    JOINTS_0: joints0Accessor,
    WEIGHTS_0: weights0Accessor,
  };

  // 2. Compliant Outline Packing
  if (input.exportSettings.outlinePacking === 'texcoord') {
    const tex1 = new Float32Array(renderVertCount * 2);
    const flipV = input.exportSettings.flipOutlineV;
    for (let i = 0; i < renderVertCount; i++) {
      const octX = clamp01(input.outlineOct[i * 2]);
      const rawOctY = clamp01(input.outlineOct[i * 2 + 1]);
      tex1[i * 2] = octX;
      tex1[i * 2 + 1] = flipV ? 1 - rawOctY : rawOctY;
    }
    attributes.TEXCOORD_1 = addFloatAccessor(tex1, 'VEC2', 2, GLTF_TARGET.ARRAY_BUFFER, true);
    attributes.TEXCOORD_2 = addFloatAccessor(
      input.outlineParams,
      'VEC2',
      2,
      GLTF_TARGET.ARRAY_BUFFER,
      true,
    );
    // Explicitly NEVER emit COLOR_0 in 'texcoord' mode (prevents glTF baseColor tinting).
  } else {
    // Opt-in 'color0' preset: decode oct normal to tangent-space XYZ mapped [0,1] + width in alpha.
    const color0 = new Float32Array(renderVertCount * 4);
    const flipV = input.exportSettings.flipOutlineV;
    for (let i = 0; i < renderVertCount; i++) {
      const octX = clamp01(input.outlineOct[i * 2]);
      const rawOctY = clamp01(input.outlineOct[i * 2 + 1]);
      const octY = flipV ? 1 - rawOctY : rawOctY;
      const [nx, ny, nz] = decodeOctNormal(octX, octY);
      const width = clamp01(input.outlineParams[i * 2]);
      color0[i * 4] = clamp01(nx * 0.5 + 0.5);
      color0[i * 4 + 1] = clamp01(ny * 0.5 + 0.5);
      color0[i * 4 + 2] = clamp01(nz * 0.5 + 0.5);
      color0[i * 4 + 3] = width;
    }
    attributes.COLOR_0 = addFloatAccessor(color0, 'VEC4', 4, GLTF_TARGET.ARRAY_BUFFER, true);
  }

  // 3. Optional Morph Targets
  const targets: Record<string, number>[] = [];
  const morphNames: string[] = [];
  if (input.morphs && input.morphs.length > 0) {
    for (let m = 0; m < input.morphs.length; m++) {
      const morph = input.morphs[m];
      if (morph.positionDeltas.length !== renderVertCount * 3) {
        throw new Error(
          `packGlb: morph "${morph.name}" positionDeltas length (${morph.positionDeltas.length}) !== ${renderVertCount * 3}`,
        );
      }
      assertAllFinite(morph.positionDeltas, `morph[${morph.name}].positionDeltas`);
      const targetEntry: Record<string, number> = {
        POSITION: addFloatAccessor(
          morph.positionDeltas,
          'VEC3',
          3,
          GLTF_TARGET.ARRAY_BUFFER,
          true,
        ),
      };
      if (morph.normalDeltas) {
        if (morph.normalDeltas.length !== renderVertCount * 3) {
          throw new Error(
            `packGlb: morph "${morph.name}" normalDeltas length (${morph.normalDeltas.length}) !== ${renderVertCount * 3}`,
          );
        }
        assertAllFinite(morph.normalDeltas, `morph[${morph.name}].normalDeltas`);
        targetEntry.NORMAL = addFloatAccessor(
          morph.normalDeltas,
          'VEC3',
          3,
          GLTF_TARGET.ARRAY_BUFFER,
          true,
        );
      }
      targets.push(targetEntry);
      morphNames.push(morph.name);
    }
  }

  // 5. Inverse Bind Matrices (strictly unit scale validation)
  const ibmFlat = new Float32Array(jointCount * 16);
  for (let j = 0; j < jointCount; j++) {
    const joint = input.joints[j];
    if (joint.inverseBindMatrix.length !== 16) {
      throw new Error(`packGlb: joint "${joint.name}" inverseBindMatrix must have 16 elements`);
    }
    assertAllFinite(joint.inverseBindMatrix, `joints[${joint.name}].inverseBindMatrix`);
    const m = joint.inverseBindMatrix;
    const sx = Math.hypot(m[0], m[1], m[2]);
    const sy = Math.hypot(m[4], m[5], m[6]);
    const sz = Math.hypot(m[8], m[9], m[10]);
    if (Math.abs(sx - 1) > 1e-3 || Math.abs(sy - 1) > 1e-3 || Math.abs(sz - 1) > 1e-3) {
      throw new Error(
        `packGlb: joint "${joint.name}" inverseBindMatrix is not unit scale (${sx}, ${sy}, ${sz})`,
      );
    }
    ibmFlat.set(m, j * 16);
  }
  const ibmAccessor = addFloatAccessor(ibmFlat, 'MAT4', 16, undefined, false);

  // 6. Scene Graph Nodes:
  //    Node 0: Root Armature node (identity TRS; carries extras.controlRigMeta when enabled)
  //    Nodes 1..jointCount: Joint nodes (translation + rotation ONLY, never scale)
  //    Node jointCount+1: Mesh node (mesh: 0, skin: 0)
  const nodes: GltfNodeJson[] = [];
  const armatureNodeIndex = 0;
  const firstJointNodeIndex = 1;
  const meshNodeIndex = 1 + jointCount;

  const jointChildren: number[][] = Array.from({ length: jointCount }, () => []);
  const rootJointNodeIndices: number[] = [];

  for (let j = 0; j < jointCount; j++) {
    const joint = input.joints[j];
    const p = joint.parentIndex;
    if (p === -1) {
      rootJointNodeIndices.push(firstJointNodeIndex + j);
    } else if (p >= 0 && p < jointCount && p !== j) {
      jointChildren[p].push(firstJointNodeIndex + j);
    } else {
      throw new Error(`packGlb: joint "${joint.name}" has invalid parentIndex ${p}`);
    }
  }

  if (rootJointNodeIndices.length === 0) {
    throw new Error('packGlb: skeleton must have at least one root joint (parentIndex === -1)');
  }

  const armatureNode: GltfNodeJson = {
    name: 'Armature',
    children: [...rootJointNodeIndices, meshNodeIndex],
  };
  if (input.exportSettings.embedControlRigMeta && input.controlRigMeta) {
    armatureNode.extras = {
      controlRigMeta: JSON.parse(JSON.stringify(input.controlRigMeta)),
    };
  }
  nodes.push(armatureNode);

  const skinJointNodeIndices: number[] = [];
  for (let j = 0; j < jointCount; j++) {
    const joint = input.joints[j];
    assertAllFinite(joint.restLocalPos, `joints[${joint.name}].restLocalPos`);
    assertAllFinite(joint.restLocalRot, `joints[${joint.name}].restLocalRot`);
    const node: GltfNodeJson = {
      name: joint.name,
      translation: [joint.restLocalPos[0], joint.restLocalPos[1], joint.restLocalPos[2]],
      rotation: normalizeQuatTuple(joint.restLocalRot),
      // Never write 'scale' on skeleton joint nodes.
    };
    if (jointChildren[j].length > 0) {
      node.children = jointChildren[j];
    }
    skinJointNodeIndices.push(nodes.length);
    nodes.push(node);
  }

  const meshName = input.meshName ?? 'CharacterBody';
  nodes.push({
    name: meshName,
    mesh: 0,
    skin: 0,
  });

  // 7. Material(s)
  const baseColorFactor = parseHexToLinearRgba(input.materials.skinBase);
  const materials: Record<string, unknown>[] =
    input.materialDefs && input.materialDefs.length > 0
      ? input.materialDefs
      : [
          {
            name: 'AnimeSkin',
            pbrMetallicRoughness: {
              baseColorFactor,
              metallicFactor: 0.0,
              roughnessFactor: 0.85,
            },
            extras: {
              animePalette: {
                skinBase: input.materials.skinBase,
                skinShadow: input.materials.skinShadow,
                outlineColor: input.materials.outlineColor,
                eyeColor: input.materials.eyeColor,
                hairColor: input.materials.hairColor,
                lipColor: input.materials.lipColor,
                browColor: input.materials.browColor,
                rimColor: input.materials.rimColor,
                shadeShift: input.materials.shadeShift,
                shadeToony: input.materials.shadeToony,
                rimIntensity: input.materials.rimIntensity,
                faceNormalTransfer: input.materials.faceNormalTransfer,
              },
            },
          },
        ];

  // 8. Primitive(s) & Mesh
  const primitives: Record<string, unknown>[] = [];
  if (input.primitiveGroups && input.primitiveGroups.length > 0) {
    for (let g = 0; g < input.primitiveGroups.length; g++) {
      const group = input.primitiveGroups[g];
      if (group.indices.length === 0) continue;
      if (group.indices.length % 3 !== 0) {
        throw new Error(`packGlb: primitiveGroup[${g}] indices length must be a multiple of 3`);
      }
      if (group.materialIndex < 0 || group.materialIndex >= materials.length) {
        throw new Error(`packGlb: primitiveGroup[${g}] invalid materialIndex ${group.materialIndex}`);
      }
      let groupMaxIdx = 0;
      for (let i = 0; i < group.indices.length; i++) {
        const idx = group.indices[i];
        if (!Number.isInteger(idx) || idx < 0 || idx >= renderVertCount) {
          throw new Error(`packGlb: primitiveGroup[${g}] index ${idx} out of range`);
        }
        if (idx > groupMaxIdx) groupMaxIdx = idx;
      }
      const groupIndicesAccessor =
        groupMaxIdx < 65535
          ? addUint16Accessor(group.indices, 'SCALAR', 1, GLTF_TARGET.ELEMENT_ARRAY_BUFFER)
          : addUint32Accessor(group.indices, 'SCALAR', 1, GLTF_TARGET.ELEMENT_ARRAY_BUFFER);

      const prim: Record<string, unknown> = {
        attributes,
        indices: groupIndicesAccessor,
        material: group.materialIndex,
        mode: 4, // TRIANGLES
      };
      if (targets.length > 0) {
        prim.targets = targets;
      }
      primitives.push(prim);
    }
  }

  if (primitives.length === 0) {
    // Fallback single-primitive triangle indices (only written when primitiveGroups is unused)
    const indicesAccessor =
      maxVertexIndex < 65535
        ? addUint16Accessor(input.indices, 'SCALAR', 1, GLTF_TARGET.ELEMENT_ARRAY_BUFFER)
        : addUint32Accessor(input.indices, 'SCALAR', 1, GLTF_TARGET.ELEMENT_ARRAY_BUFFER);

    const primitive: Record<string, unknown> = {
      attributes,
      indices: indicesAccessor,
      material: 0,
      mode: 4, // TRIANGLES
    };
    if (targets.length > 0) {
      primitive.targets = targets;
    }
    primitives.push(primitive);
  }

  const meshObj: Record<string, unknown> = {
    name: meshName,
    primitives,
  };
  if (targets.length > 0) {
    meshObj.weights = new Array<number>(targets.length).fill(0);
    meshObj.extras = { targetNames: morphNames };
  }

  // 9. Optional Animation Clip
  const animations: unknown[] = [];
  if (input.testAnimation && input.testAnimation.channels.length > 0) {
    const samplers: { input: number; interpolation: 'LINEAR' | 'STEP'; output: number }[] = [];
    const channels: { sampler: number; target: { node: number; path: 'translation' | 'rotation' } }[] = [];

    for (let c = 0; c < input.testAnimation.channels.length; c++) {
      const ch = input.testAnimation.channels[c];
      if (!Number.isInteger(ch.jointIndex) || ch.jointIndex < 0 || ch.jointIndex >= jointCount) {
        throw new Error(`packGlb: animation channel ${c} targets invalid jointIndex ${ch.jointIndex}`);
      }
      if (ch.times.length === 0) {
        throw new Error(`packGlb: animation channel ${c} has empty times`);
      }
      assertAllFinite(ch.times, `animation.channels[${c}].times`);
      assertAllFinite(ch.values, `animation.channels[${c}].values`);

      for (let t = 0; t < ch.times.length; t++) {
        if (ch.times[t] < 0) {
          throw new Error(`packGlb: animation channel ${c} has negative time ${ch.times[t]}`);
        }
        if (t > 0 && ch.times[t] <= ch.times[t - 1]) {
          throw new Error(
            `packGlb: animation channel ${c} timestamps must be strictly increasing (${ch.times[t - 1]} -> ${ch.times[t]})`,
          );
        }
      }

      const compCount = ch.path === 'rotation' ? 4 : 3;
      if (ch.values.length !== ch.times.length * compCount) {
        throw new Error(
          `packGlb: animation channel ${c} values length (${ch.values.length}) !== ${ch.times.length * compCount}`,
        );
      }

      const timeAccessor = addFloatAccessor(ch.times, 'SCALAR', 1, undefined, true);
      let outputData = ch.values;
      if (ch.path === 'rotation') {
        const normalized = new Float32Array(ch.values.length);
        for (let k = 0; k < ch.times.length; k++) {
          const q = normalizeQuatTuple([
            ch.values[k * 4],
            ch.values[k * 4 + 1],
            ch.values[k * 4 + 2],
            ch.values[k * 4 + 3],
          ]);
          normalized.set(q, k * 4);
        }
        outputData = normalized;
      }

      const valueAccessor = addFloatAccessor(
        outputData,
        ch.path === 'rotation' ? 'VEC4' : 'VEC3',
        compCount,
        undefined,
        true,
      );

      const samplerIndex = samplers.length;
      samplers.push({
        input: timeAccessor,
        interpolation: ch.interpolation ?? 'LINEAR',
        output: valueAccessor,
      });
      channels.push({
        sampler: samplerIndex,
        target: {
          node: skinJointNodeIndices[ch.jointIndex],
          path: ch.path,
        },
      });
    }

    animations.push({
      name: input.testAnimation.name,
      samplers,
      channels,
    });
  }

  const binBytes = bin.toPaddedBytes();

  const gltfJson: Record<string, unknown> = {
    asset: {
      version: '2.0',
      generator: 'AnimeBodyStudio-GltfPacker',
    },
    scene: 0,
    scenes: [
      {
        name: 'Scene',
        nodes: [armatureNodeIndex],
      },
    ],
    nodes,
    meshes: [meshObj],
    skins: [
      {
        name: `${meshName}_Skin`,
        skeleton: rootJointNodeIndices[0],
        joints: skinJointNodeIndices,
        inverseBindMatrices: ibmAccessor,
      },
    ],
    materials,
    buffers: [
      {
        byteLength: binBytes.byteLength,
      },
    ],
    bufferViews,
    accessors,
  };

  if (animations.length > 0) {
    gltfJson.animations = animations;
  }

  return {
    gltfJson,
    binBytes,
    armatureNodeIndex,
    meshNodeIndex,
    skinJointNodeIndices,
    morphNames,
  };
}

/**
 * Encodes a glTF JSON document and 4-byte-padded BIN chunk into a binary GLB ArrayBuffer.
 */
export function encodeGlbFromDocument(
  gltfJson: Record<string, unknown>,
  binBytes: Uint8Array,
): ArrayBuffer {
  const encoder = new TextEncoder();
  const rawJsonBytes = encoder.encode(JSON.stringify(gltfJson));
  const jsonPad = (4 - (rawJsonBytes.byteLength & 3)) & 3;
  const jsonChunkLength = rawJsonBytes.byteLength + jsonPad;
  const binPad = (4 - (binBytes.byteLength & 3)) & 3;
  const binChunkLength = binBytes.byteLength + binPad;

  const totalLength = 12 + 8 + jsonChunkLength + 8 + binChunkLength;
  const out = new ArrayBuffer(totalLength);
  const outBytes = new Uint8Array(out);
  const outView = new DataView(out);

  // 12-byte GLB header
  outView.setUint32(0, GLB_MAGIC, true);
  outView.setUint32(4, GLB_VERSION, true);
  outView.setUint32(8, totalLength, true);

  // Chunk 0: JSON (space-padded per glTF 2.0 spec)
  let offset = 12;
  outView.setUint32(offset, jsonChunkLength, true);
  outView.setUint32(offset + 4, GLB_CHUNK_JSON, true);
  offset += 8;
  outBytes.set(rawJsonBytes, offset);
  for (let i = 0; i < jsonPad; i++) {
    outBytes[offset + rawJsonBytes.byteLength + i] = 0x20;
  }
  offset += jsonChunkLength;

  // Chunk 1: BIN (zero-padded per glTF 2.0 spec)
  outView.setUint32(offset, binChunkLength, true);
  outView.setUint32(offset + 4, GLB_CHUNK_BIN, true);
  offset += 8;
  outBytes.set(binBytes, offset);

  return out;
}

/**
 * Pure zero-dependency binary glTF 2.0 (.glb) exporter.
 * Enforces unit-scale skeleton nodes, compliant outline packing, and strict binary alignment.
 */
export function packGlb(input: GlbExportInput): ArrayBuffer {
  const doc = buildGlbDocument(input);
  return encodeGlbFromDocument(doc.gltfJson, doc.binBytes);
}
