import type {
  ArchetypeManifest,
  BinaryBufferSlice,
  BindPose,
  JointDef,
  MorphTargetDef,
  Vec3Tuple,
} from '../types.ts';

const FNV1A_64_OFFSET = 0xcbf29ce484222325n;
const FNV1A_64_PRIME = 0x100000001b3n;
const MASK_64 = 0xffffffffffffffffn;

const _scratchBuf = new ArrayBuffer(4);
const _scratchView = new DataView(_scratchBuf);

function fnvUpdateByte(h: bigint, b: number): bigint {
  return ((h ^ BigInt(b & 0xff)) * FNV1A_64_PRIME) & MASK_64;
}

function fnvUpdateU32LE(h: bigint, v: number): bigint {
  let out = fnvUpdateByte(h, v & 0xff);
  out = fnvUpdateByte(out, (v >>> 8) & 0xff);
  out = fnvUpdateByte(out, (v >>> 16) & 0xff);
  out = fnvUpdateByte(out, (v >>> 24) & 0xff);
  return out;
}

function fnvUpdateF32LE(h: bigint, v: number): bigint {
  const normalized = v === 0 ? 0 : Math.fround(v);
  _scratchView.setFloat32(0, normalized, true);
  let out = fnvUpdateByte(h, _scratchView.getUint8(0));
  out = fnvUpdateByte(out, _scratchView.getUint8(1));
  out = fnvUpdateByte(out, _scratchView.getUint8(2));
  out = fnvUpdateByte(out, _scratchView.getUint8(3));
  return out;
}

function fnvUpdateBytes(h: bigint, bytes: Uint8Array): bigint {
  let out = h;
  for (let i = 0; i < bytes.length; i++) {
    out = fnvUpdateByte(out, bytes[i]!);
  }
  return out;
}

/**
 * Deterministic 64-bit FNV-1a hex hash of mesh topology only (`vertCount` + `quads`).
 * Independent of vertex coordinates, UVs, skin weights, zones, flags, and creases.
 */
export function hashTopology(quads: Uint32Array, vertCount: number): string {
  if (!Number.isInteger(vertCount) || vertCount < 0) {
    throw new Error(`hashTopology: invalid vertCount ${vertCount}`);
  }
  if (quads.length % 4 !== 0) {
    throw new Error(`hashTopology: quads length (${quads.length}) must be divisible by 4`);
  }

  let h = FNV1A_64_OFFSET;
  h = fnvUpdateU32LE(h, vertCount >>> 0);
  h = fnvUpdateU32LE(h, quads.length >>> 0);
  for (let i = 0; i < quads.length; i++) {
    h = fnvUpdateU32LE(h, quads[i]! >>> 0);
  }
  return h.toString(16).padStart(16, '0');
}

/**
 * Deterministic 64-bit FNV-1a hex hash of semantic tags, materials, creases, and flags.
 * Independent of topology (`quads`) and vertex geometry (`positions`).
 */
export function hashTags(
  vertZone: Uint8Array,
  vertFlags: Uint8Array,
  faceZone: Uint8Array,
  faceMaterial: Uint8Array,
  heCrease: Float32Array,
  heFlags: Uint8Array,
): string {
  let h = FNV1A_64_OFFSET;

  h = fnvUpdateByte(h, 1);
  h = fnvUpdateU32LE(h, vertZone.length >>> 0);
  h = fnvUpdateBytes(h, vertZone);

  h = fnvUpdateByte(h, 2);
  h = fnvUpdateU32LE(h, vertFlags.length >>> 0);
  h = fnvUpdateBytes(h, vertFlags);

  h = fnvUpdateByte(h, 3);
  h = fnvUpdateU32LE(h, faceZone.length >>> 0);
  h = fnvUpdateBytes(h, faceZone);

  h = fnvUpdateByte(h, 4);
  h = fnvUpdateU32LE(h, faceMaterial.length >>> 0);
  h = fnvUpdateBytes(h, faceMaterial);

  h = fnvUpdateByte(h, 5);
  h = fnvUpdateU32LE(h, heCrease.length >>> 0);
  for (let i = 0; i < heCrease.length; i++) {
    h = fnvUpdateF32LE(h, heCrease[i]!);
  }

  h = fnvUpdateByte(h, 6);
  h = fnvUpdateU32LE(h, heFlags.length >>> 0);
  h = fnvUpdateBytes(h, heFlags);

  return h.toString(16).padStart(16, '0');
}

export interface RawArchetypeInput {
  id: string;
  version: string;
  bindPose: BindPose;
  eyePivotOffset: Vec3Tuple;
  joints: JointDef[];
  positions: Float32Array;
  quads: Uint32Array;
  cornerUvs: Float32Array;
  boneIndices: Uint16Array;
  boneWeights: Float32Array;
  vertZone: Uint8Array;
  vertFlags: Uint8Array;
  faceZone: Uint8Array;
  faceMaterial: Uint8Array;
  heCrease: Float32Array;
  heFlags: Uint8Array;
  outlineWidth: Float32Array;
  faceNormalBlend: Float32Array;
  morphs: MorphTargetDef[];
}

export interface UnpackedArchetype {
  manifest: ArchetypeManifest;
  vertCount: number;
  faceCount: number;
  eyePivotOffset: Vec3Tuple;
  joints: JointDef[];
  positions: Float32Array;
  quads: Uint32Array;
  cornerUvs: Float32Array;
  boneIndices: Uint16Array;
  boneWeights: Float32Array;
  vertZone: Uint8Array;
  vertFlags: Uint8Array;
  faceZone: Uint8Array;
  faceMaterial: Uint8Array;
  heCrease: Float32Array;
  heFlags: Uint8Array;
  outlineWidth: Float32Array;
  faceNormalBlend: Float32Array;
  morphs: MorphTargetDef[];
}

function align4(n: number): number {
  return (n + 3) & ~3;
}

function assertFiniteArray(name: string, arr: Float32Array): void {
  for (let i = 0; i < arr.length; i++) {
    if (!Number.isFinite(arr[i]!)) {
      throw new Error(`packArchetype: non-finite value in ${name}[${i}]`);
    }
  }
}

function cloneJoints(joints: JointDef[]): JointDef[] {
  return joints.map((j) => ({
    name: j.name,
    parentIndex: j.parentIndex,
    restLocalPos: [j.restLocalPos[0], j.restLocalPos[1], j.restLocalPos[2]],
    restLocalRot: [j.restLocalRot[0], j.restLocalRot[1], j.restLocalRot[2], j.restLocalRot[3]],
    restWorldPos: [j.restWorldPos[0], j.restWorldPos[1], j.restWorldPos[2]],
    inverseBindMatrix: [...j.inverseBindMatrix],
    ...(j.aToTRot
      ? { aToTRot: [j.aToTRot[0], j.aToTRot[1], j.aToTRot[2], j.aToTRot[3]] as [number, number, number, number] }
      : {}),
  }));
}

function validateInput(input: RawArchetypeInput): { vertCount: number; faceCount: number } {
  if (!input.id || !input.version) {
    throw new Error('packArchetype: id and version must be non-empty');
  }
  if (input.positions.length === 0 || input.positions.length % 3 !== 0) {
    throw new Error(`packArchetype: invalid positions length ${input.positions.length}`);
  }
  if (input.quads.length === 0 || input.quads.length % 4 !== 0) {
    throw new Error(`packArchetype: invalid quads length ${input.quads.length}`);
  }

  const vertCount = input.positions.length / 3;
  const faceCount = input.quads.length / 4;

  const checkLen = (name: string, actual: number, expected: number): void => {
    if (actual !== expected) {
      throw new Error(`packArchetype: ${name} length ${actual} !== expected ${expected}`);
    }
  };

  checkLen('cornerUvs', input.cornerUvs.length, faceCount * 8);
  checkLen('boneIndices', input.boneIndices.length, vertCount * 4);
  checkLen('boneWeights', input.boneWeights.length, vertCount * 4);
  checkLen('vertZone', input.vertZone.length, vertCount);
  checkLen('vertFlags', input.vertFlags.length, vertCount);
  checkLen('faceZone', input.faceZone.length, faceCount);
  checkLen('faceMaterial', input.faceMaterial.length, faceCount);
  checkLen('heCrease', input.heCrease.length, faceCount * 4);
  checkLen('heFlags', input.heFlags.length, faceCount * 4);
  checkLen('outlineWidth', input.outlineWidth.length, vertCount);
  checkLen('faceNormalBlend', input.faceNormalBlend.length, vertCount);

  for (let i = 0; i < input.quads.length; i++) {
    if (input.quads[i]! >= vertCount) {
      throw new Error(`packArchetype: quad index ${input.quads[i]} out of bounds (vertCount=${vertCount})`);
    }
  }

  assertFiniteArray('positions', input.positions);
  assertFiniteArray('cornerUvs', input.cornerUvs);
  assertFiniteArray('boneWeights', input.boneWeights);
  assertFiniteArray('heCrease', input.heCrease);
  assertFiniteArray('outlineWidth', input.outlineWidth);
  assertFiniteArray('faceNormalBlend', input.faceNormalBlend);

  for (let m = 0; m < input.morphs.length; m++) {
    const morph = input.morphs[m]!;
    checkLen(`morphs[${m}](${morph.name}).deltas`, morph.deltas.length, vertCount * 3);
    assertFiniteArray(`morphs[${m}](${morph.name}).deltas`, morph.deltas);
  }

  return { vertCount, faceCount };
}

function writeF32Slice(view: DataView, byteOffset: number, arr: Float32Array): void {
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i]!;
    view.setFloat32(byteOffset + i * 4, v === 0 ? 0 : Math.fround(v), true);
  }
}

function writeU32Slice(view: DataView, byteOffset: number, arr: Uint32Array): void {
  for (let i = 0; i < arr.length; i++) {
    view.setUint32(byteOffset + i * 4, arr[i]!, true);
  }
}

function writeU16Slice(view: DataView, byteOffset: number, arr: Uint16Array): void {
  for (let i = 0; i < arr.length; i++) {
    view.setUint16(byteOffset + i * 2, arr[i]!, true);
  }
}

function writeU8Slice(bytes: Uint8Array, byteOffset: number, arr: Uint8Array): void {
  bytes.set(arr, byteOffset);
}

/**
 * Packs all TypedArrays into a single 4-byte-aligned little-endian ArrayBuffer
 * and generates the matching ArchetypeManifest with independent topologyHash & tagsHash.
 */
export function packArchetype(input: RawArchetypeInput): { manifest: ArchetypeManifest; binary: ArrayBuffer } {
  const { vertCount, faceCount } = validateInput(input);

  const topologyHash = hashTopology(input.quads, vertCount);
  const tagsHash = hashTags(
    input.vertZone,
    input.vertFlags,
    input.faceZone,
    input.faceMaterial,
    input.heCrease,
    input.heFlags,
  );

  let cursor = 0;
  const alloc = (byteLength: number, dtype: BinaryBufferSlice['dtype']): BinaryBufferSlice => {
    const byteOffset = align4(cursor);
    cursor = byteOffset + byteLength;
    return { byteOffset, byteLength, dtype };
  };

  const positionsSlice = alloc(input.positions.length * 4, 'f32');
  const quadsSlice = alloc(input.quads.length * 4, 'u32');
  const cornerUvsSlice = alloc(input.cornerUvs.length * 4, 'f32');
  const boneIndicesSlice = alloc(input.boneIndices.length * 2, 'u16');
  const boneWeightsSlice = alloc(input.boneWeights.length * 4, 'f32');
  const vertZoneSlice = alloc(input.vertZone.length, 'u8');
  const vertFlagsSlice = alloc(input.vertFlags.length, 'u8');
  const faceZoneSlice = alloc(input.faceZone.length, 'u8');
  const faceMaterialSlice = alloc(input.faceMaterial.length, 'u8');
  const heCreaseSlice = alloc(input.heCrease.length * 4, 'f32');
  const heFlagsSlice = alloc(input.heFlags.length, 'u8');
  const outlineWidthSlice = alloc(input.outlineWidth.length * 4, 'f32');
  const faceNormalBlendSlice = alloc(input.faceNormalBlend.length * 4, 'f32');

  const morphDeltasSlice =
    input.morphs.length > 0
      ? alloc(input.morphs.length * vertCount * 3 * 4, 'f32')
      : undefined;

  const totalBytes = align4(cursor);
  const binary = new ArrayBuffer(totalBytes);
  const view = new DataView(binary);
  const rawBytes = new Uint8Array(binary);

  writeF32Slice(view, positionsSlice.byteOffset, input.positions);
  writeU32Slice(view, quadsSlice.byteOffset, input.quads);
  writeF32Slice(view, cornerUvsSlice.byteOffset, input.cornerUvs);
  writeU16Slice(view, boneIndicesSlice.byteOffset, input.boneIndices);
  writeF32Slice(view, boneWeightsSlice.byteOffset, input.boneWeights);
  writeU8Slice(rawBytes, vertZoneSlice.byteOffset, input.vertZone);
  writeU8Slice(rawBytes, vertFlagsSlice.byteOffset, input.vertFlags);
  writeU8Slice(rawBytes, faceZoneSlice.byteOffset, input.faceZone);
  writeU8Slice(rawBytes, faceMaterialSlice.byteOffset, input.faceMaterial);
  writeF32Slice(view, heCreaseSlice.byteOffset, input.heCrease);
  writeU8Slice(rawBytes, heFlagsSlice.byteOffset, input.heFlags);
  writeF32Slice(view, outlineWidthSlice.byteOffset, input.outlineWidth);
  writeF32Slice(view, faceNormalBlendSlice.byteOffset, input.faceNormalBlend);

  if (morphDeltasSlice) {
    const strideBytes = vertCount * 3 * 4;
    for (let m = 0; m < input.morphs.length; m++) {
      writeF32Slice(view, morphDeltasSlice.byteOffset + m * strideBytes, input.morphs[m]!.deltas);
    }
  }

  const buffers: ArchetypeManifest['buffers'] = {
    positions: positionsSlice,
    quads: quadsSlice,
    cornerUvs: cornerUvsSlice,
    boneIndices: boneIndicesSlice,
    boneWeights: boneWeightsSlice,
    vertZone: vertZoneSlice,
    vertFlags: vertFlagsSlice,
    faceZone: faceZoneSlice,
    faceMaterial: faceMaterialSlice,
    heCrease: heCreaseSlice,
    heFlags: heFlagsSlice,
    outlineWidth: outlineWidthSlice,
    faceNormalBlend: faceNormalBlendSlice,
    ...(morphDeltasSlice ? { morphDeltas: morphDeltasSlice } : {}),
  };

  const manifest: ArchetypeManifest = {
    formatVersion: 1,
    id: input.id,
    version: input.version,
    bindPose: input.bindPose,
    topologyHash,
    tagsHash,
    vertCount,
    faceCount,
    eyePivotOffset: [input.eyePivotOffset[0], input.eyePivotOffset[1], input.eyePivotOffset[2]],
    joints: cloneJoints(input.joints),
    morphNames: input.morphs.map((m) => m.name),
    buffers,
  };

  return { manifest, binary };
}

function validateSlice(
  name: string,
  slice: BinaryBufferSlice | undefined,
  expectedDtype: BinaryBufferSlice['dtype'],
  expectedElementCount: number,
  binaryByteLength: number,
): BinaryBufferSlice {
  if (!slice) {
    throw new Error(`unpackArchetype: missing buffer slice "${name}"`);
  }
  if (slice.dtype !== expectedDtype) {
    throw new Error(`unpackArchetype: slice "${name}" dtype ${slice.dtype} !== expected ${expectedDtype}`);
  }
  if (!Number.isInteger(slice.byteOffset) || slice.byteOffset < 0 || slice.byteOffset % 4 !== 0) {
    throw new Error(`unpackArchetype: slice "${name}" invalid 4-byte aligned byteOffset ${slice.byteOffset}`);
  }
  const bpe = expectedDtype === 'u8' ? 1 : expectedDtype === 'u16' ? 2 : 4;
  const expectedByteLength = expectedElementCount * bpe;
  if (slice.byteLength !== expectedByteLength) {
    throw new Error(
      `unpackArchetype: slice "${name}" byteLength ${slice.byteLength} !== expected ${expectedByteLength}`,
    );
  }
  if (slice.byteOffset + slice.byteLength > binaryByteLength) {
    throw new Error(
      `unpackArchetype: slice "${name}" exceeds binary byteLength (${slice.byteOffset + slice.byteLength} > ${binaryByteLength})`,
    );
  }
  return slice;
}

function readF32Slice(view: DataView, slice: BinaryBufferSlice): Float32Array {
  const len = slice.byteLength / 4;
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = view.getFloat32(slice.byteOffset + i * 4, true);
  }
  return out;
}

function readU32Slice(view: DataView, slice: BinaryBufferSlice): Uint32Array {
  const len = slice.byteLength / 4;
  const out = new Uint32Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = view.getUint32(slice.byteOffset + i * 4, true);
  }
  return out;
}

function readU16Slice(view: DataView, slice: BinaryBufferSlice): Uint16Array {
  const len = slice.byteLength / 2;
  const out = new Uint16Array(len);
  for (let i = 0; i < len; i++) {
    out[i] = view.getUint16(slice.byteOffset + i * 2, true);
  }
  return out;
}

function readU8Slice(bytes: Uint8Array, slice: BinaryBufferSlice): Uint8Array {
  return bytes.slice(slice.byteOffset, slice.byteOffset + slice.byteLength);
}

/**
 * Validates manifest version, buffer bounds, topologyHash, and tagsHash,
 * returning typed copies of all archetype buffers, joints, and morph targets.
 */
export function unpackArchetype(manifest: ArchetypeManifest, binary: ArrayBuffer): UnpackedArchetype {
  if (manifest.formatVersion !== 1) {
    throw new Error(`unpackArchetype: unsupported formatVersion ${String(manifest.formatVersion)}`);
  }
  if (!Number.isInteger(manifest.vertCount) || manifest.vertCount <= 0) {
    throw new Error(`unpackArchetype: invalid vertCount ${manifest.vertCount}`);
  }
  if (!Number.isInteger(manifest.faceCount) || manifest.faceCount <= 0) {
    throw new Error(`unpackArchetype: invalid faceCount ${manifest.faceCount}`);
  }

  const { vertCount, faceCount, buffers } = manifest;
  const binLen = binary.byteLength;
  const view = new DataView(binary);
  const rawBytes = new Uint8Array(binary);

  const positions = readF32Slice(view, validateSlice('positions', buffers.positions, 'f32', vertCount * 3, binLen));
  const quads = readU32Slice(view, validateSlice('quads', buffers.quads, 'u32', faceCount * 4, binLen));
  const cornerUvs = readF32Slice(view, validateSlice('cornerUvs', buffers.cornerUvs, 'f32', faceCount * 8, binLen));
  const boneIndices = readU16Slice(view, validateSlice('boneIndices', buffers.boneIndices, 'u16', vertCount * 4, binLen));
  const boneWeights = readF32Slice(view, validateSlice('boneWeights', buffers.boneWeights, 'f32', vertCount * 4, binLen));
  const vertZone = readU8Slice(rawBytes, validateSlice('vertZone', buffers.vertZone, 'u8', vertCount, binLen));
  const vertFlags = readU8Slice(rawBytes, validateSlice('vertFlags', buffers.vertFlags, 'u8', vertCount, binLen));
  const faceZone = readU8Slice(rawBytes, validateSlice('faceZone', buffers.faceZone, 'u8', faceCount, binLen));
  const faceMaterial = readU8Slice(rawBytes, validateSlice('faceMaterial', buffers.faceMaterial, 'u8', faceCount, binLen));
  const heCrease = readF32Slice(view, validateSlice('heCrease', buffers.heCrease, 'f32', faceCount * 4, binLen));
  const heFlags = readU8Slice(rawBytes, validateSlice('heFlags', buffers.heFlags, 'u8', faceCount * 4, binLen));
  const outlineWidth = readF32Slice(view, validateSlice('outlineWidth', buffers.outlineWidth, 'f32', vertCount, binLen));
  const faceNormalBlend = readF32Slice(
    view,
    validateSlice('faceNormalBlend', buffers.faceNormalBlend, 'f32', vertCount, binLen),
  );

  for (let i = 0; i < quads.length; i++) {
    if (quads[i]! >= vertCount) {
      throw new Error(`unpackArchetype: quad index ${quads[i]} out of bounds (vertCount=${vertCount})`);
    }
  }

  const computedTopologyHash = hashTopology(quads, vertCount);
  if (computedTopologyHash !== manifest.topologyHash) {
    throw new Error(
      `unpackArchetype: topologyHash mismatch (manifest=${manifest.topologyHash}, computed=${computedTopologyHash})`,
    );
  }

  const computedTagsHash = hashTags(vertZone, vertFlags, faceZone, faceMaterial, heCrease, heFlags);
  if (computedTagsHash !== manifest.tagsHash) {
    throw new Error(`unpackArchetype: tagsHash mismatch (manifest=${manifest.tagsHash}, computed=${computedTagsHash})`);
  }

  const morphs: MorphTargetDef[] = [];
  if (manifest.morphNames.length > 0) {
    const morphSlice = validateSlice(
      'morphDeltas',
      buffers.morphDeltas,
      'f32',
      manifest.morphNames.length * vertCount * 3,
      binLen,
    );
    const flatMorphs = readF32Slice(view, morphSlice);
    const stride = vertCount * 3;
    for (let m = 0; m < manifest.morphNames.length; m++) {
      morphs.push({
        name: manifest.morphNames[m]!,
        deltas: flatMorphs.slice(m * stride, (m + 1) * stride),
      });
    }
  } else if (buffers.morphDeltas) {
    validateSlice('morphDeltas', buffers.morphDeltas, 'f32', 0, binLen);
  }

  return {
    manifest: {
      ...manifest,
      eyePivotOffset: [manifest.eyePivotOffset[0], manifest.eyePivotOffset[1], manifest.eyePivotOffset[2]],
      joints: cloneJoints(manifest.joints),
      morphNames: [...manifest.morphNames],
      buffers: { ...manifest.buffers },
    },
    vertCount,
    faceCount,
    eyePivotOffset: [manifest.eyePivotOffset[0], manifest.eyePivotOffset[1], manifest.eyePivotOffset[2]],
    joints: cloneJoints(manifest.joints),
    positions,
    quads,
    cornerUvs,
    boneIndices,
    boneWeights,
    vertZone,
    vertFlags,
    faceZone,
    faceMaterial,
    heCrease,
    heFlags,
    outlineWidth,
    faceNormalBlend,
    morphs,
  };
}
