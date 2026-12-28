import type { OutlinePackingMode } from '../types.ts';
import {
  GLB_CHUNK_BIN,
  GLB_CHUNK_JSON,
  GLB_MAGIC,
  GLB_VERSION,
  GLTF_COMPONENT_TYPE,
} from './GltfPacker.ts';

export interface GltfBufferView {
  buffer: number;
  byteOffset?: number;
  byteLength: number;
  byteStride?: number;
  target?: number;
}

export interface GltfAccessor {
  bufferView?: number;
  byteOffset?: number;
  componentType: number;
  count: number;
  type: 'SCALAR' | 'VEC2' | 'VEC3' | 'VEC4' | 'MAT2' | 'MAT3' | 'MAT4';
  min?: number[];
  max?: number[];
  normalized?: boolean;
}

export interface GltfPrimitive {
  attributes: Record<string, number>;
  indices?: number;
  material?: number;
  mode?: number;
  targets?: Record<string, number>[];
}

export interface GltfMesh {
  name?: string;
  primitives: GltfPrimitive[];
  weights?: number[];
  extras?: Record<string, unknown>;
}

export interface GltfNode {
  name?: string;
  children?: number[];
  translation?: number[];
  rotation?: number[];
  scale?: number[];
  matrix?: number[];
  mesh?: number;
  skin?: number;
  extras?: Record<string, unknown>;
}

export interface GltfSkin {
  name?: string;
  skeleton?: number;
  joints: number[];
  inverseBindMatrices?: number;
}

export interface GltfAnimationSampler {
  input: number;
  interpolation?: 'LINEAR' | 'STEP' | 'CUBICSPLINE';
  output: number;
}

export interface GltfAnimationChannel {
  sampler: number;
  target: {
    node?: number;
    path: 'translation' | 'rotation' | 'scale' | 'weights';
  };
}

export interface GltfAnimation {
  name?: string;
  samplers: GltfAnimationSampler[];
  channels: GltfAnimationChannel[];
}

export interface GltfRootJson {
  asset?: { version?: string; generator?: string };
  extensionsUsed?: string[];
  extensionsRequired?: string[];
  extensions?: Record<string, unknown>;
  scene?: number;
  scenes?: { name?: string; nodes?: number[] }[];
  nodes?: GltfNode[];
  meshes?: GltfMesh[];
  skins?: GltfSkin[];
  materials?: Record<string, unknown>[];
  buffers?: { byteLength: number }[];
  bufferViews?: GltfBufferView[];
  accessors?: GltfAccessor[];
  animations?: GltfAnimation[];
}

export interface ParsedGlb {
  header: {
    magic: number;
    version: number;
    length: number;
  };
  json: GltfRootJson;
  bin: Uint8Array | null;
  jsonChunkByteLength: number;
  binChunkByteLength: number;
}

export interface ValidateGlbOptions {
  expectedOutlinePacking?: OutlinePackingMode;
}

export interface GlbValidationStats {
  byteLength: number;
  vertexCount: number;
  triangleCount: number;
  jointCount: number;
  morphTargetCount: number;
  animationCount: number;
  animationChannelCount: number;
  hasColor0: boolean;
  hasTexcoord1: boolean;
  hasTexcoord2: boolean;
  hasControlRigMeta: boolean;
}

export interface GlbValidationResult {
  ok: boolean;
  errors: string[];
  stats: GlbValidationStats;
}

const ACCESSOR_COMPONENTS: Record<string, number> = {
  SCALAR: 1,
  VEC2: 2,
  VEC3: 3,
  VEC4: 4,
  MAT2: 4,
  MAT3: 9,
  MAT4: 16,
};

const COMPONENT_BYTE_SIZE: Record<number, number> = {
  [GLTF_COMPONENT_TYPE.BYTE]: 1,
  [GLTF_COMPONENT_TYPE.UNSIGNED_BYTE]: 1,
  [GLTF_COMPONENT_TYPE.SHORT]: 2,
  [GLTF_COMPONENT_TYPE.UNSIGNED_SHORT]: 2,
  [GLTF_COMPONENT_TYPE.UNSIGNED_INT]: 4,
  [GLTF_COMPONENT_TYPE.FLOAT]: 4,
};

export type DecodedAccessorArray =
  | Float32Array
  | Uint32Array
  | Uint16Array
  | Int16Array
  | Uint8Array
  | Int8Array;

/**
 * Parses a binary glTF 2.0 (.glb) container into its header, JSON root, and BIN chunk.
 */
export function parseGlb(buffer: ArrayBuffer): ParsedGlb {
  if (!(buffer instanceof ArrayBuffer)) {
    throw new Error('parseGlb: expected ArrayBuffer');
  }
  if (buffer.byteLength < 12) {
    throw new Error(`parseGlb: buffer too small (${buffer.byteLength} bytes, minimum 12)`);
  }

  const view = new DataView(buffer);
  const magic = view.getUint32(0, true);
  const version = view.getUint32(4, true);
  const length = view.getUint32(8, true);

  if (magic !== GLB_MAGIC) {
    throw new Error(
      `parseGlb: invalid GLB magic 0x${magic.toString(16)}, expected 0x${GLB_MAGIC.toString(16)}`,
    );
  }
  if (version !== GLB_VERSION) {
    throw new Error(`parseGlb: unsupported GLB version ${version}, expected ${GLB_VERSION}`);
  }
  if (length !== buffer.byteLength) {
    throw new Error(
      `parseGlb: header length (${length}) does not match buffer byteLength (${buffer.byteLength})`,
    );
  }
  if ((length & 3) !== 0) {
    throw new Error(`parseGlb: total length (${length}) is not 4-byte aligned`);
  }

  let offset = 12;
  if (offset + 8 > length) {
    throw new Error('parseGlb: missing JSON chunk header');
  }

  const jsonChunkByteLength = view.getUint32(offset, true);
  const jsonChunkType = view.getUint32(offset + 4, true);
  offset += 8;

  if (jsonChunkType !== GLB_CHUNK_JSON) {
    throw new Error(
      `parseGlb: first chunk type is 0x${jsonChunkType.toString(16)}, expected JSON (0x${GLB_CHUNK_JSON.toString(16)})`,
    );
  }
  if ((jsonChunkByteLength & 3) !== 0) {
    throw new Error(`parseGlb: JSON chunk length (${jsonChunkByteLength}) is not 4-byte aligned`);
  }
  if (offset + jsonChunkByteLength > length) {
    throw new Error('parseGlb: JSON chunk exceeds GLB length');
  }

  const jsonBytes = new Uint8Array(buffer, offset, jsonChunkByteLength);
  const jsonText = new TextDecoder('utf-8', { fatal: true }).decode(jsonBytes);
  const json = JSON.parse(jsonText) as GltfRootJson;
  if (typeof json !== 'object' || json === null || Array.isArray(json)) {
    throw new Error('parseGlb: glTF JSON root must be an object');
  }
  offset += jsonChunkByteLength;

  let bin: Uint8Array | null = null;
  let binChunkByteLength = 0;

  while (offset < length) {
    if (offset + 8 > length) {
      throw new Error(`parseGlb: truncated chunk header at byte ${offset}`);
    }
    const chunkLen = view.getUint32(offset, true);
    const chunkType = view.getUint32(offset + 4, true);
    offset += 8;
    if ((chunkLen & 3) !== 0) {
      throw new Error(`parseGlb: chunk length (${chunkLen}) at byte ${offset - 8} is not 4-byte aligned`);
    }
    if (offset + chunkLen > length) {
      throw new Error(`parseGlb: chunk at byte ${offset - 8} exceeds GLB length`);
    }
    if (chunkType === GLB_CHUNK_BIN) {
      if (bin !== null) {
        throw new Error('parseGlb: multiple BIN chunks found');
      }
      bin = new Uint8Array(buffer, offset, chunkLen);
      binChunkByteLength = chunkLen;
    }
    offset += chunkLen;
  }

  return {
    header: { magic, version, length },
    json,
    bin,
    jsonChunkByteLength,
    binChunkByteLength,
  };
}

function createDecodedArray(
  componentType: number,
  totalElements: number,
): DecodedAccessorArray {
  switch (componentType) {
    case GLTF_COMPONENT_TYPE.BYTE:
      return new Int8Array(totalElements);
    case GLTF_COMPONENT_TYPE.UNSIGNED_BYTE:
      return new Uint8Array(totalElements);
    case GLTF_COMPONENT_TYPE.SHORT:
      return new Int16Array(totalElements);
    case GLTF_COMPONENT_TYPE.UNSIGNED_SHORT:
      return new Uint16Array(totalElements);
    case GLTF_COMPONENT_TYPE.UNSIGNED_INT:
      return new Uint32Array(totalElements);
    case GLTF_COMPONENT_TYPE.FLOAT:
      return new Float32Array(totalElements);
    default:
      throw new Error(`Unsupported accessor componentType ${componentType}`);
  }
}

function readDataViewScalar(
  view: DataView,
  byteOffset: number,
  componentType: number,
): number {
  switch (componentType) {
    case GLTF_COMPONENT_TYPE.BYTE:
      return view.getInt8(byteOffset);
    case GLTF_COMPONENT_TYPE.UNSIGNED_BYTE:
      return view.getUint8(byteOffset);
    case GLTF_COMPONENT_TYPE.SHORT:
      return view.getInt16(byteOffset, true);
    case GLTF_COMPONENT_TYPE.UNSIGNED_SHORT:
      return view.getUint16(byteOffset, true);
    case GLTF_COMPONENT_TYPE.UNSIGNED_INT:
      return view.getUint32(byteOffset, true);
    case GLTF_COMPONENT_TYPE.FLOAT:
      return view.getFloat32(byteOffset, true);
    default:
      throw new Error(`Unsupported accessor componentType ${componentType}`);
  }
}

/**
 * Extracts and decodes an accessor's elements from a parsed GLB container.
 */
export function readAccessor(
  parsed: ParsedGlb,
  accessorIndex: number,
): {
  values: DecodedAccessorArray;
  componentCount: number;
  count: number;
  accessor: GltfAccessor;
} {
  const accessors = parsed.json.accessors;
  const bufferViews = parsed.json.bufferViews;
  if (!accessors || accessorIndex < 0 || accessorIndex >= accessors.length) {
    throw new Error(`readAccessor: invalid accessor index ${accessorIndex}`);
  }
  const accessor = accessors[accessorIndex];
  const componentCount = ACCESSOR_COMPONENTS[accessor.type];
  if (!componentCount) {
    throw new Error(`readAccessor: unsupported accessor type "${String(accessor.type)}"`);
  }
  const compSize = COMPONENT_BYTE_SIZE[accessor.componentType];
  if (!compSize) {
    throw new Error(`readAccessor: unsupported componentType ${accessor.componentType}`);
  }
  if (accessor.bufferView === undefined) {
    throw new Error(`readAccessor: accessor ${accessorIndex} has no bufferView`);
  }
  if (!bufferViews || accessor.bufferView < 0 || accessor.bufferView >= bufferViews.length) {
    throw new Error(`readAccessor: invalid bufferView ${accessor.bufferView}`);
  }
  if (!parsed.bin) {
    throw new Error('readAccessor: GLB has no BIN chunk');
  }

  const bv = bufferViews[accessor.bufferView];
  const bvOffset = bv.byteOffset ?? 0;
  const accOffset = accessor.byteOffset ?? 0;
  const elemBytes = componentCount * compSize;
  const stride = bv.byteStride ?? elemBytes;

  if (stride < elemBytes) {
    throw new Error(`readAccessor: byteStride (${stride}) < element size (${elemBytes})`);
  }
  const requiredBvBytes =
    accessor.count === 0 ? 0 : accOffset + (accessor.count - 1) * stride + elemBytes;
  if (accOffset < 0 || requiredBvBytes > bv.byteLength) {
    throw new Error(
      `readAccessor: accessor ${accessorIndex} exceeds bufferView ${accessor.bufferView} bounds`,
    );
  }
  if (bvOffset < 0 || bvOffset + bv.byteLength > parsed.bin.byteLength) {
    throw new Error(
      `readAccessor: bufferView ${accessor.bufferView} exceeds BIN chunk bounds`,
    );
  }

  const view = new DataView(
    parsed.bin.buffer,
    parsed.bin.byteOffset,
    parsed.bin.byteLength,
  );
  const values = createDecodedArray(accessor.componentType, accessor.count * componentCount);

  for (let i = 0; i < accessor.count; i++) {
    const baseByte = bvOffset + accOffset + i * stride;
    const outBase = i * componentCount;
    for (let c = 0; c < componentCount; c++) {
      values[outBase + c] = readDataViewScalar(
        view,
        baseByte + c * compSize,
        accessor.componentType,
      );
    }
  }

  return { values, componentCount, count: accessor.count, accessor };
}

/**
 * Validates a binary glTF 2.0 (.glb) buffer for structural integrity, unit-scale skeleton,
 * finite numeric values, valid skinning weights/IBMs, compliant outline packing, and animation channels.
 */
export function validateGlb(
  buffer: ArrayBuffer,
  options?: ValidateGlbOptions,
): GlbValidationResult {
  const expectedOutlinePacking = options?.expectedOutlinePacking ?? 'texcoord';
  const errors: string[] = [];
  const stats: GlbValidationStats = {
    byteLength: buffer instanceof ArrayBuffer ? buffer.byteLength : 0,
    vertexCount: 0,
    triangleCount: 0,
    jointCount: 0,
    morphTargetCount: 0,
    animationCount: 0,
    animationChannelCount: 0,
    hasColor0: false,
    hasTexcoord1: false,
    hasTexcoord2: false,
    hasControlRigMeta: false,
  };

  let parsed: ParsedGlb;
  try {
    parsed = parseGlb(buffer);
  } catch (err) {
    errors.push(err instanceof Error ? err.message : String(err));
    return { ok: false, errors, stats };
  }

  const json = parsed.json;
  if (json.asset?.version !== '2.0') {
    errors.push(`Invalid glTF asset.version: expected "2.0", got "${String(json.asset?.version)}"`);
  }

  const buffers = json.buffers ?? [];
  const bufferViews = json.bufferViews ?? [];
  const accessors = json.accessors ?? [];
  const nodes = json.nodes ?? [];
  const meshes = json.meshes ?? [];
  const skins = json.skins ?? [];
  const animations = json.animations ?? [];

  // 1. Validate buffers & bufferViews
  if (buffers.length === 0) {
    errors.push('Missing glTF buffers array entry');
  } else {
    const buf0 = buffers[0];
    if (!Number.isInteger(buf0.byteLength) || buf0.byteLength < 0) {
      errors.push(`Invalid buffers[0].byteLength: ${buf0.byteLength}`);
    } else if (!parsed.bin || buf0.byteLength > parsed.bin.byteLength) {
      errors.push(
        `buffers[0].byteLength (${buf0.byteLength}) exceeds BIN chunk byteLength (${parsed.bin?.byteLength ?? 0})`,
      );
    }
  }

  for (let i = 0; i < bufferViews.length; i++) {
    const bv = bufferViews[i];
    const byteOffset = bv.byteOffset ?? 0;
    if (bv.buffer < 0 || bv.buffer >= buffers.length) {
      errors.push(`bufferView[${i}] references invalid buffer ${bv.buffer}`);
      continue;
    }
    if (byteOffset < 0 || bv.byteLength < 0) {
      errors.push(`bufferView[${i}] has negative offset or length`);
      continue;
    }
    if ((byteOffset & 3) !== 0) {
      errors.push(`bufferView[${i}].byteOffset (${byteOffset}) is not 4-byte aligned`);
    }
    const maxLen = parsed.bin ? Math.min(buffers[bv.buffer].byteLength, parsed.bin.byteLength) : 0;
    if (byteOffset + bv.byteLength > maxLen) {
      errors.push(`bufferView[${i}] (${byteOffset} + ${bv.byteLength}) exceeds buffer bounds (${maxLen})`);
    }
  }

  // 2. Decode & validate every accessor for bounds, NaN/Infinity, and min/max
  const decodedCache = new Map<
    number,
    { values: DecodedAccessorArray; componentCount: number; count: number; accessor: GltfAccessor }
  >();

  for (let i = 0; i < accessors.length; i++) {
    try {
      const dec = readAccessor(parsed, i);
      decodedCache.set(i, dec);
      const { values, componentCount, count, accessor } = dec;
      if (count <= 0) {
        errors.push(`accessor[${i}] has non-positive count ${count}`);
      }
      for (let k = 0; k < values.length; k++) {
        if (!Number.isFinite(values[k])) {
          errors.push(`accessor[${i}] contains non-finite value (${values[k]}) at index ${k}`);
          break;
        }
      }
      if (accessor.min !== undefined || accessor.max !== undefined) {
        if (
          !Array.isArray(accessor.min) ||
          !Array.isArray(accessor.max) ||
          accessor.min.length !== componentCount ||
          accessor.max.length !== componentCount
        ) {
          errors.push(`accessor[${i}] min/max arrays must both have length ${componentCount}`);
        } else {
          for (let c = 0; c < componentCount; c++) {
            if (accessor.min[c] > accessor.max[c]) {
              errors.push(`accessor[${i}] min[${c}] (${accessor.min[c]}) > max[${c}] (${accessor.max[c]})`);
            }
          }
          for (let elem = 0; elem < count; elem++) {
            for (let c = 0; c < componentCount; c++) {
              const v = values[elem * componentCount + c];
              if (v < accessor.min[c] - 1e-4 || v > accessor.max[c] + 1e-4) {
                errors.push(
                  `accessor[${i}] value ${v} at [${elem},${c}] outside declared [min, max] = [${accessor.min[c]}, ${accessor.max[c]}]`,
                );
                elem = count;
                break;
              }
            }
          }
        }
      }
    } catch (err) {
      errors.push(err instanceof Error ? err.message : String(err));
    }
  }

  // 2b. Validate scenes & root node references
  const scenes = json.scenes ?? [];
  if (json.scene !== undefined && (json.scene < 0 || json.scene >= scenes.length)) {
    errors.push(`Invalid default scene index ${json.scene}`);
  }
  for (let sc = 0; sc < scenes.length; sc++) {
    const rootNodes = scenes[sc].nodes ?? [];
    for (let r = 0; r < rootNodes.length; r++) {
      if (rootNodes[r] < 0 || rootNodes[r] >= nodes.length) {
        errors.push(`scene[${sc}].nodes[${r}] references invalid node ${rootNodes[r]}`);
      }
    }
  }

  // 3. Validate skins & joint nodes
  const jointNodeSet = new Set<number>();
  for (let s = 0; s < skins.length; s++) {
    const skin = skins[s];
    if (!Array.isArray(skin.joints) || skin.joints.length === 0) {
      errors.push(`skin[${s}] has no joints`);
      continue;
    }
    stats.jointCount += skin.joints.length;

    for (let j = 0; j < skin.joints.length; j++) {
      const nodeIdx = skin.joints[j];
      if (!Number.isInteger(nodeIdx) || nodeIdx < 0 || nodeIdx >= nodes.length) {
        errors.push(`skin[${s}].joints[${j}] references invalid node ${nodeIdx}`);
        continue;
      }
      jointNodeSet.add(nodeIdx);
      const node = nodes[nodeIdx];
      if (node.scale !== undefined) {
        const sc = node.scale;
        if (
          sc.length !== 3 ||
          Math.abs(sc[0] - 1) > 1e-5 ||
          Math.abs(sc[1] - 1) > 1e-5 ||
          Math.abs(sc[2] - 1) > 1e-5
        ) {
          errors.push(
            `Joint node[${nodeIdx}] ("${node.name ?? ''}") has non-unit scale [${sc.join(', ')}]`,
          );
        }
      }
      if (node.matrix !== undefined) {
        const m = node.matrix;
        if (m.length !== 16) {
          errors.push(`Joint node[${nodeIdx}] matrix must have 16 elements`);
        } else {
          const sx = Math.hypot(m[0], m[1], m[2]);
          const sy = Math.hypot(m[4], m[5], m[6]);
          const sz = Math.hypot(m[8], m[9], m[10]);
          if (Math.abs(sx - 1) > 1e-4 || Math.abs(sy - 1) > 1e-4 || Math.abs(sz - 1) > 1e-4) {
            errors.push(`Joint node[${nodeIdx}] matrix has non-unit scale (${sx}, ${sy}, ${sz})`);
          }
        }
      }
      if (node.rotation !== undefined) {
        const q = node.rotation;
        const norm = Math.hypot(q[0] ?? 0, q[1] ?? 0, q[2] ?? 0, q[3] ?? 0);
        if (Math.abs(norm - 1) > 1e-3) {
          errors.push(`Joint node[${nodeIdx}] rotation quaternion is not unit length (${norm})`);
        }
      }
    }

    if (skin.inverseBindMatrices === undefined) {
      errors.push(`skin[${s}] is missing inverseBindMatrices accessor`);
    } else {
      const ibm = decodedCache.get(skin.inverseBindMatrices);
      if (!ibm) {
        errors.push(`skin[${s}] inverseBindMatrices accessor ${skin.inverseBindMatrices} missing`);
      } else {
        if (ibm.accessor.type !== 'MAT4' || ibm.accessor.componentType !== GLTF_COMPONENT_TYPE.FLOAT) {
          errors.push(`skin[${s}] inverseBindMatrices must be MAT4 FLOAT`);
        }
        if (ibm.count !== skin.joints.length) {
          errors.push(
            `skin[${s}].joints.length (${skin.joints.length}) !== ibmAccessor.count (${ibm.count})`,
          );
        } else {
          for (let j = 0; j < ibm.count; j++) {
            const base = j * 16;
            const sx = Math.hypot(ibm.values[base], ibm.values[base + 1], ibm.values[base + 2]);
            const sy = Math.hypot(ibm.values[base + 4], ibm.values[base + 5], ibm.values[base + 6]);
            const sz = Math.hypot(ibm.values[base + 8], ibm.values[base + 9], ibm.values[base + 10]);
            if (Math.abs(sx - 1) > 1e-3 || Math.abs(sy - 1) > 1e-3 || Math.abs(sz - 1) > 1e-3) {
              errors.push(
                `skin[${s}] inverseBindMatrix[${j}] has non-unit scale (${sx}, ${sy}, ${sz})`,
              );
            }
          }
        }
      }
    }
  }

  // Check root armature extras.controlRigMeta
  for (let n = 0; n < nodes.length; n++) {
    const extras = nodes[n].extras;
    if (extras && typeof extras === 'object' && 'controlRigMeta' in extras && extras.controlRigMeta != null) {
      stats.hasControlRigMeta = true;
      break;
    }
  }

  // 4. Validate meshes, primitives, skinning weights, morphs, and outline packing
  if (meshes.length === 0) {
    errors.push('GLB contains no meshes');
  }

  const seenPositionAccessors = new Set<number>();
  for (let m = 0; m < meshes.length; m++) {
    const mesh = meshes[m];
    let meshMorphCount = 0;
    const meshNode = nodes.find((n) => n.mesh === m);
    const skinIdx = meshNode?.skin;
    const meshSkinJointCount =
      skinIdx !== undefined && skins[skinIdx] ? skins[skinIdx].joints.length : 0;

    for (let p = 0; p < mesh.primitives.length; p++) {
      const prim = mesh.primitives[p];
      const attrs = prim.attributes ?? {};

      const posIdx = attrs.POSITION;
      if (posIdx === undefined) {
        errors.push(`mesh[${m}].primitive[${p}] missing POSITION`);
        continue;
      }
      const posDec = decodedCache.get(posIdx);
      if (!posDec) {
        errors.push(`mesh[${m}].primitive[${p}] invalid POSITION accessor`);
        continue;
      }
      if (!posDec.accessor.min || !posDec.accessor.max) {
        errors.push(`mesh[${m}].primitive[${p}] POSITION accessor missing required min/max`);
      }

      const vertCount = posDec.count;
      if (!seenPositionAccessors.has(posIdx)) {
        seenPositionAccessors.add(posIdx);
        stats.vertexCount += vertCount;
      }

      if (attrs.NORMAL === undefined) {
        errors.push(`mesh[${m}].primitive[${p}] missing NORMAL`);
      }
      if (attrs.TEXCOORD_0 === undefined) {
        errors.push(`mesh[${m}].primitive[${p}] missing TEXCOORD_0`);
      }

      for (const [attrName, accIdx] of Object.entries(attrs)) {
        const dec = decodedCache.get(accIdx);
        if (!dec) {
          errors.push(`mesh[${m}].primitive[${p}] attribute ${attrName} references invalid accessor ${accIdx}`);
          continue;
        }
        if (dec.count !== vertCount) {
          errors.push(
            `mesh[${m}].primitive[${p}] attribute ${attrName} count (${dec.count}) !== POSITION count (${vertCount})`,
          );
        }
      }

      // Indices check
      if (prim.indices !== undefined) {
        const idxDec = decodedCache.get(prim.indices);
        if (!idxDec) {
          errors.push(`mesh[${m}].primitive[${p}] invalid indices accessor ${prim.indices}`);
        } else {
          if (idxDec.count % 3 !== 0) {
            errors.push(`mesh[${m}].primitive[${p}] index count (${idxDec.count}) is not divisible by 3`);
          }
          stats.triangleCount += Math.floor(idxDec.count / 3);
          for (let i = 0; i < idxDec.values.length; i++) {
            const idx = idxDec.values[i];
            if (idx < 0 || idx >= vertCount) {
              errors.push(
                `mesh[${m}].primitive[${p}] index ${idx} at [${i}] out of range [0, ${vertCount - 1}]`,
              );
              break;
            }
          }
        }
      }

      // Outline packing compliance checks
      const hasColor0 = attrs.COLOR_0 !== undefined;
      const hasTexcoord1 = attrs.TEXCOORD_1 !== undefined;
      const hasTexcoord2 = attrs.TEXCOORD_2 !== undefined;
      stats.hasColor0 = stats.hasColor0 || hasColor0;
      stats.hasTexcoord1 = stats.hasTexcoord1 || hasTexcoord1;
      stats.hasTexcoord2 = stats.hasTexcoord2 || hasTexcoord2;

      if (expectedOutlinePacking === 'texcoord') {
        if (hasColor0) {
          errors.push(
            `mesh[${m}].primitive[${p}] emits COLOR_0 in 'texcoord' mode (breaks glTF baseColor)`,
          );
        }
        if (!hasTexcoord1) {
          errors.push(`mesh[${m}].primitive[${p}] missing TEXCOORD_1 in 'texcoord' mode`);
        } else {
          const tc1 = decodedCache.get(attrs.TEXCOORD_1);
          if (tc1) {
            for (let i = 0; i < tc1.values.length; i++) {
              const v = tc1.values[i];
              if (v < -1e-6 || v > 1 + 1e-6) {
                errors.push(`TEXCOORD_1 value ${v} at [${i}] outside [0, 1]`);
                break;
              }
            }
          }
        }
        if (!hasTexcoord2) {
          errors.push(`mesh[${m}].primitive[${p}] missing TEXCOORD_2 in 'texcoord' mode`);
        }
      } else {
        if (!hasColor0) {
          errors.push(`mesh[${m}].primitive[${p}] missing COLOR_0 in 'color0' mode`);
        } else {
          const c0 = decodedCache.get(attrs.COLOR_0);
          if (c0) {
            for (let i = 0; i < c0.values.length; i++) {
              const v = c0.values[i];
              if (v < -1e-6 || v > 1 + 1e-6) {
                errors.push(`COLOR_0 value ${v} at [${i}] outside [0, 1]`);
                break;
              }
            }
          }
        }
      }

      // JOINTS_0 & WEIGHTS_0 validation
      if (attrs.JOINTS_0 !== undefined && attrs.WEIGHTS_0 !== undefined) {
        const jDec = decodedCache.get(attrs.JOINTS_0);
        const wDec = decodedCache.get(attrs.WEIGHTS_0);
        if (jDec && wDec) {
          for (let v = 0; v < vertCount; v++) {
            const base = v * 4;
            let sum = 0;
            for (let k = 0; k < 4; k++) {
              const ji = jDec.values[base + k];
              const wi = wDec.values[base + k];
              if (meshSkinJointCount > 0 && (ji < 0 || ji >= meshSkinJointCount)) {
                errors.push(
                  `JOINTS_0 index ${ji} at vertex ${v} out of range [0, ${meshSkinJointCount - 1}]`,
                );
                v = vertCount;
                break;
              }
              if (wi < -1e-6) {
                errors.push(`WEIGHTS_0 negative weight ${wi} at vertex ${v}`);
                v = vertCount;
                break;
              }
              sum += wi;
            }
            if (v < vertCount && Math.abs(sum - 1.0) > 1e-4) {
              errors.push(`WEIGHTS_0 at vertex ${v} sum to ${sum} (expected 1.0 ± 1e-4)`);
              break;
            }
          }
        }
      }

      // Morph targets check
      if (prim.targets) {
        if (prim.targets.length > meshMorphCount) {
          meshMorphCount = prim.targets.length;
        }
        for (let t = 0; t < prim.targets.length; t++) {
          const target = prim.targets[t];
          if (target.POSITION === undefined) {
            errors.push(`mesh[${m}].primitive[${p}].targets[${t}] missing POSITION`);
          }
          for (const [tAttr, tAccIdx] of Object.entries(target)) {
            const dec = decodedCache.get(tAccIdx);
            if (!dec) {
              errors.push(`Morph target[${t}].${tAttr} references invalid accessor ${tAccIdx}`);
              continue;
            }
            if (dec.count !== vertCount) {
              errors.push(
                `Morph target[${t}].${tAttr} count (${dec.count}) !== vertexCount (${vertCount})`,
              );
            }
            if (tAttr === 'POSITION' && (!dec.accessor.min || !dec.accessor.max)) {
              errors.push(`Morph target[${t}].POSITION missing required min/max`);
            }
          }
        }
      }
    }
    stats.morphTargetCount += meshMorphCount;
  }

  // 5. Validate animations
  stats.animationCount = animations.length;
  for (let a = 0; a < animations.length; a++) {
    const anim = animations[a];
    stats.animationChannelCount += anim.channels.length;

    for (let s = 0; s < anim.samplers.length; s++) {
      const sampler = anim.samplers[s];
      const inDec = decodedCache.get(sampler.input);
      const outDec = decodedCache.get(sampler.output);
      if (!inDec) {
        errors.push(`animation[${a}].sampler[${s}] invalid input accessor ${sampler.input}`);
        continue;
      }
      if (inDec.accessor.type !== 'SCALAR' || inDec.accessor.componentType !== GLTF_COMPONENT_TYPE.FLOAT) {
        errors.push(`animation[${a}].sampler[${s}] input must be SCALAR FLOAT`);
      }
      if (!inDec.accessor.min || !inDec.accessor.max) {
        errors.push(`animation[${a}].sampler[${s}] input missing required min/max`);
      }
      for (let t = 0; t < inDec.values.length; t++) {
        if (inDec.values[t] < 0) {
          errors.push(`animation[${a}].sampler[${s}] negative timestamp ${inDec.values[t]}`);
          break;
        }
        if (t > 0 && inDec.values[t] <= inDec.values[t - 1]) {
          errors.push(
            `animation[${a}].sampler[${s}] timestamps not strictly increasing at [${t}]: ${inDec.values[t - 1]} -> ${inDec.values[t]}`,
          );
          break;
        }
      }
      if (!outDec) {
        errors.push(`animation[${a}].sampler[${s}] invalid output accessor ${sampler.output}`);
      } else if (sampler.interpolation !== 'CUBICSPLINE' && outDec.count !== inDec.count) {
        errors.push(
          `animation[${a}].sampler[${s}] output count (${outDec.count}) !== input count (${inDec.count})`,
        );
      }
    }

    for (let c = 0; c < anim.channels.length; c++) {
      const ch = anim.channels[c];
      if (ch.sampler < 0 || ch.sampler >= anim.samplers.length) {
        errors.push(`animation[${a}].channel[${c}] invalid sampler ${ch.sampler}`);
      }
      const targetNode = ch.target?.node;
      if (targetNode === undefined || targetNode < 0 || targetNode >= nodes.length) {
        errors.push(`animation[${a}].channel[${c}] targets invalid node ${String(targetNode)}`);
      } else if (jointNodeSet.size > 0 && !jointNodeSet.has(targetNode)) {
        errors.push(
          `animation[${a}].channel[${c}] targets node ${targetNode} which is not a skin joint`,
        );
      }
    }
  }

  return {
    ok: errors.length === 0,
    errors,
    stats,
  };
}
