import {
  MaterialSlot,
  ZoneId,
  type ClothingParams,
  type JointDef,
  type QuadMesh,
} from '../types.ts';
import { buildFittedShell, type GarmentMeshPart } from './FittedShells.ts';
import { buildLoftedSkirt } from './GarmentLofter.ts';

export interface ClothingGeometryOutput {
  vertCount: number;
  indexCount: number;
  quadCount: number;
  positions: Float32Array;
  normals: Float32Array;
  tangents: Float32Array;
  uv0: Float32Array;
  outlineOct: Float32Array;
  outlineParams: Float32Array;
  indices: Uint32Array;
  quads: Uint32Array;
  boneIndices: Uint16Array;
  boneWeights: Float32Array;
  materialSlots: Float32Array;
  triangleMaterials: Uint8Array;
  coveredBodyFaces: Uint32Array[];
  partNames: string[];
}

function findJointY(joints: readonly JointDef[], pattern: RegExp, fallback: number): number {
  const j = joints.find((item) => pattern.test(item.name));
  return j ? j.restWorldPos[1] : fallback;
}

function mergeGarmentParts(parts: readonly GarmentMeshPart[]): ClothingGeometryOutput | null {
  if (parts.length === 0) return null;

  let totalVerts = 0;
  let totalIdx = 0;
  let totalQuads = 0;
  let totalTris = 0;
  for (const p of parts) {
    totalVerts += p.vertCount;
    totalIdx += p.indexCount;
    totalQuads += p.quadCount;
    totalTris += p.triangleMaterials.length;
  }

  const positions = new Float32Array(totalVerts * 3);
  const normals = new Float32Array(totalVerts * 3);
  const tangents = new Float32Array(totalVerts * 4);
  const uv0 = new Float32Array(totalVerts * 2);
  const outlineOct = new Float32Array(totalVerts * 2);
  const outlineParams = new Float32Array(totalVerts * 2);
  const indices = new Uint32Array(totalIdx);
  const quads = new Uint32Array(totalQuads * 4);
  const boneIndices = new Uint16Array(totalVerts * 4);
  const boneWeights = new Float32Array(totalVerts * 4);
  const materialSlots = new Float32Array(totalVerts);
  const triangleMaterials = new Uint8Array(totalTris);
  const coveredBodyFaces: Uint32Array[] = [];
  const partNames: string[] = [];

  let vOff = 0;
  let iOff = 0;
  let qOff = 0;
  let tOff = 0;

  for (const p of parts) {
    positions.set(p.positions, vOff * 3);
    normals.set(p.normals, vOff * 3);
    tangents.set(p.tangents, vOff * 4);
    uv0.set(p.uv0, vOff * 2);
    outlineOct.set(p.outlineOct, vOff * 2);
    outlineParams.set(p.outlineParams, vOff * 2);
    boneIndices.set(p.boneIndices, vOff * 4);
    boneWeights.set(p.boneWeights, vOff * 4);
    materialSlots.set(p.materialSlots, vOff);
    triangleMaterials.set(p.triangleMaterials, tOff);

    for (let i = 0; i < p.indexCount; i++) {
      indices[iOff + i] = p.indices[i] + vOff;
    }
    for (let q = 0; q < p.quads.length; q++) {
      quads[qOff + q] = p.quads[q] + vOff;
    }

    if (p.coveredBodyFaces.length > 0) {
      coveredBodyFaces.push(p.coveredBodyFaces);
    }
    partNames.push(p.name);

    vOff += p.vertCount;
    iOff += p.indexCount;
    qOff += p.quads.length;
    tOff += p.triangleMaterials.length;
  }

  return {
    vertCount: totalVerts,
    indexCount: totalIdx,
    quadCount: totalQuads,
    positions,
    normals,
    tangents,
    uv0,
    outlineOct,
    outlineParams,
    indices,
    quads,
    boneIndices,
    boneWeights,
    materialSlots,
    triangleMaterials,
    coveredBodyFaces,
    partNames,
  };
}

/**
 * Generates layered anime clothing (`socks` layer 0, `bottom` layer 1, `top` layer 2)
 * combining body-offset fitted all-quad shells and lofted pleated/flared skirts.
 * Returns `null` when all slots are `'none'`.
 */
export function generateClothing(
  bodyMesh: QuadMesh,
  joints: readonly JointDef[],
  clothing: ClothingParams,
  flipOutlineV: boolean,
): ClothingGeometryOutput | null {
  if (
    clothing.top === 'none' &&
    clothing.bottom === 'none' &&
    clothing.socks === 'none'
  ) {
    return null;
  }

  const spineY = findJointY(joints, /^spine/i, 1.05);
  const parts: GarmentMeshPart[] = [];

  // Layer 0: Socks
  if (clothing.socks === 'ankle_socks' || clothing.socks === 'knee_socks') {
    const zones =
      clothing.socks === 'knee_socks'
        ? [ZoneId.FootL, ZoneId.FootR, ZoneId.AnkleL, ZoneId.AnkleR, ZoneId.LowerLegL, ZoneId.LowerLegR]
        : [ZoneId.FootL, ZoneId.FootR, ZoneId.AnkleL, ZoneId.AnkleR];
    const socksPart = buildFittedShell(
      bodyMesh,
      {
        name: clothing.socks === 'knee_socks' ? 'KneeSocks' : 'AnkleSocks',
        layerIndex: 0,
        zones,
        offsetMeters: clothing.fabricOffset * 0.7,
        materialSlot: MaterialSlot.Clothing,
        outlineScale: 0.9,
      },
      flipOutlineV,
    );
    if (socksPart) parts.push(socksPart);
  }

  // Layer 1: Bottom
  if (clothing.bottom === 'pants') {
    const pantsPart = buildFittedShell(
      bodyMesh,
      {
        name: 'Pants',
        layerIndex: 1,
        zones: [
          ZoneId.Pelvis,
          ZoneId.UpperLegL,
          ZoneId.UpperLegR,
          ZoneId.KneeL,
          ZoneId.KneeR,
          ZoneId.LowerLegL,
          ZoneId.LowerLegR,
        ],
        offsetMeters: clothing.fabricOffset,
        materialSlot: MaterialSlot.ClothingSecondary,
      },
      flipOutlineV,
    );
    if (pantsPart) parts.push(pantsPart);
  } else if (clothing.bottom === 'pleated_skirt' || clothing.bottom === 'flare_skirt') {
    const isFlare = clothing.bottom === 'flare_skirt';
    const skirtPart = buildLoftedSkirt(
      bodyMesh,
      joints,
      {
        layerIndex: 1,
        length: clothing.skirtLength,
        flare: clothing.skirtFlare,
        pleatCount: isFlare ? 0 : clothing.pleatCount,
        pleatDepth: isFlare ? 0 : clothing.pleatDepth,
        ruffleAmp: isFlare ? 0.008 : 0,
        offsetMeters: clothing.fabricOffset + 0.004,
        materialSlot: MaterialSlot.ClothingSecondary,
      },
      flipOutlineV,
    );
    parts.push(skirtPart);
  }

  // Layer 2: Top
  if (clothing.top !== 'none') {
    let zones: number[];
    let yMin: number | undefined;
    if (clothing.top === 'long_sleeve') {
      zones = [
        ZoneId.Torso,
        ZoneId.BustL,
        ZoneId.BustR,
        ZoneId.ShoulderL,
        ZoneId.ShoulderR,
        ZoneId.UpperArmL,
        ZoneId.UpperArmR,
        ZoneId.ElbowL,
        ZoneId.ElbowR,
        ZoneId.ForearmL,
        ZoneId.ForearmR,
        ZoneId.WristL,
        ZoneId.WristR,
      ];
    } else if (clothing.top === 'cropped_top') {
      zones = [ZoneId.Torso, ZoneId.BustL, ZoneId.BustR, ZoneId.ShoulderL, ZoneId.ShoulderR];
      yMin = spineY + 0.02;
    } else {
      zones = [
        ZoneId.Torso,
        ZoneId.BustL,
        ZoneId.BustR,
        ZoneId.ShoulderL,
        ZoneId.ShoulderR,
        ZoneId.UpperArmL,
        ZoneId.UpperArmR,
      ];
    }

    const topPart = buildFittedShell(
      bodyMesh,
      {
        name:
          clothing.top === 'long_sleeve'
            ? 'LongSleeveTop'
            : clothing.top === 'cropped_top'
              ? 'CroppedTop'
              : 'Shirt',
        layerIndex: 2,
        zones,
        yMin,
        offsetMeters: clothing.fabricOffset,
        materialSlot: MaterialSlot.Clothing,
      },
      flipOutlineV,
    );
    if (topPart) parts.push(topPart);
  }

  return mergeGarmentParts(parts);
}
