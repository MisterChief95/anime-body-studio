import { findJointByPriority } from '../rig/JointLookup.ts';
import {
  ZoneId,
  type JointDef,
  type QuadMesh,
} from '../types.ts';
import { finalizeGarmentPart, type GarmentMeshPart } from './FittedShells.ts';

export interface SkirtLoftSpec {
  layerIndex: number;
  length: number;
  flare: number;
  pleatCount: number;
  pleatDepth: number;
  ruffleAmp: number;
  offsetMeters: number;
  materialSlot: number;
  radialSegments?: number;
  rings?: number;
}

function findJointIdx(joints: readonly JointDef[], pattern: RegExp, fallback: number): number {
  const idx = joints.findIndex((j) => pattern.test(j.name));
  return idx >= 0 ? idx : Math.min(fallback, Math.max(0, joints.length - 1));
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = Math.min(1, Math.max(0, (x - edge0) / Math.max(1e-6, edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

/**
 * Lofts an all-quad stylized anime skirt (pleated or flared) around the character's
 * waist/pelvis cross-section, with exact X-symmetry and smooth Hips/UpperLeg skinning.
 */
export function buildLoftedSkirt(
  bodyMesh: QuadMesh,
  joints: readonly JointDef[],
  spec: SkirtLoftSpec,
  flipOutlineV: boolean,
): GarmentMeshPart {
  const hipsIdx = Math.max(0, findJointByPriority(joints, /^(hips|pelvis)$/i, /^root$/i));
  const legLIdx = findJointIdx(joints, /^upper_?leg_?l|^thigh_?l/i, hipsIdx);
  const legRIdx = findJointIdx(joints, /^upper_?leg_?r|^thigh_?r/i, hipsIdx);

  const hipsY = joints[hipsIdx]?.restWorldPos[1] ?? 0.90;
  const waistY = hipsY + 0.06;

  // Measure actual pelvis/waist X and Z radii around waistY so skirt never clips body
  let maxAbsX = 0.11;
  let maxAbsZ = 0.085;
  for (let v = 0; v < bodyMesh.vertCount; v++) {
    const z = bodyMesh.vertZone[v];
    if (z !== ZoneId.Pelvis && z !== ZoneId.Torso && z !== ZoneId.UpperLegL && z !== ZoneId.UpperLegR) {
      continue;
    }
    const py = bodyMesh.pos[v * 3 + 1];
    if (py < waistY - 0.12 || py > waistY + 0.08) continue;
    const ax = Math.abs(bodyMesh.pos[v * 3]);
    const az = Math.abs(bodyMesh.pos[v * 3 + 2]);
    if (ax > maxAbsX) maxAbsX = ax;
    if (az > maxAbsZ) maxAbsZ = az;
  }

  const baseRx = maxAbsX + spec.offsetMeters + spec.layerIndex * 0.004;
  const baseRz = maxAbsZ + spec.offsetMeters + spec.layerIndex * 0.004;
  const rings = Math.max(4, Math.min(12, spec.rings ?? 7));
  let radial = spec.radialSegments ?? Math.max(24, spec.pleatCount * 2);
  radial = Math.max(20, Math.min(56, radial));
  if ((radial & 1) === 1) radial += 1; // Ensure even count for exact X-symmetry

  const positions: number[] = [];
  const uv0: number[] = [];
  const outlineWidths: number[] = [];
  const boneIndices: number[] = [];
  const boneWeights: number[] = [];
  const quads: number[] = [];
  const indices: number[] = [];

  const grid: number[][] = [];
  const hemY = Math.max(0.06, waistY - spec.length);

  for (let r = 0; r < rings; r++) {
    const t = r / (rings - 1); // 0 = waist, 1 = hem
    const y = waistY + (hemY - waistY) * t;
    const flareR = spec.flare * Math.pow(t, 1.15);
    const pleatEnv = smoothstep(0.06, 0.42, t);
    const row: number[] = [];

    for (let s = 0; s <= radial; s++) {
      // Seam wraps at s=0 and s=radial (back center, angle = PI)
      const u = s / radial;
      const theta = Math.PI - u * Math.PI * 2;
      const sinT = Math.sin(theta);
      const cosT = Math.cos(theta);

      let pleat = 0;
      if (spec.pleatCount > 0 && spec.pleatDepth > 0) {
        // Symmetric triangle wave about x=0 (cos(k*theta) is even)
        const c = Math.cos(spec.pleatCount * theta);
        const sharp = Math.asin(Math.max(-1, Math.min(1, c))) / (Math.PI * 0.5);
        pleat = spec.pleatDepth * pleatEnv * sharp;
      }

      const ruffleY =
        spec.ruffleAmp > 0
          ? spec.ruffleAmp * Math.pow(t, 2.0) * Math.cos(theta * 8)
          : 0;

      const rx = baseRx + flareR + pleat;
      const rz = baseRz + flareR * 0.96 + pleat;
      // Snap exact centerline seams (s=0, s=radial/2, s=radial) to x=0
      const isCenter = s === 0 || s === radial || s === radial / 2;
      const px = isCenter ? 0 : rx * sinT;
      const py = y + ruffleY;
      const pz = rz * cosT;

      const vIdx = positions.length / 3;
      positions.push(px, py, pz);
      uv0.push(u, t); // top-left origin: waist at v = 0
      outlineWidths.push(0.95);

      // Smooth skin weight blend: Hips at waist -> UpperLeg_L/R toward hem
      const legBlend = smoothstep(0.15, 0.95, t) * 0.65;
      const hipW = 1 - legBlend;
      const sideBlend = Math.min(1, Math.max(0, 0.5 + 0.5 * (sinT / 0.35)));
      const legLW = legBlend * sideBlend;
      const legRW = legBlend * (1 - sideBlend);
      boneIndices.push(hipsIdx, legLIdx, legRIdx, 0);
      boneWeights.push(hipW, legLW, legRW, 0);
      row.push(vIdx);
    }
    grid.push(row);
  }

  for (let r = 0; r < rings - 1; r++) {
    for (let s = 0; s < radial; s++) {
      const a = grid[r][s];
      const b = grid[r][s + 1];
      const c = grid[r + 1][s + 1];
      const d = grid[r + 1][s];
      // theta decreases with s (PI -> -PI), so (a -> b) x (a -> d) points outward (+Z at front)
      quads.push(a, b, c, d);
      indices.push(a, b, c, a, c, d);
    }
  }

  return finalizeGarmentPart({
    name: spec.pleatCount > 0 ? 'PleatedSkirt' : 'FlareSkirt',
    layerIndex: spec.layerIndex,
    materialSlot: spec.materialSlot,
    coveredBodyFaces: new Uint32Array(0),
    positions: new Float32Array(positions),
    uv0: new Float32Array(uv0),
    outlineWidths: new Float32Array(outlineWidths),
    indices: new Uint32Array(indices),
    quads: new Uint32Array(quads),
    boneIndices: new Uint16Array(boneIndices),
    boneWeights: new Float32Array(boneWeights),
    flipOutlineV,
  });
}
