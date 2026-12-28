import {
  HeFlag,
  MaterialSlot,
  VertFlag,
  ZoneId,
  type ArchetypeManifest,
  type JointDef,
  type MorphTargetDef,
  type QuatTuple,
  type Vec3Tuple,
} from '../types.ts';
import { packArchetype, type RawArchetypeInput } from './ArchetypeFormat.ts';

/**
 * Generates `anime_base_v1` (1.0.0) — a dense ~10,200-quad stylized anime
 * character base mesh inspired by Arknights: Endfield proportions (~1.68 m tall,
 * ~7.0 heads tall, athletic semi-realistic silhouette, sharper anime jawline,
 * shallow recessed eye sockets, sclera bowls, concave iris discs, catchlights,
 * 3D lashes & brows, sculpted lips, watertight mouth cavity with teeth/tongue,
 * sculpted ears, feet, and 5-finger hands) with all 12 standard expressions.
 */

function f32(v: number): number {
  const f = Math.fround(v);
  return f === 0 ? 0 : f;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = clamp01((x - e0) / (e1 - e0 || 1));
  return t * t * (3 - 2 * t);
}

function gauss(d: number, sigma: number): number {
  const r = d / sigma;
  return Math.exp(-0.5 * r * r);
}

function invertTranslationMat4(p: Vec3Tuple): number[] {
  return [
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    -p[0], -p[1], -p[2], 1,
  ];
}

// ============================================================================
// Skeleton (~1.68 m tall, ~7.0 heads, A-pose 30 deg downward)
// ============================================================================

const A_POSE_RAD = Math.PI / 6;
const HALF_A_RAD = A_POSE_RAD * 0.5;
const COS_A = Math.cos(A_POSE_RAD);
const SIN_A = Math.sin(A_POSE_RAD);

const ARM_ROOT_X = 0.168;
const ARM_ROOT_Y = 1.335;
const ARM_ROOT_Z = -0.012;
const LEN_UPPER_ARM = 0.265;
const LEN_LOWER_ARM = 0.245;

const J = {
  Hips: 0,
  Spine: 1,
  Chest: 2,
  Neck: 3,
  Head: 4,
  ShoulderL: 5,
  UpperArmL: 6,
  LowerArmL: 7,
  HandL: 8,
  ShoulderR: 9,
  UpperArmR: 10,
  LowerArmR: 11,
  HandR: 12,
  UpperLegL: 13,
  LowerLegL: 14,
  FootL: 15,
  ToeL: 16,
  UpperLegR: 17,
  LowerLegR: 18,
  FootR: 19,
  ToeR: 20,
} as const;

const MIRROR_JOINT: readonly number[] = [
  J.Hips,
  J.Spine,
  J.Chest,
  J.Neck,
  J.Head,
  J.ShoulderR,
  J.UpperArmR,
  J.LowerArmR,
  J.HandR,
  J.ShoulderL,
  J.UpperArmL,
  J.LowerArmL,
  J.HandL,
  J.UpperLegR,
  J.LowerLegR,
  J.FootR,
  J.ToeR,
  J.UpperLegL,
  J.LowerLegL,
  J.FootL,
  J.ToeL,
];

function buildSkeleton(): JointDef[] {
  const laX = ARM_ROOT_X + LEN_UPPER_ARM * COS_A;
  const laY = ARM_ROOT_Y - LEN_UPPER_ARM * SIN_A;
  const haX = laX + LEN_LOWER_ARM * COS_A;
  const haY = laY - LEN_LOWER_ARM * SIN_A;

  const specs: Array<{
    name: string;
    parentIndex: number;
    worldPos: Vec3Tuple;
    aToTRot?: QuatTuple;
  }> = [
    { name: 'Hips', parentIndex: -1, worldPos: [0, 0.900, 0] },
    { name: 'Spine', parentIndex: 0, worldPos: [0, 1.070, 0] },
    { name: 'Chest', parentIndex: 1, worldPos: [0, 1.240, -0.004] },
    { name: 'Neck', parentIndex: 2, worldPos: [0, 1.400, -0.006] },
    { name: 'Head', parentIndex: 3, worldPos: [0, 1.480, -0.004] },

    { name: 'Shoulder_L', parentIndex: 2, worldPos: [0.062, 1.350, -0.008] },
    {
      name: 'UpperArm_L',
      parentIndex: 5,
      worldPos: [ARM_ROOT_X, ARM_ROOT_Y, ARM_ROOT_Z],
      aToTRot: [0, 0, Math.sin(HALF_A_RAD), Math.cos(HALF_A_RAD)],
    },
    { name: 'LowerArm_L', parentIndex: 6, worldPos: [laX, laY, ARM_ROOT_Z - 0.008] },
    { name: 'Hand_L', parentIndex: 7, worldPos: [haX, haY, ARM_ROOT_Z + 0.004] },

    { name: 'Shoulder_R', parentIndex: 2, worldPos: [-0.062, 1.350, -0.008] },
    {
      name: 'UpperArm_R',
      parentIndex: 9,
      worldPos: [-ARM_ROOT_X, ARM_ROOT_Y, ARM_ROOT_Z],
      aToTRot: [0, 0, -Math.sin(HALF_A_RAD), Math.cos(HALF_A_RAD)],
    },
    { name: 'LowerArm_R', parentIndex: 10, worldPos: [-laX, laY, ARM_ROOT_Z - 0.008] },
    { name: 'Hand_R', parentIndex: 11, worldPos: [-haX, haY, ARM_ROOT_Z + 0.004] },

    { name: 'UpperLeg_L', parentIndex: 0, worldPos: [0.088, 0.875, 0] },
    { name: 'LowerLeg_L', parentIndex: 13, worldPos: [0.082, 0.470, 0.006] },
    { name: 'Foot_L', parentIndex: 14, worldPos: [0.078, 0.078, -0.008] },
    { name: 'Toe_L', parentIndex: 15, worldPos: [0.078, 0.016, 0.120] },

    { name: 'UpperLeg_R', parentIndex: 0, worldPos: [-0.088, 0.875, 0] },
    { name: 'LowerLeg_R', parentIndex: 17, worldPos: [-0.082, 0.470, 0.006] },
    { name: 'Foot_R', parentIndex: 18, worldPos: [-0.078, 0.078, -0.008] },
    { name: 'Toe_R', parentIndex: 19, worldPos: [-0.078, 0.016, 0.120] },
  ];

  return specs.map((s) => {
    const parentPos: Vec3Tuple =
      s.parentIndex >= 0 ? specs[s.parentIndex]!.worldPos : [0, 0, 0];
    const restLocalPos: Vec3Tuple = [
      f32(s.worldPos[0] - parentPos[0]),
      f32(s.worldPos[1] - parentPos[1]),
      f32(s.worldPos[2] - parentPos[2]),
    ];
    const restWorldPos: Vec3Tuple = [
      f32(s.worldPos[0]),
      f32(s.worldPos[1]),
      f32(s.worldPos[2]),
    ];
    return {
      name: s.name,
      parentIndex: s.parentIndex,
      restLocalPos,
      restLocalRot: [0, 0, 0, 1],
      restWorldPos,
      inverseBindMatrix: invertTranslationMat4(restWorldPos).map(f32),
      ...(s.aToTRot
        ? {
            aToTRot: [
              f32(s.aToTRot[0]),
              f32(s.aToTRot[1]),
              f32(s.aToTRot[2]),
              f32(s.aToTRot[3]),
            ] as QuatTuple,
          }
        : {}),
    };
  });
}

// ============================================================================
// Mesh Accumulator with Strict Mirror Pairing
// ============================================================================

type WeightPair = readonly [number, number];

function normalizeWeights(pairs: readonly WeightPair[]): {
  indices: [number, number, number, number];
  weights: [number, number, number, number];
} {
  const accum = new Map<number, number>();
  for (let i = 0; i < pairs.length; i++) {
    const [j, w] = pairs[i]!;
    if (w > 0) accum.set(j, (accum.get(j) ?? 0) + w);
  }
  const sorted = Array.from(accum.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, 4);
  if (sorted.length === 0) {
    return { indices: [0, 0, 0, 0], weights: [1, 0, 0, 0] };
  }
  let sum = 0;
  for (let i = 0; i < sorted.length; i++) sum += sorted[i]![1];
  const indices: [number, number, number, number] = [0, 0, 0, 0];
  const weights: [number, number, number, number] = [0, 0, 0, 0];
  let fSum = 0;
  for (let i = 0; i < sorted.length; i++) {
    indices[i] = sorted[i]![0];
    const w = f32(sorted[i]![1] / sum);
    weights[i] = w;
    fSum += w;
  }
  weights[0] = f32(weights[0] + (1 - fSum));
  return { indices, weights };
}

class MeshAcc {
  positions: number[] = [];
  vertZone: number[] = [];
  vertFlags: number[] = [];
  outlineWidth: number[] = [];
  faceNormalBlend: number[] = [];
  boneIndices: number[] = [];
  boneWeights: number[] = [];
  mirrorVert: number[] = [];

  quads: number[] = [];
  cornerUvs: number[] = [];
  faceZone: number[] = [];
  faceMaterial: number[] = [];
  heCrease: number[] = [];
  heFlags: number[] = [];

  get vertCount(): number {
    return this.positions.length / 3;
  }

  get faceCount(): number {
    return this.quads.length / 4;
  }

  private pushVert(
    x: number,
    y: number,
    z: number,
    zone: number,
    flags: number,
    outlineW: number,
    faceBlend: number,
    weights: readonly WeightPair[],
  ): number {
    const idx = this.vertCount;
    this.positions.push(f32(x), f32(y), f32(z));
    this.vertZone.push(zone);
    this.vertFlags.push(flags);
    this.outlineWidth.push(f32(outlineW));
    this.faceNormalBlend.push(f32(faceBlend));
    const norm = normalizeWeights(weights);
    this.boneIndices.push(...norm.indices);
    this.boneWeights.push(...norm.weights);
    this.mirrorVert.push(-1);
    return idx;
  }

  addCenterVert(
    y: number,
    z: number,
    zone: number,
    extraFlags: number,
    weights: readonly WeightPair[],
    outlineW = 1.0,
    faceBlend = 0.0,
  ): number {
    const weightsC = weights.map(([j, w]) => [j, w] as const);
    // Keep centerline weights symmetric (pair L/R joint weights evenly or collapse to parent)
    const symMap = new Map<number, number>();
    for (const [j, w] of weightsC) {
      const mj = MIRROR_JOINT[j]!;
      if (mj === j) {
        symMap.set(j, (symMap.get(j) ?? 0) + w);
      } else {
        symMap.set(j, (symMap.get(j) ?? 0) + w * 0.5);
        symMap.set(mj, (symMap.get(mj) ?? 0) + w * 0.5);
      }
    }
    const v = this.pushVert(
      0,
      y,
      z,
      zone,
      extraFlags | VertFlag.Centerline,
      outlineW,
      faceBlend,
      Array.from(symMap.entries()),
    );
    this.mirrorVert[v] = v;
    return v;
  }

  addSymPair(
    x: number,
    y: number,
    z: number,
    zoneL: number,
    zoneR: number,
    flags: number,
    weightsL: readonly WeightPair[],
    outlineW = 1.0,
    faceBlend = 0.0,
  ): [number, number] {
    const absX = Math.max(0.001, Math.abs(x));
    const xf = f32(absX);
    const vL = this.pushVert(xf, y, z, zoneL, flags, outlineW, faceBlend, weightsL);
    const weightsR: WeightPair[] = weightsL.map(([j, w]) => [MIRROR_JOINT[j]!, w]);
    const vR = this.pushVert(-xf, y, z, zoneR, flags, outlineW, faceBlend, weightsR);
    this.mirrorVert[vL] = vR;
    this.mirrorVert[vR] = vL;
    return [vL, vR];
  }

  /** Helper: mirror of vertex v */
  mv(v: number): number {
    return this.mirrorVert[v]!;
  }

  addQuad(
    v0: number,
    v1: number,
    v2: number,
    v3: number,
    uv0: readonly [number, number],
    uv1: readonly [number, number],
    uv2: readonly [number, number],
    uv3: readonly [number, number],
    zone: number,
    material: number,
    creases: readonly [number, number, number, number] = [0, 0, 0, 0],
    flags: readonly [number, number, number, number] = [0, 0, 0, 0],
  ): number {
    const f = this.faceCount;
    this.quads.push(v0, v1, v2, v3);
    this.cornerUvs.push(
      f32(uv0[0]), f32(uv0[1]),
      f32(uv1[0]), f32(uv1[1]),
      f32(uv2[0]), f32(uv2[1]),
      f32(uv3[0]), f32(uv3[1]),
    );
    this.faceZone.push(zone);
    this.faceMaterial.push(material);
    this.heCrease.push(f32(creases[0]), f32(creases[1]), f32(creases[2]), f32(creases[3]));
    this.heFlags.push(flags[0], flags[1], flags[2], flags[3]);
    return f;
  }

  /** Emits a quad on the Left and its exact winding-reversed mirror quad on the Right. */
  addSymQuad(
    v0: number,
    v1: number,
    v2: number,
    v3: number,
    uv0: readonly [number, number],
    uv1: readonly [number, number],
    uv2: readonly [number, number],
    uv3: readonly [number, number],
    zoneL: number,
    zoneR: number,
    material: number,
    creases: readonly [number, number, number, number] = [0, 0, 0, 0],
    flags: readonly [number, number, number, number] = [0, 0, 0, 0],
  ): void {
    this.addQuad(v0, v1, v2, v3, uv0, uv1, uv2, uv3, zoneL, material, creases, flags);
    // Mirror winding: edge (v0->v1) -> (m1->m0), (v1->v2) -> (m0->m3), (v2->v3) -> (m3->m2), (v3->v0) -> (m2->m1)
    this.addQuad(
      this.mv(v1), this.mv(v0), this.mv(v3), this.mv(v2),
      uv1, uv0, uv3, uv2,
      zoneR, material,
      [creases[0], creases[3], creases[2], creases[1]],
      [flags[0], flags[3], flags[2], flags[1]],
    );
  }

  /** Connects two symmetric rings (`lower` -> `upper`, CCW viewed from +Y -> outward normals). */
  connectRings(
    lower: readonly number[],
    upper: readonly number[],
    v0: number,
    v1: number,
    uMin: number,
    uMax: number,
    zoneFn: (i: number) => number,
    materialFn: (i: number) => number,
    opts?: {
      skipLeft?: (i: number) => boolean;
      creaseBot?: (i: number) => number;
      flagBot?: (i: number) => number;
      seamAt?: number;
    },
  ): void {
    const N = lower.length;
    const half = N >> 1;
    const seam = opts?.seamAt ?? half;
    for (let i = 0; i < N; i++) {
      if (opts?.skipLeft?.(i)) continue;
      const next = (i + 1) % N;
      const ua = lerp(uMin, uMax, i / N);
      const ub = lerp(uMin, uMax, (i + 1) / N);
      const cBot = opts?.creaseBot?.(i) ?? 0;
      const fBot = opts?.flagBot?.(i) ?? 0;
      const fSideL = i === seam ? HeFlag.UvSeam : 0;
      const fSideR = next === seam ? HeFlag.UvSeam : 0;
      this.addQuad(
        lower[i]!, lower[next]!, upper[next]!, upper[i]!,
        [ua, v0], [ub, v0], [ub, v1], [ua, v1],
        zoneFn(i), materialFn(i),
        [cBot, 0, 0, 0],
        [fBot, fSideR, 0, fSideL],
      );
    }
  }
}

function mirrorZone(z: number): number {
  switch (z) {
    case ZoneId.BustL: return ZoneId.BustR;
    case ZoneId.BustR: return ZoneId.BustL;
    case ZoneId.ShoulderL: return ZoneId.ShoulderR;
    case ZoneId.ShoulderR: return ZoneId.ShoulderL;
    case ZoneId.UpperArmL: return ZoneId.UpperArmR;
    case ZoneId.UpperArmR: return ZoneId.UpperArmL;
    case ZoneId.ElbowL: return ZoneId.ElbowR;
    case ZoneId.ElbowR: return ZoneId.ElbowL;
    case ZoneId.ForearmL: return ZoneId.ForearmR;
    case ZoneId.ForearmR: return ZoneId.ForearmL;
    case ZoneId.WristL: return ZoneId.WristR;
    case ZoneId.WristR: return ZoneId.WristL;
    case ZoneId.HandL: return ZoneId.HandR;
    case ZoneId.HandR: return ZoneId.HandL;
    case ZoneId.UpperLegL: return ZoneId.UpperLegR;
    case ZoneId.UpperLegR: return ZoneId.UpperLegL;
    case ZoneId.KneeL: return ZoneId.KneeR;
    case ZoneId.KneeR: return ZoneId.KneeL;
    case ZoneId.LowerLegL: return ZoneId.LowerLegR;
    case ZoneId.LowerLegR: return ZoneId.LowerLegL;
    case ZoneId.AnkleL: return ZoneId.AnkleR;
    case ZoneId.AnkleR: return ZoneId.AnkleL;
    case ZoneId.FootL: return ZoneId.FootR;
    case ZoneId.FootR: return ZoneId.FootL;
    default: return z;
  }
}

// ============================================================================
// Parametric Surface Samplers (Arknights: Endfield Proportions)
// ============================================================================

interface TorsoSample {
  x: number;
  y: number;
  z: number;
  zoneL: number;
  flags: number;
  weightsL: WeightPair[];
  outlineW: number;
  isUnderbust: boolean;
}

/** Evaluates a point on the torso half-ring (t=0 front center -> t=1 back center, +X side). */
function evalTorsoPoint(y: number, angle: number): TorsoSample {
  // angle in [0, PI]: 0 = front (+Z), PI/2 = left (+X), PI = back (-Z)
  const s = Math.sin(angle);
  const c = Math.cos(angle);
  const u = clamp01((y - 0.83) / (1.40 - 0.83));

  // Athletic, semi-realistic anime torso profile (7.0-head tall Endfield vibe)
  const rxKeys: Array<[number, number]> = [
    [0.83, 0.140],
    [0.88, 0.160],
    [0.94, 0.158],
    [1.00, 0.128],
    [1.07, 0.106], // defined waist
    [1.14, 0.118],
    [1.21, 0.132],
    [1.28, 0.144],
    [1.34, 0.152],
    [1.38, 0.118],
    [1.40, 0.056],
  ];
  const rzFKeys: Array<[number, number]> = [
    [0.83, 0.070],
    [0.88, 0.088],
    [0.94, 0.092],
    [1.00, 0.084],
    [1.07, 0.073],
    [1.14, 0.080],
    [1.21, 0.092],
    [1.28, 0.095],
    [1.34, 0.082],
    [1.38, 0.064],
    [1.40, 0.044],
  ];
  const rzBKeys: Array<[number, number]> = [
    [0.83, 0.074],
    [0.88, 0.104], // glute peak
    [0.94, 0.102],
    [1.00, 0.086],
    [1.07, 0.076], // lumbar hollow
    [1.14, 0.082],
    [1.21, 0.092],
    [1.28, 0.094], // upper back / scapula
    [1.34, 0.084],
    [1.38, 0.064],
    [1.40, 0.046],
  ];
  const zShiftKeys: Array<[number, number]> = [
    [0.83, -0.008],
    [0.88, -0.010],
    [0.94, -0.006],
    [1.00, 0.002],
    [1.07, 0.008], // subtle S-curve lordosis
    [1.14, 0.004],
    [1.21, -0.002],
    [1.28, -0.006],
    [1.34, -0.010],
    [1.38, -0.008],
    [1.40, -0.006],
  ];

  const interp = (keys: Array<[number, number]>): number => {
    if (y <= keys[0]![0]) return keys[0]![1];
    for (let i = 0; i < keys.length - 1; i++) {
      const [y0, v0] = keys[i]!;
      const [y1, v1] = keys[i + 1]!;
      if (y <= y1) {
        const t = smoothstep(y0, y1, y);
        return lerp(v0, v1, t);
      }
    }
    return keys[keys.length - 1]![1];
  };

  let rx = interp(rxKeys);
  let rz = c >= 0 ? interp(rzFKeys) : interp(rzBKeys);
  const zShift = interp(zShiftKeys);

  // Subtle squaring around pelvis/shoulders for realistic anime cross-section
  const superPow = 0.88 + 0.10 * gauss(y - 1.07, 0.10);
  let x = rx * Math.sign(s) * Math.pow(Math.abs(s), superPow);
  let z = zShift + rz * Math.sign(c) * Math.pow(Math.abs(c), superPow);

  // Bust domes + sternum valley + underbust crease
  let zoneL: number = y < 0.99 ? ZoneId.Pelvis : ZoneId.Torso;
  let isUnderbust = false;
  if (c > 0.15 && y > 1.15 && y < 1.33) {
    const bustCy = 1.245;
    const bustCx = 0.068;
    const bx = Math.abs(x) - bustCx;
    const by = y - bustCy;
    const dist = Math.hypot(bx / 0.056, by / 0.052);
    if (dist < 1.55) {
      const dome = Math.exp(-0.92 * dist * dist);
      // Slight natural teardrop shape (fuller slightly below nipple line)
      const tear = by < 0 ? 1.12 : 0.92;
      z += 0.044 * dome * tear * smoothstep(0.15, 0.55, c);
      x += Math.sign(x) * 0.008 * dome * smoothstep(0.15, 0.55, c);
      if (by < -0.028 && by > -0.055 && Math.abs(bx) < 0.058) {
        z -= 0.005 * gauss(by + 0.040, 0.011);
      }
      if (dist < 1.18 && Math.abs(x) > 0.014) {
        zoneL = ZoneId.BustL;
      }
    }
    // Sternum hollow
    z -= 0.006 * gauss(x, 0.018) * gauss(y - 1.24, 0.045) * smoothstep(0.6, 1.0, c);
    if (Math.abs(y - 1.198) < 0.010 && c > 0.35 && Math.abs(x) > 0.015 && Math.abs(x) < 0.115) {
      isUnderbust = true;
    }
  }

  // Clavicle subtle ridge
  if (c > 0.25 && y > 1.32 && y < 1.385) {
    z += 0.005 * gauss(y - 1.358, 0.012) * smoothstep(0.015, 0.06, Math.abs(x)) * smoothstep(0.14, 0.09, Math.abs(x));
  }

  // Gluteal contour (posterior pelvis)
  if (c < -0.25 && y < 0.985 && y > 0.82) {
    const gx = Math.abs(x) - 0.062;
    const gy = y - 0.895;
    const gDist = Math.hypot(gx / 0.060, gy / 0.065);
    const glute = Math.exp(-0.85 * gDist * gDist) * smoothstep(-0.25, -0.65, c);
    z -= 0.026 * glute;
    // Center gluteal cleft
    z += 0.013 * gauss(x, 0.016) * gauss(y - 0.89, 0.055) * smoothstep(-0.5, -1.0, c);
  }

  // Spine furrow on back
  if (c < -0.55 && y > 1.00 && y < 1.35) {
    z += 0.005 * gauss(x, 0.016) * smoothstep(-0.55, -0.95, c);
  }

  // Shoulder & joint cluster tagging
  let flags: number = VertFlag.None;
  if (y >= 1.245 && y <= 1.385 && Math.abs(angle - Math.PI * 0.5) < 0.65) {
    zoneL = ZoneId.ShoulderL;
    flags |= VertFlag.JointCluster;
  }

  // Gentle dip on front/back pelvis centerline for crisp crotch bridge transition
  let yOut = y;
  if (y < 0.835 && (angle < 0.08 || angle > Math.PI - 0.08)) {
    yOut = y - 0.006;
  }

  // Skin weights
  let weightsL: WeightPair[];
  if (y < 0.95) {
    const wLeg = y < 0.88 ? smoothstep(0.88, 0.83, y) * 0.42 * smoothstep(0.02, 0.12, Math.abs(x)) : 0;
    const wSpine = smoothstep(0.88, 0.98, y) * 0.25;
    weightsL = [[J.Hips, 1 - wLeg - wSpine], [J.UpperLegL, wLeg], [J.Spine, wSpine]];
  } else if (y < 1.15) {
    const t = smoothstep(0.95, 1.15, y);
    weightsL = [[J.Hips, (1 - t) * 0.65], [J.Spine, 0.70], [J.Chest, t * 0.35]];
  } else if (y < 1.30) {
    const t = smoothstep(1.15, 1.30, y);
    weightsL = [[J.Spine, (1 - t) * 0.40], [J.Chest, 0.60 + t * 0.30], [J.ShoulderL, t * 0.20]];
  } else {
    const t = smoothstep(1.30, 1.40, y);
    const wSh = smoothstep(0.04, 0.13, Math.abs(x)) * 0.55;
    const wArm = y < 1.36 && Math.abs(x) > 0.12 ? 0.22 : 0;
    const wNeck = t * (1 - smoothstep(0.04, 0.08, Math.abs(x))) * 0.55;
    weightsL = [[J.Chest, Math.max(0.15, 1 - wSh - wArm - wNeck)], [J.ShoulderL, wSh], [J.UpperArmL, wArm], [J.Neck, wNeck]];
  }

  return {
    x,
    y: yOut,
    z,
    zoneL,
    flags,
    weightsL,
    outlineW: u > 0.92 ? 0.85 : 1.0,
    isUnderbust,
  };
}

// ============================================================================
// Head & Sculpted Anime Face Evaluator (Endfield-style balanced cranium & jaw)
// ============================================================================

const HEAD_BASE_Y = 1.448;
const HEAD_TOP_Y = 1.676; // 1.676 - 1.448 = 0.228m height -> 1.68 / 0.238 ~ 7.06 heads!
const EYE_CY = 1.546;
const EYE_CX = 0.0325;
const EYE_CZ = 0.0725;
const MOUTH_CY = 1.484;

function evalHeadPoint(vNorm: number, angle: number): {
  x: number;
  y: number;
  z: number;
  zone: number;
  material: number;
  flags: number;
  outlineW: number;
  faceBlend: number;
  weightsL: WeightPair[];
} {
  // vNorm in [0..1] from bottom of chin/jaw/neck (1.448) up to crown cap edge (1.662)
  const y = lerp(HEAD_BASE_Y, 1.660, vNorm);
  const s = Math.sin(angle);
  const c = Math.cos(angle);
  const front = smoothstep(0.15, 0.70, c);

  // Horizontal width profile: sleek tapered chin, sharp anime jaw (gonion), balanced cranium
  const rxKeys: Array<[number, number]> = [
    [0.00, 0.044], // blends to neck base
    [0.06, 0.046],
    [0.14, 0.048], // chin level
    [0.24, 0.056], // jaw angle (gonion)
    [0.36, 0.064], // lower cheek
    [0.48, 0.070], // cheekbone
    [0.62, 0.073], // temple / ear
    [0.76, 0.072], // parietal
    [0.88, 0.062], // upper cranium
    [1.00, 0.042], // crown cap border
  ];
  // Front Z profile (from neck center z ≈ -0.004)
  const rzFKeys: Array<[number, number]> = [
    [0.00, 0.044], // neck
    [0.08, 0.058], // under-chin
    [0.14, 0.079], // chin tip
    [0.22, 0.081], // lower lip zone
    [0.30, 0.081], // upper lip zone
    [0.38, 0.080], // philtrum / nose base
    [0.47, 0.082], // cheek/socket plane
    [0.58, 0.084], // brow plane
    [0.72, 0.083], // forehead
    [0.86, 0.070],
    [1.00, 0.046],
  ];
  // Back Z profile
  const rzBKeys: Array<[number, number]> = [
    [0.00, 0.048],
    [0.10, 0.056],
    [0.24, 0.068],
    [0.40, 0.086],
    [0.56, 0.098], // occiput peak
    [0.72, 0.096],
    [0.86, 0.078],
    [1.00, 0.046],
  ];

  const interp = (keys: Array<[number, number]>): number => {
    if (vNorm <= keys[0]![0]) return keys[0]![1];
    for (let i = 0; i < keys.length - 1; i++) {
      const [t0, a0] = keys[i]!;
      const [t1, a1] = keys[i + 1]!;
      if (vNorm <= t1) return lerp(a0, a1, smoothstep(t0, t1, vNorm));
    }
    return keys[keys.length - 1]![1];
  };

  let rx = interp(rxKeys);
  const rz = c >= 0 ? interp(rzFKeys) : interp(rzBKeys);

  // Subtle jaw V-taper on the front face (sharper lower anime jawline)
  if (c > 0 && vNorm > 0.08 && vNorm < 0.42) {
    const jawTaper = gauss(vNorm - 0.16, 0.12) * Math.pow(c, 1.3);
    rx *= 1 - 0.18 * jawTaper;
  }

  let x = rx * Math.sign(s) * Math.pow(Math.abs(s), 0.94);
  let z = -0.004 + rz * Math.sign(c) * Math.pow(Math.abs(c), c > 0 ? 0.92 : 0.96);

  // Refined Endfield chin curve (pointed yet natural, slightly lifted in front)
  let yOut = y;
  if (c > 0.3 && vNorm < 0.22) {
    const chinPeak = gauss(x, 0.022) * gauss(vNorm - 0.12, 0.06) * smoothstep(0.3, 0.9, c);
    z += 0.011 * chinPeak;
    yOut -= 0.006 * chinPeak;
  }

  // Subtle sculpted 3D nose bridge + delicate tip (Endfield holds clean profile light)
  if (c > 0.65 && yOut > 1.498 && yOut < 1.560) {
    const noseBridge =
      gauss(x, 0.0075) *
      smoothstep(1.560, 1.535, yOut) *
      smoothstep(1.498, 1.512, yOut) *
      smoothstep(0.65, 0.95, c);
    const noseTip =
      gauss(x, 0.0065) *
      gauss(yOut - 1.513, 0.007) *
      smoothstep(0.75, 0.98, c);
    z += 0.0085 * noseBridge + 0.009 * noseTip;
  }

  // Shallow recessed almond eye sockets (so sclera bowls sit cleanly inside)
  let inSocket = false;
  if (c > 0.32 && yOut > 1.520 && yOut < 1.576) {
    const ex = Math.abs(x) - EYE_CX;
    const ey = yOut - EYE_CY;
    // Slight attractive anime upward outer tilt
    const tiltedEy = ey - ex * 0.12;
    const dEye = Math.hypot(ex / 0.0215, tiltedEy / 0.0145);
    if (dEye < 1.45) {
      const recess = Math.exp(-1.4 * dEye * dEye) * smoothstep(0.32, 0.65, c);
      z -= 0.0135 * recess;
      if (dEye < 1.05) inSocket = true;
    }
  }

  // Brow ridge slight forward cushion
  if (c > 0.45 && yOut > 1.564 && yOut < 1.588) {
    const brow = gauss(Math.abs(x) - 0.032, 0.016) * gauss(yOut - 1.576, 0.009) * smoothstep(0.45, 0.85, c);
    z += 0.0038 * brow;
  }

  // Cheekbone subtle sculpted plane
  if (c > 0.30 && yOut > 1.500 && yOut < 1.545) {
    const cheek = gauss(Math.abs(x) - 0.044, 0.016) * gauss(yOut - 1.522, 0.016) * smoothstep(0.30, 0.72, c);
    z += 0.0045 * cheek;
    x += Math.sign(x) * 0.002 * cheek;
  }

  // Sculpted upper & lower anime lips
  let isLip = false;
  if (c > 0.68 && Math.abs(x) < 0.026 && Math.abs(yOut - MOUTH_CY) < 0.014) {
    const lipW = smoothstep(0.024, 0.010, Math.abs(x));
    const upper = gauss(yOut - (MOUTH_CY + 0.0045), 0.0032) * lipW;
    const lower = gauss(yOut - (MOUTH_CY - 0.0052), 0.0036) * lipW;
    const parting = gauss(yOut - MOUTH_CY, 0.0018) * lipW;
    z += 0.0042 * upper + 0.0038 * lower - 0.0030 * parting;
    if (Math.abs(yOut - MOUTH_CY) < 0.0085 && Math.abs(x) < 0.019) {
      isLip = true;
    }
  }

  // Zone / Material / Outline / FaceNormalBlend
  const isFaceMask = front > 0.25 && vNorm >= 0.08 && vNorm <= 0.84;
  const zone = isFaceMask ? ZoneId.FaceMask : ZoneId.Head;
  const material = isLip ? MaterialSlot.Lip : isFaceMask ? MaterialSlot.Face : MaterialSlot.Face;
  const flags = isFaceMask ? VertFlag.FaceLocked : VertFlag.None;

  // Finer interior outlines for clean Endfield cel face linework
  let outlineW = 0.78;
  if (inSocket) outlineW = 0.12;
  else if (isLip) outlineW = 0.20;
  else if (isFaceMask) outlineW = lerp(0.70, 0.30, front);

  const faceBlend = isFaceMask ? smoothstep(0.25, 0.75, c) * (0.95 - 0.15 * Math.abs(vNorm - 0.45)) : 0.0;

  // Weights: blend Neck -> Head cleanly at base of chin/jaw
  const wHead = smoothstep(0.0, 0.14, vNorm);
  const weightsL: WeightPair[] =
    wHead >= 0.999 ? [[J.Head, 1.0]] : [[J.Head, wHead], [J.Neck, 1 - wHead]];

  return {
    x,
    y: yOut,
    z,
    zone,
    material,
    flags,
    outlineW,
    faceBlend,
    weightsL,
  };
}

// ============================================================================
// Pole-Free Grid Cap Helper (exact 4*M perimeter verts -> M*M interior quads)
// ============================================================================

/**
 * Generates an M×M quad grid cap whose outer boundary is the given CCW loop of `4*M`
 * vertices (indexed side0: 0..M, side1: M..2M, side2: 2M..3M, side3: 3M..4M).
 * `posFn(u, v)` maps normalized grid coords u,v in [-1, 1] -> [x, y, z].
 * Strictly X-symmetric when `u` corresponds to X (u = 0 on centerline if M is even!).
 */
function buildSymmetricGridCap(
  m: MeshAcc,
  M: number,
  boundary: readonly number[],
  evalPos: (u: number, v: number) => {
    pos: Vec3Tuple;
    zone: number;
    flags: number;
    outlineW: number;
    faceBlend: number;
    weightsL: WeightPair[];
  },
  uvRect: readonly [number, number, number, number],
  material: number,
  reverseWinding = false,
): void {
  // boundary order:
  // row=0 (v=-1): col 0..M   -> boundary[0..M]
  // col=M (u=+1): row 0..M   -> boundary[M..2M]
  // row=M (v=+1): col M..0   -> boundary[2M..3M]
  // col=0 (u=-1): row M..0   -> boundary[3M..4M] (with 4M wrapping to 0)
  const grid: number[][] = Array.from({ length: M + 1 }, () => new Array(M + 1).fill(-1));
  for (let c = 0; c <= M; c++) grid[0]![c] = boundary[c]!;
  for (let r = 0; r <= M; r++) grid[r]![M] = boundary[M + r]!;
  for (let c = 0; c <= M; c++) grid[M]![M - c] = boundary[2 * M + c]!;
  for (let r = 1; r < M; r++) grid[M - r]![0] = boundary[3 * M + r]!;

  const half = M >> 1;
  const isEven = (M & 1) === 0;
  for (let r = 1; r < M; r++) {
    const vNorm = (r / M) * 2 - 1;
    for (let c = 1; c < M; c++) {
      if (isEven && c === half) {
        const sample = evalPos(0, vNorm);
        grid[r]![c] = m.addCenterVert(
          sample.pos[1],
          sample.pos[2],
          sample.zone,
          sample.flags,
          sample.weightsL,
          sample.outlineW,
          sample.faceBlend,
        );
      } else if (c > half) {
        const uNorm = (c / M) * 2 - 1;
        const sample = evalPos(uNorm, vNorm);
        const [vL, vR] = m.addSymPair(
          sample.pos[0],
          sample.pos[1],
          sample.pos[2],
          sample.zone,
          mirrorZone(sample.zone),
          sample.flags,
          sample.weightsL,
          sample.outlineW,
          sample.faceBlend,
        );
        grid[r]![c] = vL;
        grid[r]![M - c] = vR;
      }
    }
  }

  const [u0, v0, u1, v1] = uvRect;
  for (let r = 0; r < M; r++) {
    const va = lerp(v0, v1, r / M);
    const vb = lerp(v0, v1, (r + 1) / M);
    for (let c = 0; c < M; c++) {
      const ua = lerp(u0, u1, c / M);
      const ub = lerp(u0, u1, (c + 1) / M);
      const a = grid[r]![c]!;
      const b = grid[r]![c + 1]!;
      const d = grid[r + 1]![c + 1]!;
      const e = grid[r + 1]![c]!;
      if (reverseWinding) {
        m.addQuad(a, e, d, b, [ua, va], [ua, vb], [ub, vb], [ub, va], ZoneId.Head, material);
      } else {
        m.addQuad(a, b, d, e, [ua, va], [ub, va], [ub, vb], [ua, vb], ZoneId.Head, material);
      }
    }
  }
}

// ============================================================================
// Main Builder
// ============================================================================

export function buildAnimeBaseArchetype(): {
  input: RawArchetypeInput;
  manifest: ArchetypeManifest;
  binary: ArrayBuffer;
  mirrorVert: Int32Array;
} {
  const joints = buildSkeleton();
  const m = new MeshAcc();

  // Track landmark vertex groups for authored expression morphs
  const upperLipVerts: number[] = [];
  const lowerLipVerts: number[] = [];
  const mouthCornerVerts: number[] = [];
  const mouthCavityLowerVerts: number[] = [];
  const upperEyelidVertsL: number[] = [];
  const upperEyelidVertsR: number[] = [];
  const lowerEyelidVertsL: number[] = [];
  const lowerEyelidVertsR: number[] = [];
  const cheekVertsL: number[] = [];
  const cheekVertsR: number[] = [];
  const chinVerts: number[] = [];
  const upperLashVertsL: number[] = [];
  const upperLashVertsR: number[] = [];
  const lowerLashVertsL: number[] = [];
  const lowerLashVertsR: number[] = [];
  const eyelidCreaseVertsL: number[] = [];
  const eyelidCreaseVertsR: number[] = [];
  const browVertsL: number[] = [];
  const browVertsR: number[] = [];
  const eyeDiscVertsL: number[] = [];
  const eyeDiscVertsR: number[] = [];

  const makeSymRing = (
    N: number,
    sampleFn: (angle: number) => {
      x: number;
      y: number;
      z: number;
      zoneL: number;
      flags: number;
      weightsL: WeightPair[];
      outlineW: number;
      faceBlend: number;
    },
  ): number[] => {
    const half = N >> 1;
    const ring: number[] = new Array(N);
    const s0 = sampleFn(0);
    ring[0] = m.addCenterVert(s0.y, s0.z, s0.zoneL, s0.flags, s0.weightsL, s0.outlineW, s0.faceBlend);
    const sH = sampleFn(Math.PI);
    ring[half] = m.addCenterVert(sH.y, sH.z, sH.zoneL, sH.flags, sH.weightsL, sH.outlineW, sH.faceBlend);
    for (let i = 1; i < half; i++) {
      const ang = (i / half) * Math.PI;
      const s = sampleFn(ang);
      const [vL, vR] = m.addSymPair(
        s.x, s.y, s.z,
        s.zoneL, mirrorZone(s.zoneL),
        s.flags, s.weightsL, s.outlineW, s.faceBlend,
      );
      ring[i] = vL;
      ring[N - i] = vR;
    }
    return ring;
  };

  // =========================================================================
  // 1. TORSO & PELVIS (48 verts/ring x 36 bands, ~1,668 quads)
  // =========================================================================
  const TORSO_N = 48;
  const TORSO_BANDS = 36;
  const ARM_BOT_BAND = 27; // 4 bands high: 27, 28, 29, 30 (y ~ 1.26..1.35)
  const ARM_TOP_BAND = 31;
  const ARM_I_START_L = 8; // 8 quads wide: 8..15 (centered at i=12 = pure +X)
  const ARM_I_END_L = 16;
  const ARM_I_START_R = TORSO_N - ARM_I_END_L; // 32
  const ARM_I_END_R = TORSO_N - ARM_I_START_L; // 40

  const torsoRings: number[][] = [];
  const torsoYs: number[] = [];
  for (let b = 0; b <= TORSO_BANDS; b++) {
    const t = b / TORSO_BANDS;
    const y = lerp(0.830, 1.400, t);
    torsoYs.push(y);
    const ring = makeSymRing(TORSO_N, (ang) => {
      const s = evalTorsoPoint(y, ang);
      return {
        x: s.x, y: s.y, z: s.z,
        zoneL: s.zoneL,
        flags: s.flags,
        weightsL: s.weightsL,
        outlineW: s.outlineW,
        faceBlend: 0,
      };
    });
    torsoRings.push(ring);
  }

  for (let b = 0; b < TORSO_BANDS; b++) {
    const v0 = lerp(0.05, 0.45, b / TORSO_BANDS);
    const v1 = lerp(0.05, 0.45, (b + 1) / TORSO_BANDS);
    const inArmY = b >= ARM_BOT_BAND && b < ARM_TOP_BAND;
    const isUnderbustBand = b === 23; // ~y=1.198
    m.connectRings(
      torsoRings[b]!,
      torsoRings[b + 1]!,
      v0, v1,
      0.02, 0.48,
      (i) => {
        const yMid = 0.5 * (torsoYs[b]! + torsoYs[b + 1]!);
        const s = evalTorsoPoint(yMid, ((i + 0.5) / TORSO_N) * Math.PI * 2);
        return i < TORSO_N >> 1 ? s.zoneL : mirrorZone(s.zoneL);
      },
      () => MaterialSlot.Body,
      {
        skipLeft: (i) =>
          inArmY &&
          ((i >= ARM_I_START_L && i < ARM_I_END_L) ||
            (i >= ARM_I_START_R && i < ARM_I_END_R)),
        creaseBot: (i) => {
          if (!isUnderbustBand) return 0;
          const ang = ((i + 0.5) / TORSO_N) * Math.PI * 2;
          return Math.cos(ang) > 0.35 && Math.abs(Math.sin(ang)) > 0.14 ? 0.48 : 0;
        },
        flagBot: (i) => {
          if (!isUnderbustBand) return 0;
          const ang = ((i + 0.5) / TORSO_N) * Math.PI * 2;
          return Math.cos(ang) > 0.35 && Math.abs(Math.sin(ang)) > 0.14 ? HeFlag.UnderbustCrease : 0;
        },
      },
    );
  }

  // Exact 2-quad self-mirrored crotch bridge -> partitions pelvisBottom into two 24-edge leg loops
  const pelvisBot = torsoRings[0]!;
  const crotchMid = m.addCenterVert(0.804, -0.004, ZoneId.Pelvis, VertFlag.None, [[J.Hips, 0.7], [J.UpperLegL, 0.3]]);
  // Front crotch quad: (1, 0, 47, crotchMid) — outward normal points -Y
  m.addQuad(
    pelvisBot[1]!, pelvisBot[0]!, pelvisBot[TORSO_N - 1]!, crotchMid,
    [0.24, 0.03], [0.25, 0.03], [0.26, 0.03], [0.25, 0.01],
    ZoneId.Pelvis, MaterialSlot.Body,
  );
  // Back crotch quad: (25, 24, 23, crotchMid) — outward normal points -Y
  m.addQuad(
    pelvisBot[25]!, pelvisBot[24]!, pelvisBot[23]!, crotchMid,
    [0.26, 0.03], [0.25, 0.03], [0.24, 0.03], [0.25, 0.01],
    ZoneId.Pelvis, MaterialSlot.Body,
  );

  // =========================================================================
  // 2. NECK (48 verts/ring x 6 bands, 288 quads)
  // =========================================================================
  const NECK_BANDS = 6;
  const neckRings: number[][] = [torsoRings[TORSO_BANDS]!];
  for (let b = 1; b < NECK_BANDS; b++) {
    const t = b / NECK_BANDS;
    const y = lerp(1.400, HEAD_BASE_Y, t);
    const rx = lerp(0.052, 0.044, smoothstep(0, 0.7, t));
    const rzF = lerp(0.044, 0.043, t);
    const rzB = lerp(0.046, 0.046, t);
    const zShift = lerp(-0.006, -0.005, t);
    const wHead = smoothstep(0.35, 1.0, t) * 0.35;
    const wChest = (1 - smoothstep(0, 0.55, t)) * 0.35;
    const wNeck = 1 - wHead - wChest;

    neckRings.push(
      makeSymRing(TORSO_N, (ang) => ({
        x: rx * Math.sin(ang),
        y,
        z: zShift + (Math.cos(ang) >= 0 ? rzF : rzB) * Math.cos(ang),
        zoneL: ZoneId.Neck,
        flags: VertFlag.None,
        weightsL: [[J.Neck, wNeck], [J.Head, wHead], [J.Chest, wChest]],
        outlineW: 0.72,
        faceBlend: 0,
      })),
    );
  }

  // =========================================================================
  // 3. HEAD & SCULPTED ANIME FACE (48 verts/ring x 42 bands + 12x12 crown cap)
  // =========================================================================
  const HEAD_BANDS = 42;
  const headRings: number[][] = [];
  const headVNorms: number[] = [];
  for (let b = 0; b <= HEAD_BANDS; b++) {
    const vNorm = b / HEAD_BANDS;
    headVNorms.push(vNorm);
    const ring = makeSymRing(TORSO_N, (ang) => {
      const s = evalHeadPoint(vNorm, ang);
      return {
        x: s.x, y: s.y, z: s.z,
        zoneL: s.zone,
        flags: s.flags,
        weightsL: s.weightsL,
        outlineW: s.outlineW,
        faceBlend: s.faceBlend,
      };
    });
    headRings.push(ring);
  }
  // Attach top of neck to head base ring
  neckRings.push(headRings[0]!);
  for (let b = 0; b < NECK_BANDS; b++) {
    m.connectRings(
      neckRings[b]!,
      neckRings[b + 1]!,
      lerp(0.45, 0.51, b / NECK_BANDS),
      lerp(0.45, 0.51, (b + 1) / NECK_BANDS),
      0.02, 0.48,
      () => ZoneId.Neck,
      () => MaterialSlot.Body,
    );
  }

  // Mouth slit hole: 1 band tall (b = 7), 8 quads wide centered at front i = 0
  // vNorm = 7/42 ≈ 0.167 -> y ≈ 1.483..1.489 (aligned with MOUTH_CY = 1.484!)
  const MOUTH_BAND = 7;
  const isMouthSlit = (b: number, i: number): boolean =>
    b === MOUTH_BAND && (i >= 44 || i < 4);

  for (let b = 0; b < HEAD_BANDS; b++) {
    const v0 = lerp(0.51, 0.96, b / HEAD_BANDS);
    const v1 = lerp(0.51, 0.96, (b + 1) / HEAD_BANDS);
    const vMid = (b + 0.5) / HEAD_BANDS;
    m.connectRings(
      headRings[b]!,
      headRings[b + 1]!,
      v0, v1,
      0.52, 0.98,
      (i) => {
        const ang = ((i + 0.5) / TORSO_N) * Math.PI * 2;
        return Math.cos(ang) > 0.25 && vMid >= 0.08 && vMid <= 0.84 ? ZoneId.FaceMask : ZoneId.Head;
      },
      (i) => {
        const ang = ((i + 0.5) / TORSO_N) * Math.PI * 2;
        if (Math.cos(ang) > 0.65 && (i >= 44 || i < 4) && (b === MOUTH_BAND - 1 || b === MOUTH_BAND + 1)) {
          return MaterialSlot.Lip;
        }
        return MaterialSlot.Face;
      },
      { skipLeft: (i) => isMouthSlit(b, i) },
    );
  }

  // Track face landmark vertices for authored expression morphs
  for (let b = 0; b <= HEAD_BANDS; b++) {
    const ring = headRings[b]!;
    for (let i = 0; i < TORSO_N; i++) {
      const v = ring[i]!;
      const x = m.positions[v * 3]!;
      const y = m.positions[v * 3 + 1]!;
      const z = m.positions[v * 3 + 2]!;
      if (z < 0.02) continue;

      if (b === MOUTH_BAND + 1 && (i >= 44 || i <= 4)) upperLipVerts.push(v);
      if (b === MOUTH_BAND && (i >= 44 || i <= 4)) lowerLipVerts.push(v);
      if ((b === MOUTH_BAND || b === MOUTH_BAND + 1) && (i === 4 || i === 44)) mouthCornerVerts.push(v);
      if (b >= 2 && b <= 6 && Math.abs(x) < 0.042 && z > 0.045) chinVerts.push(v);
      if (b >= 10 && b <= 18 && Math.abs(x) >= 0.022 && Math.abs(x) <= 0.062) {
        if (x > 0) cheekVertsL.push(v);
        else cheekVertsR.push(v);
      }
      if (y > EYE_CY + 0.002 && y < EYE_CY + 0.026 && Math.abs(x - EYE_CX) < 0.028) {
        upperEyelidVertsL.push(v);
      }
      if (y > EYE_CY + 0.002 && y < EYE_CY + 0.026 && Math.abs(x + EYE_CX) < 0.028) {
        upperEyelidVertsR.push(v);
      }
      if (y < EYE_CY - 0.002 && y > EYE_CY - 0.022 && Math.abs(x - EYE_CX) < 0.028) {
        lowerEyelidVertsL.push(v);
      }
      if (y < EYE_CY - 0.002 && y > EYE_CY - 0.022 && Math.abs(x + EYE_CX) < 0.028) {
        lowerEyelidVertsR.push(v);
      }
    }
  }

  // Pole-free 12x12 crown grid cap matching 48-vert top head ring!
  // Reorder headTop starting at front-left corner (-X,+Z = i=42 -> +X,+Z = i=6, +X,-Z = i=18, -X,-Z = i=30)
  const headTop = headRings[HEAD_BANDS]!;
  const crownBoundary: number[] = [];
  // v=-1 (front +Z): left(-X) i=42 -> 47 -> 0 -> 6 (12 edges)
  for (let k = 0; k < 12; k++) crownBoundary.push(headTop[(42 + k) % TORSO_N]!);
  // u=+1 (left +X): front(+Z) i=6 -> 18 (12 edges)
  for (let k = 0; k < 12; k++) crownBoundary.push(headTop[(6 + k) % TORSO_N]!);
  // v=+1 (back -Z): left(+X) i=18 -> 30 (12 edges)
  for (let k = 0; k < 12; k++) crownBoundary.push(headTop[(18 + k) % TORSO_N]!);
  // u=-1 (right -X): back(-Z) i=30 -> 42 (12 edges)
  for (let k = 0; k < 12; k++) crownBoundary.push(headTop[(30 + k) % TORSO_N]!);

  buildSymmetricGridCap(
    m,
    12,
    crownBoundary,
    (u, v) => {
      // u = +X, v = -Z
      const r2 = u * u + v * v;
      const dome = Math.max(0, 1 - r2 * 0.45);
      const x = u * 0.042 * (1 - 0.06 * v * v);
      const z = -0.004 - v * 0.046 * (1 - 0.06 * u * u);
      const y = lerp(1.660, HEAD_TOP_Y, Math.sqrt(Math.max(0, dome)) - 0.25 > 0 ? clamp01(1 - r2 * 0.5) : 0);
      return {
        pos: [x, Math.max(1.661, y), z],
        zone: ZoneId.Head,
        flags: VertFlag.None,
        outlineW: 0.78,
        faceBlend: 0,
        weightsL: [[J.Head, 1.0]],
      };
    },
    [0.54, 0.90, 0.74, 0.99],
    MaterialSlot.Face,
    false,
  );

  // =========================================================================
  // 4. WATERTIGHT MOUTH INTERIOR, TEETH & TONGUE (~308 quads)
  // =========================================================================
  // Mouth slit loop (18 verts): bottom 44..47,0..4 (9 verts) then top 4..0,47..44 (9 verts)
  const mouthLoopBot = [
    headRings[MOUTH_BAND]![44]!, headRings[MOUTH_BAND]![45]!, headRings[MOUTH_BAND]![46]!,
    headRings[MOUTH_BAND]![47]!, headRings[MOUTH_BAND]![0]!, headRings[MOUTH_BAND]![1]!,
    headRings[MOUTH_BAND]![2]!, headRings[MOUTH_BAND]![3]!, headRings[MOUTH_BAND]![4]!,
  ];
  const mouthLoopTop = [
    headRings[MOUTH_BAND + 1]![44]!, headRings[MOUTH_BAND + 1]![45]!, headRings[MOUTH_BAND + 1]![46]!,
    headRings[MOUTH_BAND + 1]![47]!, headRings[MOUTH_BAND + 1]![0]!, headRings[MOUTH_BAND + 1]![1]!,
    headRings[MOUTH_BAND + 1]![2]!, headRings[MOUTH_BAND + 1]![3]!, headRings[MOUTH_BAND + 1]![4]!,
  ];
  const mouthOuterLoop: number[] = [
    ...mouthLoopBot,
    ...mouthLoopTop.slice().reverse(),
  ]; // 18 edges matching exact CCW slit interior (bot[0]->bot[1] goes -X->+X; wait: head skipped quad (44,45,t45,t44) so head has 44->t44, 45->44, t44->t45!)

  const CAVITY_DEPTHS = 10;
  const mouthRings: number[][] = [mouthOuterLoop];
  for (let d = 1; d <= CAVITY_DEPTHS; d++) {
    const t = d / CAVITY_DEPTHS;
    const zPos = lerp(0.070, 0.024, t);
    const openH = Math.sin(t * Math.PI * 0.85) * 0.011 + 0.004;
    const ring: number[] = new Array(18);
    // Bottom 9 verts (index 0..8 = -X..+X, index 4 is centerline)
    const botMidY = MOUTH_CY - openH - 0.002;
    const topMidY = MOUTH_CY + openH + 0.002;
    ring[4] = m.addCenterVert(botMidY, zPos, ZoneId.FaceMask, VertFlag.FaceLocked, [[J.Head, 1.0]], 0.0, 0.0);
    ring[13] = m.addCenterVert(topMidY, zPos, ZoneId.FaceMask, VertFlag.FaceLocked, [[J.Head, 1.0]], 0.0, 0.0);
    mouthCavityLowerVerts.push(ring[4]!);

    for (let k = 1; k <= 4; k++) {
      const frac = k / 4; // 0 = center, 1 = corner
      const x = lerp(0.0, 0.021 * (1 - 0.25 * t), frac);
      const yOff = Math.sqrt(Math.max(0.05, 1 - frac * frac * 0.72));
      const zCurve = zPos - frac * frac * 0.008;
      const [bL, bR] = m.addSymPair(
        x, MOUTH_CY - openH * yOff - 0.001, zCurve,
        ZoneId.FaceMask, ZoneId.FaceMask, VertFlag.FaceLocked, [[J.Head, 1.0]], 0.0, 0.0,
      );
      const [tL, tR] = m.addSymPair(
        x, MOUTH_CY + openH * yOff + 0.001, zCurve,
        ZoneId.FaceMask, ZoneId.FaceMask, VertFlag.FaceLocked, [[J.Head, 1.0]], 0.0, 0.0,
      );
      ring[4 + k] = bL;
      ring[4 - k] = bR;
      ring[13 - k] = tL;
      ring[13 + k] = tR;
      mouthCavityLowerVerts.push(bL, bR);
    }
    mouthRings.push(ring);
  }

  // Connect mouth rings inward (inward-facing normals into cavity)
  for (let d = 0; d < CAVITY_DEPTHS; d++) {
    const r0 = mouthRings[d]!;
    const r1 = mouthRings[d + 1]!;
    for (let i = 0; i < 18; i++) {
      const next = (i + 1) % 18;
      // Head skipped (bot[k], bot[k+1], top[k+1], top[k]), so rim edge from adjacent head quads is bot[k+1]->bot[k]
      // Therefore cavity quad MUST use r0[i]->r0[next] to weld cleanly & face into the mouth cavity!
      m.addQuad(
        r0[i]!, r0[next]!, r1[next]!, r1[i]!,
        [0.02, 0.90], [0.06, 0.90], [0.06, 0.96], [0.02, 0.96],
        ZoneId.FaceMask, MaterialSlot.MouthInterior,
      );
    }
  }
  // Watertight back wall of mouth cavity (8 quads connecting bottom[0..8] to top[17..9])
  const backRing = mouthRings[CAVITY_DEPTHS]!;
  for (let k = 0; k < 8; k++) {
    m.addQuad(
      backRing[k]!, backRing[k + 1]!, backRing[16 - k]!, backRing[17 - k]!,
      [0.02, 0.92], [0.06, 0.92], [0.06, 0.96], [0.02, 0.96],
      ZoneId.FaceMask, MaterialSlot.MouthInterior,
    );
  }

  // Stylized upper & lower teeth ribbons (closed manifold symmetric arches)
  const addTeethArch = (yCenter: number, halfH: number, isUpper: boolean): void => {
    const SEG = 8; // even -> symmetric centerline at k = 4
    const frontTop: number[] = new Array(SEG + 1);
    const frontBot: number[] = new Array(SEG + 1);
    const backTop: number[] = new Array(SEG + 1);
    const backBot: number[] = new Array(SEG + 1);

    for (let k = 0; k <= SEG; k++) {
      const f = (k / SEG) * 2 - 1; // -1..+1
      const x = f * 0.0155;
      const zF = 0.063 - f * f * 0.011;
      const zB = zF - 0.003;
      const yT = yCenter + halfH;
      const yB = yCenter - halfH;
      if (k === SEG / 2) {
        frontTop[k] = m.addCenterVert(yT, zF, ZoneId.FaceMask, VertFlag.FaceLocked, [[J.Head, 1.0]], 0.0, 0.0);
        frontBot[k] = m.addCenterVert(yB, zF, ZoneId.FaceMask, VertFlag.FaceLocked, [[J.Head, 1.0]], 0.0, 0.0);
        backTop[k] = m.addCenterVert(yT, zB, ZoneId.FaceMask, VertFlag.FaceLocked, [[J.Head, 1.0]], 0.0, 0.0);
        backBot[k] = m.addCenterVert(yB, zB, ZoneId.FaceMask, VertFlag.FaceLocked, [[J.Head, 1.0]], 0.0, 0.0);
      } else if (k > SEG / 2) {
        const mk = SEG - k;
        [frontTop[k], frontTop[mk]] = m.addSymPair(x, yT, zF, ZoneId.FaceMask, ZoneId.FaceMask, VertFlag.FaceLocked, [[J.Head, 1.0]], 0.0, 0.0);
        [frontBot[k], frontBot[mk]] = m.addSymPair(x, yB, zF, ZoneId.FaceMask, ZoneId.FaceMask, VertFlag.FaceLocked, [[J.Head, 1.0]], 0.0, 0.0);
        [backTop[k], backTop[mk]] = m.addSymPair(x, yT, zB, ZoneId.FaceMask, ZoneId.FaceMask, VertFlag.FaceLocked, [[J.Head, 1.0]], 0.0, 0.0);
        [backBot[k], backBot[mk]] = m.addSymPair(x, yB, zB, ZoneId.FaceMask, ZoneId.FaceMask, VertFlag.FaceLocked, [[J.Head, 1.0]], 0.0, 0.0);
      }
    }
    if (!isUpper) {
      for (const v of [...frontTop, ...frontBot, ...backTop, ...backBot]) mouthCavityLowerVerts.push(v);
    }
    const uv: readonly [number, number] = [0.5, 0.5];
    for (let k = 0; k < SEG; k++) {
      // Front face (+Z)
      m.addQuad(frontBot[k]!, frontBot[k + 1]!, frontTop[k + 1]!, frontTop[k]!, uv, uv, uv, uv, ZoneId.FaceMask, MaterialSlot.EyeSclera);
      // Back face (-Z)
      m.addQuad(backBot[k + 1]!, backBot[k]!, backTop[k]!, backTop[k + 1]!, uv, uv, uv, uv, ZoneId.FaceMask, MaterialSlot.EyeSclera);
      // Top (+Y)
      m.addQuad(frontTop[k]!, frontTop[k + 1]!, backTop[k + 1]!, backTop[k]!, uv, uv, uv, uv, ZoneId.FaceMask, MaterialSlot.EyeSclera);
      // Bottom (-Y)
      m.addQuad(backBot[k]!, backBot[k + 1]!, frontBot[k + 1]!, frontBot[k]!, uv, uv, uv, uv, ZoneId.FaceMask, MaterialSlot.EyeSclera);
    }
    // Side caps
    m.addQuad(backBot[0]!, frontBot[0]!, frontTop[0]!, backTop[0]!, uv, uv, uv, uv, ZoneId.FaceMask, MaterialSlot.EyeSclera);
    m.addQuad(frontBot[SEG]!, backBot[SEG]!, backTop[SEG]!, frontTop[SEG]!, uv, uv, uv, uv, ZoneId.FaceMask, MaterialSlot.EyeSclera);
  };
  addTeethArch(MOUTH_CY + 0.0045, 0.0032, true);
  addTeethArch(MOUTH_CY - 0.0052, 0.0028, false);

  // Stylized Tongue (closed manifold rounded slab inside lower cavity)
  {
    const T_RINGS = 4;
    const T_N = 8;
    const tRings: number[][] = [];
    for (let r = 0; r <= T_RINGS; r++) {
      const t = r / T_RINGS;
      const z = lerp(0.032, 0.056, t);
      const rx = lerp(0.012, 0.007, t * t);
      const ry = lerp(0.004, 0.0025, t * t);
      const yC = MOUTH_CY - 0.0085;
      const ring = makeSymRing(T_N, (ang) => ({
        x: rx * Math.sin(ang),
        y: yC + ry * Math.cos(ang),
        z,
        zoneL: ZoneId.FaceMask,
        flags: VertFlag.FaceLocked,
        weightsL: [[J.Head, 1.0]],
        outlineW: 0.0,
        faceBlend: 0.0,
      }));
      tRings.push(ring);
      mouthCavityLowerVerts.push(...ring);
    }
    for (let r = 0; r < T_RINGS; r++) {
      for (let i = 0; i < T_N; i++) {
        const next = (i + 1) % T_N;
        m.addQuad(
          tRings[r]![i]!, tRings[r + 1]![i]!, tRings[r + 1]![next]!, tRings[r]![next]!,
          [0.05, 0.90], [0.05, 0.94], [0.08, 0.94], [0.08, 0.90],
          ZoneId.FaceMask, MaterialSlot.Lip,
        );
      }
    }
    // Front & back 4-quad symmetric caps on 8-vert tongue (zero unmatched mirrorBaseHe)
    const uvT: readonly [number, number] = [0.06, 0.92];
    const tb = tRings[0]!;
    const tf = tRings[T_RINGS]!;
    const tbMid = m.addCenterVert(MOUTH_CY - 0.0085, 0.031, ZoneId.FaceMask, VertFlag.FaceLocked, [[J.Head, 1.0]], 0.0, 0.0);
    const tfMid = m.addCenterVert(MOUTH_CY - 0.0085, 0.057, ZoneId.FaceMask, VertFlag.FaceLocked, [[J.Head, 1.0]], 0.0, 0.0);
    mouthCavityLowerVerts.push(tbMid, tfMid);
    // Back cap (faces -Z)
    m.addQuad(tb[0]!, tb[1]!, tb[2]!, tbMid, uvT, uvT, uvT, uvT, ZoneId.FaceMask, MaterialSlot.Lip);
    m.addQuad(tb[2]!, tb[3]!, tb[4]!, tbMid, uvT, uvT, uvT, uvT, ZoneId.FaceMask, MaterialSlot.Lip);
    m.addQuad(tb[4]!, tb[5]!, tb[6]!, tbMid, uvT, uvT, uvT, uvT, ZoneId.FaceMask, MaterialSlot.Lip);
    m.addQuad(tb[6]!, tb[7]!, tb[0]!, tbMid, uvT, uvT, uvT, uvT, ZoneId.FaceMask, MaterialSlot.Lip);
    // Front cap (faces +Z)
    m.addQuad(tf[2]!, tf[1]!, tf[0]!, tfMid, uvT, uvT, uvT, uvT, ZoneId.FaceMask, MaterialSlot.Lip);
    m.addQuad(tf[4]!, tf[3]!, tf[2]!, tfMid, uvT, uvT, uvT, uvT, ZoneId.FaceMask, MaterialSlot.Lip);
    m.addQuad(tf[6]!, tf[5]!, tf[4]!, tfMid, uvT, uvT, uvT, uvT, ZoneId.FaceMask, MaterialSlot.Lip);
    m.addQuad(tf[0]!, tf[7]!, tf[6]!, tfMid, uvT, uvT, uvT, uvT, ZoneId.FaceMask, MaterialSlot.Lip);
  }

  // =========================================================================
  // 5. SCULPTED ANIME EARS (L/R closed manifold quad shells, ~224 quads)
  // =========================================================================
  {
    const EAR_N = 16;
    const EAR_STEPS = 5;
    const earRingsL: number[][] = [];
    for (let s = 0; s <= EAR_STEPS; s++) {
      const t = s / EAR_STEPS;
      const xBase = lerp(0.067, 0.082, Math.sin(t * Math.PI * 0.78));
      const scale = lerp(1.0, 0.72, Math.pow(t, 1.3));
      const ringL: number[] = [];
      for (let i = 0; i < EAR_N; i++) {
        const ang = (i / EAR_N) * Math.PI * 2;
        const cs = Math.cos(ang);
        const sn = Math.sin(ang);
        // Sculpted helix rim + softer tapered lobe
        const yOff = sn * (sn > 0 ? 0.030 : 0.023) * scale;
        const zOff = cs * 0.015 * scale - t * 0.009;
        // Concha depression on outer front half
        const xFlare = (sn > -0.2 && cs < 0.2 ? 0.003 : 0.0) * Math.sin(t * Math.PI);
        const [vL] = m.addSymPair(
          xBase + xFlare,
          1.534 + yOff,
          -0.010 + zOff,
          ZoneId.Head, ZoneId.Head, VertFlag.None, [[J.Head, 1.0]], 0.75, 0,
        );
        ringL.push(vL);
      }
      earRingsL.push(ringL);
    }
    for (let s = 0; s < EAR_STEPS; s++) {
      for (let i = 0; i < EAR_N; i++) {
        const next = (i + 1) % EAR_N;
        m.addSymQuad(
          earRingsL[s]![i]!, earRingsL[s]![next]!, earRingsL[s + 1]![next]!, earRingsL[s + 1]![i]!,
          [0.54, 0.62], [0.56, 0.62], [0.56, 0.66], [0.54, 0.66],
          ZoneId.Head, ZoneId.Head, MaterialSlot.Face,
        );
      }
    }
    // Closed 4x2 -> Wait, EAR_N=16 -> cap with 6 quads (strip of 6 across 16-vert loop: 0-15,1-14,...,6-9!)
    const capEar = (ringL: number[], reverse: boolean): void => {
      const uvE: readonly [number, number] = [0.55, 0.64];
      for (let k = 0; k < 6; k++) {
        const a = ringL[k]!;
        const b = ringL[k + 1]!;
        const c = ringL[15 - k - 1]!;
        const d = ringL[15 - k]!;
        if (reverse) m.addSymQuad(d, c, b, a, uvE, uvE, uvE, uvE, ZoneId.Head, ZoneId.Head, MaterialSlot.Face);
        else m.addSymQuad(a, b, c, d, uvE, uvE, uvE, uvE, ZoneId.Head, ZoneId.Head, MaterialSlot.Face);
      }
      // Close the last 2 edges (6-7-8-9)
      if (reverse) m.addSymQuad(ringL[9]!, ringL[8]!, ringL[7]!, ringL[6]!, uvE, uvE, uvE, uvE, ZoneId.Head, ZoneId.Head, MaterialSlot.Face);
      else m.addSymQuad(ringL[6]!, ringL[7]!, ringL[8]!, ringL[9]!, uvE, uvE, uvE, uvE, ZoneId.Head, ZoneId.Head, MaterialSlot.Face);
    };
    capEar(earRingsL[0]!, true);
    capEar(earRingsL[EAR_STEPS]!, false);
  }

  // =========================================================================
  // 6. MULTI-LAYER ANIME EYES (Sclera + Concave Iris Discs + Catchlights)
  // =========================================================================
  // Eye orientation: faces +Z, gently angled outward ~10 deg to follow head curvature
  const eyeCenterZ = EYE_CZ - 0.0055;
  const eyeYaw = 0.16; // ~9 deg outward
  const eCos = Math.cos(eyeYaw);
  const eSin = Math.sin(eyeYaw);
  const eyeToWorldL = (lx: number, ly: number, lz: number): Vec3Tuple => [
    EYE_CX + lx * eCos + lz * eSin,
    EYE_CY + ly,
    eyeCenterZ - lx * eSin + lz * eCos,
  ];

  // 6a. Curved Sclera bowls (12 x 8 quads x 2 = 192 quads)
  {
    const NX = 12;
    const NY = 8;
    const gridL: number[][] = [];
    for (let r = 0; r <= NY; r++) {
      const v = r / NY; // 0 = bottom, 1 = top
      const ly = (v * 2 - 1) * 0.0150;
      const row: number[] = [];
      for (let c = 0; c <= NX; c++) {
        const u = c / NX;
        const lx = (u * 2 - 1) * 0.0205;
        // Shallow curved bowl wrapping gently backward at edges
        const lz = -0.0040 * ((u * 2 - 1) ** 2 + (v * 2 - 1) ** 2 * 0.7);
        const p = eyeToWorldL(lx, ly, lz);
        const [vL] = m.addSymPair(
          p[0], p[1], p[2],
          ZoneId.FaceMask, ZoneId.FaceMask, VertFlag.FaceLocked, [[J.Head, 1.0]], 0.0, 0.0,
        );
        row.push(vL);
      }
      gridL.push(row);
    }
    for (let r = 0; r < NY; r++) {
      for (let c = 0; c < NX; c++) {
        m.addSymQuad(
          gridL[r]![c]!, gridL[r]![c + 1]!, gridL[r + 1]![c + 1]!, gridL[r + 1]![c]!,
          [c / NX, r / NY], [(c + 1) / NX, r / NY], [(c + 1) / NX, (r + 1) / NY], [c / NX, (r + 1) / NY],
          ZoneId.FaceMask, ZoneId.FaceMask, MaterialSlot.EyeSclera,
        );
      }
    }
  }

  // 6b. Concave Iris discs (pole-free 4x4 center + 6 concentric 16-vert rings x 2 = 224 quads)
  {
    const IRIS_RX = 0.0110;
    const IRIS_RY = 0.0132;
    const IRIS_Z_BASE = 0.0018;
    const toIrisPosL = (nx: number, ny: number): Vec3Tuple => {
      const r2 = nx * nx + ny * ny;
      // Subtle anime concave dish for lively parallax
      const lz = IRIS_Z_BASE - 0.0016 * (1 - r2);
      return eyeToWorldL(nx * IRIS_RX, ny * IRIS_RY, lz);
    };

    const irisGridL: number[][] = Array.from({ length: 5 }, () => new Array(5).fill(-1));
    const irisUvs: Array<Array<[number, number]>> = Array.from({ length: 5 }, () => new Array(5));
    for (let r = 0; r <= 4; r++) {
      const ny = ((r / 4) * 2 - 1) * 0.42;
      for (let c = 0; c <= 4; c++) {
        const nx = ((c / 4) * 2 - 1) * 0.42;
        const p = toIrisPosL(nx, ny);
        const [vL, vR] = m.addSymPair(
          p[0], p[1], p[2],
          ZoneId.Eyes, ZoneId.Eyes, VertFlag.FaceLocked, [[J.Head, 1.0]], 0.0, 0.0,
        );
        irisGridL[r]![c] = vL;
        eyeDiscVertsL.push(vL);
        eyeDiscVertsR.push(vR);
        irisUvs[r]![c] = [nx * 0.5 + 0.5, ny * 0.5 + 0.5];
      }
    }
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        m.addSymQuad(
          irisGridL[r]![c]!, irisGridL[r]![c + 1]!, irisGridL[r + 1]![c + 1]!, irisGridL[r + 1]![c]!,
          irisUvs[r]![c]!, irisUvs[r]![c + 1]!, irisUvs[r + 1]![c + 1]!, irisUvs[r + 1]![c]!,
          ZoneId.Eyes, ZoneId.Eyes, MaterialSlot.Eyes,
        );
      }
    }

    // Perimeter 16-vert CCW loop of 4x4 grid
    const innerRingL: number[] = [];
    const innerUvRing: Array<[number, number]> = [];
    for (let c = 0; c < 4; c++) { innerRingL.push(irisGridL[0]![c]!); innerUvRing.push(irisUvs[0]![c]!); }
    for (let r = 0; r < 4; r++) { innerRingL.push(irisGridL[r]![4]!); innerUvRing.push(irisUvs[r]![4]!); }
    for (let c = 4; c > 0; c--) { innerRingL.push(irisGridL[4]![c]!); innerUvRing.push(irisUvs[4]![c]!); }
    for (let r = 4; r > 0; r--) { innerRingL.push(irisGridL[r]![0]!); innerUvRing.push(irisUvs[r]![0]!); }

    const ringsL: number[][] = [innerRingL];
    const uvRings: Array<Array<[number, number]>> = [innerUvRing];
    const RING_STEPS = 6;
    for (let s = 1; s <= RING_STEPS; s++) {
      const t = s / RING_STEPS;
      const rad = lerp(0.55, 1.0, t);
      const rL: number[] = [];
      const uvs: Array<[number, number]> = [];
      for (let i = 0; i < 16; i++) {
        // Match perimeter angle alignment of 4x4 grid starting at (-1, -1)
        const baseUv = innerUvRing[i]!;
        const dx = baseUv[0] - 0.5;
        const dy = baseUv[1] - 0.5;
        const len = Math.hypot(dx, dy) || 1;
        const nx = (dx / len) * rad;
        const ny = (dy / len) * rad;
        const p = toIrisPosL(nx, ny);
        const [vL, vR] = m.addSymPair(
          p[0], p[1], p[2],
          ZoneId.Eyes, ZoneId.Eyes, VertFlag.FaceLocked, [[J.Head, 1.0]], 0.0, 0.0,
        );
        rL.push(vL);
        eyeDiscVertsL.push(vL);
        eyeDiscVertsR.push(vR);
        uvs.push([nx * 0.5 + 0.5, ny * 0.5 + 0.5]);
      }
      ringsL.push(rL);
      uvRings.push(uvs);
    }

    for (let s = 0; s < RING_STEPS; s++) {
      for (let i = 0; i < 16; i++) {
        const next = (i + 1) % 16;
        m.addSymQuad(
          ringsL[s]![i]!, ringsL[s + 1]![i]!, ringsL[s + 1]![next]!, ringsL[s]![next]!,
          uvRings[s]![i]!, uvRings[s + 1]![i]!, uvRings[s + 1]![next]!, uvRings[s]![next]!,
          ZoneId.Eyes, ZoneId.Eyes, MaterialSlot.Eyes,
        );
      }
    }
  }

  // 6c. Floating Catchlights (5 quads x 2 = 10 quads)
  {
    const addHighlightGrid = (cx: number, cy: number, rx: number, ry: number, segs: number): void => {
      const z = 0.0029;
      const g: number[][] = [];
      for (let r = 0; r <= segs; r++) {
        const ny = ((r / segs) * 2 - 1) * ry;
        const row: number[] = [];
        for (let c = 0; c <= segs; c++) {
          const nx = ((c / segs) * 2 - 1) * rx;
          const p = eyeToWorldL(cx + nx, cy + ny, z);
          const [vL, vR] = m.addSymPair(
            p[0], p[1], p[2],
            ZoneId.Eyes, ZoneId.Eyes, VertFlag.FaceLocked, [[J.Head, 1.0]], 0.0, 0.0,
          );
          row.push(vL);
          eyeDiscVertsL.push(vL);
          eyeDiscVertsR.push(vR);
        }
        g.push(row);
      }
      for (let r = 0; r < segs; r++) {
        for (let c = 0; c < segs; c++) {
          m.addSymQuad(
            g[r]![c]!, g[r]![c + 1]!, g[r + 1]![c + 1]!, g[r + 1]![c]!,
            [0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5],
            ZoneId.Eyes, ZoneId.Eyes, MaterialSlot.EyeHighlight,
          );
        }
      }
    };
    addHighlightGrid(0.0040, 0.0048, 0.0030, 0.0028, 2); // primary upper-outer highlight (2x2)
    addHighlightGrid(-0.0038, -0.0052, 0.0014, 0.0013, 1); // secondary lower-inner accent (1x1)
  }

  // =========================================================================
  // 7. 3D EYELASHES, EYELID CREASE & FLOATING BROWS (~304 quads)
  // =========================================================================
  const addClosedRibbon = (
    segs: number,
    sampleCenter: (t: number) => { p: Vec3Tuple; h: number; d: number; tiltY: number },
    material: number,
    trackL: number[],
    trackR: number[],
    outlineW: number,
  ): void => {
    const ringsL: number[][] = [];
    for (let s = 0; s <= segs; s++) {
      const t = s / segs;
      const { p, h, d, tiltY } = sampleCenter(t);
      const pts: Vec3Tuple[] = [
        [p[0], p[1] - h, p[2] + d],
        [p[0], p[1] + h, p[2] + d + tiltY],
        [p[0], p[1] + h, p[2] - d + tiltY],
        [p[0], p[1] - h, p[2] - d],
      ];
      const ringL: number[] = [];
      for (let k = 0; k < 4; k++) {
        const pt = pts[k]!;
        const [vL, vR] = m.addSymPair(
          pt[0], pt[1], pt[2],
          ZoneId.FaceMask, ZoneId.FaceMask, VertFlag.FaceLocked, [[J.Head, 1.0]], outlineW, 0.0,
        );
        ringL.push(vL);
        trackL.push(vL);
        trackR.push(vR);
      }
      ringsL.push(ringL);
    }
    const uvR: readonly [number, number] = [0.5, 0.5];
    for (let s = 0; s < segs; s++) {
      for (let k = 0; k < 4; k++) {
        const nk = (k + 1) % 4;
        m.addSymQuad(
          ringsL[s]![k]!, ringsL[s + 1]![k]!, ringsL[s + 1]![nk]!, ringsL[s]![nk]!,
          uvR, uvR, uvR, uvR,
          ZoneId.FaceMask, ZoneId.FaceMask, material,
        );
      }
    }
    const r0 = ringsL[0]!;
    const rN = ringsL[segs]!;
    m.addSymQuad(r0[0]!, r0[1]!, r0[2]!, r0[3]!, uvR, uvR, uvR, uvR, ZoneId.FaceMask, ZoneId.FaceMask, material);
    m.addSymQuad(rN[0]!, rN[3]!, rN[2]!, rN[1]!, uvR, uvR, uvR, uvR, ZoneId.FaceMask, ZoneId.FaceMask, material);
  };

  // Upper Eyelash (winged Endfield silhouette)
  addClosedRibbon(10, (t) => {
    const lx = lerp(-0.0205, 0.0235, t);
    const arch = Math.sin(clamp01(t / 0.92) * Math.PI);
    const wing = smoothstep(0.75, 1.0, t) * 0.0045;
    const ly = 0.0085 + arch * 0.0068 + wing;
    const lz = 0.0040 - Math.pow(t * 2 - 1, 2) * 0.0038;
    return { p: eyeToWorldL(lx, ly, lz), h: lerp(0.0012, 0.0028, arch) * (1 - 0.3 * smoothstep(0.88, 1, t)), d: 0.0016, tiltY: 0.0005 };
  }, MaterialSlot.Lash, upperLashVertsL, upperLashVertsR, 0.14);

  // Lower Lash line (delicate outer accent)
  addClosedRibbon(8, (t) => {
    const lx = lerp(-0.0170, 0.0185, t);
    const dip = Math.sin(t * Math.PI);
    const ly = -0.0108 - dip * 0.0032;
    const lz = 0.0032 - Math.pow(t * 2 - 1, 2) * 0.0030;
    return { p: eyeToWorldL(lx, ly, lz), h: lerp(0.0005, 0.0011, dip), d: 0.0010, tiltY: 0 };
  }, MaterialSlot.Lash, lowerLashVertsL, lowerLashVertsR, 0.08);

  // Upper Eyelid Fold Crease (floating thin anime lid line)
  addClosedRibbon(8, (t) => {
    const lx = lerp(-0.0175, 0.0180, t);
    const arch = Math.sin(t * Math.PI);
    const ly = 0.0168 + arch * 0.0042;
    const lz = 0.0032 - Math.pow(t * 2 - 1, 2) * 0.0030;
    return { p: eyeToWorldL(lx, ly, lz), h: 0.00065, d: 0.0009, tiltY: 0 };
  }, MaterialSlot.Lash, eyelidCreaseVertsL, eyelidCreaseVertsR, 0.08);

  // Floating 3D Eyebrows (expressive sleek Endfield curve)
  addClosedRibbon(10, (t) => {
    const lx = lerp(-0.0180, 0.0255, t);
    const arch = Math.sin(t * Math.PI * 0.9);
    const ly = 0.0285 + arch * 0.0052 - t * 0.0015;
    const lz = 0.0072 - Math.pow(t * 2 - 1, 2) * 0.0042;
    return { p: eyeToWorldL(lx, ly, lz), h: lerp(0.0022, 0.0009, t), d: 0.0014, tiltY: 0 };
  }, MaterialSlot.Brow, browVertsL, browVertsR, 0.12);

  // =========================================================================
  // 8. ELONGATED ATHLETIC LEGS & SCULPTED FEET (24 verts/ring, ~2,856 quads)
  // =========================================================================
  {
    const LEG_N = 24;
    const LEG_BANDS = 44;
    const FOOT_BANDS = 14;

    // Build Left & Right loop rings matching the crotch bridge exactly:
    // Left loop: pelvisBot[1..23] + crotchMid (24 verts)
    const legTopL: number[] = [];
    for (let i = 1; i <= 23; i++) legTopL.push(pelvisBot[i]!);
    legTopL.push(crotchMid);
    // Right loop: crotchMid + pelvisBot[25..47] (24 verts, mirror of legTopL!)
    const legTopR: number[] = [crotchMid];
    for (let i = 25; i < TORSO_N; i++) legTopR.push(pelvisBot[i]!);

    const legRingsL: number[][] = [legTopL];
    const legRingsR: number[][] = [legTopR];

    const evalLegCrossSection = (y: number, phi: number): { x: number; z: number; zoneL: number; flags: number; weightsL: WeightPair[]; isKneeCrease: boolean } => {
      // phi=0 -> front(+Z), PI/2 -> outer(+X), PI -> back(-Z), 3PI/2 -> inner(-X)
      const cx = lerp(0.088, 0.078, smoothstep(0.85, 0.08, y));
      const cz = lerp(0.000, 0.006, gauss(y - 0.47, 0.18)) - lerp(0, 0.012, smoothstep(0.22, 0.08, y));

      const rKeys: Array<[number, number, number, number]> = [
        // [y, rxOuter, rxInner, rzFront/Back avg]
        [0.83, 0.074, 0.074, 0.078],
        [0.74, 0.074, 0.068, 0.078], // upper thigh fullness
        [0.64, 0.064, 0.058, 0.068],
        [0.54, 0.052, 0.048, 0.056],
        [0.47, 0.048, 0.046, 0.052], // knee hinge
        [0.40, 0.050, 0.046, 0.053],
        [0.32, 0.054, 0.048, 0.058], // gastroc calf peak
        [0.21, 0.041, 0.038, 0.044],
        [0.13, 0.032, 0.031, 0.036], // sleek Achilles/ankle taper
        [0.078, 0.031, 0.031, 0.037], // ankle joint
      ];

      let rxOut = 0.05, rxIn = 0.05, rz = 0.05;
      if (y >= rKeys[0]![0]) {
        [, rxOut, rxIn, rz] = rKeys[0]!;
      } else if (y <= rKeys[rKeys.length - 1]![0]) {
        [, rxOut, rxIn, rz] = rKeys[rKeys.length - 1]!;
      } else {
        for (let i = 0; i < rKeys.length - 1; i++) {
          const [y0, o0, i0, z0] = rKeys[i]!;
          const [y1, o1, i1, z1] = rKeys[i + 1]!;
          if (y <= y0 && y >= y1) {
            const t = smoothstep(y0, y1, y);
            rxOut = lerp(o0, o1, t);
            rxIn = lerp(i0, i1, t);
            rz = lerp(z0, z1, t);
            break;
          }
        }
      }

      const sn = Math.sin(phi);
      const cs = Math.cos(phi);
      let x = cx + sn * (sn >= 0 ? rxOut : rxIn);
      let z = cz + cs * rz;

      // Sculpted calf gastrocnemius back bulge & sleek shin
      if (y > 0.16 && y < 0.42 && cs < 0) {
        z += cs * 0.011 * gauss(y - 0.32, 0.065);
      }
      if (y > 0.43 && y < 0.51 && cs > 0.4) {
        // Subtle patella knee cap definition
        z += 0.004 * gauss(y - 0.472, 0.024) * smoothstep(0.4, 1.0, cs);
      }

      // Strict inner-thigh clearance so L/R legs never cross x=0
      x = Math.max(0.008, x);

      let zoneL: number = ZoneId.UpperLegL;
      let flags: number = VertFlag.None;
      let isKneeCrease = false;
      if (y > 0.43 && y < 0.51) {
        zoneL = ZoneId.KneeL;
        flags = VertFlag.JointCluster;
        if (Math.abs(y - 0.47) < 0.012) isKneeCrease = true;
      } else if (y <= 0.43 && y > 0.11) {
        zoneL = ZoneId.LowerLegL;
      } else if (y <= 0.11) {
        zoneL = ZoneId.AnkleL;
        flags = VertFlag.JointCluster;
      }

      let weightsL: WeightPair[];
      if (y > 0.72) {
        const t = smoothstep(0.83, 0.72, y);
        weightsL = [[J.Hips, (1 - t) * 0.35], [J.UpperLegL, 0.65 + t * 0.35]];
      } else if (y > 0.44) {
        const wKnee = smoothstep(0.54, 0.44, y) * 0.5;
        weightsL = [[J.UpperLegL, 1 - wKnee], [J.LowerLegL, wKnee]];
      } else if (y > 0.13) {
        const wUpper = smoothstep(0.39, 0.44, y) * 0.25;
        weightsL = [[J.LowerLegL, 1 - wUpper], [J.UpperLegL, wUpper]];
      } else {
        const wFoot = smoothstep(0.14, 0.078, y) * 0.55;
        weightsL = [[J.LowerLegL, 1 - wFoot], [J.FootL, wFoot]];
      }

      return { x, z, zoneL, flags, weightsL, isKneeCrease };
    };

    for (let b = 1; b <= LEG_BANDS; b++) {
      const y = lerp(0.812, 0.078, b / LEG_BANDS);
      const rL: number[] = [];
      const rR: number[] = new Array(LEG_N);
      for (let i = 0; i < LEG_N; i++) {
        // i=0 aligns near front (+Z), i=11 near back (-Z), i=23 near crotch inner (-X)
        const phi = ((i + 0.5) / LEG_N) * Math.PI * 2;
        const s = evalLegCrossSection(y, phi);
        const [vL, vR] = m.addSymPair(
          s.x, y, s.z,
          s.zoneL, mirrorZone(s.zoneL),
          s.flags, s.weightsL, 0.95, 0,
        );
        rL.push(vL);
        // Mirror around vertical axis: index i=0 (front) matches Right index 23 (front)!
        rR[(LEG_N - 1 - i) % LEG_N] = vR;
      }
      legRingsL.push(rL);
      legRingsR.push(rR);
    }

    for (let b = 0; b < LEG_BANDS; b++) {
      const v0 = lerp(0.05, 0.50, b / LEG_BANDS);
      const v1 = lerp(0.05, 0.50, (b + 1) / LEG_BANDS);
      const yMid = lerp(0.812, 0.078, (b + 0.5) / LEG_BANDS);
      const isKnee = yMid > 0.45 && yMid < 0.49;
      for (let i = 0; i < LEG_N; i++) {
        const next = (i + 1) % LEG_N;
        const ua = lerp(0.02, 0.24, i / LEG_N);
        const ub = lerp(0.02, 0.24, (i + 1) / LEG_N);
        const zL = yMid > 0.51 ? ZoneId.UpperLegL : yMid > 0.43 ? ZoneId.KneeL : yMid > 0.11 ? ZoneId.LowerLegL : ZoneId.AnkleL;
        const c = isKnee ? 0.18 : 0;
        const fl = isKnee ? HeFlag.JointCrease : 0;
        // Downward rings: (lower[i], lower[next], upper[next], upper[i]) is outward!
        // Since legTopL[next]->legTopL[i] matches pelvisBot's i->i+1 direction, verify:
        // At b=0, upper=legTopL=[1..23, crotchMid]; torso used 1->2, so leg uses 2->1 -> upper[next]->upper[i]!
        const aL = legRingsL[b + 1]![i]!;
        const bL = legRingsL[b + 1]![next]!;
        const cL = legRingsL[b]![next]!;
        const dL = legRingsL[b]![i]!;
        m.addQuad(aL, bL, cL, dL, [ua, v1], [ub, v1], [ub, v0], [ua, v0], zL, MaterialSlot.Body, [c, 0, 0, 0], [fl, 0, 0, 0]);

        const zR = mirrorZone(zL);
        m.addQuad(
          m.mv(bL), m.mv(aL), m.mv(dL), m.mv(cL),
          [ub, v1], [ua, v1], [ua, v0], [ub, v0],
          zR, MaterialSlot.Body, [c, 0, 0, 0], [fl, 0, 0, 0],
        );
      }
    }

    // Sculpted Foot (14 bands sweeping forward along +Z + flat sole at y = 0.0 + 6x6 toe box cap)
    const footRingsL: number[][] = [legRingsL[LEG_BANDS]!];
    for (let f = 1; f <= FOOT_BANDS; f++) {
      const t = f / FOOT_BANDS; // 0 = ankle, 1 = toes
      const rL: number[] = [];
      for (let i = 0; i < LEG_N; i++) {
        const phi = ((i + 0.5) / LEG_N) * Math.PI * 2;
        const sn = Math.sin(phi);
        const cs = Math.cos(phi);
        // Sweep ring smoothly from horizontal ankle circle to vertical toe-box circle facing +Z
        const footW = lerp(0.031, 0.041, Math.sin(t * Math.PI * 0.65));
        const x = 0.078 + sn * footW;
        const z = lerp(-0.045, 0.165, Math.pow(t, 0.92)) + cs * lerp(0.034, 0.008, t) * (1 - smoothstep(0.1, 0.6, t));
        // Arch instep on top (+Z/front -> cs>0), flat grounded sole at y=0.0 on back/bottom!
        const rawY = lerp(0.078, 0.024, t) + cs * lerp(0.022, 0.018, t);
        const isBottom = cs < -0.15;
        const y = isBottom ? Math.max(0.0, lerp(0.025, 0.0, smoothstep(0.0, 0.35, t))) : Math.max(0.006, rawY);
        const wToe = smoothstep(0.45, 0.85, t);
        const [vL] = m.addSymPair(
          x, y, z,
          ZoneId.FootL, ZoneId.FootR,
          VertFlag.None,
          [[J.FootL, 1 - wToe], [J.ToeL, wToe]],
          0.95, 0,
        );
        rL.push(vL);
      }
      footRingsL.push(rL);
    }

    for (let f = 0; f < FOOT_BANDS; f++) {
      const v0 = lerp(0.50, 0.58, f / FOOT_BANDS);
      const v1 = lerp(0.50, 0.58, (f + 1) / FOOT_BANDS);
      for (let i = 0; i < LEG_N; i++) {
        const next = (i + 1) % LEG_N;
        const ua = lerp(0.02, 0.24, i / LEG_N);
        const ub = lerp(0.02, 0.24, (i + 1) / LEG_N);
        m.addSymQuad(
          footRingsL[f + 1]![i]!, footRingsL[f + 1]![next]!, footRingsL[f]![next]!, footRingsL[f]![i]!,
          [ua, v1], [ub, v1], [ub, v0], [ua, v0],
          ZoneId.FootL, ZoneId.FootR, MaterialSlot.Body,
        );
      }
    }

    // Pole-free 6x6 toe box cap matching 24-vert foot tip loop!
    const toeLoop = footRingsL[FOOT_BANDS]!;
    const gridL: number[][] = Array.from({ length: 7 }, () => new Array(7).fill(-1));
    for (let c = 0; c <= 6; c++) gridL[0]![c] = toeLoop[c]!;
    for (let r = 0; r <= 6; r++) gridL[r]![6] = toeLoop[6 + r]!;
    for (let c = 0; c <= 6; c++) gridL[6]![6 - c] = toeLoop[12 + c]!;
    for (let r = 1; r < 6; r++) gridL[6 - r]![0] = toeLoop[18 + r]!;

    for (let r = 1; r < 6; r++) {
      for (let c = 1; c < 6; c++) {
        const u = (c / 6) * 2 - 1;
        const v = (r / 6) * 2 - 1;
        const p0 = m.positions[gridL[r]![0]! * 3]!;
        const p1 = m.positions[gridL[r]![6]! * 3]!;
        const py = lerp(
          m.positions[gridL[0]![c]! * 3 + 1]!,
          m.positions[gridL[6]![c]! * 3 + 1]!,
          r / 6,
        );
        const pz = 0.172 + 0.008 * Math.max(0, 1 - u * u - v * v);
        const [vL] = m.addSymPair(
          lerp(p0, p1, c / 6), Math.max(0.0, py), pz,
          ZoneId.FootL, ZoneId.FootR, VertFlag.None, [[J.ToeL, 1.0]], 0.90, 0,
        );
        gridL[r]![c] = vL;
      }
    }
    for (let r = 0; r < 6; r++) {
      for (let c = 0; c < 6; c++) {
        const uvF: readonly [number, number] = [0.12, 0.56];
        m.addSymQuad(
          gridL[r]![c]!, gridL[r + 1]![c]!, gridL[r + 1]![c + 1]!, gridL[r]![c + 1]!,
          uvF, uvF, uvF, uvF,
          ZoneId.FootL, ZoneId.FootR, MaterialSlot.Body,
        );
      }
    }
  }

  // =========================================================================
  // 9. ATHLETIC ARMS & SCULPTED 5-FINGER HANDS (24 verts/ring, ~1,978 quads)
  // =========================================================================
  {
    // Exact 24-edge perimeter of torso left arm hole (4 vert x 8 horiz):
    // CCW viewed looking from +X outward along the arm!
    const armSocketL: number[] = [];
    // Bottom edge: front(8) -> back(16) (8 edges)
    for (let i = ARM_I_START_L; i < ARM_I_END_L; i++) armSocketL.push(torsoRings[ARM_BOT_BAND]![i]!);
    // Back edge: bot -> top (4 edges)
    for (let b = ARM_BOT_BAND; b < ARM_TOP_BAND; b++) armSocketL.push(torsoRings[b]![ARM_I_END_L]!);
    // Top edge: back(16) -> front(8) (8 edges)
    for (let i = ARM_I_END_L; i > ARM_I_START_L; i--) armSocketL.push(torsoRings[ARM_TOP_BAND]![i]!);
    // Front edge: top -> bot (4 edges)
    for (let b = ARM_TOP_BAND; b > ARM_BOT_BAND; b--) armSocketL.push(torsoRings[b]![ARM_I_START_L]!);

    const ARM_N = 24;
    const ARM_BANDS = 32; // up to knuckle line (dist = 0.605m)
    const armRingsL: number[][] = [armSocketL];

    const evalArmRingVert = (dist: number, idx: number): { x: number; y: number; z: number; zoneL: number; flags: number; weightsL: WeightPair[] } => {
      // Parameterize angle matching armSocketL starting at bottom (idx=0..7 front->back, 8..11 back up, 12..19 top back->front, 20..23 front down)
      // Angle phi: 0 = down (-upPerp), PI/2 = back (-Z), PI = up (+upPerp), 3PI/2 = front (+Z)
      const phi = ((idx - 4 + ARM_N) % ARM_N) / ARM_N * Math.PI * 2;
      const dKeys: Array<[number, number, number]> = [
        // [dist, rUp, rZ]
        [0.02, 0.056, 0.052], // deltoid shoulder cap
        [0.11, 0.044, 0.043], // upper arm
        [0.20, 0.039, 0.038],
        [0.265, 0.036, 0.035], // elbow hinge
        [0.34, 0.035, 0.036], // forearm brachioradialis
        [0.44, 0.027, 0.030],
        [0.51, 0.022, 0.028], // oval wrist
        [0.56, 0.017, 0.039], // palm mid
        [0.605, 0.015, 0.042], // knuckle line
      ];

      let rUp = 0.035, rZ = 0.035;
      if (dist <= dKeys[0]![0]) {
        [, rUp, rZ] = dKeys[0]!;
      } else if (dist >= dKeys[dKeys.length - 1]![0]) {
        [, rUp, rZ] = dKeys[dKeys.length - 1]!;
      } else {
        for (let i = 0; i < dKeys.length - 1; i++) {
          const [d0, u0, z0] = dKeys[i]!;
          const [d1, u1, z1] = dKeys[i + 1]!;
          if (dist >= d0 && dist <= d1) {
            const t = smoothstep(d0, d1, dist);
            rUp = lerp(u0, u1, t);
            rZ = lerp(z0, z1, t);
            break;
          }
        }
      }

      const cx = ARM_ROOT_X + dist * COS_A;
      const cy = ARM_ROOT_Y - dist * SIN_A;
      const cz = ARM_ROOT_Z + (dist > 0.25 ? lerp(0, 0.004, smoothstep(0.25, 0.51, dist)) : 0);

      const uOff = -Math.cos(phi) * rUp;
      const zOff = -Math.sin(phi) * rZ;

      const x = cx + uOff * SIN_A;
      const y = cy + uOff * COS_A;
      const z = cz + zOff;

      let zoneL: number = ZoneId.UpperArmL;
      let flags: number = VertFlag.None;
      let weightsL: WeightPair[];
      if (dist < 0.08) {
        zoneL = ZoneId.UpperArmL;
        flags = VertFlag.JointCluster;
        weightsL = [[J.ShoulderL, 0.35], [J.UpperArmL, 0.55], [J.Chest, 0.10]];
      } else if (dist < 0.23) {
        zoneL = ZoneId.UpperArmL;
        const wLow = smoothstep(0.18, 0.265, dist) * 0.25;
        weightsL = [[J.UpperArmL, 1 - wLow], [J.LowerArmL, wLow]];
      } else if (dist < 0.30) {
        zoneL = ZoneId.ElbowL;
        flags = VertFlag.JointCluster;
        weightsL = [[J.UpperArmL, 0.5], [J.LowerArmL, 0.5]];
      } else if (dist < 0.48) {
        zoneL = ZoneId.ForearmL;
        const wHand = smoothstep(0.42, 0.51, dist) * 0.3;
        weightsL = [[J.LowerArmL, 1 - wHand], [J.HandL, wHand]];
      } else if (dist < 0.535) {
        zoneL = ZoneId.WristL;
        flags = VertFlag.JointCluster;
        weightsL = [[J.LowerArmL, 0.35], [J.HandL, 0.65]];
      } else {
        zoneL = ZoneId.HandL;
        weightsL = [[J.HandL, 1.0]];
      }

      return { x, y, z, zoneL, flags, weightsL };
    };

    for (let b = 1; b <= ARM_BANDS; b++) {
      const dist = lerp(0.02, 0.605, b / ARM_BANDS);
      const rL: number[] = [];
      for (let i = 0; i < ARM_N; i++) {
        const s = evalArmRingVert(dist, i);
        const [vL] = m.addSymPair(
          s.x, s.y, s.z,
          s.zoneL, mirrorZone(s.zoneL),
          s.flags, s.weightsL, 0.92, 0,
        );
        rL.push(vL);
      }
      armRingsL.push(rL);
    }

    // Thumb socket hole: leave 2x1 patch open on palmar-front side of palm (b = 28..29, i = 20..21)
    const THUMB_BAND = 28;
    const isThumbHole = (b: number, i: number): boolean =>
      b === THUMB_BAND && (i === 20 || i === 21);

    for (let b = 0; b < ARM_BANDS; b++) {
      const distMid = lerp(0.02, 0.605, (b + 0.5) / ARM_BANDS);
      const isElbow = distMid > 0.24 && distMid < 0.29;
      const zL = distMid < 0.23 ? ZoneId.UpperArmL : distMid < 0.30 ? ZoneId.ElbowL : distMid < 0.48 ? ZoneId.ForearmL : distMid < 0.535 ? ZoneId.WristL : ZoneId.HandL;
      const v0 = lerp(0.58, 0.90, b / ARM_BANDS);
      const v1 = lerp(0.58, 0.90, (b + 1) / ARM_BANDS);
      for (let i = 0; i < ARM_N; i++) {
        if (isThumbHole(b, i)) continue;
        const next = (i + 1) % ARM_N;
        const ua = lerp(0.28, 0.50, i / ARM_N);
        const ub = lerp(0.28, 0.50, (i + 1) / ARM_N);
        const c = isElbow ? 0.16 : 0;
        const fl = isElbow ? HeFlag.JointCrease : 0;
        // Outward winding matches torso arm socket reversed edges:
        // armSocketL[i]->armSocketL[next] is twin of torso edge armSocketL[next]->armSocketL[i]
        m.addSymQuad(
          armRingsL[b]![i]!, armRingsL[b]![next]!, armRingsL[b + 1]![next]!, armRingsL[b + 1]![i]!,
          [ua, v0], [ub, v0], [ub, v1], [ua, v1],
          zL, mirrorZone(zL), MaterialSlot.Body, [c, 0, 0, 0], [fl, 0, 0, 0],
        );
      }
    }

    // Extrude a 6-sided finger/thumb loop (7 rings + 2-quad all-quad fingertip cap = 44 quads)
    const extrudeFinger = (
      baseLoopL: readonly number[],
      dir: Vec3Tuple,
      length: number,
      rBase: number,
    ): void => {
      // Compute loop center
      let cx = 0, cy = 0, cz = 0;
      for (let i = 0; i < 6; i++) {
        const v = baseLoopL[i]!;
        cx += m.positions[v * 3]!;
        cy += m.positions[v * 3 + 1]!;
        cz += m.positions[v * 3 + 2]!;
      }
      cx /= 6; cy /= 6; cz /= 6;

      // Normalize dir
      const dl = Math.hypot(dir[0], dir[1], dir[2]) || 1;
      const dx = dir[0] / dl, dy = dir[1] / dl, dz = dir[2] / dl;

      // Store base radial offsets projected perpendicular to dir
      const baseOffs: Vec3Tuple[] = baseLoopL.map((v) => [
        m.positions[v * 3]! - cx,
        m.positions[v * 3 + 1]! - cy,
        m.positions[v * 3 + 2]! - cz,
      ]);

      const RINGS = 7;
      const ringsL: number[][] = [Array.from(baseLoopL)];
      for (let r = 1; r <= RINGS; r++) {
        const t = r / RINGS;
        const scale = lerp(1.0, 0.56, Math.pow(t, 1.15)) * (rBase > 0 ? 1 : 1);
        const curlDrop = t * t * length * 0.14; // gentle relaxed anime finger curl
        const ringL: number[] = [];
        for (let i = 0; i < 6; i++) {
          const bo = baseOffs[i]!;
          const px = cx + dx * (t * length) + bo[0] * scale;
          const py = cy + dy * (t * length) - curlDrop + bo[1] * scale;
          const pz = cz + dz * (t * length) + bo[2] * scale;
          const [vL] = m.addSymPair(
            px, py, pz,
            ZoneId.HandL, ZoneId.HandR, VertFlag.None, [[J.HandL, 1.0]], 0.72, 0,
          );
          ringL.push(vL);
        }
        ringsL.push(ringL);
      }

      const uvF: readonly [number, number] = [0.40, 0.94];
      for (let r = 0; r < RINGS; r++) {
        for (let i = 0; i < 6; i++) {
          const next = (i + 1) % 6;
          m.addSymQuad(
            ringsL[r]![i]!, ringsL[r]![next]!, ringsL[r + 1]![next]!, ringsL[r + 1]![i]!,
            uvF, uvF, uvF, uvF,
            ZoneId.HandL, ZoneId.HandR, MaterialSlot.Body,
          );
        }
      }
      // 2-quad all-quad fingertip cap on 6-edge loop
      const tip = ringsL[RINGS]!;
      m.addSymQuad(tip[0]!, tip[1]!, tip[2]!, tip[3]!, uvF, uvF, uvF, uvF, ZoneId.HandL, ZoneId.HandR, MaterialSlot.Body);
      m.addSymQuad(tip[3]!, tip[4]!, tip[5]!, tip[0]!, uvF, uvF, uvF, uvF, ZoneId.HandL, ZoneId.HandR, MaterialSlot.Body);
    };

    // 1. Thumb (exact 6-edge perimeter of 2x1 thumb hole on palm)
    // Skipped quads: (b,20)-(b,21)-(b+1,21)-(b+1,20) and (b,21)-(b,22)-(b+1,22)-(b+1,21)
    const thumbLoopL = [
      armRingsL[THUMB_BAND]![20]!,
      armRingsL[THUMB_BAND]![21]!,
      armRingsL[THUMB_BAND]![22]!,
      armRingsL[THUMB_BAND + 1]![22]!,
      armRingsL[THUMB_BAND + 1]![21]!,
      armRingsL[THUMB_BAND + 1]![20]!,
    ];
    extrudeFinger(thumbLoopL, [0.45, -0.45, 0.77], 0.056, 0.01);

    // 2. Partition 24-vert palm distal ring into 4 exact 6-edge finger loops via 3 webbing quads!
    const p = armRingsL[ARM_BANDS]!;
    const uvW: readonly [number, number] = [0.38, 0.90];
    // Webbing quads (winding matches skipped palm distal edges)
    m.addSymQuad(p[2]!, p[3]!, p[20]!, p[21]!, uvW, uvW, uvW, uvW, ZoneId.HandL, ZoneId.HandR, MaterialSlot.Body);
    m.addSymQuad(p[5]!, p[6]!, p[17]!, p[18]!, uvW, uvW, uvW, uvW, ZoneId.HandL, ZoneId.HandR, MaterialSlot.Body);
    m.addSymQuad(p[8]!, p[9]!, p[14]!, p[15]!, uvW, uvW, uvW, uvW, ZoneId.HandL, ZoneId.HandR, MaterialSlot.Body);

    // Reverse loop order relative to palm distal edges so twins match cleanly
    const fingerDir: Vec3Tuple = [COS_A, -SIN_A, 0.04];
    extrudeFinger([p[23]!, p[0]!, p[1]!, p[2]!, p[21]!, p[22]!], [COS_A, -SIN_A, -0.10], 0.058, 0.008); // Pinky
    extrudeFinger([p[3]!, p[4]!, p[5]!, p[18]!, p[19]!, p[20]!], fingerDir, 0.074, 0.009);               // Ring
    extrudeFinger([p[6]!, p[7]!, p[8]!, p[15]!, p[16]!, p[17]!], [COS_A, -SIN_A, 0.06], 0.082, 0.0095); // Middle
    extrudeFinger([p[9]!, p[10]!, p[11]!, p[12]!, p[13]!, p[14]!], [COS_A, -SIN_A, 0.14], 0.075, 0.009);// Index
  }

  // =========================================================================
  // 10. AUTHORED 12 STANDARD EXPRESSION MORPH TARGETS
  // =========================================================================
  const vertCount = m.vertCount;
  const makeMorph = (name: string): { name: string; deltas: Float32Array } => ({
    name,
    deltas: new Float32Array(vertCount * 3),
  });
  const addDelta = (d: Float32Array, v: number, dx: number, dy: number, dz: number): void => {
    const isCenter = m.mirrorVert[v] === v;
    d[v * 3] = f32(d[v * 3]! + (isCenter ? 0 : dx));
    d[v * 3 + 1] = f32(d[v * 3 + 1]! + dy);
    d[v * 3 + 2] = f32(d[v * 3 + 2]! + dz);
  };

  const applyBlinkSide = (d: Float32Array, sideSign: number): void => {
    const uLid = sideSign > 0 ? upperEyelidVertsL : upperEyelidVertsR;
    const lLid = sideSign > 0 ? lowerEyelidVertsL : lowerEyelidVertsR;
    const uLash = sideSign > 0 ? upperLashVertsL : upperLashVertsR;
    const lLash = sideSign > 0 ? lowerLashVertsL : lowerLashVertsR;
    const crease = sideSign > 0 ? eyelidCreaseVertsL : eyelidCreaseVertsR;
    const brow = sideSign > 0 ? browVertsL : browVertsR;
    const disc = sideSign > 0 ? eyeDiscVertsL : eyeDiscVertsR;

    for (const v of uLid) addDelta(d, v, 0, -0.011, 0.002);
    for (const v of lLid) addDelta(d, v, 0, 0.004, 0.001);
    for (const v of uLash) addDelta(d, v, 0, -0.0165, 0.002);
    for (const v of lLash) addDelta(d, v, 0, 0.007, 0.001);
    for (const v of crease) addDelta(d, v, 0, -0.011, 0.001);
    for (const v of brow) addDelta(d, v, 0, -0.0035, 0);
    // Tuck iris/highlight slightly back during blink so it never clips through closed lash
    for (const v of disc) addDelta(d, v, 0, -0.003, -0.005);
  };

  const morphBlinkLeft = makeMorph('blinkLeft');
  applyBlinkSide(morphBlinkLeft.deltas, 1);

  const morphBlinkRight = makeMorph('blinkRight');
  // Exact mirror of blinkLeft
  for (let v = 0; v < vertCount; v++) {
    const mv = m.mirrorVert[v]!;
    if (mv < 0) continue;
    morphBlinkRight.deltas[mv * 3] = f32(-morphBlinkLeft.deltas[v * 3]!);
    morphBlinkRight.deltas[mv * 3 + 1] = morphBlinkLeft.deltas[v * 3 + 1]!;
    morphBlinkRight.deltas[mv * 3 + 2] = morphBlinkLeft.deltas[v * 3 + 2]!;
  }

  const morphHappy = makeMorph('happy');
  for (const v of mouthCornerVerts) addDelta(morphHappy.deltas, v, Math.sign(m.positions[v * 3]!) * 0.0045, 0.0075, -0.0035);
  for (const v of upperLipVerts) addDelta(morphHappy.deltas, v, 0, 0.0028, 0.001);
  for (const v of [...cheekVertsL, ...cheekVertsR]) addDelta(morphHappy.deltas, v, 0, 0.0045, 0.0022);
  for (const v of [...lowerEyelidVertsL, ...lowerEyelidVertsR]) addDelta(morphHappy.deltas, v, 0, 0.0035, 0.001);
  for (const v of [...lowerLashVertsL, ...lowerLashVertsR]) addDelta(morphHappy.deltas, v, 0, 0.0038, 0.001);

  const morphAngry = makeMorph('angry');
  for (const v of [...browVertsL, ...browVertsR]) {
    const x = m.positions[v * 3]!;
    const inner = clamp01(1 - (Math.abs(x) - 0.015) / 0.042);
    addDelta(morphAngry.deltas, v, 0, lerp(0.0025, -0.0085, inner), 0.0018 * inner);
  }
  for (const v of mouthCornerVerts) addDelta(morphAngry.deltas, v, 0, -0.0048, -0.001);
  for (const v of [...upperLashVertsL, ...upperLashVertsR]) addDelta(morphAngry.deltas, v, 0, -0.0025, 0.001);

  const morphSad = makeMorph('sad');
  for (const v of [...browVertsL, ...browVertsR]) {
    const x = m.positions[v * 3]!;
    const inner = clamp01(1 - (Math.abs(x) - 0.015) / 0.042);
    addDelta(morphSad.deltas, v, 0, lerp(-0.0035, 0.0068, inner), 0.0);
  }
  for (const v of mouthCornerVerts) addDelta(morphSad.deltas, v, -Math.sign(m.positions[v * 3]!) * 0.0018, -0.0058, 0);

  const morphRelaxed = makeMorph('relaxed');
  for (const v of [...upperLashVertsL, ...upperLashVertsR]) addDelta(morphRelaxed.deltas, v, 0, -0.0055, 0.001);
  for (const v of [...eyelidCreaseVertsL, ...eyelidCreaseVertsR]) addDelta(morphRelaxed.deltas, v, 0, -0.0038, 0);
  for (const v of mouthCornerVerts) addDelta(morphRelaxed.deltas, v, Math.sign(m.positions[v * 3]!) * 0.002, 0.0042, -0.002);

  const morphSurprised = makeMorph('surprised');
  for (const v of [...browVertsL, ...browVertsR]) addDelta(morphSurprised.deltas, v, 0, 0.0095, 0);
  for (const v of [...upperLashVertsL, ...upperLashVertsR]) addDelta(morphSurprised.deltas, v, 0, 0.0045, 0.001);
  for (const v of upperLipVerts) addDelta(morphSurprised.deltas, v, 0, 0.0035, 0.001);
  for (const v of lowerLipVerts) addDelta(morphSurprised.deltas, v, 0, -0.0115, 0.001);
  for (const v of mouthCavityLowerVerts) addDelta(morphSurprised.deltas, v, 0, -0.0085, 0);
  for (const v of chinVerts) addDelta(morphSurprised.deltas, v, 0, -0.0045, -0.001);

  const morphAa = makeMorph('aa');
  for (const v of upperLipVerts) addDelta(morphAa.deltas, v, 0, 0.0025, 0.001);
  for (const v of lowerLipVerts) addDelta(morphAa.deltas, v, 0, -0.0135, 0.001);
  for (const v of mouthCavityLowerVerts) addDelta(morphAa.deltas, v, 0, -0.0105, 0);
  for (const v of chinVerts) addDelta(morphAa.deltas, v, 0, -0.0055, -0.001);

  const morphIh = makeMorph('ih');
  for (const v of mouthCornerVerts) addDelta(morphIh.deltas, v, Math.sign(m.positions[v * 3]!) * 0.0068, 0.001, -0.002);
  for (const v of upperLipVerts) addDelta(morphIh.deltas, v, 0, 0.0022, 0.001);
  for (const v of lowerLipVerts) addDelta(morphIh.deltas, v, 0, -0.0035, 0.001);

  const morphOu = makeMorph('ou');
  for (const v of mouthCornerVerts) addDelta(morphOu.deltas, v, -Math.sign(m.positions[v * 3]!) * 0.0055, -0.001, 0.004);
  for (const v of upperLipVerts) addDelta(morphOu.deltas, v, 0, 0.0025, 0.005);
  for (const v of lowerLipVerts) addDelta(morphOu.deltas, v, 0, -0.0055, 0.005);

  const morphEe = makeMorph('ee');
  for (const v of mouthCornerVerts) addDelta(morphEe.deltas, v, Math.sign(m.positions[v * 3]!) * 0.0048, 0.0015, -0.0015);
  for (const v of upperLipVerts) addDelta(morphEe.deltas, v, 0, 0.002, 0.001);
  for (const v of lowerLipVerts) addDelta(morphEe.deltas, v, 0, -0.0062, 0.001);
  for (const v of mouthCavityLowerVerts) addDelta(morphEe.deltas, v, 0, -0.0045, 0);

  const morphOh = makeMorph('oh');
  for (const v of mouthCornerVerts) addDelta(morphOh.deltas, v, -Math.sign(m.positions[v * 3]!) * 0.0042, 0, 0.003);
  for (const v of upperLipVerts) addDelta(morphOh.deltas, v, 0, 0.0032, 0.0035);
  for (const v of lowerLipVerts) addDelta(morphOh.deltas, v, 0, -0.0108, 0.003);
  for (const v of mouthCavityLowerVerts) addDelta(morphOh.deltas, v, 0, -0.0085, 0);
  for (const v of chinVerts) addDelta(morphOh.deltas, v, 0, -0.0035, 0);

  const morphs: MorphTargetDef[] = [
    morphBlinkLeft,
    morphBlinkRight,
    morphHappy,
    morphAngry,
    morphSad,
    morphRelaxed,
    morphSurprised,
    morphAa,
    morphIh,
    morphOu,
    morphEe,
    morphOh,
  ];

  const input: RawArchetypeInput = {
    id: 'anime_base_v1',
    version: '1.0.0',
    bindPose: 'a_pose',
    eyePivotOffset: [0, 0, -0.022],
    joints,
    positions: new Float32Array(m.positions),
    quads: new Uint32Array(m.quads),
    cornerUvs: new Float32Array(m.cornerUvs),
    boneIndices: new Uint16Array(m.boneIndices),
    boneWeights: new Float32Array(m.boneWeights),
    vertZone: new Uint8Array(m.vertZone),
    vertFlags: new Uint8Array(m.vertFlags),
    faceZone: new Uint8Array(m.faceZone),
    faceMaterial: new Uint8Array(m.faceMaterial),
    heCrease: new Float32Array(m.heCrease),
    heFlags: new Uint8Array(m.heFlags),
    outlineWidth: new Float32Array(m.outlineWidth),
    faceNormalBlend: new Float32Array(m.faceNormalBlend),
    morphs,
  };

  const { manifest, binary } = packArchetype(input);

  return {
    input,
    manifest,
    binary,
    mirrorVert: new Int32Array(m.mirrorVert),
  };
}
