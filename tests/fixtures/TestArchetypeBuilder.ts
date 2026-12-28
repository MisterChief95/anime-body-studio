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
} from '../../src/core/types.ts';
import { packArchetype, type RawArchetypeInput } from '../../src/core/archetypes/ArchetypeFormat.ts';

function normalizeF32(v: number): number {
  const f = Math.fround(v);
  return f === 0 ? 0 : f;
}

function invertTranslationMat4(p: Vec3Tuple): number[] {
  return [
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    -p[0], -p[1], -p[2], 1,
  ];
}

interface JointSpec {
  name: string;
  parentIndex: number;
  worldPos: Vec3Tuple;
  aToTRot?: QuatTuple;
}

const A_POSE_RAD = Math.PI / 6; // 30 deg downward from horizontal
const HALF_A_RAD = A_POSE_RAD * 0.5;
const COS_A = Math.cos(A_POSE_RAD);
const SIN_A = Math.sin(A_POSE_RAD);

function buildSkeleton(): JointDef[] {
  const uaX = 0.16;
  const uaY = 1.34;
  const lenUpper = 0.24;
  const lenLower = 0.22;

  const laX = uaX + lenUpper * COS_A;
  const laY = uaY - lenUpper * SIN_A;
  const haX = laX + lenLower * COS_A;
  const haY = laY - lenLower * SIN_A;

  const specs: JointSpec[] = [
    { name: 'Hips', parentIndex: -1, worldPos: [0, 0.90, 0] },           // 0
    { name: 'Spine', parentIndex: 0, worldPos: [0, 1.05, 0] },           // 1
    { name: 'Chest', parentIndex: 1, worldPos: [0, 1.24, 0] },           // 2
    { name: 'Neck', parentIndex: 2, worldPos: [0, 1.43, 0] },            // 3
    { name: 'Head', parentIndex: 3, worldPos: [0, 1.52, 0] },            // 4

    { name: 'Shoulder_L', parentIndex: 2, worldPos: [0.06, 1.35, 0] },   // 5
    {
      name: 'UpperArm_L',
      parentIndex: 5,
      worldPos: [uaX, uaY, 0],
      aToTRot: [0, 0, Math.sin(HALF_A_RAD), Math.cos(HALF_A_RAD)],
    }, // 6
    { name: 'LowerArm_L', parentIndex: 6, worldPos: [laX, laY, 0] },     // 7
    { name: 'Hand_L', parentIndex: 7, worldPos: [haX, haY, 0] },         // 8

    { name: 'Shoulder_R', parentIndex: 2, worldPos: [-0.06, 1.35, 0] },  // 9
    {
      name: 'UpperArm_R',
      parentIndex: 9,
      worldPos: [-uaX, uaY, 0],
      aToTRot: [0, 0, -Math.sin(HALF_A_RAD), Math.cos(HALF_A_RAD)],
    }, // 10
    { name: 'LowerArm_R', parentIndex: 10, worldPos: [-laX, laY, 0] },   // 11
    { name: 'Hand_R', parentIndex: 11, worldPos: [-haX, haY, 0] },       // 12

    { name: 'UpperLeg_L', parentIndex: 0, worldPos: [0.09, 0.85, 0] },   // 13
    { name: 'LowerLeg_L', parentIndex: 13, worldPos: [0.09, 0.48, 0] },  // 14
    { name: 'Foot_L', parentIndex: 14, worldPos: [0.09, 0.08, 0] },      // 15
    { name: 'Toe_L', parentIndex: 15, worldPos: [0.09, 0.02, 0.10] },    // 16

    { name: 'UpperLeg_R', parentIndex: 0, worldPos: [-0.09, 0.85, 0] },  // 17
    { name: 'LowerLeg_R', parentIndex: 17, worldPos: [-0.09, 0.48, 0] }, // 18
    { name: 'Foot_R', parentIndex: 18, worldPos: [-0.09, 0.08, 0] },     // 19
    { name: 'Toe_R', parentIndex: 19, worldPos: [-0.09, 0.02, 0.10] },   // 20
  ];

  return specs.map((s) => {
    const parentPos: Vec3Tuple =
      s.parentIndex >= 0 ? specs[s.parentIndex]!.worldPos : [0, 0, 0];
    const restLocalPos: Vec3Tuple = [
      normalizeF32(s.worldPos[0] - parentPos[0]),
      normalizeF32(s.worldPos[1] - parentPos[1]),
      normalizeF32(s.worldPos[2] - parentPos[2]),
    ];
    const restWorldPos: Vec3Tuple = [
      normalizeF32(s.worldPos[0]),
      normalizeF32(s.worldPos[1]),
      normalizeF32(s.worldPos[2]),
    ];
    // World-aligned identity local rotation -> pure rigid translation matrix
    return {
      name: s.name,
      parentIndex: s.parentIndex,
      restLocalPos,
      restLocalRot: [0, 0, 0, 1],
      restWorldPos,
      inverseBindMatrix: invertTranslationMat4(restWorldPos).map(normalizeF32),
      ...(s.aToTRot
        ? {
            aToTRot: [
              normalizeF32(s.aToTRot[0]),
              normalizeF32(s.aToTRot[1]),
              normalizeF32(s.aToTRot[2]),
              normalizeF32(s.aToTRot[3]),
            ] as QuatTuple,
          }
        : {}),
    };
  });
}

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

type WeightPair = readonly [number, number];

function normalizeWeights(pairs: readonly WeightPair[]): { indices: [number, number, number, number]; weights: [number, number, number, number] } {
  const sorted = [...pairs]
    .filter((p) => p[1] > 0)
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
    const w = Math.fround(sorted[i]![1] / sum);
    weights[i] = w;
    fSum += w;
  }
  weights[0] = Math.fround(weights[0] + (1 - fSum));
  return { indices, weights };
}

class MeshAccumulator {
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
    this.positions.push(normalizeF32(x), normalizeF32(y), normalizeF32(z));
    this.vertZone.push(zone);
    this.vertFlags.push(flags);
    this.outlineWidth.push(normalizeF32(outlineW));
    this.faceNormalBlend.push(normalizeF32(faceBlend));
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
    const v = this.pushVert(0, y, z, zone, extraFlags | VertFlag.Centerline, outlineW, faceBlend, weights);
    this.mirrorVert[v] = v;
    return v;
  }

  addSymmetricPair(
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
    if (x <= 0) {
      throw new Error(`addSymmetricPair expects x > 0, got ${x}`);
    }
    const xf = normalizeF32(x);
    const vL = this.pushVert(xf, y, z, zoneL, flags, outlineW, faceBlend, weightsL);
    const weightsR: WeightPair[] = weightsL.map(([j, w]) => [MIRROR_JOINT[j]!, w]);
    const vR = this.pushVert(-xf, y, z, zoneR, flags, outlineW, faceBlend, weightsR);
    this.mirrorVert[vL] = vR;
    this.mirrorVert[vR] = vL;
    return [vL, vR];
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
      normalizeF32(uv0[0]), normalizeF32(uv0[1]),
      normalizeF32(uv1[0]), normalizeF32(uv1[1]),
      normalizeF32(uv2[0]), normalizeF32(uv2[1]),
      normalizeF32(uv3[0]), normalizeF32(uv3[1]),
    );
    this.faceZone.push(zone);
    this.faceMaterial.push(material);
    this.heCrease.push(
      normalizeF32(creases[0]),
      normalizeF32(creases[1]),
      normalizeF32(creases[2]),
      normalizeF32(creases[3]),
    );
    this.heFlags.push(flags[0], flags[1], flags[2], flags[3]);
    return f;
  }
}

/**
 * Generates the crude, manifold, all-quad, strictly X-symmetric, UV-mapped,
 * skinned, and semantically tagged `placeholder_v1` humanoid archetype.
 */
export function buildPlaceholderArchetype(): {
  input: RawArchetypeInput;
  manifest: ArchetypeManifest;
  binary: ArrayBuffer;
  mirrorVert: Int32Array;
} {
  const joints = buildSkeleton();
  const m = new MeshAccumulator();

  // -------------------------------------------------------------------------
  // 1. Torso 12-vertex rings (CCW viewed from +Y: Front=0 -> Left=3 -> Back=6 -> Right=9)
  // -------------------------------------------------------------------------
  interface TorsoRingDef {
    y: number;
    rx: number;
    rzF: number;
    rzB: number;
    x1: number;
    z1F: number;
    z1B: number;
    x2: number;
    z2F: number;
    z2B: number;
    zoneL: number;
    zoneR: number;
    zoneC: number;
    flags: number;
    weightsL: readonly WeightPair[];
    vCoord: number;
  }

  const torsoDefs: TorsoRingDef[] = [
    {
      y: 0.85, rx: 0.15, rzF: 0.085, rzB: 0.095,
      x1: 0.045, z1F: 0.080, z1B: 0.088, x2: 0.125, z2F: 0.060, z2B: 0.068,
      zoneL: ZoneId.Pelvis, zoneR: ZoneId.Pelvis, zoneC: ZoneId.Pelvis,
      flags: VertFlag.None,
      weightsL: [[J.Hips, 0.7], [J.UpperLegL, 0.3]],
      vCoord: 0.06,
    },
    {
      y: 0.94, rx: 0.155, rzF: 0.088, rzB: 0.098,
      x1: 0.055, z1F: 0.084, z1B: 0.092, x2: 0.125, z2F: 0.064, z2B: 0.072,
      zoneL: ZoneId.Pelvis, zoneR: ZoneId.Pelvis, zoneC: ZoneId.Pelvis,
      flags: VertFlag.None,
      weightsL: [[J.Hips, 0.85], [J.Spine, 0.15]],
      vCoord: 0.14,
    },
    {
      y: 1.04, rx: 0.115, rzF: 0.078, rzB: 0.082,
      x1: 0.045, z1F: 0.075, z1B: 0.078, x2: 0.095, z2F: 0.056, z2B: 0.060,
      zoneL: ZoneId.Torso, zoneR: ZoneId.Torso, zoneC: ZoneId.Torso,
      flags: VertFlag.None,
      weightsL: [[J.Spine, 0.75], [J.Hips, 0.25]],
      vCoord: 0.22,
    },
    {
      y: 1.15, rx: 0.130, rzF: 0.086, rzB: 0.088,
      x1: 0.050, z1F: 0.082, z1B: 0.084, x2: 0.108, z2F: 0.062, z2B: 0.065,
      zoneL: ZoneId.Torso, zoneR: ZoneId.Torso, zoneC: ZoneId.Torso,
      flags: VertFlag.None,
      weightsL: [[J.Spine, 0.5], [J.Chest, 0.5]],
      vCoord: 0.30,
    },
    {
      y: 1.25, rx: 0.145, rzF: 0.096, rzB: 0.092,
      x1: 0.055, z1F: 0.092, z1B: 0.088, x2: 0.120, z2F: 0.068, z2B: 0.068,
      zoneL: ZoneId.Torso, zoneR: ZoneId.Torso, zoneC: ZoneId.Torso,
      flags: VertFlag.None,
      weightsL: [[J.Chest, 0.85], [J.Spine, 0.15]],
      vCoord: 0.38,
    },
    {
      y: 1.33, rx: 0.152, rzF: 0.088, rzB: 0.088,
      x1: 0.055, z1F: 0.084, z1B: 0.084, x2: 0.122, z2F: 0.062, z2B: 0.064,
      zoneL: ZoneId.ShoulderL, zoneR: ZoneId.ShoulderR, zoneC: ZoneId.Torso,
      flags: VertFlag.None,
      weightsL: [[J.Chest, 0.7], [J.ShoulderL, 0.3]],
      vCoord: 0.45,
    },
    {
      y: 1.40, rx: 0.142, rzF: 0.072, rzB: 0.075,
      x1: 0.052, z1F: 0.068, z1B: 0.070, x2: 0.115, z2F: 0.050, z2B: 0.052,
      zoneL: ZoneId.ShoulderL, zoneR: ZoneId.ShoulderR, zoneC: ZoneId.Torso,
      flags: VertFlag.None,
      weightsL: [[J.Chest, 0.65], [J.ShoulderL, 0.25], [J.Neck, 0.10]],
      vCoord: 0.52,
    },
  ];

  const torsoRings: number[][] = [];
  for (let ringIdx = 0; ringIdx < torsoDefs.length; ringIdx++) {
    const d = torsoDefs[ringIdx]!;
    const weightsC: WeightPair[] = d.weightsL.map(([j, w]) =>
      j === J.UpperLegL ? [J.Hips, w] : j === J.ShoulderL ? [J.Chest, w] : [j, w],
    );
    const v0 = m.addCenterVert(d.y, d.rzF, d.zoneC, d.flags, weightsC);
    const [v1, v11] = m.addSymmetricPair(d.x1, d.y, d.z1F, d.zoneL, d.zoneR, d.flags, d.weightsL);
    const [v2, v10] = m.addSymmetricPair(
      d.x2, d.y, d.z2F,
      d.zoneL, d.zoneR,
      d.y >= 1.25 ? VertFlag.JointCluster : d.flags,
      d.y >= 1.25 ? [[J.Chest, 0.55], [J.ShoulderL, 0.35], [J.UpperArmL, 0.10]] : d.weightsL,
    );
    let v3 = -1;
    let v9 = -1;
    if (ringIdx !== 5) {
      [v3, v9] = m.addSymmetricPair(
        d.rx, d.y, 0,
        d.zoneL, d.zoneR,
        d.y >= 1.25 ? VertFlag.JointCluster : d.flags,
        d.y >= 1.25 ? [[J.ShoulderL, 0.5], [J.UpperArmL, 0.3], [J.Chest, 0.2]] : d.weightsL,
      );
    }
    const [v4, v8] = m.addSymmetricPair(
      d.x2, d.y, -d.z2B,
      d.zoneL, d.zoneR,
      d.y >= 1.25 ? VertFlag.JointCluster : d.flags,
      d.y >= 1.25 ? [[J.Chest, 0.55], [J.ShoulderL, 0.35], [J.UpperArmL, 0.10]] : d.weightsL,
    );
    const [v5, v7] = m.addSymmetricPair(d.x1, d.y, -d.z1B, d.zoneL, d.zoneR, d.flags, d.weightsL);
    const v6 = m.addCenterVert(d.y, -d.rzB, d.zoneC, d.flags, weightsC);
    torsoRings.push([v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11]);
  }

  // Torso UVs: u in [0.05, 0.55] with back seam at index 6
  const TORSO_U_MIN = 0.05;
  const TORSO_U_MAX = 0.55;
  const TORSO_U_MID = 0.30; // front centerline u
  const torsoULeft = (i: number): number => TORSO_U_MID + (i / 6) * (TORSO_U_MAX - TORSO_U_MID);
  const torsoURight = (i: number): number => TORSO_U_MIN + ((i - 6) / 6) * (TORSO_U_MID - TORSO_U_MIN);

  for (let b = 0; b < torsoRings.length - 1; b++) {
    const bot = torsoRings[b]!;
    const top = torsoRings[b + 1]!;
    const v0 = torsoDefs[b]!.vCoord;
    const v1 = torsoDefs[b + 1]!.vCoord;
    const isArmHoleBand = b === 4 || b === 5; // between ChestLow(4)->ChestMid(5)->ChestTop(6)

    for (let i = 0; i < 12; i++) {
      // Leave 2x2 arm holes on Left (i=2,3) and Right (i=8,9)
      if (isArmHoleBand && (i === 2 || i === 3 || i === 8 || i === 9)) {
        continue;
      }
      const next = (i + 1) % 12;
      const isLeftHalf = i < 6;
      const uA = isLeftHalf ? torsoULeft(i) : torsoURight(i);
      const uB = isLeftHalf ? torsoULeft(i + 1) : torsoURight(i + 1);
      const zone = b <= 1 ? ZoneId.Pelvis : ZoneId.Torso;

      // Seam flags along back centerline edge (i=5->6 and i=6->7)
      const heFlag0 = 0;
      const heFlag1 = i === 5 ? HeFlag.UvSeam : 0;
      const heFlag2 = 0;
      const heFlag3 = i === 6 ? HeFlag.UvSeam : 0;

      m.addQuad(
        bot[i]!, bot[next]!, top[next]!, top[i]!,
        [uA, v0], [uB, v0], [uB, v1], [uA, v1],
        zone, MaterialSlot.Body,
        [0, 0, 0, 0],
        [heFlag0, heFlag1, heFlag2, heFlag3],
      );
    }
  }

  // -------------------------------------------------------------------------
  // 2. Crotch Bridge (2 centerline quads connecting PelvisBot[0] and PelvisBot[6])
  // -------------------------------------------------------------------------
  const crotchVert = m.addCenterVert(
    0.815, 0, ZoneId.Pelvis, VertFlag.None,
    [[J.Hips, 0.7], [J.UpperLegL, 0.15], [J.UpperLegR, 0.15]],
  );
  const pBot = torsoRings[0]!;
  // Front crotch quad: [C, pBot[1], pBot[0], pBot[11]] -> outward normal -Y
  m.addQuad(
    crotchVert, pBot[1]!, pBot[0]!, pBot[11]!,
    [0.30, 0.03], [torsoULeft(1), 0.06], [TORSO_U_MID, 0.06], [torsoURight(11), 0.06],
    ZoneId.Pelvis, MaterialSlot.Body,
  );
  // Back crotch quad: [C, pBot[7], pBot[6], pBot[5]] -> outward normal -Y
  m.addQuad(
    crotchVert, pBot[7]!, pBot[6]!, pBot[5]!,
    [0.30, 0.03], [torsoURight(7), 0.06], [TORSO_U_MIN, 0.06], [torsoULeft(5), 0.06],
    ZoneId.Pelvis, MaterialSlot.Body,
  );

  // -------------------------------------------------------------------------
  // 3. Neck & Head (8-vertex rings, index 0 = Front Center, index 4 = Back Center)
  // -------------------------------------------------------------------------
  interface HeadRingDef {
    y: number;
    rx: number;
    rzF: number;
    rzB: number;
    x1: number;
    z1F: number;
    z1B: number;
    zOffset: number;
    zone: number;
    isFaceMask: boolean;
    weights: readonly WeightPair[];
    vCoord: number;
  }

  const neckHeadDefs: HeadRingDef[] = [
    {
      y: 1.44, rx: 0.048, rzF: 0.048, rzB: 0.050, x1: 0.034, z1F: 0.036, z1B: 0.038, zOffset: 0.004,
      zone: ZoneId.Neck, isFaceMask: false, weights: [[J.Neck, 0.7], [J.Chest, 0.3]], vCoord: 0.58,
    },
    {
      y: 1.50, rx: 0.046, rzF: 0.046, rzB: 0.048, x1: 0.032, z1F: 0.035, z1B: 0.036, zOffset: 0.006,
      zone: ZoneId.Neck, isFaceMask: false, weights: [[J.Neck, 0.6], [J.Head, 0.4]], vCoord: 0.63,
    },
    {
      y: 1.535, rx: 0.066, rzF: 0.072, rzB: 0.068, x1: 0.048, z1F: 0.054, z1B: 0.052, zOffset: 0.010,
      zone: ZoneId.Head, isFaceMask: false, weights: [[J.Head, 0.9], [J.Neck, 0.1]], vCoord: 0.68,
    },
    {
      y: 1.575, rx: 0.074, rzF: 0.084, rzB: 0.078, x1: 0.052, z1F: 0.066, z1B: 0.060, zOffset: 0.010,
      zone: ZoneId.Head, isFaceMask: true, weights: [[J.Head, 1.0]], vCoord: 0.73,
    },
    {
      y: 1.625, rx: 0.078, rzF: 0.088, rzB: 0.082, x1: 0.054, z1F: 0.070, z1B: 0.064, zOffset: 0.008,
      zone: ZoneId.Head, isFaceMask: true, weights: [[J.Head, 1.0]], vCoord: 0.78,
    },
    {
      y: 1.665, rx: 0.078, rzF: 0.086, rzB: 0.084, x1: 0.054, z1F: 0.068, z1B: 0.065, zOffset: 0.006,
      zone: ZoneId.Head, isFaceMask: true, weights: [[J.Head, 1.0]], vCoord: 0.83,
    },
    {
      y: 1.705, rx: 0.072, rzF: 0.078, rzB: 0.078, x1: 0.050, z1F: 0.060, z1B: 0.060, zOffset: 0.004,
      zone: ZoneId.Head, isFaceMask: true, weights: [[J.Head, 1.0]], vCoord: 0.88,
    },
    {
      y: 1.745, rx: 0.048, rzF: 0.052, rzB: 0.054, x1: 0.034, z1F: 0.038, z1B: 0.040, zOffset: 0.002,
      zone: ZoneId.Head, isFaceMask: false, weights: [[J.Head, 1.0]], vCoord: 0.93,
    },
  ];

  const neckHeadRings: number[][] = [];

  for (const d of neckHeadDefs) {
    const frontFlags = d.isFaceMask ? VertFlag.FaceLocked : VertFlag.None;
    const frontZone = d.isFaceMask ? ZoneId.FaceMask : d.zone;

    const n0 = m.addCenterVert(d.y, d.rzF + d.zOffset, frontZone, frontFlags, d.weights);
    const [n1, n7] = m.addSymmetricPair(
      d.x1, d.y, d.z1F + d.zOffset, frontZone, frontZone, frontFlags, d.weights,
    );
    const [n2, n6] = m.addSymmetricPair(
      d.rx, d.y, d.zOffset, d.zone, d.zone, VertFlag.None, d.weights,
    );
    const [n3, n5] = m.addSymmetricPair(
      d.x1, d.y, -d.z1B + d.zOffset, d.zone, d.zone, VertFlag.None, d.weights,
    );
    const n4 = m.addCenterVert(d.y, -d.rzB + d.zOffset, d.zone, VertFlag.None, d.weights);

    neckHeadRings.push([n0, n1, n2, n3, n4, n5, n6, n7]);
  }

  // ChestTop (12-vert) -> NeckBase (8-vert) transition (10 symmetric quads)
  const chestTop = torsoRings[6]!;
  const neckBase = neckHeadRings[0]!;
  const neckULeft = (i: number): number => TORSO_U_MID + (i / 4) * (TORSO_U_MAX - TORSO_U_MID);
  const neckURight = (i: number): number => TORSO_U_MIN + ((i - 4) / 4) * (TORSO_U_MID - TORSO_U_MIN);

  const vCT = torsoDefs[6]!.vCoord;
  const vNB = neckHeadDefs[0]!.vCoord;

  // Front center pair
  m.addQuad(
    chestTop[0]!, chestTop[1]!, neckBase[1]!, neckBase[0]!,
    [TORSO_U_MID, vCT], [torsoULeft(1), vCT], [neckULeft(1), vNB], [TORSO_U_MID, vNB],
    ZoneId.Neck, MaterialSlot.Body,
  );
  m.addQuad(
    chestTop[11]!, chestTop[0]!, neckBase[0]!, neckBase[7]!,
    [torsoURight(11), vCT], [TORSO_U_MID, vCT], [TORSO_U_MID, vNB], [neckURight(7), vNB],
    ZoneId.Neck, MaterialSlot.Body,
  );
  // Back center pair (with UV seam on centerline index 6 / 4)
  m.addQuad(
    chestTop[5]!, chestTop[6]!, neckBase[4]!, neckBase[3]!,
    [torsoULeft(5), vCT], [TORSO_U_MAX, vCT], [TORSO_U_MAX, vNB], [neckULeft(3), vNB],
    ZoneId.Neck, MaterialSlot.Body, [0, 0, 0, 0], [0, HeFlag.UvSeam, 0, 0],
  );
  m.addQuad(
    chestTop[6]!, chestTop[7]!, neckBase[5]!, neckBase[4]!,
    [TORSO_U_MIN, vCT], [torsoURight(7), vCT], [neckURight(5), vNB], [TORSO_U_MIN, vNB],
    ZoneId.Neck, MaterialSlot.Body, [0, 0, 0, 0], [0, 0, 0, HeFlag.UvSeam],
  );
  // Left shoulder 3-quad fan: [1,2,N2,N1], [2,3,4,N2], [4,5,N3,N2]
  m.addQuad(
    chestTop[1]!, chestTop[2]!, neckBase[2]!, neckBase[1]!,
    [torsoULeft(1), vCT], [torsoULeft(2), vCT], [neckULeft(2), vNB], [neckULeft(1), vNB],
    ZoneId.ShoulderL, MaterialSlot.Body,
  );
  m.addQuad(
    chestTop[2]!, chestTop[3]!, chestTop[4]!, neckBase[2]!,
    [torsoULeft(2), vCT], [torsoULeft(3), vCT], [torsoULeft(4), vCT], [neckULeft(2), vNB],
    ZoneId.ShoulderL, MaterialSlot.Body,
  );
  m.addQuad(
    chestTop[4]!, chestTop[5]!, neckBase[3]!, neckBase[2]!,
    [torsoULeft(4), vCT], [torsoULeft(5), vCT], [neckULeft(3), vNB], [neckULeft(2), vNB],
    ZoneId.ShoulderL, MaterialSlot.Body,
  );
  // Right shoulder exact mirror 3-quad fan: [10,11,N7,N6], [8,9,10,N6], [7,8,N6,N5]
  m.addQuad(
    chestTop[10]!, chestTop[11]!, neckBase[7]!, neckBase[6]!,
    [torsoURight(10), vCT], [torsoURight(11), vCT], [neckURight(7), vNB], [neckURight(6), vNB],
    ZoneId.ShoulderR, MaterialSlot.Body,
  );
  m.addQuad(
    chestTop[8]!, chestTop[9]!, chestTop[10]!, neckBase[6]!,
    [torsoURight(8), vCT], [torsoURight(9), vCT], [torsoURight(10), vCT], [neckURight(6), vNB],
    ZoneId.ShoulderR, MaterialSlot.Body,
  );
  m.addQuad(
    chestTop[7]!, chestTop[8]!, neckBase[6]!, neckBase[5]!,
    [torsoURight(7), vCT], [torsoURight(8), vCT], [neckURight(6), vNB], [neckURight(5), vNB],
    ZoneId.ShoulderR, MaterialSlot.Body,
  );

  // Neck + Head cylindrical bands
  for (let b = 0; b < neckHeadRings.length - 1; b++) {
    const bot = neckHeadRings[b]!;
    const top = neckHeadRings[b + 1]!;
    const v0 = neckHeadDefs[b]!.vCoord;
    const v1 = neckHeadDefs[b + 1]!.vCoord;
    const botFace = neckHeadDefs[b]!.isFaceMask;
    const topFace = neckHeadDefs[b + 1]!.isFaceMask;

    for (let i = 0; i < 8; i++) {
      const next = (i + 1) % 8;
      const isLeftHalf = i < 4;
      const uA = isLeftHalf ? neckULeft(i) : neckURight(i);
      const uB = isLeftHalf ? neckULeft(i + 1) : neckURight(i + 1);
      const isFrontFaceQuad = botFace && topFace && (i === 0 || i === 7);
      const zone = isFrontFaceQuad ? ZoneId.FaceMask : neckHeadDefs[b + 1]!.zone;
      const mat = isFrontFaceQuad ? MaterialSlot.Face : MaterialSlot.Body;
      const jawCrease = b === 1 ? 0.35 : 0.0;

      m.addQuad(
        bot[i]!, bot[next]!, top[next]!, top[i]!,
        [uA, v0], [uB, v0], [uB, v1], [uA, v1],
        zone, mat,
        [jawCrease, 0, 0, 0],
        [0, i === 3 ? HeFlag.UvSeam : 0, 0, i === 4 ? HeFlag.UvSeam : 0],
      );
    }
  }

  // Head crown 4-quad symmetric cap
  const crown = neckHeadRings[neckHeadRings.length - 1]!;
  const crownCenter = m.addCenterVert(1.765, 0.002, ZoneId.Head, VertFlag.None, [[J.Head, 1.0]]);
  const vCrown = neckHeadDefs[neckHeadDefs.length - 1]!.vCoord;
  m.addQuad(
    crown[0]!, crown[1]!, crown[2]!, crownCenter,
    [neckULeft(0), vCrown], [neckULeft(1), vCrown], [neckULeft(2), vCrown], [TORSO_U_MID, 0.97],
    ZoneId.Head, MaterialSlot.Body,
  );
  m.addQuad(
    crown[2]!, crown[3]!, crown[4]!, crownCenter,
    [neckULeft(2), vCrown], [neckULeft(3), vCrown], [TORSO_U_MAX, vCrown], [TORSO_U_MAX, 0.97],
    ZoneId.Head, MaterialSlot.Body,
  );
  m.addQuad(
    crown[4]!, crown[5]!, crown[6]!, crownCenter,
    [TORSO_U_MIN, vCrown], [neckURight(5), vCrown], [neckURight(6), vCrown], [TORSO_U_MIN, 0.97],
    ZoneId.Head, MaterialSlot.Body,
  );
  m.addQuad(
    crown[6]!, crown[7]!, crown[0]!, crownCenter,
    [neckURight(6), vCrown], [neckURight(7), vCrown], [TORSO_U_MID, vCrown], [TORSO_U_MID, 0.97],
    ZoneId.Head, MaterialSlot.Body,
  );

  // -------------------------------------------------------------------------
  // 4. Left & Right Legs (6-vertex rings starting at inner crotch vertex index 0)
  //    Left top socket:  [C, 5, 4, 3, 2, 1] -> wait! Check order!
  //    Earlier we verified Left leg CCW ring viewed from +Y is [C, 1, 2, 3, 4, 5]!
  //    Right leg CCW ring viewed from +Y is [C, 7, 8, 9, 10, 11]!
  //    Wait: check mirror of [C, 1, 2, 3, 4, 5]:
  //    m(C)=C, m(1)=11, m(2)=10, m(3)=9, m(4)=8, m(5)=7.
  //    Reversed mirror ring is [C, 7, 8, 9, 10, 11]! EXACT MATCH!
  // -------------------------------------------------------------------------
  interface LegRingDef {
    cx: number; // +X center for Left leg
    cy: number;
    cz: number;
    rx: number;
    rz: number;
    zoneL: number;
    zoneR: number;
    flags: number;
    weightsL: readonly WeightPair[];
    vCoord: number;
    crease?: number;
  }

  const legDefs: LegRingDef[] = [
    {
      cx: 0.088, cy: 0.75, cz: 0.0, rx: 0.068, rz: 0.068,
      zoneL: ZoneId.UpperLegL, zoneR: ZoneId.UpperLegR, flags: VertFlag.None,
      weightsL: [[J.UpperLegL, 0.85], [J.Hips, 0.15]], vCoord: 0.45,
    },
    {
      cx: 0.090, cy: 0.62, cz: 0.0, rx: 0.060, rz: 0.060,
      zoneL: ZoneId.UpperLegL, zoneR: ZoneId.UpperLegR, flags: VertFlag.None,
      weightsL: [[J.UpperLegL, 0.90], [J.LowerLegL, 0.10]], vCoord: 0.39,
    },
    {
      cx: 0.090, cy: 0.48, cz: 0.005, rx: 0.050, rz: 0.052,
      zoneL: ZoneId.KneeL, zoneR: ZoneId.KneeR, flags: VertFlag.JointCluster,
      weightsL: [[J.UpperLegL, 0.50], [J.LowerLegL, 0.50]], vCoord: 0.33, crease: 0.15,
    },
    {
      cx: 0.090, cy: 0.33, cz: -0.004, rx: 0.050, rz: 0.052,
      zoneL: ZoneId.LowerLegL, zoneR: ZoneId.LowerLegR, flags: VertFlag.None,
      weightsL: [[J.LowerLegL, 0.90], [J.UpperLegL, 0.10]], vCoord: 0.27,
    },
    {
      cx: 0.090, cy: 0.18, cz: -0.004, rx: 0.040, rz: 0.042,
      zoneL: ZoneId.LowerLegL, zoneR: ZoneId.LowerLegR, flags: VertFlag.None,
      weightsL: [[J.LowerLegL, 0.85], [J.FootL, 0.15]], vCoord: 0.21,
    },
    {
      cx: 0.090, cy: 0.08, cz: 0.0, rx: 0.036, rz: 0.040,
      zoneL: ZoneId.AnkleL, zoneR: ZoneId.AnkleR, flags: VertFlag.JointCluster,
      weightsL: [[J.LowerLegL, 0.45], [J.FootL, 0.55]], vCoord: 0.15,
    },
    {
      cx: 0.090, cy: 0.035, cz: 0.06, rx: 0.038, rz: 0.055,
      zoneL: ZoneId.FootL, zoneR: ZoneId.FootR, flags: VertFlag.None,
      weightsL: [[J.FootL, 0.70], [J.ToeL, 0.30]], vCoord: 0.10,
    },
    {
      cx: 0.090, cy: 0.012, cz: 0.12, rx: 0.034, rz: 0.030,
      zoneL: ZoneId.FootL, zoneR: ZoneId.FootR, flags: VertFlag.None,
      weightsL: [[J.ToeL, 0.85], [J.FootL, 0.15]], vCoord: 0.06,
    },
  ];

  // Angles around leg ring (index 0 = inner -X, then CCW from +Y: front-inner -> front-outer -> outer -> back-outer -> back-inner)
  // Wait: at index 0 (-X) -> front (+Z) -> outer (+X) -> back (-Z):
  // Let's check CCW from +Y starting at -X (angle = PI):
  // angle = PI -> (-1, 0) in (X, Z)
  // In (X, Z), (+Z) cross (+X) = +Y, so going from -X toward +Z is DECREASING angle in atan2(z, x)?
  // Check: (-1, 0) -> (0, +1) -> (+1, 0) -> (0, -1):
  // (-1,0,0) -> (0,0,+1): (-X) x (+Z) = +Y! Wait: (-1,0,0) x (0,0,1) = (0, +1, 0) = +Y!
  // Let's verify: [C(-X), 1(+Z), 2(+X,+Z), 3(+X), 4(+X,-Z), 5(-Z)] goes -X -> +Z -> +X -> -Z!
  // That IS decreasing angle from PI -> +PI/2 -> 0 -> -PI/2 -> -PI!
  const legAnglesL = [
    Math.PI,                 // 0: inner (-X)
    Math.PI * 2 / 3,         // 1: front-inner
    Math.PI / 3,             // 2: front-outer
    0,                       // 3: outer (+X)
    -Math.PI / 3,            // 4: back-outer
    -Math.PI * 2 / 3,        // 5: back-inner
  ];

  const legRingsL: number[][] = [[crotchVert, pBot[1]!, pBot[2]!, pBot[3]!, pBot[4]!, pBot[5]!]];
  const legRingsR: number[][] = [[crotchVert, pBot[7]!, pBot[8]!, pBot[9]!, pBot[10]!, pBot[11]!]];

  for (const d of legDefs) {
    const ringL: number[] = [];
    const ringR: number[] = new Array(6);
    for (let k = 0; k < 6; k++) {
      const a = legAnglesL[k]!;
      const x = d.cx + d.rx * Math.cos(a);
      const z = d.cz + d.rz * Math.sin(a);
      const [vL, vR] = m.addSymmetricPair(x, d.cy, z, d.zoneL, d.zoneR, d.flags, d.weightsL);
      ringL.push(vL);
      // Mirror ring order: k=0 -> 0, k=1 -> 5, k=2 -> 4, k=3 -> 3, k=4 -> 2, k=5 -> 1
      ringR[(6 - k) % 6] = vR;
    }
    legRingsL.push(ringL);
    legRingsR.push(ringR);
  }

  const LEG_L_U0 = 0.58;
  const LEG_L_U1 = 0.78;
  const LEG_R_U0 = 0.79;
  const LEG_R_U1 = 0.99;

  for (let b = 0; b < legRingsL.length - 1; b++) {
    const topL = legRingsL[b]!;
    const botL = legRingsL[b + 1]!;
    const topR = legRingsR[b]!;
    const botR = legRingsR[b + 1]!;
    const vTop = b === 0 ? 0.50 : legDefs[b - 1]!.vCoord;
    const vBot = legDefs[b]!.vCoord;
    const def = legDefs[b]!;
    const crease = def.crease ?? 0;
    const jointFlag = crease > 0 ? HeFlag.JointCrease : 0;

    for (let i = 0; i < 6; i++) {
      const next = (i + 1) % 6;
      const uLA = LEG_L_U0 + (i / 6) * (LEG_L_U1 - LEG_L_U0);
      const uLB = LEG_L_U0 + ((i + 1) / 6) * (LEG_L_U1 - LEG_L_U0);
      const seamFlagL3 = i === 0 ? HeFlag.UvSeam : 0;
      const seamFlagL1 = i === 5 ? HeFlag.UvSeam : 0;

      // Quad [bot[i], bot[next], top[next], top[i]] -> outward normal
      m.addQuad(
        botL[i]!, botL[next]!, topL[next]!, topL[i]!,
        [uLA, vBot], [uLB, vBot], [uLB, vTop], [uLA, vTop],
        def.zoneL, MaterialSlot.Body,
        [crease, 0, 0, 0],
        [jointFlag, seamFlagL1, 0, seamFlagL3],
      );

      const uRA = LEG_R_U0 + (i / 6) * (LEG_R_U1 - LEG_R_U0);
      const uRB = LEG_R_U0 + ((i + 1) / 6) * (LEG_R_U1 - LEG_R_U0);
      const seamFlagR3 = i === 0 ? HeFlag.UvSeam : 0;
      const seamFlagR1 = i === 5 ? HeFlag.UvSeam : 0;

      m.addQuad(
        botR[i]!, botR[next]!, topR[next]!, topR[i]!,
        [uRA, vBot], [uRB, vBot], [uRB, vTop], [uRA, vTop],
        def.zoneR, MaterialSlot.Body,
        [crease, 0, 0, 0],
        [jointFlag, seamFlagR1, 0, seamFlagR3],
      );
    }
  }

  // Foot toe caps (2 symmetric quads per foot, facing -Y downward)
  const toeL = legRingsL[legRingsL.length - 1]!;
  const toeR = legRingsR[legRingsR.length - 1]!;
  const vToe = legDefs[legDefs.length - 1]!.vCoord;
  m.addQuad(
    toeL[3]!, toeL[2]!, toeL[1]!, toeL[0]!,
    [LEG_L_U0 + 0.10, vToe], [LEG_L_U0 + 0.08, vToe - 0.02], [LEG_L_U0 + 0.04, vToe - 0.02], [LEG_L_U0, vToe],
    ZoneId.FootL, MaterialSlot.Body,
  );
  m.addQuad(
    toeL[0]!, toeL[5]!, toeL[4]!, toeL[3]!,
    [LEG_L_U1, vToe], [LEG_L_U0 + 0.18, vToe - 0.02], [LEG_L_U0 + 0.14, vToe - 0.02], [LEG_L_U0 + 0.10, vToe],
    ZoneId.FootL, MaterialSlot.Body,
  );
  m.addQuad(
    toeR[3]!, toeR[2]!, toeR[1]!, toeR[0]!,
    [LEG_R_U0 + 0.10, vToe], [LEG_R_U0 + 0.08, vToe - 0.02], [LEG_R_U0 + 0.04, vToe - 0.02], [LEG_R_U0, vToe],
    ZoneId.FootR, MaterialSlot.Body,
  );
  m.addQuad(
    toeR[0]!, toeR[5]!, toeR[4]!, toeR[3]!,
    [LEG_R_U1, vToe], [LEG_R_U0 + 0.18, vToe - 0.02], [LEG_R_U0 + 0.14, vToe - 0.02], [LEG_R_U0 + 0.10, vToe],
    ZoneId.FootR, MaterialSlot.Body,
  );

  // -------------------------------------------------------------------------
  // 5. Left & Right Arms (8-vertex rings extruded in A-pose)
  //    Arm socket start index 0 = armpit bottom-mid:
  //    Left:  [(3,CL), (4,CL), (4,CM), (4,CU), (3,CU), (2,CU), (2,CM), (2,CL)]
  //    Right: [(9,CL), (10,CL), (10,CM), (10,CU), (9,CU), (8,CU), (8,CM), (8,CL)]
  // -------------------------------------------------------------------------
  const rCL = torsoRings[4]!;
  const rCM = torsoRings[5]!;
  const rCU = torsoRings[6]!;

  const armSocketL = [rCL[3]!, rCL[4]!, rCM[4]!, rCU[4]!, rCU[3]!, rCU[2]!, rCM[2]!, rCL[2]!];
  const armSocketR = [rCL[9]!, rCL[10]!, rCM[10]!, rCU[10]!, rCU[9]!, rCU[8]!, rCM[8]!, rCL[8]!];

  interface ArmRingDef {
    dist: number; // distance along A-pose arm axis from (0.16, 1.34, 0)
    rUp: number;
    rZ: number;
    zoneL: number;
    zoneR: number;
    flags: number;
    weightsL: readonly WeightPair[];
    vCoord: number;
    crease?: number;
  }

  const armDefs: ArmRingDef[] = [
    {
      dist: 0.025, rUp: 0.052, rZ: 0.048,
      zoneL: ZoneId.UpperArmL, zoneR: ZoneId.UpperArmR, flags: VertFlag.JointCluster,
      weightsL: [[J.ShoulderL, 0.35], [J.UpperArmL, 0.55], [J.Chest, 0.10]], vCoord: 0.58,
    },
    {
      dist: 0.10, rUp: 0.043, rZ: 0.043,
      zoneL: ZoneId.UpperArmL, zoneR: ZoneId.UpperArmR, flags: VertFlag.None,
      weightsL: [[J.UpperArmL, 0.90], [J.ShoulderL, 0.10]], vCoord: 0.63,
    },
    {
      dist: 0.18, rUp: 0.039, rZ: 0.039,
      zoneL: ZoneId.UpperArmL, zoneR: ZoneId.UpperArmR, flags: VertFlag.None,
      weightsL: [[J.UpperArmL, 0.85], [J.LowerArmL, 0.15]], vCoord: 0.68,
    },
    {
      dist: 0.24, rUp: 0.036, rZ: 0.036,
      zoneL: ZoneId.ElbowL, zoneR: ZoneId.ElbowR, flags: VertFlag.JointCluster,
      weightsL: [[J.UpperArmL, 0.50], [J.LowerArmL, 0.50]], vCoord: 0.73, crease: 0.15,
    },
    {
      dist: 0.31, rUp: 0.034, rZ: 0.035,
      zoneL: ZoneId.ForearmL, zoneR: ZoneId.ForearmR, flags: VertFlag.None,
      weightsL: [[J.LowerArmL, 0.90], [J.UpperArmL, 0.10]], vCoord: 0.78,
    },
    {
      dist: 0.39, rUp: 0.028, rZ: 0.031,
      zoneL: ZoneId.ForearmL, zoneR: ZoneId.ForearmR, flags: VertFlag.None,
      weightsL: [[J.LowerArmL, 0.85], [J.HandL, 0.15]], vCoord: 0.83,
    },
    {
      dist: 0.46, rUp: 0.024, rZ: 0.028,
      zoneL: ZoneId.WristL, zoneR: ZoneId.WristR, flags: VertFlag.JointCluster,
      weightsL: [[J.LowerArmL, 0.40], [J.HandL, 0.60]], vCoord: 0.87,
    },
    {
      dist: 0.52, rUp: 0.020, rZ: 0.036,
      zoneL: ZoneId.HandL, zoneR: ZoneId.HandR, flags: VertFlag.None,
      weightsL: [[J.HandL, 1.0]], vCoord: 0.91,
    },
    {
      dist: 0.58, rUp: 0.015, rZ: 0.030,
      zoneL: ZoneId.HandL, zoneR: ZoneId.HandR, flags: VertFlag.None,
      weightsL: [[J.HandL, 1.0]], vCoord: 0.95,
    },
  ];

  // Arm ring parameterization around axis (+COS_A, -SIN_A, 0):
  // up_perp = (+SIN_A, +COS_A, 0), back = (0, 0, -1)
  // Angle phi around arm: phi=0 is down (-up_perp), phi=PI/2 is back (-Z), phi=PI is up (+up_perp), phi=3PI/2 is front (+Z)
  // Matches armSocketL: 0=bottom, 1=back-bot, 2=back-mid, 3=back-top, 4=top, 5=front-top, 6=front-mid, 7=front-bot!
  const armRingsL: number[][] = [armSocketL];
  const armRingsR: number[][] = [armSocketR];

  for (const d of armDefs) {
    const cx = 0.16 + d.dist * COS_A;
    const cy = 1.34 - d.dist * SIN_A;
    const ringL: number[] = [];
    const ringR: number[] = new Array(8);

    for (let k = 0; k < 8; k++) {
      const phi = (k / 8) * Math.PI * 2;
      const uVal = -Math.cos(phi) * d.rUp; // k=0 -> -rUp (down), k=4 -> +rUp (up)
      const zVal = -Math.sin(phi) * d.rZ;  // k=2 -> -rZ (back), k=6 -> +rZ (front)
      const x = cx + uVal * SIN_A;
      const y = cy + uVal * COS_A;
      const [vL, vR] = m.addSymmetricPair(x, y, zVal, d.zoneL, d.zoneR, d.flags, d.weightsL);
      ringL.push(vL);
      // Mirror of k=0(bot), 1(back-bot), ..., 7(front-bot) -> on Right: 0(bot), 1(front-bot), ..., 7(back-bot)
      ringR[(8 - k) % 8] = vR;
    }
    armRingsL.push(ringL);
    armRingsR.push(ringR);
  }

  const ARM_L_U0 = 0.58;
  const ARM_L_U1 = 0.78;
  const ARM_R_U0 = 0.79;
  const ARM_R_U1 = 0.99;

  for (let b = 0; b < armRingsL.length - 1; b++) {
    const innerL = armRingsL[b]!;
    const outerL = armRingsL[b + 1]!;
    const innerR = armRingsR[b]!;
    const outerR = armRingsR[b + 1]!;
    const vIn = b === 0 ? 0.54 : armDefs[b - 1]!.vCoord;
    const vOut = armDefs[b]!.vCoord;
    const def = armDefs[b]!;
    const crease = def.crease ?? 0;
    const jointFlag = crease > 0 ? HeFlag.JointCrease : 0;

    for (let i = 0; i < 8; i++) {
      const next = (i + 1) % 8;
      const uLA = ARM_L_U0 + (i / 8) * (ARM_L_U1 - ARM_L_U0);
      const uLB = ARM_L_U0 + ((i + 1) / 8) * (ARM_L_U1 - ARM_L_U0);

      // Left arm: inner[i] -> inner[next] -> outer[next] -> outer[i]
      // Wait: check normal! At i=4 (top), inner[4]->inner[5] is +Z, inner[4]->outer[4] is +X. (+Z)x(+X) = +Y (OUTWARD)!
      m.addQuad(
        innerL[i]!, innerL[next]!, outerL[next]!, outerL[i]!,
        [uLA, vIn], [uLB, vIn], [uLB, vOut], [uLA, vOut],
        def.zoneL, MaterialSlot.Body,
        [crease, 0, 0, 0],
        [jointFlag, i === 7 ? HeFlag.UvSeam : 0, 0, i === 0 ? HeFlag.UvSeam : 0],
      );

      // Right arm: innerR[i] -> innerR[next] -> outerR[next] -> outerR[i]
      // At i=4 (top), innerR[4]->innerR[5] is -Z, innerR[4]->outerR[4] is -X. (-Z)x(-X) = +Y (OUTWARD)!
      const uRA = ARM_R_U0 + (i / 8) * (ARM_R_U1 - ARM_R_U0);
      const uRB = ARM_R_U0 + ((i + 1) / 8) * (ARM_R_U1 - ARM_R_U0);
      m.addQuad(
        innerR[i]!, innerR[next]!, outerR[next]!, outerR[i]!,
        [uRA, vIn], [uRB, vIn], [uRB, vOut], [uRA, vOut],
        def.zoneR, MaterialSlot.Body,
        [crease, 0, 0, 0],
        [jointFlag, i === 7 ? HeFlag.UvSeam : 0, 0, i === 0 ? HeFlag.UvSeam : 0],
      );
    }
  }

  // Hand fingertip 4-quad cap (symmetric pair)
  const tipL = armRingsL[armRingsL.length - 1]!;
  const tipR = armRingsR[armRingsR.length - 1]!;
  const tipDist = 0.605;
  const [tipCenterL, tipCenterR] = m.addSymmetricPair(
    0.16 + tipDist * COS_A,
    1.34 - tipDist * SIN_A,
    0,
    ZoneId.HandL,
    ZoneId.HandR,
    VertFlag.None,
    [[J.HandL, 1.0]],
  );
  const vTip = armDefs[armDefs.length - 1]!.vCoord;
  for (let q = 0; q < 4; q++) {
    const i0 = q * 2;
    const i1 = (q * 2 + 1) % 8;
    const i2 = (q * 2 + 2) % 8;
    m.addQuad(
      tipL[i0]!, tipL[i1]!, tipL[i2]!, tipCenterL,
      [ARM_L_U0 + (i0 / 8) * 0.2, vTip],
      [ARM_L_U0 + ((i0 + 1) / 8) * 0.2, vTip],
      [ARM_L_U0 + ((i0 + 2) / 8) * 0.2, vTip],
      [ARM_L_U0 + 0.1, 0.98],
      ZoneId.HandL, MaterialSlot.Body,
    );
    m.addQuad(
      tipR[i0]!, tipR[i1]!, tipR[i2]!, tipCenterR,
      [ARM_R_U0 + (i0 / 8) * 0.2, vTip],
      [ARM_R_U0 + ((i0 + 1) / 8) * 0.2, vTip],
      [ARM_R_U0 + ((i0 + 2) / 8) * 0.2, vTip],
      [ARM_R_U0 + 0.1, 0.98],
      ZoneId.HandR, MaterialSlot.Body,
    );
  }

  // -------------------------------------------------------------------------
  // 6. Facial Morph Targets (`blinkLeft`, `happy`) on FaceMask vertices
  // -------------------------------------------------------------------------
  const vertCount = m.vertCount;
  const blinkLeftDeltas = new Float32Array(vertCount * 3);
  const happyDeltas = new Float32Array(vertCount * 3);

  // EyeLine ring = neckHeadRings[5] (y=1.665), Brow = neckHeadRings[6] (y=1.705)
  // Mouth/Chin = neckHeadRings[3] (y=1.575), Nose/Cheek = neckHeadRings[4] (y=1.625)
  const eyeLineRing = neckHeadRings[5]!;
  const browRing = neckHeadRings[6]!;
  const mouthRing = neckHeadRings[3]!;
  const cheekRing = neckHeadRings[4]!;

  // blinkLeft: lower Left eyelid vertex (index 1, +X side) and brow slightly
  const eyeLeftV = eyeLineRing[1]!;
  blinkLeftDeltas[eyeLeftV * 3 + 1] = normalizeF32(-0.012);
  blinkLeftDeltas[eyeLeftV * 3 + 2] = normalizeF32(0.002);
  const browLeftV = browRing[1]!;
  blinkLeftDeltas[browLeftV * 3 + 1] = normalizeF32(-0.004);

  // happy: lift cheeks and smile mouth corners (symmetric on L/R)
  for (const v of [mouthRing[1]!, mouthRing[7]!]) {
    happyDeltas[v * 3 + 1] = normalizeF32(0.008);
    happyDeltas[v * 3 + 2] = normalizeF32(-0.004);
  }
  for (const v of [cheekRing[1]!, cheekRing[7]!]) {
    happyDeltas[v * 3 + 1] = normalizeF32(0.005);
    happyDeltas[v * 3 + 2] = normalizeF32(0.003);
  }
  happyDeltas[mouthRing[0]! * 3 + 1] = normalizeF32(0.003);

  const morphs: MorphTargetDef[] = [
    { name: 'blinkLeft', deltas: blinkLeftDeltas },
    { name: 'happy', deltas: happyDeltas },
  ];

  const input: RawArchetypeInput = {
    id: 'placeholder_v1',
    version: '1.0.0',
    bindPose: 'a_pose',
    eyePivotOffset: [0, 0, -0.014],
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

let cachedFixture: { manifest: ArchetypeManifest; binary: ArrayBuffer } | null = null;

/**
 * Returns a fresh copy of the synthetic test archetype fixture (`placeholder_v1`)
 * strictly for unit/integration tests without shipping any placeholder asset in `assets/`.
 */
export function loadTestArchetypeFixture(): {
  manifest: ArchetypeManifest;
  binary: ArrayBuffer;
} {
  if (!cachedFixture) {
    const built = buildPlaceholderArchetype();
    cachedFixture = { manifest: built.manifest, binary: built.binary };
  }
  return {
    manifest: structuredClone(cachedFixture.manifest),
    binary: cachedFixture.binary.slice(0),
  };
}
