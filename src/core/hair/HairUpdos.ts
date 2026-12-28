import type {
  HairBoneChainDef,
  HairBoneChainNode,
  HairProfileType,
  HairTipMode,
  Vec3Tuple,
} from '../types.ts';
import type { HeadFaceBounds } from '../face/FaceMorphs.ts';
import { buildBishopFrames, sampleCatmullRom } from './BishopFrame.ts';
import type { HairAppendTarget } from './ScalpFlowDome.ts';

export interface BunSpec {
  chainName: string;
  parentJointName?: string;
  center: Vec3Tuple;
  axis: Vec3Tuple;
  radius: number;
  twistRidges: number;
}

export interface PonytailClusterSpec {
  chainName: string;
  parentJointName?: string;
  anchor: Vec3Tuple;
  outDir: Vec3Tuple;
  length: number;
  volume: number;
  strandWidth: number;
  subStrands: number;
  profile: HairProfileType;
  tipMode: HairTipMode;
}

function buildOrthonormalBasis(axis: Vec3Tuple): { a: Vec3Tuple; u: Vec3Tuple; v: Vec3Tuple } {
  const len = Math.hypot(axis[0], axis[1], axis[2]) || 1;
  const a: Vec3Tuple = [axis[0] / len, axis[1] / len, axis[2] / len];
  const ref: Vec3Tuple = Math.abs(a[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  let ux = ref[1] * a[2] - ref[2] * a[1];
  let uy = ref[2] * a[0] - ref[0] * a[2];
  let uz = ref[0] * a[1] - ref[1] * a[0];
  const uLen = Math.hypot(ux, uy, uz) || 1;
  ux /= uLen; uy /= uLen; uz /= uLen;
  const u: Vec3Tuple = [ux, uy, uz];
  const v: Vec3Tuple = [
    a[1] * u[2] - a[2] * u[1],
    a[2] * u[0] - a[0] * u[2],
    a[0] * u[1] - a[1] * u[0],
  ];
  return { a, u, v };
}

/**
 * Lofts a 100% quad swirled anime bun (odango / chignon) with spiral twist ridges.
 * Returns a 2-node spring-bone chain for subtle bounce.
 */
export function appendLoftedBun(
  target: HairAppendTarget,
  spec: BunSpec,
  headJointIdx: number,
): HairBoneChainDef {
  const { a, u, v } = buildOrthonormalBasis(spec.axis);
  const latSegs = 6;
  const lonSegs = 8; // Multiple of 4 so poles close with 100% quads
  const r = spec.radius;
  const grid: number[][] = [];

  for (let i = 0; i <= latSegs; i++) {
    const t = i / latSegs;
    const phi = -0.35 * Math.PI + t * 0.78 * Math.PI;
    const cosPhi = Math.cos(phi);
    const sinPhi = Math.sin(phi);
    const row: number[] = [];
    for (let j = 0; j < lonSegs; j++) {
      const theta = (j / lonSegs) * Math.PI * 2;
      const ridge =
        spec.twistRidges > 0
          ? 1 + 0.09 * spec.twistRidges * Math.sin(theta * 4 + t * 5.2)
          : 1;
      const rad = Math.max(0.004, r * cosPhi * ridge);
      const axOff = r * (0.85 + 0.72 * sinPhi);
      const px = spec.center[0] + a[0] * axOff + (u[0] * Math.cos(theta) + v[0] * Math.sin(theta)) * rad;
      const py = spec.center[1] + a[1] * axOff + (u[1] * Math.cos(theta) + v[1] * Math.sin(theta)) * rad;
      const pz = spec.center[2] + a[2] * axOff + (u[2] * Math.cos(theta) + v[2] * Math.sin(theta)) * rad;
      row.push(target.addVert([px, py, pz], j / lonSegs, 1 - t, 0.95, headJointIdx, 1.0));
    }
    grid.push(row);
  }

  for (let i = 0; i < latSegs; i++) {
    for (let j = 0; j < lonSegs; j++) {
      const jn = (j + 1) % lonSegs;
      target.addQuad(grid[i][j], grid[i][jn], grid[i + 1][jn], grid[i + 1][j]);
    }
  }

  // Close bottom and top poles cleanly with zero gap using center vertices (100% quads)
  const bot = grid[0];
  const top = grid[latSegs];
  const botPoleIdx = target.addVert(
    [
      spec.center[0] + a[0] * r * (0.85 - 0.72),
      spec.center[1] + a[1] * r * (0.85 - 0.72),
      spec.center[2] + a[2] * r * (0.85 - 0.72),
    ],
    0.5,
    1.0,
    0.95,
    headJointIdx,
    1.0,
  );
  const topPoleIdx = target.addVert(
    [
      spec.center[0] + a[0] * r * (0.85 + 0.72),
      spec.center[1] + a[1] * r * (0.85 + 0.72),
      spec.center[2] + a[2] * r * (0.85 + 0.72),
    ],
    0.5,
    0.0,
    0.95,
    headJointIdx,
    1.0,
  );
  for (let k = 0; k < lonSegs; k += 2) {
    const i0 = k;
    const i1 = (k + 1) % lonSegs;
    const i2 = (k + 2) % lonSegs;
    target.addQuad(bot[i2], bot[i1], bot[i0], botPoleIdx);
    target.addQuad(top[i0], top[i1], top[i2], topPoleIdx);
  }

  const nodes: HairBoneChainNode[] = [
    { name: `${spec.chainName}_0`, worldPos: [...spec.center], hitRadius: r * 0.75 },
    {
      name: `${spec.chainName}_1`,
      worldPos: [
        spec.center[0] + a[0] * r * 1.15,
        spec.center[1] + a[1] * r * 1.15,
        spec.center[2] + a[2] * r * 1.15,
      ],
      hitRadius: r * 0.85,
    },
  ];

  return {
    chainName: spec.chainName,
    parentJointName: spec.parentJointName ?? 'Head',
    stiffness: 1.2,
    dragForce: 0.4,
    gravityPower: 0.1,
    nodes,
  };
}

/**
 * Generates a clustered ponytail/twintail volume (hair-tie band + layered
 * Bishop-frame arching ribbons) and returns a 4-node spring-bone chain def.
 */
export function appendPonytailCluster(
  target: HairAppendTarget,
  spec: PonytailClusterSpec,
  bounds: HeadFaceBounds,
  profilePts: readonly [number, number][],
  headJointIdx: number,
  chestJointIdx: number,
): HairBoneChainDef {
  const { a: dir, u: sideAxis, v: upAxis } = buildOrthonormalBasis(spec.outDir);
  const subCount = Math.max(3, Math.min(9, spec.subStrands));
  const neckY = bounds.minY;

  // Hair-tie torus ring around anchor
  const tieR = spec.strandWidth * 0.72;
  const tieLen = spec.strandWidth * 0.42;
  const tieSegs = 6;
  const tA: number[] = [];
  const tB: number[] = [];
  for (let k = 0; k < tieSegs; k++) {
    const theta = (k / tieSegs) * Math.PI * 2;
    const cu = Math.cos(theta) * tieR;
    const sv = Math.sin(theta) * tieR;
    tA.push(
      target.addVert(
        [
          spec.anchor[0] + sideAxis[0] * cu + upAxis[0] * sv,
          spec.anchor[1] + sideAxis[1] * cu + upAxis[1] * sv,
          spec.anchor[2] + sideAxis[2] * cu + upAxis[2] * sv,
        ],
        k / tieSegs,
        0,
        0.85,
        headJointIdx,
        1,
      ),
    );
    tB.push(
      target.addVert(
        [
          spec.anchor[0] + dir[0] * tieLen + sideAxis[0] * cu + upAxis[0] * sv,
          spec.anchor[1] + dir[1] * tieLen + sideAxis[1] * cu + upAxis[1] * sv,
          spec.anchor[2] + dir[2] * tieLen + sideAxis[2] * cu + upAxis[2] * sv,
        ],
        k / tieSegs,
        0.1,
        0.85,
        headJointIdx,
        1,
      ),
    );
  }
  for (let k = 0; k < tieSegs; k++) {
    const kn = (k + 1) % tieSegs;
    target.addQuad(tA[k], tA[kn], tB[kn], tB[k]);
  }

  let centerFrames = buildBishopFrames(
    sampleCatmullRom(
      [
        spec.anchor,
        [
          spec.anchor[0] + dir[0] * 0.08 * spec.volume,
          spec.anchor[1] + dir[1] * 0.08 * spec.volume + 0.04,
          spec.anchor[2] + dir[2] * 0.08 * spec.volume,
        ],
        [
          spec.anchor[0] + dir[0] * 0.14 * spec.volume,
          spec.anchor[1] - spec.length * 0.48,
          spec.anchor[2] + dir[2] * 0.14 * spec.volume,
        ],
        [
          spec.anchor[0] + dir[0] * 0.11 * spec.volume,
          spec.anchor[1] - spec.length,
          spec.anchor[2] + dir[2] * 0.11 * spec.volume,
        ],
      ],
      8,
    ),
    dir,
  );

  for (let sIdx = 0; sIdx < subCount; sIdx++) {
    const norm = subCount === 1 ? 0 : (sIdx / (subCount - 1)) * 2 - 1; // [-1..1]
    const spread = norm * spec.volume * 0.042;
    const depthBias = (1 - Math.abs(norm)) * 0.025 * spec.volume;
    const lenScale = 0.88 + (1 - Math.abs(norm)) * 0.16;

    const cp: Vec3Tuple[] = [
      spec.anchor,
      [
        spec.anchor[0] + dir[0] * (0.07 + depthBias) + sideAxis[0] * spread * 0.55,
        spec.anchor[1] + dir[1] * 0.07 + 0.035,
        spec.anchor[2] + dir[2] * (0.07 + depthBias) + sideAxis[2] * spread * 0.55,
      ],
      [
        spec.anchor[0] + dir[0] * (0.12 + depthBias) + sideAxis[0] * spread * 1.15,
        spec.anchor[1] - spec.length * 0.48 * lenScale,
        spec.anchor[2] + dir[2] * (0.12 + depthBias) + sideAxis[2] * spread * 1.15,
      ],
      [
        spec.anchor[0] + dir[0] * (0.09 + depthBias * 0.6) + sideAxis[0] * spread * 1.35,
        spec.anchor[1] - spec.length * lenScale,
        spec.anchor[2] + dir[2] * (0.09 + depthBias * 0.6) + sideAxis[2] * spread * 1.35,
      ],
    ];

    const sampled = sampleCatmullRom(cp, 7);
    const frames = buildBishopFrames(sampled, dir);
    if (Math.abs(norm) < 0.01) centerFrames = frames;

    const pCount = profilePts.length;
    const ringCount = spec.tipMode === 'pointed' ? frames.length - 1 : frames.length;
    const rings: number[][] = [];
    const widthScale = spec.strandWidth * (0.95 - Math.abs(norm) * 0.15);

    for (let st = 0; st < ringCount; st++) {
      const f = frames[st];
      const t = f.t;
      const env = (0.72 + 0.36 * Math.sin(Math.min(1, t * 1.5) * Math.PI * 0.5)) * Math.max(0.2, 1 - t * 0.78);
      const w = widthScale * env;
      const h = widthScale * 0.42 * env;
      const below = Math.max(0, Math.min(1, (neckY - f.pos[1]) / (bounds.height * 1.2)));
      const cw = below * 0.35;

      const ring: number[] = [];
      for (let k = 0; k < pCount; k++) {
        const [bc, nc] = profilePts[k];
        ring.push(
          target.addVert(
            [
              f.pos[0] + f.binormal[0] * (bc * w) + f.normal[0] * (nc * h),
              f.pos[1] + f.binormal[1] * (bc * w) + f.normal[1] * (nc * h),
              f.pos[2] + f.binormal[2] * (bc * w) + f.normal[2] * (nc * h),
            ],
            k / pCount,
            t,
            0.95,
            headJointIdx,
            1 - cw,
            chestJointIdx,
            cw,
          ),
        );
      }
      rings.push(ring);
    }

    for (let st = 0; st < rings.length - 1; st++) {
      for (let k = 0; k < pCount; k++) {
        const kn = (k + 1) % pCount;
        target.addQuad(rings[st][k], rings[st + 1][k], rings[st + 1][kn], rings[st][kn]);
      }
    }

    if (spec.tipMode === 'blunt' && rings.length > 0) {
      const cap = (ring: number[], rev: boolean) => {
        if (ring.length === 4) {
          if (rev) target.addQuad(ring[3], ring[2], ring[1], ring[0]);
          else target.addQuad(ring[0], ring[1], ring[2], ring[3]);
        } else if (ring.length === 6) {
          if (rev) {
            target.addQuad(ring[3], ring[2], ring[1], ring[0]);
            target.addQuad(ring[0], ring[5], ring[4], ring[3]);
          } else {
            target.addQuad(ring[0], ring[1], ring[2], ring[3]);
            target.addQuad(ring[3], ring[4], ring[5], ring[0]);
          }
        }
      };
      cap(rings[0], false);
      cap(rings[rings.length - 1], true);
    } else if (spec.tipMode === 'pointed' && rings.length > 0) {
      const tipF = frames[frames.length - 1];
      const below = Math.max(0, Math.min(1, (neckY - tipF.pos[1]) / (bounds.height * 1.2)));
      const cw = below * 0.35;
      const tipV = target.addVert(tipF.pos, 0.5, 1.0, 0.45, headJointIdx, 1 - cw, chestJointIdx, cw);
      const lastR = rings[rings.length - 1];
      for (let k = 0; k < pCount; k++) {
        const kn = (k + 1) % pCount;
        target.addTri(lastR[kn], lastR[k], tipV);
      }
    }
  }

  const nodes: HairBoneChainNode[] = [];
  for (let i = 0; i < 4; i++) {
    const idx = Math.min(centerFrames.length - 1, Math.round((i / 3) * (centerFrames.length - 1)));
    const p = centerFrames[idx].pos;
    nodes.push({
      name: `${spec.chainName}_${i}`,
      worldPos: [p[0], p[1], p[2]],
      hitRadius: Math.max(0.02, spec.strandWidth * 0.65),
    });
  }

  return {
    chainName: spec.chainName,
    parentJointName: spec.parentJointName ?? 'Head',
    stiffness: 0.6,
    dragForce: 0.4,
    gravityPower: 0.45,
    nodes,
  };
}
