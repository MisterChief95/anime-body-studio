import type {
  HairBoneChainDef,
  HairBoneChainNode,
  HairTipMode,
  Vec3Tuple,
} from '../types.ts';
import type { HeadFaceBounds } from '../face/FaceMorphs.ts';
import { buildBishopFrames, sampleCatmullRom } from './BishopFrame.ts';
import type { HairAppendTarget } from './ScalpFlowDome.ts';

export interface BraidSpec {
  chainName: string;
  parentJointName?: string;
  controlPoints: Vec3Tuple[];
  initialNormal: Vec3Tuple;
  width: number;
  segments: number;
  tipMode: HairTipMode;
  mirrorPhase?: boolean;
}

/**
 * Generates an interlocking chevron-lobe all-quad anime braid along a spline
 * using twist-free Bishop frames, and returns a 4-node spring-bone chain def.
 */
export function appendQuadBraid(
  target: HairAppendTarget,
  spec: BraidSpec,
  bounds: HeadFaceBounds,
  headJointIdx: number,
  chestJointIdx: number,
): HairBoneChainDef {
  const segCount = Math.max(6, Math.min(24, Math.round(spec.segments)));
  const sampled = sampleCatmullRom(spec.controlPoints, segCount);
  const frames = buildBishopFrames(sampled, spec.initialNormal);
  const neckY = bounds.minY;

  const getWeights = (y: number): [number, number] => {
    const below = Math.max(0, Math.min(1, (neckY - y) / (bounds.height * 1.2)));
    const cw = below * 0.4;
    return [1 - cw, cw];
  };

  // Hair-tie ring at braid root
  const f0 = frames[0];
  const tieR = spec.width * 0.62;
  const tieLen = spec.width * 0.4;
  const tieSegs = 6;
  const tieA: number[] = [];
  const tieB: number[] = [];
  for (let k = 0; k < tieSegs; k++) {
    const a = (k / tieSegs) * Math.PI * 2;
    const ca = Math.cos(a) * tieR;
    const sa = Math.sin(a) * tieR;
    tieA.push(
      target.addVert(
        [
          f0.pos[0] + f0.binormal[0] * ca + f0.normal[0] * sa,
          f0.pos[1] + f0.binormal[1] * ca + f0.normal[1] * sa,
          f0.pos[2] + f0.binormal[2] * ca + f0.normal[2] * sa,
        ],
        k / tieSegs,
        0,
        0.9,
        headJointIdx,
        1,
      ),
    );
    tieB.push(
      target.addVert(
        [
          f0.pos[0] + f0.tangent[0] * tieLen + f0.binormal[0] * ca + f0.normal[0] * sa,
          f0.pos[1] + f0.tangent[1] * tieLen + f0.binormal[1] * ca + f0.normal[1] * sa,
          f0.pos[2] + f0.tangent[2] * tieLen + f0.binormal[2] * ca + f0.normal[2] * sa,
        ],
        k / tieSegs,
        0.1,
        0.9,
        headJointIdx,
        1,
      ),
    );
  }
  for (let k = 0; k < tieSegs; k++) {
    const kn = (k + 1) % tieSegs;
    target.addQuad(tieA[k], tieA[kn], tieB[kn], tieB[k]);
  }

  // Alternating interlocking chevron lobes (each lobe is a closed 3-ring x 4-side quad pill)
  for (let s = 0; s < segCount; s++) {
    const f = frames[s];
    const fNext = frames[Math.min(frames.length - 1, s + 1)];
    const side = ((s & 1) === 0 ? 1 : -1) * (spec.mirrorPhase ? -1 : 1);
    const t = f.t;
    const taper = Math.max(0.42, 1.0 - t * 0.56);
    const w = spec.width * taper;

    const mid: Vec3Tuple = [
      0.5 * (f.pos[0] + fNext.pos[0]) + f.binormal[0] * side * w * 0.36 + f.normal[0] * w * 0.08,
      0.5 * (f.pos[1] + fNext.pos[1]) + f.binormal[1] * side * w * 0.36 + f.normal[1] * w * 0.08,
      0.5 * (f.pos[2] + fNext.pos[2]) + f.binormal[2] * side * w * 0.36 + f.normal[2] * w * 0.08,
    ];
    const [hw, cw] = getWeights(mid[1]);

    // Lobe axis tilted 28 deg inward along chevron toward centerline
    const lobeDir: Vec3Tuple = [
      f.tangent[0] * 0.88 - f.binormal[0] * side * 0.46,
      f.tangent[1] * 0.88 - f.binormal[1] * side * 0.46,
      f.tangent[2] * 0.88 - f.binormal[2] * side * 0.46,
    ];
    const ldLen = Math.hypot(lobeDir[0], lobeDir[1], lobeDir[2]) || 1;
    lobeDir[0] /= ldLen;
    lobeDir[1] /= ldLen;
    lobeDir[2] /= ldLen;

    const halfLen = w * 0.92;
    const lobeR = w * 0.52;
    const stationOffsets = [-halfLen, 0, halfLen];
    const stationScales = [0.42, 1.0, 0.42];
    const rings: number[][] = [];

    for (let st = 0; st < 3; st++) {
      const off = stationOffsets[st];
      const rad = lobeR * stationScales[st];
      const cx = mid[0] + lobeDir[0] * off;
      const cy = mid[1] + lobeDir[1] * off;
      const cz = mid[2] + lobeDir[2] * off;
      const ring: number[] = [];
      for (let k = 0; k < 4; k++) {
        const a = (k / 4) * Math.PI * 2;
        const bc = Math.cos(a) * rad;
        const nc = Math.sin(a) * rad * 0.82;
        ring.push(
          target.addVert(
            [
              cx + f.binormal[0] * bc + f.normal[0] * nc,
              cy + f.binormal[1] * bc + f.normal[1] * nc,
              cz + f.binormal[2] * bc + f.normal[2] * nc,
            ],
            k / 4,
            Math.min(1, t + st * 0.04),
            0.95,
            headJointIdx,
            hw,
            chestJointIdx,
            cw,
          ),
        );
      }
      rings.push(ring);
    }

    for (let st = 0; st < 2; st++) {
      for (let k = 0; k < 4; k++) {
        const kn = (k + 1) % 4;
        target.addQuad(rings[st][k], rings[st][kn], rings[st + 1][kn], rings[st + 1][k]);
      }
    }
    target.addQuad(rings[0][3], rings[0][2], rings[0][1], rings[0][0]);
    target.addQuad(rings[2][0], rings[2][1], rings[2][2], rings[2][3]);
  }

  // Tail tuft (100% quad in blunt mode, pointed fan in pointed mode)
  const fEnd = frames[frames.length - 1];
  const tuftR = spec.width * 0.34;
  const tuftLen = spec.width * 1.45;
  const [eHw, eCw] = getWeights(fEnd.pos[1]);
  const rootRing: number[] = [];
  const tipRing: number[] = [];
  for (let k = 0; k < 4; k++) {
    const a = (k / 4) * Math.PI * 2;
    const bc = Math.cos(a) * tuftR;
    const nc = Math.sin(a) * tuftR;
    rootRing.push(
      target.addVert(
        [
          fEnd.pos[0] + fEnd.binormal[0] * bc + fEnd.normal[0] * nc,
          fEnd.pos[1] + fEnd.binormal[1] * bc + fEnd.normal[1] * nc,
          fEnd.pos[2] + fEnd.binormal[2] * bc + fEnd.normal[2] * nc,
        ],
        k / 4,
        0.92,
        0.8,
        headJointIdx,
        eHw,
        chestJointIdx,
        eCw,
      ),
    );
    if (spec.tipMode === 'blunt') {
      tipRing.push(
        target.addVert(
          [
            fEnd.pos[0] + fEnd.tangent[0] * tuftLen + fEnd.binormal[0] * bc * 0.45 + fEnd.normal[0] * nc * 0.45,
            fEnd.pos[1] + fEnd.tangent[1] * tuftLen + fEnd.binormal[1] * bc * 0.45 + fEnd.normal[1] * nc * 0.45,
            fEnd.pos[2] + fEnd.tangent[2] * tuftLen + fEnd.binormal[2] * bc * 0.45 + fEnd.normal[2] * nc * 0.45,
          ],
          k / 4,
          1.0,
          0.6,
          headJointIdx,
          eHw,
          chestJointIdx,
          eCw,
        ),
      );
    }
  }
  if (spec.tipMode === 'blunt') {
    for (let k = 0; k < 4; k++) {
      const kn = (k + 1) % 4;
      target.addQuad(rootRing[k], rootRing[kn], tipRing[kn], tipRing[k]);
    }
    target.addQuad(tipRing[0], tipRing[1], tipRing[2], tipRing[3]);
  } else {
    const tipV = target.addVert(
      [
        fEnd.pos[0] + fEnd.tangent[0] * tuftLen,
        fEnd.pos[1] + fEnd.tangent[1] * tuftLen,
        fEnd.pos[2] + fEnd.tangent[2] * tuftLen,
      ],
      0.5,
      1.0,
      0.45,
      headJointIdx,
      eHw,
      chestJointIdx,
      eCw,
    );
    for (let k = 0; k < 4; k++) {
      const kn = (k + 1) % 4;
      target.addTri(rootRing[k], rootRing[kn], tipV);
    }
  }

  // 4-node spring-bone chain along braid spine
  const nodes: HairBoneChainNode[] = [];
  for (let i = 0; i < 4; i++) {
    const idx = Math.min(frames.length - 1, Math.round((i / 3) * (frames.length - 1)));
    const p = frames[idx].pos;
    nodes.push({
      name: `${spec.chainName}_${i}`,
      worldPos: [p[0], p[1], p[2]],
      hitRadius: Math.max(0.015, spec.width * 0.48),
    });
  }

  return {
    chainName: spec.chainName,
    parentJointName: spec.parentJointName ?? 'Head',
    stiffness: 0.75,
    dragForce: 0.45,
    gravityPower: 0.35,
    nodes,
  };
}
