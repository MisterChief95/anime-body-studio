import { findJointByPriority } from '../rig/JointLookup.ts';
import {
  MaterialSlot,
  VertFlag,
  ZoneId,
  type HairBoneChainDef,
  type HairParams,
  type HairProfileType,
  type JointDef,
  type QuadMesh,
  type Vec3Tuple,
} from '../types.ts';
import { computeHeadFaceBounds, type HeadFaceBounds } from '../face/FaceMorphs.ts';
import { octEncode } from '../mesh/Normals.ts';
import { buildBishopFrames, sampleCatmullRom } from './BishopFrame.ts';
import { appendQuadBraid } from './HairBraids.ts';
import { appendLoftedBun, appendPonytailCluster } from './HairUpdos.ts';
import { appendPulledBackScalpDome } from './ScalpFlowDome.ts';

export interface HairGeometryOutput {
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
  /** Quad face indices (length = quadCount * 4) for future lossless quad .obj export. */
  quads: Uint32Array;
  /** Standalone non-quad tip triangles emitted via addTri() (not interleaved quad tris). */
  extraTris: Uint32Array;
  boneIndices: Uint16Array;
  boneWeights: Float32Array;
  materialSlots: Float32Array;
  triangleMaterials: Uint8Array;
  /** Clustered spring-bone chains generated for M7 VRMC_springBone export. */
  boneChains: HairBoneChainDef[];
}

interface StrandSpec {
  controlPoints: Vec3Tuple[];
  initialNormal: Vec3Tuple;
  width: number;
  thickness: number;
  segments: number;
  outlineScale: number;
}

class HairMeshAccumulator {
  positions: number[] = [];
  uv0: number[] = [];
  outlineWidth: number[] = [];
  boneIndices: number[] = [];
  boneWeights: number[] = [];
  indices: number[] = [];
  quads: number[] = [];
  extraTris: number[] = [];

  get vertCount(): number {
    return this.positions.length / 3;
  }

  addVert(
    pos: Vec3Tuple,
    u: number,
    v: number,
    outlineW: number,
    j0: number,
    w0: number,
    j1 = 0,
    w1 = 0,
  ): number {
    const idx = this.vertCount;
    this.positions.push(pos[0], pos[1], pos[2]);
    this.uv0.push(u, v);
    this.outlineWidth.push(outlineW);
    const sum = w0 + w1 || 1;
    this.boneIndices.push(j0, j1, 0, 0);
    this.boneWeights.push(w0 / sum, w1 / sum, 0, 0);
    return idx;
  }

  addQuad(a: number, b: number, c: number, d: number): void {
    this.quads.push(a, b, c, d);
    this.indices.push(a, b, c, a, c, d);
  }

  addTri(a: number, b: number, c: number): void {
    this.indices.push(a, b, c);
    this.extraTris.push(a, b, c);
  }
}

/**
 * Returns closed CCW 2D cross-section points `[binormalCoord, normalCoord]`
 * for anime hair locks.
 */
export function getHairProfilePoints(profile: HairProfileType): Array<[number, number]> {
  switch (profile) {
    case 'diamond':
      return [
        [0, 1.0],
        [-1.0, 0],
        [0, -0.75],
        [1.0, 0],
      ];
    case 'crescent':
      return [
        [0, 0.95],
        [-0.65, 0.65],
        [-1.05, 0.0],
        [-0.45, -0.45],
        [0.45, -0.45],
        [1.05, 0.0],
      ];
    case 'beveled':
      return [
        [0, 1.0],
        [-0.78, 0.65],
        [-0.95, -0.35],
        [-0.35, -0.75],
        [0.35, -0.75],
        [0.95, -0.35],
      ];
    case 'vfold':
    default:
      return [
        [0, 1.0],
        [-1.0, -0.15],
        [0, -0.55],
        [1.0, -0.15],
      ];
  }
}

function findJointIndex(joints: readonly JointDef[], pattern: RegExp, fallback: number): number {
  const idx = joints.findIndex((j) => pattern.test(j.name));
  return idx >= 0 ? idx : Math.min(fallback, Math.max(0, joints.length - 1));
}

function buildScalpCap(
  acc: HairMeshAccumulator,
  bodyMesh: QuadMesh,
  bounds: HeadFaceBounds,
  headJointIdx: number,
  scalpOffset: number,
): void {
  const yCutoff = bounds.eyeLineY - bounds.height * 0.06;
  const remap = new Int32Array(bodyMesh.vertCount).fill(-1);

  for (let f = 0; f < bodyMesh.faceCount; f++) {
    const fZone = bodyMesh.faceZone[f];
    if (fZone !== ZoneId.Head) continue;
    const b = f * 4;
    const v0 = bodyMesh.heVert[b];
    const v1 = bodyMesh.heVert[b + 1];
    const v2 = bodyMesh.heVert[b + 2];
    const v3 = bodyMesh.heVert[b + 3];

    const cy =
      0.25 *
      (bodyMesh.pos[v0 * 3 + 1] +
        bodyMesh.pos[v1 * 3 + 1] +
        bodyMesh.pos[v2 * 3 + 1] +
        bodyMesh.pos[v3 * 3 + 1]);
    const cz =
      0.25 *
      (bodyMesh.pos[v0 * 3 + 2] +
        bodyMesh.pos[v1 * 3 + 2] +
        bodyMesh.pos[v2 * 3 + 2] +
        bodyMesh.pos[v3 * 3 + 2]);

    // Keep upper crown and back scalp; avoid covering front face area
    if (cy < yCutoff && cz > bounds.centerZ + bounds.depth * 0.1) continue;

    const verts = [v0, v1, v2, v3];
    const mapped: number[] = [0, 0, 0, 0];
    for (let s = 0; s < 4; s++) {
      const mv = verts[s];
      let outV = remap[mv];
      if (outV === -1) {
        const o = mv * 3;
        const isCenter =
          bodyMesh.mirrorVert[mv] === mv ||
          (bodyMesh.vertFlags[mv] & VertFlag.Centerline) !== 0;
        const nx = bodyMesh.normal[o];
        const ny = bodyMesh.normal[o + 1];
        const nz = bodyMesh.normal[o + 2];
        const px = isCenter ? 0 : bodyMesh.pos[o] + nx * scalpOffset;
        const py = bodyMesh.pos[o + 1] + ny * scalpOffset;
        const pz = bodyMesh.pos[o + 2] + nz * scalpOffset;
        const u = 0.5 + Math.atan2(px, pz) / (Math.PI * 2);
        // Top-left UV origin: v = 0 at the crown.
        const v = Math.min(1, Math.max(0, 1 - (py - bounds.minY) / bounds.height));
        outV = acc.addVert([px, py, pz], u, v, 0.85, headJointIdx, 1.0);
        remap[mv] = outV;
      }
      mapped[s] = outV;
    }

    acc.addQuad(mapped[0], mapped[1], mapped[2], mapped[3]);
  }
}

function mirrorStrandX(spec: StrandSpec): StrandSpec {
  return {
    controlPoints: spec.controlPoints.map((p) => [-p[0], p[1], p[2]] as Vec3Tuple),
    initialNormal: [-spec.initialNormal[0], spec.initialNormal[1], spec.initialNormal[2]],
    width: spec.width,
    thickness: spec.thickness,
    segments: spec.segments,
    outlineScale: spec.outlineScale,
  };
}

function buildPresetStrands(bounds: HeadFaceBounds, hair: HairParams): StrandSpec[] {
  const { centerY, centerZ, halfWidth, height, depth } = bounds;
  const rx = halfWidth * (1.04 + (hair.volume - 1) * 0.22);
  const rz = depth * 0.52 * (1.04 + (hair.volume - 1) * 0.22);
  const crownY = bounds.maxY + 0.008;
  const baseWidth = Math.max(0.014, halfWidth * 0.28) * hair.strandWidth;
  const baseThick = baseWidth * 0.42;
  const specs: StrandSpec[] = [];

  const totalBudget = Math.max(8, Math.min(48, Math.round(hair.strandCount)));
  const bangsPairs = Math.max(1, Math.round(totalBudget * 0.14));
  const sidePairs = Math.max(1, Math.round(totalBudget * 0.12));
  const backPairs = Math.max(2, Math.floor((totalBudget - 2 * bangsPairs - 2 * sidePairs - 2) / 2));

  const pushSymmetric = (s: StrandSpec) => {
    specs.push(s);
    if (Math.abs(s.controlPoints[0][0]) > 1e-4) {
      const mirrored = mirrorStrandX(s);
      if (!hair.mirrorSymmetry) {
        for (let i = 1; i < mirrored.controlPoints.length; i++) {
          const p = mirrored.controlPoints[i];
          const t = i / mirrored.controlPoints.length;
          mirrored.controlPoints[i] = [
            p[0] + halfWidth * 0.04 * t,
            p[1] - height * 0.015 * t,
            p[2],
          ];
        }
      }
      specs.push(mirrored);
    }
  };

  // Preset shape multipliers
  const isLong = hair.preset === 'long_straight';
  const isSideSwept = hair.preset === 'side_swept';
  const isSpiky = hair.preset === 'spiky';

  const backDrop = (isLong ? height * 2.15 : isSpiky ? height * 0.62 : height * 0.92) * hair.length;
  const sideDrop = (isLong ? height * 1.35 : isSpiky ? height * 0.56 : height * 0.85) * hair.length;
  const bangsDrop = (isSpiky ? height * 0.34 : height * 0.42) * hair.bangsLength;

  // 1. Center bang lock
  const centerSweep = isSideSwept ? halfWidth * 0.34 : 0;
  specs.push({
    controlPoints: [
      [0, crownY - height * 0.06, centerZ + rz * 0.58],
      [centerSweep * 0.35, bounds.maxY - bangsDrop * 0.28, centerZ + rz * 0.98],
      [centerSweep * 0.75, bounds.maxY - bangsDrop * 0.72, centerZ + rz * 1.06],
      [centerSweep, bounds.maxY - bangsDrop * 1.05, centerZ + rz * (isSpiky ? 1.24 : 0.96)],
    ],
    initialNormal: [0, 0.2, 1],
    width: baseWidth * 0.92,
    thickness: baseThick * 0.88,
    segments: isSpiky ? 5 : 6,
    outlineScale: 0.95,
  });

  // 2. Bangs fringe pairs
  for (let i = 0; i < bangsPairs; i++) {
    const f = (i + 1) / (bangsPairs + 0.6);
    const angle = f * 0.78;
    const x0 = Math.sin(angle) * rx * 0.72;
    const z0 = centerZ + Math.cos(angle) * rz * 0.62;
    const sweepBias = isSideSwept ? 0.018 * (1 - f * 0.4) : 0;
    const flare = isSpiky ? 1.22 : 1.0;

    const lockL: StrandSpec = {
      controlPoints: [
        [x0 * 0.85, crownY - height * 0.08, z0],
        [x0 * 1.02 + sweepBias * 0.4, bounds.maxY - bangsDrop * 0.35, centerZ + Math.cos(angle) * rz * 0.98],
        [x0 * 1.08 + sweepBias * 0.8, bounds.maxY - bangsDrop * 0.78, centerZ + Math.cos(angle) * rz * 1.04],
        [
          x0 * (isSpiky ? 1.24 : 1.02) + sweepBias,
          bounds.maxY - bangsDrop * (1.0 + f * 0.14),
          centerZ + Math.cos(angle) * rz * flare * 0.96,
        ],
      ],
      initialNormal: [Math.sin(angle), 0.15, Math.cos(angle)],
      width: baseWidth * (0.86 - f * 0.12),
      thickness: baseThick * 0.85,
      segments: isSpiky ? 5 : 6,
      outlineScale: 0.95,
    };
    specs.push(lockL);

    if (hair.mirrorSymmetry) {
      specs.push(mirrorStrandX(lockL));
    } else {
      // Asymmetric side-swept or natural offset when symmetry is disabled
      const mir = mirrorStrandX(lockL);
      mir.controlPoints[3][0] += sweepBias * 1.6;
      mir.controlPoints[3][1] += isSideSwept ? -height * 0.06 : height * 0.02;
      specs.push(mir);
    }
  }

  // 3. Side / temple framing locks
  for (let i = 0; i < sidePairs; i++) {
    const f = i / Math.max(1, sidePairs - 1);
    const angle = 0.98 + f * 0.42;
    const sinA = Math.sin(angle);
    const cosA = Math.cos(angle);
    const sDrop = sideDrop * (0.94 + f * 0.14);
    const curveIn = isLong ? 0.92 : isSpiky ? 1.48 : 0.86;

    pushSymmetric({
      controlPoints: [
        [sinA * rx * 0.78, crownY - height * 0.12, centerZ + cosA * rz * 0.74],
        [sinA * rx * 1.08, centerY + height * 0.15, centerZ + cosA * rz * 1.02],
        [sinA * rx * (isSpiky ? 1.28 : 1.04), bounds.maxY - sDrop * 0.65, centerZ + cosA * rz * 1.06],
        [sinA * rx * curveIn, bounds.maxY - sDrop, centerZ + cosA * rz * (isSpiky ? 1.15 : 0.95)],
      ],
      initialNormal: [sinA, 0.08, cosA],
      width: baseWidth * (0.95 + f * 0.08),
      thickness: baseThick * 0.95,
      segments: isLong ? 8 : 6,
      outlineScale: 1.0,
    });
  }

  // 4. Center back lock
  specs.push({
    controlPoints: [
      [0, crownY - height * 0.08, centerZ - rz * 0.45],
      [0, centerY + height * 0.12, centerZ - rz * 1.12],
      [0, bounds.maxY - backDrop * 0.56, centerZ - rz * (isLong ? 1.24 : isSpiky ? 1.55 : 1.06)],
      [0, bounds.maxY - backDrop, centerZ - rz * (isLong ? 1.18 : isSpiky ? 1.72 : 0.88)],
    ],
    initialNormal: [0, 0.12, -1],
    width: baseWidth * 1.15,
    thickness: baseThick * 1.08,
    segments: isLong ? 10 : 7,
    outlineScale: 1.0,
  });

  // 5. Layered back/nape locks
  for (let i = 0; i < backPairs; i++) {
    const f = (i + 1) / (backPairs + 1);
    const angle = Math.PI - f * 1.48;
    const sinA = Math.sin(angle);
    const cosA = Math.cos(angle);
    const bDrop = backDrop * (0.96 - Math.abs(f - 0.5) * 0.12);
    const endRadial = isLong ? 1.08 : isSpiky ? 1.62 : 0.84;

    pushSymmetric({
      controlPoints: [
        [sinA * rx * 0.68, crownY - height * 0.09, centerZ + cosA * rz * 0.66],
        [sinA * rx * 1.10, centerY + height * 0.14, centerZ + cosA * rz * 1.08],
        [
          sinA * rx * (isSpiky ? 1.38 : 1.14),
          bounds.maxY - bDrop * 0.58,
          centerZ + cosA * rz * (isLong ? 1.22 : isSpiky ? 1.48 : 1.05),
        ],
        [
          sinA * rx * endRadial,
          bounds.maxY - bDrop,
          centerZ + cosA * rz * (isLong ? 1.15 : endRadial),
        ],
      ],
      initialNormal: [sinA, 0.1, cosA],
      width: baseWidth * (1.05 + (i % 2) * 0.12),
      thickness: baseThick * 1.0,
      segments: isLong ? 10 : 7,
      outlineScale: 1.0,
    });
  }

  return specs;
}

function sweepStrand(
  acc: HairMeshAccumulator,
  spec: StrandSpec,
  profilePts: readonly [number, number][],
  tipMode: HairParams['tipMode'],
  bounds: HeadFaceBounds,
  headJointIdx: number,
  chestJointIdx: number,
): void {
  const sampled = sampleCatmullRom(spec.controlPoints, spec.segments);
  const frames = buildBishopFrames(sampled, spec.initialNormal);
  const pCount = profilePts.length;
  const ringCount = tipMode === 'pointed' ? frames.length - 1 : frames.length;
  const rings: number[][] = [];
  const neckY = bounds.minY;

  for (let s = 0; s < ringCount; s++) {
    const f = frames[s];
    // Smooth anime strand envelope: slim root, full upper-mid body, tapering tip
    const t = f.t;
    const widthEnv =
      tipMode === 'blunt'
        ? (0.72 + 0.34 * Math.sin(Math.min(1, t * 1.4) * Math.PI * 0.5)) * (1 - t * 0.62)
        : (0.78 + 0.32 * Math.sin(Math.min(1, t * 1.6) * Math.PI * 0.5)) * Math.max(0.18, 1 - t * 0.85);
    const thickEnv = widthEnv * (1 - t * 0.25);

    const w = spec.width * widthEnv;
    const h = spec.thickness * thickEnv;

    // Smoothly blend long lower-hanging hair toward Chest joint below the neckline
    const belowNeck = Math.max(0, Math.min(1, (neckY - f.pos[1]) / (bounds.height * 1.2)));
    const chestWeight = belowNeck * 0.35;
    const headWeight = 1 - chestWeight;

    const ring: number[] = [];
    for (let k = 0; k < pCount; k++) {
      const [bc, nc] = profilePts[k];
      const px = f.pos[0] + f.binormal[0] * (bc * w) + f.normal[0] * (nc * h);
      const py = f.pos[1] + f.binormal[1] * (bc * w) + f.normal[1] * (nc * h);
      const pz = f.pos[2] + f.binormal[2] * (bc * w) + f.normal[2] * (nc * h);
      const u = k / pCount;
      const outlineW = spec.outlineScale * (0.65 + 0.35 * (1 - t));
      ring.push(
        acc.addVert([px, py, pz], u, t, outlineW, headJointIdx, headWeight, chestJointIdx, chestWeight),
      );
    }
    rings.push(ring);
  }

  // Connect adjacent rings with quads (outward winding)
  for (let s = 0; s < rings.length - 1; s++) {
    const r0 = rings[s];
    const r1 = rings[s + 1];
    for (let k = 0; k < pCount; k++) {
      const kn = (k + 1) % pCount;
      acc.addQuad(r0[k], r1[k], r1[kn], r0[kn]);
    }
  }

  if (tipMode === 'blunt' && rings.length > 0) {
    // Cap root & tip using quad(s) so blunt hair stays 100% quad (quadCount * 6 === indexCount)
    const capLoop = (ring: number[], reverse: boolean) => {
      if (ring.length === 4) {
        if (reverse) {
          acc.addQuad(ring[3], ring[2], ring[1], ring[0]);
        } else {
          acc.addQuad(ring[0], ring[1], ring[2], ring[3]);
        }
      } else if (ring.length === 6) {
        if (reverse) {
          acc.addQuad(ring[3], ring[2], ring[1], ring[0]);
          acc.addQuad(ring[0], ring[5], ring[4], ring[3]);
        } else {
          acc.addQuad(ring[0], ring[1], ring[2], ring[3]);
          acc.addQuad(ring[3], ring[4], ring[5], ring[0]);
        }
      }
    };
    capLoop(rings[0], false);
    capLoop(rings[rings.length - 1], true);
  } else if (tipMode === 'pointed' && rings.length > 0) {
    const tipFrame = frames[frames.length - 1];
    const belowNeck = Math.max(0, Math.min(1, (neckY - tipFrame.pos[1]) / (bounds.height * 1.2)));
    const chestWeight = belowNeck * 0.35;
    const tipVert = acc.addVert(
      tipFrame.pos,
      0.5,
      1.0,
      spec.outlineScale * 0.45,
      headJointIdx,
      1 - chestWeight,
      chestJointIdx,
      chestWeight,
    );
    const lastRing = rings[rings.length - 1];
    for (let k = 0; k < pCount; k++) {
      const kn = (k + 1) % pCount;
      acc.addTri(lastRing[kn], lastRing[k], tipVert);
    }
  }
}

function finalizeHairAttributes(
  acc: HairMeshAccumulator,
  flipOutlineV: boolean,
  boneChains: HairBoneChainDef[],
): HairGeometryOutput {
  const vertCount = acc.vertCount;
  const positions = new Float32Array(acc.positions);
  const uv0 = new Float32Array(acc.uv0);
  const indices = new Uint32Array(acc.indices);
  const quads = new Uint32Array(acc.quads);
  const boneIndices = new Uint16Array(acc.boneIndices);
  const boneWeights = new Float32Array(acc.boneWeights);
  const normals = new Float32Array(vertCount * 3);
  const tangents = new Float32Array(vertCount * 4);
  const outlineOct = new Float32Array(vertCount * 2);
  const outlineParams = new Float32Array(vertCount * 2);
  const materialSlots = new Float32Array(vertCount).fill(MaterialSlot.Hair);
  const triangleMaterials = new Uint8Array(Math.floor(indices.length / 3)).fill(MaterialSlot.Hair);

  // Compute area-weighted vertex normals
  for (let i = 0; i + 2 < indices.length; i += 3) {
    const i0 = indices[i];
    const i1 = indices[i + 1];
    const i2 = indices[i + 2];
    const p0 = i0 * 3;
    const p1 = i1 * 3;
    const p2 = i2 * 3;
    const e1x = positions[p1] - positions[p0];
    const e1y = positions[p1 + 1] - positions[p0 + 1];
    const e1z = positions[p1 + 2] - positions[p0 + 2];
    const e2x = positions[p2] - positions[p0];
    const e2y = positions[p2 + 1] - positions[p0 + 1];
    const e2z = positions[p2 + 2] - positions[p0 + 2];
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;

    normals[p0] += nx; normals[p0 + 1] += ny; normals[p0 + 2] += nz;
    normals[p1] += nx; normals[p1 + 1] += ny; normals[p1 + 2] += nz;
    normals[p2] += nx; normals[p2 + 1] += ny; normals[p2 + 2] += nz;
  }

  for (let v = 0; v < vertCount; v++) {
    const o = v * 3;
    const len = Math.hypot(normals[o], normals[o + 1], normals[o + 2]);
    if (len > 1e-8) {
      const inv = 1 / len;
      normals[o] *= inv;
      normals[o + 1] *= inv;
      normals[o + 2] *= inv;
    } else {
      normals[o] = 0;
      normals[o + 1] = 1;
      normals[o + 2] = 0;
    }
  }

  // Compute tangent basis and tangent-space oct-encoded outline normals
  const tan1 = new Float32Array(vertCount * 3);
  const tan2 = new Float32Array(vertCount * 3);

  for (let i = 0; i + 2 < indices.length; i += 3) {
    const i0 = indices[i];
    const i1 = indices[i + 1];
    const i2 = indices[i + 2];
    const p0 = i0 * 3;
    const p1 = i1 * 3;
    const p2 = i2 * 3;
    const u0 = i0 * 2;
    const u1 = i1 * 2;
    const u2 = i2 * 2;

    const dp1x = positions[p1] - positions[p0];
    const dp1y = positions[p1 + 1] - positions[p0 + 1];
    const dp1z = positions[p1 + 2] - positions[p0 + 2];
    const dp2x = positions[p2] - positions[p0];
    const dp2y = positions[p2 + 1] - positions[p0 + 1];
    const dp2z = positions[p2 + 2] - positions[p0 + 2];

    const du1 = uv0[u1] - uv0[u0];
    const dv1 = uv0[u1 + 1] - uv0[u0 + 1];
    const du2 = uv0[u2] - uv0[u0];
    const dv2 = uv0[u2 + 1] - uv0[u0 + 1];
    const det = du1 * dv2 - dv1 * du2;
    if (Math.abs(det) < 1e-10) continue;

    const inv = 1 / det;
    const tx = (dp1x * dv2 - dp2x * dv1) * inv;
    const ty = (dp1y * dv2 - dp2y * dv1) * inv;
    const tz = (dp1z * dv2 - dp2z * dv1) * inv;
    const bx = (dp2x * du1 - dp1x * du2) * inv;
    const by = (dp2y * du1 - dp1y * du2) * inv;
    const bz = (dp2z * du1 - dp1z * du2) * inv;

    tan1[p0] += tx; tan1[p0 + 1] += ty; tan1[p0 + 2] += tz;
    tan1[p1] += tx; tan1[p1 + 1] += ty; tan1[p1 + 2] += tz;
    tan1[p2] += tx; tan1[p2 + 1] += ty; tan1[p2 + 2] += tz;
    tan2[p0] += bx; tan2[p0 + 1] += by; tan2[p0 + 2] += bz;
    tan2[p1] += bx; tan2[p1 + 1] += by; tan2[p1 + 2] += bz;
    tan2[p2] += bx; tan2[p2 + 1] += by; tan2[p2 + 2] += bz;
  }

  for (let v = 0; v < vertCount; v++) {
    const r3 = v * 3;
    const r4 = v * 4;
    const nx = normals[r3];
    const ny = normals[r3 + 1];
    const nz = normals[r3 + 2];

    const t1x = tan1[r3];
    const t1y = tan1[r3 + 1];
    const t1z = tan1[r3 + 2];
    const ndt = nx * t1x + ny * t1y + nz * t1z;
    let tx = t1x - nx * ndt;
    let ty = t1y - ny * ndt;
    let tz = t1z - nz * ndt;
    let tLen = Math.hypot(tx, ty, tz);
    let w = 1;

    if (tLen > 1e-8) {
      tx /= tLen;
      ty /= tLen;
      tz /= tLen;
      const bRefX = ny * tz - nz * ty;
      const bRefY = nz * tx - nx * tz;
      const bRefZ = nx * ty - ny * tx;
      w = bRefX * tan2[r3] + bRefY * tan2[r3 + 1] + bRefZ * tan2[r3 + 2] < 0 ? -1 : 1;
    } else {
      const ux = Math.abs(ny) < 0.99 ? 0 : 1;
      const uy = Math.abs(ny) < 0.99 ? 1 : 0;
      tx = uy * nz;
      ty = -ux * nz;
      tz = ux * ny - uy * nx;
      tLen = Math.hypot(tx, ty, tz) || 1;
      tx /= tLen;
      ty /= tLen;
      tz /= tLen;
    }

    tangents[r4] = tx;
    tangents[r4 + 1] = ty;
    tangents[r4 + 2] = tz;
    tangents[r4 + 3] = w;

    // Hair vertex outline normal equals smooth vertex normal -> [0, 0, 1] in tangent space
    const [octX, octY] = octEncode(0, 0, 1);
    const uvDst = v * 2;
    outlineOct[uvDst] = octX;
    outlineOct[uvDst + 1] = flipOutlineV ? 1 - octY : octY;
    outlineParams[uvDst] = acc.outlineWidth[v];
    outlineParams[uvDst + 1] = 0;
  }

  return {
    vertCount,
    indexCount: indices.length,
    quadCount: Math.floor(quads.length / 4),
    positions,
    normals,
    tangents,
    uv0,
    outlineOct,
    outlineParams,
    indices,
    quads,
    extraTris: new Uint32Array(acc.extraTris),
    boneIndices,
    boneWeights,
    materialSlots,
    triangleMaterials,
    boneChains,
  };
}

function buildFrontBangsOnly(bounds: HeadFaceBounds, hair: HairParams): StrandSpec[] {
  const { centerZ, halfWidth, height, depth } = bounds;
  const rx = halfWidth * (1.03 + (hair.volume - 1) * 0.16);
  const rz = depth * 0.52 * (1.03 + (hair.volume - 1) * 0.16);
  const crownY = bounds.maxY + 0.008;
  const baseWidth = Math.max(0.014, halfWidth * 0.25) * hair.strandWidth;
  const baseThick = baseWidth * 0.4;
  const bangsDrop = height * 0.40 * hair.bangsLength;
  const bangsPairs = Math.max(1, Math.min(3, Math.round(hair.strandCount * 0.12)));

  const specs: StrandSpec[] = [
    {
      controlPoints: [
        [0, crownY - height * 0.05, centerZ + rz * 0.56],
        [0, bounds.maxY - bangsDrop * 0.30, centerZ + rz * 0.98],
        [0, bounds.maxY - bangsDrop * 0.72, centerZ + rz * 1.04],
        [0, bounds.maxY - bangsDrop * 1.02, centerZ + rz * 0.96],
      ],
      initialNormal: [0, 0.2, 1],
      width: baseWidth * 0.9,
      thickness: baseThick * 0.85,
      segments: 6,
      outlineScale: 0.92,
    },
  ];

  for (let i = 0; i < bangsPairs; i++) {
    const f = (i + 1) / (bangsPairs + 0.5);
    const angle = f * 0.76;
    const x0 = Math.sin(angle) * rx * 0.72;
    const z0 = centerZ + Math.cos(angle) * rz * 0.60;
    const lock: StrandSpec = {
      controlPoints: [
        [x0 * 0.86, crownY - height * 0.07, z0],
        [x0 * 1.02, bounds.maxY - bangsDrop * 0.35, centerZ + Math.cos(angle) * rz * 0.97],
        [x0 * 1.08, bounds.maxY - bangsDrop * 0.76, centerZ + Math.cos(angle) * rz * 1.03],
        [x0 * 1.04, bounds.maxY - bangsDrop * (1.0 + f * 0.15), centerZ + Math.cos(angle) * rz * 0.95],
      ],
      initialNormal: [Math.sin(angle), 0.15, Math.cos(angle)],
      width: baseWidth * (0.85 - f * 0.1),
      thickness: baseThick * 0.85,
      segments: 6,
      outlineScale: 0.92,
    };
    specs.push(lock);
    specs.push(mirrorStrandX(lock));
  }
  return specs;
}

function buildBasicClusterChains(bounds: HeadFaceBounds, hair: HairParams): HairBoneChainDef[] {
  const drop = (hair.preset === 'long_straight' ? bounds.height * 2.0 : bounds.height * 0.85) * hair.length;
  const backZ = bounds.centerZ - bounds.depth * 0.52;
  const sideX = bounds.halfWidth * 1.05;
  const makeChain = (name: string, x: number, z: number): HairBoneChainDef => ({
    chainName: name,
    parentJointName: 'Head',
    stiffness: 0.65,
    dragForce: 0.4,
    gravityPower: 0.4,
    nodes: [0, 1, 2, 3].map((i) => ({
      name: `${name}_${i}`,
      worldPos: [x, bounds.maxY - (i / 3) * drop * 0.9, z],
      hitRadius: 0.025,
    })),
  });
  return [
    makeChain('HairBack_C', 0, backZ),
    makeChain('HairSide_L', sideX, bounds.centerZ),
    makeChain('HairSide_R', -sideX, bounds.centerZ),
  ];
}

/**
 * Generates anime hair (both M3 spline-strand presets and M6 pulled-back flow-dome
 * ponytails, twintails, interlocking quad braids, and lofted buns).
 * Returns `null` when `hair.preset === 'none'`.
 */
export function generateBasicHair(
  bodyMesh: QuadMesh,
  joints: readonly JointDef[],
  hair: HairParams,
  flipOutlineV: boolean,
): HairGeometryOutput | null {
  if (hair.preset === 'none') {
    return null;
  }

  const bounds = computeHeadFaceBounds(bodyMesh, joints);
  const headJointIdx = findJointIndex(joints, /^head$/i, 0);
  const chestIdx = findJointByPriority(joints, /^chest$/i, /^upper_?chest$/i, /^neck$/i, /^spine/i);
  const chestJointIdx = chestIdx >= 0 ? chestIdx : headJointIdx;
  const acc = new HairMeshAccumulator();
  const profilePts = getHairProfilePoints(hair.profile);
  const boneChains: HairBoneChainDef[] = [];

  const isAdvanced =
    hair.preset === 'ponytail' ||
    hair.preset === 'twintails' ||
    hair.preset === 'twin_braids' ||
    hair.preset === 'single_braid' ||
    hair.preset === 'twin_buns' ||
    hair.preset === 'high_bun';

  if (!isAdvanced) {
    buildScalpCap(acc, bodyMesh, bounds, headJointIdx, hair.scalpOffset);
    const strands = buildPresetStrands(bounds, hair);
    for (const strand of strands) {
      sweepStrand(acc, strand, profilePts, hair.tipMode, bounds, headJointIdx, chestJointIdx);
    }
    boneChains.push(...buildBasicClusterChains(bounds, hair));
    return finalizeHairAttributes(acc, flipOutlineV, boneChains);
  }

  // Advanced M6 presets: pulled-back flow-field scalp dome + bangs + updos/braids
  const rx = bounds.halfWidth * 1.03 + hair.scalpOffset;
  const rz = bounds.depth * 0.52 + hair.scalpOffset;
  const tieY = bounds.centerY + bounds.height * (0.14 + hair.tieHeight * 0.24);
  const spreadX = rx * Math.min(1.08, Math.max(0.32, 0.78 * hair.tieSpread));
  const strandW = Math.max(0.015, bounds.halfWidth * 0.28) * hair.strandWidth;
  const subStrands = Math.max(3, Math.min(9, Math.round(hair.strandCount / 3)));

  if (hair.preset === 'ponytail') {
    const anchor: Vec3Tuple = [0, tieY, bounds.centerZ - rz * 0.96];
    appendPulledBackScalpDome(acc, bounds, headJointIdx, hair.scalpOffset, [{ pos: anchor }], hair.tensionRidges);
    for (const s of buildFrontBangsOnly(bounds, hair)) {
      sweepStrand(acc, s, profilePts, hair.tipMode, bounds, headJointIdx, chestJointIdx);
    }
    boneChains.push(
      appendPonytailCluster(
        acc,
        {
          chainName: 'HairPonytail_C',
          anchor,
          outDir: [0, 0.18 + hair.tieHeight * 0.2, -1],
          length: bounds.height * 1.65 * hair.length,
          volume: hair.volume,
          strandWidth: strandW,
          subStrands,
          profile: hair.profile,
          tipMode: hair.tipMode,
        },
        bounds,
        profilePts,
        headJointIdx,
        chestJointIdx,
      ),
    );
  } else if (hair.preset === 'twintails') {
    const anchorL: Vec3Tuple = [spreadX, tieY, bounds.centerZ - rz * 0.62];
    const anchorR: Vec3Tuple = [-spreadX, tieY, bounds.centerZ - rz * 0.62];
    appendPulledBackScalpDome(
      acc,
      bounds,
      headJointIdx,
      hair.scalpOffset,
      [{ pos: anchorL }, { pos: anchorR }],
      hair.tensionRidges,
    );
    for (const s of buildFrontBangsOnly(bounds, hair)) {
      sweepStrand(acc, s, profilePts, hair.tipMode, bounds, headJointIdx, chestJointIdx);
    }
    const len = bounds.height * 1.55 * hair.length;
    boneChains.push(
      appendPonytailCluster(
        acc,
        {
          chainName: 'HairTwintail_L',
          anchor: anchorL,
          outDir: [0.85, 0.25 + hair.tieHeight * 0.15, -0.45],
          length: len,
          volume: hair.volume * 0.85,
          strandWidth: strandW * 0.85,
          subStrands: Math.max(3, Math.min(7, subStrands)),
          profile: hair.profile,
          tipMode: hair.tipMode,
        },
        bounds,
        profilePts,
        headJointIdx,
        chestJointIdx,
      ),
      appendPonytailCluster(
        acc,
        {
          chainName: 'HairTwintail_R',
          anchor: anchorR,
          outDir: [-0.85, 0.25 + hair.tieHeight * 0.15, -0.45],
          length: len,
          volume: hair.volume * 0.85,
          strandWidth: strandW * 0.85,
          subStrands: Math.max(3, Math.min(7, subStrands)),
          profile: hair.profile,
          tipMode: hair.tipMode,
        },
        bounds,
        profilePts,
        headJointIdx,
        chestJointIdx,
      ),
    );
  } else if (hair.preset === 'twin_braids') {
    const anchorL: Vec3Tuple = [spreadX * 0.82, bounds.centerY - bounds.height * 0.04, bounds.centerZ - rz * 0.64];
    const anchorR: Vec3Tuple = [-spreadX * 0.82, bounds.centerY - bounds.height * 0.04, bounds.centerZ - rz * 0.64];
    appendPulledBackScalpDome(
      acc,
      bounds,
      headJointIdx,
      hair.scalpOffset,
      [{ pos: anchorL }, { pos: anchorR }],
      hair.tensionRidges,
    );
    for (const s of buildFrontBangsOnly(bounds, hair)) {
      sweepStrand(acc, s, profilePts, hair.tipMode, bounds, headJointIdx, chestJointIdx);
    }
    const drop = bounds.height * 1.45 * hair.length;
    boneChains.push(
      appendQuadBraid(
        acc,
        {
          chainName: 'HairBraid_L',
          controlPoints: [
            anchorL,
            [anchorL[0] + 0.03, anchorL[1] - drop * 0.28, anchorL[2] + 0.05],
            [anchorL[0] + 0.025, anchorL[1] - drop * 0.65, anchorL[2] + 0.11],
            [anchorL[0] + 0.015, anchorL[1] - drop, anchorL[2] + 0.13],
          ],
          initialNormal: [0.5, 0, -0.86],
          width: strandW * 1.15,
          segments: hair.braidSegments,
          tipMode: hair.tipMode,
        },
        bounds,
        headJointIdx,
        chestJointIdx,
      ),
      appendQuadBraid(
        acc,
        {
          chainName: 'HairBraid_R',
          controlPoints: [
            anchorR,
            [anchorR[0] - 0.03, anchorR[1] - drop * 0.28, anchorR[2] + 0.05],
            [anchorR[0] - 0.025, anchorR[1] - drop * 0.65, anchorR[2] + 0.11],
            [anchorR[0] - 0.015, anchorR[1] - drop, anchorR[2] + 0.13],
          ],
          initialNormal: [-0.5, 0, -0.86],
          width: strandW * 1.15,
          segments: hair.braidSegments,
          tipMode: hair.tipMode,
          mirrorPhase: true,
        },
        bounds,
        headJointIdx,
        chestJointIdx,
      ),
    );
  } else if (hair.preset === 'single_braid') {
    const anchor: Vec3Tuple = [0, bounds.centerY - bounds.height * 0.05, bounds.centerZ - rz * 0.94];
    appendPulledBackScalpDome(acc, bounds, headJointIdx, hair.scalpOffset, [{ pos: anchor }], hair.tensionRidges);
    for (const s of buildFrontBangsOnly(bounds, hair)) {
      sweepStrand(acc, s, profilePts, hair.tipMode, bounds, headJointIdx, chestJointIdx);
    }
    const drop = bounds.height * 1.75 * hair.length;
    boneChains.push(
      appendQuadBraid(
        acc,
        {
          chainName: 'HairBraid_C',
          controlPoints: [
            anchor,
            [0, anchor[1] - drop * 0.3, anchor[2] - 0.04],
            [0, anchor[1] - drop * 0.68, anchor[2] - 0.05],
            [0, anchor[1] - drop, anchor[2] - 0.03],
          ],
          initialNormal: [0, 0, -1],
          width: strandW * 1.35,
          segments: hair.braidSegments,
          tipMode: hair.tipMode,
        },
        bounds,
        headJointIdx,
        chestJointIdx,
      ),
    );
  } else if (hair.preset === 'twin_buns') {
    const bunR = bounds.halfWidth * 0.44 * hair.bunSize;
    const bx = spreadX * 0.85;
    const by = bounds.maxY - bounds.height * 0.06 + hair.tieHeight * 0.03;
    const bz = bounds.centerZ - rz * 0.38;
    const anchorL: Vec3Tuple = [bx, by, bz];
    const anchorR: Vec3Tuple = [-bx, by, bz];
    appendPulledBackScalpDome(
      acc,
      bounds,
      headJointIdx,
      hair.scalpOffset,
      [{ pos: anchorL }, { pos: anchorR }],
      hair.tensionRidges,
    );
    for (const s of buildFrontBangsOnly(bounds, hair)) {
      sweepStrand(acc, s, profilePts, hair.tipMode, bounds, headJointIdx, chestJointIdx);
    }
    boneChains.push(
      appendLoftedBun(acc, { chainName: 'HairBun_L', center: anchorL, axis: [0.65, 0.72, -0.25], radius: bunR, twistRidges: hair.tensionRidges }, headJointIdx),
      appendLoftedBun(acc, { chainName: 'HairBun_R', center: anchorR, axis: [-0.65, 0.72, -0.25], radius: bunR, twistRidges: hair.tensionRidges }, headJointIdx),
    );
  } else if (hair.preset === 'high_bun') {
    const bunR = bounds.halfWidth * 0.56 * hair.bunSize;
    const anchor: Vec3Tuple = [0, bounds.maxY - 0.01 + hair.tieHeight * 0.025, bounds.centerZ - rz * 0.48];
    appendPulledBackScalpDome(acc, bounds, headJointIdx, hair.scalpOffset, [{ pos: anchor }], hair.tensionRidges);
    for (const s of buildFrontBangsOnly(bounds, hair)) {
      sweepStrand(acc, s, profilePts, hair.tipMode, bounds, headJointIdx, chestJointIdx);
    }
    boneChains.push(
      appendLoftedBun(acc, { chainName: 'HairBun_C', center: anchor, axis: [0, 0.78, -0.62], radius: bunR, twistRidges: hair.tensionRidges }, headJointIdx),
    );
  }

  return finalizeHairAttributes(acc, flipOutlineV, boneChains);
}
