import {
  STANDARD_EXPRESSION_NAMES,
  VertFlag,
  ZoneId,
  type ExpressionName,
  type ExpressionPreviewState,
  type EyeGazeParams,
  type FaceShapeParams,
  type JointDef,
  type MorphTargetDef,
  type QuadMesh,
  type Vec3Tuple,
} from '../types.ts';
import { computeVertexNormals } from '../mesh/Normals.ts';
import { nextHe } from '../mesh/QuadMesh.ts';

const EPS = Math.fround(1e-8);
const DEG_TO_RAD = Math.PI / 180;

export interface HeadFaceBounds {
  headJointPos: Vec3Tuple;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  minZ: number;
  maxZ: number;
  centerX: number;
  centerY: number;
  centerZ: number;
  halfWidth: number;
  height: number;
  depth: number;
  /** World-space Y coordinate (meters) of the eye line */
  eyeLineY: number;
  /** Front-most Z of the face at the eye line */
  frontZ: number;
}

export interface EyePivotsResult {
  leftCenter: Vec3Tuple;
  rightCenter: Vec3Tuple;
  leftPivot: Vec3Tuple;
  rightPivot: Vec3Tuple;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const denom = edge1 - edge0;
  if (Math.abs(denom) < EPS) return x >= edge0 ? 1 : 0;
  const t = clamp01((x - edge0) / denom);
  return t * t * (3 - 2 * t);
}

function gauss(d: number, sigma: number): number {
  if (sigma <= EPS) return 0;
  const r = d / sigma;
  return Math.exp(-0.5 * r * r);
}

function isHeadOrFaceZone(zone: number): boolean {
  return (
    zone === ZoneId.Head ||
    zone === ZoneId.FaceMask ||
    zone === ZoneId.Eyes
  );
}

function isFaceFrontZone(zone: number): boolean {
  return zone === ZoneId.FaceMask || zone === ZoneId.Eyes;
}

function isFaceShapeNeutral(shape: FaceShapeParams): boolean {
  return (
    shape.jawWidth === 0 &&
    shape.chinLength === 0 &&
    shape.cheekFullness === 0 &&
    shape.eyeSize === 0 &&
    shape.eyeSpacing === 0 &&
    shape.eyeHeight === 0 &&
    shape.noseBridge === 0 &&
    shape.mouthWidth === 0
  );
}

/**
 * Computes head/face bounding box derived from semantic zones (`FaceMask`, `Eyes`, `Head`)
 * and the `Head` joint position so face math generalizes across any archetype mesh.
 */
export function computeHeadFaceBounds(
  mesh: QuadMesh,
  joints: readonly JointDef[],
): HeadFaceBounds {
  const headJoint = joints.find((j) => /^head$/i.test(j.name));
  const headJointPos: Vec3Tuple = headJoint
    ? [headJoint.restWorldPos[0], headJoint.restWorldPos[1], headJoint.restWorldPos[2]]
    : [0, 1.52, 0];

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  let minZ = Infinity;
  let maxZ = -Infinity;
  let found = false;

  for (let v = 0; v < mesh.vertCount; v++) {
    if (!isHeadOrFaceZone(mesh.vertZone[v])) continue;
    const o = v * 3;
    const x = mesh.pos[o];
    const y = mesh.pos[o + 1];
    const z = mesh.pos[o + 2];
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
    found = true;
  }

  if (!found) {
    // Fallback centered around Head joint
    minX = headJointPos[0] - 0.1;
    maxX = headJointPos[0] + 0.1;
    minY = headJointPos[1];
    maxY = headJointPos[1] + 0.24;
    minZ = headJointPos[2] - 0.1;
    maxZ = headJointPos[2] + 0.1;
  }

  const height = Math.max(0.05, maxY - minY);
  const halfWidth = Math.max(0.03, Math.max(Math.abs(minX), Math.abs(maxX)));
  const depth = Math.max(0.05, maxZ - minZ);
  const centerX = 0;
  const centerY = 0.5 * (minY + maxY);
  const centerZ = 0.5 * (minZ + maxZ);

  // Measure actual Eye vertices if present, otherwise use standard anime eye line (~55% up head)
  let eyeYSum = 0;
  let eyeZSum = 0;
  let eyeCount = 0;
  for (let v = 0; v < mesh.vertCount; v++) {
    if (mesh.vertZone[v] === ZoneId.Eyes) {
      eyeYSum += mesh.pos[v * 3 + 1];
      eyeZSum += mesh.pos[v * 3 + 2];
      eyeCount += 1;
    }
  }

  const eyeLineY = eyeCount > 0 ? eyeYSum / eyeCount : minY + height * 0.55;
  const frontZ = eyeCount > 0 ? eyeZSum / eyeCount : maxZ;

  return {
    headJointPos,
    minX,
    maxX,
    minY,
    maxY,
    minZ,
    maxZ,
    centerX,
    centerY,
    centerZ,
    halfWidth,
    height,
    depth,
    eyeLineY,
    frontZ,
  };
}

/**
 * Computes left/right eye centers and behind-iris rotation pivots by applying
 * `eyePivotOffset` (X-mirrored for the right eye: `[-ox, oy, oz]`).
 */
export function computeEyePivots(
  mesh: QuadMesh,
  joints: readonly JointDef[],
  eyePivotOffset: Vec3Tuple,
): EyePivotsResult {
  const bounds = computeHeadFaceBounds(mesh, joints);

  let lx = 0;
  let ly = 0;
  let lz = 0;
  let lCount = 0;
  let rx = 0;
  let ry = 0;
  let rz = 0;
  let rCount = 0;

  for (let v = 0; v < mesh.vertCount; v++) {
    if (mesh.vertZone[v] !== ZoneId.Eyes) continue;
    const o = v * 3;
    const x = mesh.pos[o];
    const y = mesh.pos[o + 1];
    const z = mesh.pos[o + 2];
    if (x > EPS) {
      lx += x; ly += y; lz += z; lCount += 1;
    } else if (x < -EPS) {
      rx += x; ry += y; rz += z; rCount += 1;
    }
  }

  let leftCenter: Vec3Tuple;
  let rightCenter: Vec3Tuple;

  if (lCount > 0 && rCount > 0) {
    // Average symmetrically to preserve X-symmetry
    const cx = 0.5 * (lx / lCount + Math.abs(rx / rCount));
    const cy = 0.5 * (ly / lCount + ry / rCount);
    const cz = 0.5 * (lz / lCount + rz / rCount);
    leftCenter = [cx, cy, cz];
    rightCenter = [-cx, cy, cz];
  } else {
    // Derive symmetric eye centers from FaceMask upper-front region
    const fallbackX = bounds.halfWidth * 0.42;
    const fallbackY = bounds.minY + bounds.height * 0.56;
    const fallbackZ = bounds.maxZ * 0.85 + bounds.centerZ * 0.15;
    leftCenter = [fallbackX, fallbackY, fallbackZ];
    rightCenter = [-fallbackX, fallbackY, fallbackZ];
  }

  const leftPivot: Vec3Tuple = [
    leftCenter[0] + eyePivotOffset[0],
    leftCenter[1] + eyePivotOffset[1],
    leftCenter[2] + eyePivotOffset[2],
  ];
  const rightPivot: Vec3Tuple = [
    rightCenter[0] - eyePivotOffset[0],
    rightCenter[1] + eyePivotOffset[1],
    rightCenter[2] + eyePivotOffset[2],
  ];

  return { leftCenter, rightCenter, leftPivot, rightPivot };
}

/**
 * Applies smooth, strictly X-symmetric anime face shape deformations in-place.
 * Centerline vertices (`mirrorVert[v] === v`) are strictly clamped to `x = 0`.
 */
export function applyFaceShapeDeformation(
  mesh: QuadMesh,
  joints: readonly JointDef[],
  shape: FaceShapeParams,
): void {
  if (isFaceShapeNeutral(shape)) {
    return;
  }

  const bounds = computeHeadFaceBounds(mesh, joints);
  const { minY, height, halfWidth, frontZ, centerZ } = bounds;
  const eyeOffset: Vec3Tuple = [0, 0, 0];
  const { leftCenter } = computeEyePivots(mesh, joints, eyeOffset);

  const deltaX = new Float32Array(mesh.vertCount);
  const deltaY = new Float32Array(mesh.vertCount);
  const deltaZ = new Float32Array(mesh.vertCount);
  const visited = new Uint8Array(mesh.vertCount);

  const hScale = height;
  const wScale = halfWidth;

  for (let v = 0; v < mesh.vertCount; v++) {
    if (visited[v]) continue;
    const mv = mesh.mirrorVert[v];
    if (!isHeadOrFaceZone(mesh.vertZone[v])) continue;

    // Canonical representative on +X side (or centerline)
    let srcV = v;
    if (mv >= 0 && mv !== v && mesh.pos[v * 3] < 0) {
      srcV = mv;
    }
    const partnerV = mesh.mirrorVert[srcV];

    const o = srcV * 3;
    const x = Math.max(0, mesh.pos[o]);
    const y = mesh.pos[o + 1];
    const z = mesh.pos[o + 2];

    const uY = clamp01((y - minY) / hScale);
    const uX = clamp01(x / wScale);
    const frontMask = smoothstep(centerZ - bounds.depth * 0.1, frontZ, z);
    const isEyeVert = mesh.vertZone[srcV] === ZoneId.Eyes;

    let dx = 0;
    let dy = 0;
    let dz = 0;

    // 1. Jaw width (lower third of face)
    if (shape.jawWidth !== 0) {
      const jawMask = gauss(uY - 0.24, 0.15) * (0.35 + 0.65 * frontMask) * smoothstep(0.05, 0.3, uX);
      dx += x * shape.jawWidth * 0.18 * jawMask;
    }

    // 2. Chin length (vertical pull near bottom center)
    if (shape.chinLength !== 0) {
      const chinMask = gauss(uY - 0.10, 0.12) * gauss(uX, 0.55) * (0.4 + 0.6 * frontMask);
      dy -= shape.chinLength * 0.022 * hScale * 4.0 * chinMask;
      dz += shape.chinLength * 0.008 * chinMask;
    }

    // 3. Cheek fullness (mid-face outward push)
    if (shape.cheekFullness !== 0) {
      const cheekMask = gauss(uY - 0.36, 0.14) * gauss(uX - 0.55, 0.32) * frontMask;
      dx += shape.cheekFullness * 0.015 * cheekMask;
      dz += shape.cheekFullness * 0.012 * cheekMask;
    }

    // 4. Eye size, spacing, and height (Eyes + tight surrounding socket)
    const ex = x - leftCenter[0];
    const ey = y - leftCenter[1];
    const ez = z - leftCenter[2];
    const eyeDist = Math.hypot(ex, ey, ez * 0.8);
    const eyeRadius = Math.max(0.025, wScale * 0.42);
    const socketMask = isEyeVert ? 1.0 : gauss(eyeDist, eyeRadius) * frontMask;

    if (shape.eyeSize !== 0 && socketMask > 1e-4) {
      const scaleAmt = shape.eyeSize * 0.22 * socketMask;
      dx += ex * scaleAmt;
      dy += ey * scaleAmt;
    }

    if (shape.eyeSpacing !== 0 && socketMask > 1e-4) {
      const spacingShift = shape.eyeSpacing * 0.014 * wScale * 10.0;
      dx += spacingShift * socketMask;
    }

    if (shape.eyeHeight !== 0 && socketMask > 1e-4) {
      dy += shape.eyeHeight * 0.016 * socketMask;
    }

    // 5. Nose bridge (center-front mid-upper face Z projection)
    if (shape.noseBridge !== 0) {
      const noseMask = gauss(uX, 0.28) * gauss(uY - 0.46, 0.13) * frontMask;
      dz += shape.noseBridge * 0.016 * noseMask;
    }

    // 6. Mouth width (lower-front X spread)
    if (shape.mouthWidth !== 0) {
      const mouthMask = gauss(uY - 0.23, 0.08) * gauss(uX - 0.25, 0.35) * frontMask;
      dx += x * shape.mouthWidth * 0.24 * mouthMask;
    }

    // Centerline clamp: strictly zero X displacement
    if (partnerV === srcV || (mesh.vertFlags[srcV] & VertFlag.Centerline) !== 0) {
      dx = 0;
    }

    deltaX[srcV] = dx;
    deltaY[srcV] = dy;
    deltaZ[srcV] = dz;
    visited[srcV] = 1;

    if (partnerV >= 0 && partnerV !== srcV) {
      deltaX[partnerV] = -dx;
      deltaY[partnerV] = dy;
      deltaZ[partnerV] = dz;
      visited[partnerV] = 1;
    }
  }

  for (let v = 0; v < mesh.vertCount; v++) {
    if (!visited[v]) continue;
    const o = v * 3;
    const isCenter =
      mesh.mirrorVert[v] === v || (mesh.vertFlags[v] & VertFlag.Centerline) !== 0;
    mesh.pos[o] = isCenter ? 0 : Math.fround(mesh.pos[o] + deltaX[v]);
    mesh.pos[o + 1] = Math.fround(mesh.pos[o + 1] + deltaY[v]);
    mesh.pos[o + 2] = Math.fround(mesh.pos[o + 2] + deltaZ[v]);
  }

  computeVertexNormals(mesh);
}

/**
 * Rotates `ZoneId.Eyes` vertices around behind-iris left/right pivots.
 * Leaves all non-eye vertices untouched.
 */
export function applyEyeGaze(
  pos: Float32Array,
  mesh: QuadMesh,
  joints: readonly JointDef[],
  eyePivotOffset: Vec3Tuple,
  gaze: EyeGazeParams,
): boolean {
  if (Math.abs(gaze.yaw) < 1e-5 && Math.abs(gaze.pitch) < 1e-5) {
    return false;
  }

  const { leftPivot, rightPivot } = computeEyePivots(mesh, joints, eyePivotOffset);
  const yawRad = gaze.yaw * DEG_TO_RAD;
  const pitchRad = gaze.pitch * DEG_TO_RAD;
  const cy = Math.cos(yawRad);
  const sy = Math.sin(yawRad);
  const cp = Math.cos(pitchRad);
  const sp = Math.sin(pitchRad);

  let moved = false;
  for (let v = 0; v < mesh.vertCount; v++) {
    if (mesh.vertZone[v] !== ZoneId.Eyes) continue;
    const o = v * 3;
    const x = pos[o];
    const y = pos[o + 1];
    const z = pos[o + 2];
    const pivot = x >= 0 ? leftPivot : rightPivot;

    const rx = x - pivot[0];
    const ry = y - pivot[1];
    const rz = z - pivot[2];

    // Pitch about +X
    const py = ry * cp - rz * sp;
    const pz = ry * sp + rz * cp;

    // Yaw about +Y
    const yx = rx * cy + pz * sy;
    const yz = -rx * sy + pz * cy;

    pos[o] = pivot[0] + yx;
    pos[o + 1] = pivot[1] + py;
    pos[o + 2] = pivot[2] + yz;
    moved = true;
  }

  return moved;
}

interface VertexFrames {
  tx: Float32Array;
  ty: Float32Array;
  tz: Float32Array;
  bx: Float32Array;
  by: Float32Array;
  bz: Float32Array;
  nx: Float32Array;
  ny: Float32Array;
  nz: Float32Array;
  meanLen: Float32Array;
}

function buildLocalVertexFrames(mesh: QuadMesh): VertexFrames {
  const { vertCount, faceCount, pos, heVert } = mesh;
  const normals = new Float32Array(mesh.normal);
  // Ensure normals reflect current positions without mutating caller if stale
  computeVertexNormals({ ...mesh, normal: normals });

  const dirX = new Float32Array(vertCount);
  const dirY = new Float32Array(vertCount);
  const dirZ = new Float32Array(vertCount);
  const lenSum = new Float32Array(vertCount);
  const deg = new Uint32Array(vertCount);

  for (let f = 0; f < faceCount; f++) {
    const b = f * 4;
    for (let s = 0; s < 4; s++) {
      const h = b + s;
      const v0 = heVert[h];
      const v1 = heVert[nextHe(h)];
      const ex = pos[v1 * 3] - pos[v0 * 3];
      const ey = pos[v1 * 3 + 1] - pos[v0 * 3 + 1];
      const ez = pos[v1 * 3 + 2] - pos[v0 * 3 + 2];
      const len = Math.hypot(ex, ey, ez);
      if (len > EPS) {
        if (deg[v0] === 0) {
          // Use canonical first outgoing edge direction for deterministic tangent alignment
          dirX[v0] = ex / len;
          dirY[v0] = ey / len;
          dirZ[v0] = ez / len;
        }
        lenSum[v0] += len;
        deg[v0] += 1;
      }
    }
  }

  const tx = new Float32Array(vertCount);
  const ty = new Float32Array(vertCount);
  const tz = new Float32Array(vertCount);
  const bx = new Float32Array(vertCount);
  const by = new Float32Array(vertCount);
  const bz = new Float32Array(vertCount);
  const nx = new Float32Array(vertCount);
  const ny = new Float32Array(vertCount);
  const nz = new Float32Array(vertCount);
  const meanLen = new Float32Array(vertCount);

  for (let v = 0; v < vertCount; v++) {
    const n0 = normals[v * 3];
    const n1 = normals[v * 3 + 1];
    const n2 = normals[v * 3 + 2];
    const nLen = Math.hypot(n0, n1, n2) || 1;
    const unx = n0 / nLen;
    const uny = n1 / nLen;
    const unz = n2 / nLen;
    nx[v] = unx;
    ny[v] = uny;
    nz[v] = unz;

    let rx = dirX[v];
    let ry = dirY[v];
    let rz = dirZ[v];
    const dotNR = unx * rx + uny * ry + unz * rz;
    rx -= unx * dotNR;
    ry -= uny * dotNR;
    rz -= unz * dotNR;
    let rLen = Math.hypot(rx, ry, rz);

    if (rLen < 1e-6) {
      // Deterministic orthonormal fallback
      const ux = Math.abs(uny) < 0.99 ? 0 : 1;
      const uy = Math.abs(uny) < 0.99 ? 1 : 0;
      rx = uy * unz;
      ry = -ux * unz;
      rz = ux * uny - uy * unx;
      rLen = Math.hypot(rx, ry, rz) || 1;
    }

    const utx = rx / rLen;
    const uty = ry / rLen;
    const utz = rz / rLen;
    tx[v] = utx;
    ty[v] = uty;
    tz[v] = utz;

    bx[v] = uny * utz - unz * uty;
    by[v] = unz * utx - unx * utz;
    bz[v] = unx * uty - uny * utx;

    meanLen[v] = deg[v] > 0 ? lenSum[v] / deg[v] : 1;
  }

  return { tx, ty, tz, bx, by, bz, nx, ny, nz, meanLen };
}

/**
 * Adapts morph target deltas from `baseMesh` to `deformedMesh` via per-vertex
 * tangent-space projection and local mean-edge-length scaling.
 */
export function adaptMorphsTangentSpace(
  baseMesh: QuadMesh,
  deformedMesh: QuadMesh,
  baseMorphs: readonly MorphTargetDef[],
): MorphTargetDef[] {
  if (baseMorphs.length === 0) return [];
  const f0 = buildLocalVertexFrames(baseMesh);
  const f1 = buildLocalVertexFrames(deformedMesh);
  const vertCount = Math.min(baseMesh.vertCount, deformedMesh.vertCount);

  return baseMorphs.map((morph) => {
    const out = new Float32Array(deformedMesh.vertCount * 3);
    for (let v = 0; v < vertCount; v++) {
      const o = v * 3;
      const dx = morph.deltas[o];
      const dy = morph.deltas[o + 1];
      const dz = morph.deltas[o + 2];
      if (dx === 0 && dy === 0 && dz === 0) continue;

      const cT = dx * f0.tx[v] + dy * f0.ty[v] + dz * f0.tz[v];
      const cB = dx * f0.bx[v] + dy * f0.by[v] + dz * f0.bz[v];
      const cN = dx * f0.nx[v] + dy * f0.ny[v] + dz * f0.nz[v];

      const rawScale = f0.meanLen[v] > EPS ? f1.meanLen[v] / f0.meanLen[v] : 1;
      const scale = Math.min(4.0, Math.max(0.25, rawScale));

      out[o] = (cT * f1.tx[v] + cB * f1.bx[v] + cN * f1.nx[v]) * scale;
      out[o + 1] = (cT * f1.ty[v] + cB * f1.by[v] + cN * f1.ny[v]) * scale;
      out[o + 2] = (cT * f1.tz[v] + cB * f1.bz[v] + cN * f1.nz[v]) * scale;
    }
    return { name: morph.name, deltas: out };
  });
}

function mirrorMorphDeltas(mesh: QuadMesh, srcDeltas: Float32Array): Float32Array {
  const out = new Float32Array(mesh.vertCount * 3);
  for (let v = 0; v < mesh.vertCount; v++) {
    const mv = mesh.mirrorVert[v];
    if (mv < 0) continue;
    const isCenter =
      mv === v || (mesh.vertFlags[v] & VertFlag.Centerline) !== 0;
    const s = v * 3;
    const d = mv * 3;
    out[d] = isCenter ? 0 : Math.fround(-srcDeltas[s]);
    out[d + 1] = srcDeltas[s + 1];
    out[d + 2] = srcDeltas[s + 2];
  }
  return out;
}

function synthesizeExpressionMorph(
  name: ExpressionName,
  mesh: QuadMesh,
  bounds: HeadFaceBounds,
): MorphTargetDef {
  const deltas = new Float32Array(mesh.vertCount * 3);
  const { minY, height, halfWidth, frontZ, centerZ } = bounds;

  for (let v = 0; v < mesh.vertCount; v++) {
    const zone = mesh.vertZone[v];
    if (zone === ZoneId.Eyes || (!isFaceFrontZone(zone) && zone !== ZoneId.Head)) continue;

    const o = v * 3;
    const x = mesh.pos[o];
    const y = mesh.pos[o + 1];
    const z = mesh.pos[o + 2];
    const absX = Math.abs(x);
    const uX = clamp01(absX / halfWidth);
    const uY = clamp01((y - minY) / height);
    const front = smoothstep(centerZ, frontZ, z);
    if (front < 0.05) continue;

    const isCenter =
      mesh.mirrorVert[v] === v || (mesh.vertFlags[v] & VertFlag.Centerline) !== 0;

    let dx = 0;
    let dy = 0;
    let dz = 0;

    const eyeLineU = clamp01((bounds.eyeLineY - minY) / height);
    const isEyeZone = zone === ZoneId.Eyes;
    const browMask = isEyeZone ? 0 : gauss(uY - 0.72, 0.11) * smoothstep(0.05, 0.25, uX) * front;
    // Blink/relaxed closes upper eyelids (FaceMask) toward eyeLineY without translating eyeballs (ZoneId.Eyes)
    const upperLidGate = smoothstep(eyeLineU - 0.04, eyeLineU + 0.04, uY);
    const eyeMask = isEyeZone
      ? 0
      : gauss(uY - (eyeLineU + 0.03), 0.09) * gauss(uX - 0.42, 0.28) * upperLidGate * front;
    const mouthMask = gauss(uY - 0.22, 0.09) * gauss(uX, 0.48) * front;
    const mouthCornerMask = gauss(uY - 0.23, 0.09) * gauss(uX - 0.35, 0.24) * front;
    const cheekMask = gauss(uY - 0.38, 0.12) * gauss(uX - 0.50, 0.28) * front;
    const lowerLipMask = gauss(uY - 0.16, 0.07) * gauss(uX, 0.42) * front;
    const upperLipMask = gauss(uY - 0.26, 0.07) * gauss(uX, 0.42) * front;
    const sideSign = x >= 0 ? 1 : -1;
    const scale = height * 0.05;

    switch (name) {
      case 'blinkLeft':
        if (x > EPS) {
          dy -= eyeMask * scale * 1.1;
          dz += eyeMask * scale * 0.15;
          dy -= browMask * scale * 0.25;
        }
        break;
      case 'blinkRight':
        if (x < -EPS) {
          dy -= eyeMask * scale * 1.1;
          dz += eyeMask * scale * 0.15;
          dy -= browMask * scale * 0.25;
        }
        break;
      case 'happy':
        dy += mouthCornerMask * scale * 0.75;
        dz -= mouthCornerMask * scale * 0.25;
        dy += cheekMask * scale * 0.35;
        dz += cheekMask * scale * 0.20;
        break;
      case 'angry':
        dy -= browMask * scale * 0.85 * (1 - 0.55 * uX);
        dy += browMask * scale * 0.25 * uX;
        dz += browMask * scale * 0.20;
        dy -= mouthCornerMask * scale * 0.45;
        break;
      case 'sad':
        dy += browMask * scale * 0.55 * (1 - 0.65 * uX);
        dy -= browMask * scale * 0.30 * uX;
        dy -= mouthCornerMask * scale * 0.55;
        break;
      case 'relaxed':
        dy -= eyeMask * scale * 0.45;
        dy += mouthCornerMask * scale * 0.35;
        break;
      case 'surprised':
        dy += browMask * scale * 0.85;
        dy += upperLipMask * scale * 0.25;
        dy -= lowerLipMask * scale * 0.85;
        dz += mouthMask * scale * 0.15;
        break;
      case 'aa':
        dy -= lowerLipMask * scale * 1.1;
        dy += upperLipMask * scale * 0.2;
        dx -= sideSign * mouthCornerMask * scale * 0.18;
        break;
      case 'ih':
        dx += sideSign * mouthCornerMask * scale * 0.65;
        dy += upperLipMask * scale * 0.15;
        dy -= lowerLipMask * scale * 0.20;
        break;
      case 'ou':
        dx -= sideSign * mouthCornerMask * scale * 0.55;
        dz += mouthMask * scale * 0.55;
        dy -= lowerLipMask * scale * 0.35;
        break;
      case 'ee':
        dx += sideSign * mouthCornerMask * scale * 0.48;
        dy -= lowerLipMask * scale * 0.40;
        dy += upperLipMask * scale * 0.15;
        break;
      case 'oh':
        dx -= sideSign * mouthCornerMask * scale * 0.35;
        dy -= lowerLipMask * scale * 0.80;
        dz += mouthMask * scale * 0.42;
        break;
    }

    if (isCenter) dx = 0;

    if (dx !== 0 || dy !== 0 || dz !== 0) {
      deltas[o] = Math.fround(dx);
      deltas[o + 1] = Math.fround(dy);
      deltas[o + 2] = Math.fround(dz);
    }
  }

  return { name, deltas };
}

/**
 * Ensures all 12 `STANDARD_EXPRESSION_NAMES` are present in the returned morph list.
 * Preserves authored archetype morphs and mirrors `blinkLeft -> blinkRight` when available.
 */
export function ensureStandardExpressionMorphs(
  mesh: QuadMesh,
  joints: readonly JointDef[],
  adaptedMorphs: readonly MorphTargetDef[],
): MorphTargetDef[] {
  const byName = new Map<string, MorphTargetDef>();
  const extras: MorphTargetDef[] = [];

  for (const m of adaptedMorphs) {
    byName.set(m.name, m);
  }

  // Mirror blinkLeft <-> blinkRight if only one side was authored
  if (byName.has('blinkLeft') && !byName.has('blinkRight')) {
    byName.set('blinkRight', {
      name: 'blinkRight',
      deltas: mirrorMorphDeltas(mesh, byName.get('blinkLeft')!.deltas),
    });
  } else if (byName.has('blinkRight') && !byName.has('blinkLeft')) {
    byName.set('blinkLeft', {
      name: 'blinkLeft',
      deltas: mirrorMorphDeltas(mesh, byName.get('blinkRight')!.deltas),
    });
  }

  const bounds = computeHeadFaceBounds(mesh, joints);
  const result: MorphTargetDef[] = [];

  for (const name of STANDARD_EXPRESSION_NAMES) {
    const existing = byName.get(name);
    if (existing) {
      result.push(existing);
    } else {
      result.push(synthesizeExpressionMorph(name, mesh, bounds));
    }
  }

  // Keep any non-standard authored morphs after the 12 standard expressions
  const stdSet = new Set<string>(STANDARD_EXPRESSION_NAMES);
  for (const m of adaptedMorphs) {
    if (!stdSet.has(m.name)) {
      extras.push(m);
    }
  }

  return result.concat(extras);
}

/**
 * Applies the selected live expression preview morph(s) into `pos`.
 * Returns `true` if any non-zero displacement was applied.
 */
export function applyExpressionPreview(
  pos: Float32Array,
  morphs: readonly MorphTargetDef[],
  preview: ExpressionPreviewState,
): boolean {
  if (preview.preset === 'none' || preview.weight <= 0) {
    return false;
  }

  const targetNames: string[] =
    preview.preset === 'blink' ? ['blinkLeft', 'blinkRight'] : [preview.preset];

  const w = preview.weight;
  let applied = false;

  for (const targetName of targetNames) {
    const morph = morphs.find((m) => m.name === targetName);
    if (!morph) continue;
    const deltas = morph.deltas;
    const len = Math.min(pos.length, deltas.length);
    for (let i = 0; i < len; i++) {
      const d = deltas[i];
      if (d !== 0) {
        pos[i] += d * w;
        applied = true;
      }
    }
  }

  return applied;
}
