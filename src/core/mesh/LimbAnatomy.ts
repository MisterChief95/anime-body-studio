import { findJointByPriority } from '../rig/JointLookup.ts';
import {
  HeFlag,
  VertFlag,
  ZoneId,
  type AnatomyParams,
  type JointDef,
  type QuadMesh,
  type Vec3Tuple,
} from '../types.ts';
import { computeVertexNormals } from './Normals.ts';
import { clampCenterline, symmetrizePositions } from './Symmetry.ts';

const EPS = Math.fround(1e-7);
const INNER_THIGH_MIN_X = Math.fround(0.004);

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function gauss(d: number, sigma: number): number {
  if (sigma <= EPS) return 0;
  const r = d / sigma;
  return Math.exp(-0.5 * r * r);
}

function findJointPos(joints: readonly JointDef[], pattern: RegExp, fallback: Vec3Tuple): Vec3Tuple {
  const j = joints.find((item) => pattern.test(item.name));
  return j ? [j.restWorldPos[0], j.restWorldPos[1], j.restWorldPos[2]] : fallback;
}

function isAnatomyShapeNeutral(a: AnatomyParams): boolean {
  return (
    a.bustSize === 0 &&
    a.bustLift === 0 &&
    a.bustSpacing === 0 &&
    a.underbustCrease === 0.5 &&
    a.waistTaper === 0 &&
    a.gluteVolume === 0 &&
    a.thighFullness === 0 &&
    a.calfDefinition === 0 &&
    a.upperArmTone === 0 &&
    a.forearmTone === 0
  );
}

/**
 * Applies directional anatomical shaft profiles (bust dome, waist, glutes,
 * inner-clamped thighs, calf gastroc/Achilles/shin, upper arm, forearm) while
 * protecting `JOINT_CLUSTER` hinges and preserving exact X-symmetry & `minY >= 0`.
 */
export function applyLimbAnatomy(
  mesh: QuadMesh,
  joints: readonly JointDef[],
  anatomy: AnatomyParams,
  mirrorBody = true,
): void {
  // Always update underbust crease weight regardless of position neutrality
  const creaseVal = Math.fround(0.15 + 0.75 * clamp01(anatomy.underbustCrease));
  for (let h = 0; h < mesh.heCrease.length; h++) {
    if ((mesh.heFlags[h] & HeFlag.UnderbustCrease) !== 0) {
      mesh.heCrease[h] = creaseVal;
    }
  }

  if (isAnatomyShapeNeutral(anatomy)) {
    return;
  }

  const hipsIdx = findJointByPriority(joints, /^(hips|pelvis)$/i, /^root$/i);
  const hipsPos = hipsIdx >= 0 ? joints[hipsIdx].restWorldPos : ([0, 0.90, 0] as Vec3Tuple);
  const spinePos = findJointPos(joints, /^spine/i, [0, 1.05, 0]);
  const chestPos = findJointPos(joints, /^chest|^upper_?chest/i, [0, 1.24, 0]);
  const upperArmL = findJointPos(joints, /^upper_?arm_?l/i, [0.16, 1.34, 0]);
  const lowerArmL = findJointPos(joints, /^lower_?arm_?l|^forearm_?l/i, [0.36, 1.22, 0]);
  const handL = findJointPos(joints, /^hand_?l/i, [0.55, 1.11, 0]);
  const upperLegL = findJointPos(joints, /^upper_?leg_?l|^thigh_?l/i, [0.09, 0.85, 0]);
  const lowerLegL = findJointPos(joints, /^lower_?leg_?l|^shin_?l/i, [0.09, 0.48, 0]);
  const footL = findJointPos(joints, /^foot_?l|^ankle_?l/i, [0.09, 0.08, 0]);

  const bustCenterY = chestPos[1] - 0.02;
  const bustCenterX = 0.068;
  const bustCenterZ = 0.07;

  // Arm segment unit axes on Left (+X) side
  const uaDx = lowerArmL[0] - upperArmL[0];
  const uaDy = lowerArmL[1] - upperArmL[1];
  const uaDz = lowerArmL[2] - upperArmL[2];
  const uaLen = Math.hypot(uaDx, uaDy, uaDz) || 1;
  const uaAx = uaDx / uaLen;
  const uaAy = uaDy / uaLen;
  const uaAz = uaDz / uaLen;

  const faDx = handL[0] - lowerArmL[0];
  const faDy = handL[1] - lowerArmL[1];
  const faDz = handL[2] - lowerArmL[2];
  const faLen = Math.hypot(faDx, faDy, faDz) || 1;
  const faAx = faDx / faLen;
  const faAy = faDy / faLen;
  const faAz = faDz / faLen;

  const visited = new Uint8Array(mesh.vertCount);
  const deltaX = new Float32Array(mesh.vertCount);
  const deltaY = new Float32Array(mesh.vertCount);
  const deltaZ = new Float32Array(mesh.vertCount);

  for (let v = 0; v < mesh.vertCount; v++) {
    if (visited[v]) continue;
    const mv = mesh.mirrorVert[v];
    const isCenter = mv === v || (mesh.vertFlags[v] & VertFlag.Centerline) !== 0;

    let srcV = v;
    if (mirrorBody && mv >= 0 && mv !== v && mesh.pos[v * 3] < 0) {
      srcV = mv;
    }
    const partnerV = mirrorBody ? mesh.mirrorVert[srcV] : -1;

    const o = srcV * 3;
    const px = mesh.pos[o];
    const py = mesh.pos[o + 1];
    const pz = mesh.pos[o + 2];
    const zone = mesh.vertZone[srcV];
    const isJointCluster = (mesh.vertFlags[srcV] & VertFlag.JointCluster) !== 0;
    const jointProtect = isJointCluster ? 0.15 : 1.0;

    let dx = 0;
    let dy = 0;
    let dz = 0;

    // 1. Concentric Bust Dome (BustL/R + anterior chest falloff)
    if (
      (anatomy.bustSize !== 0 || anatomy.bustLift !== 0 || anatomy.bustSpacing !== 0 || anatomy.underbustCrease !== 0.5) &&
      (zone === ZoneId.BustL || zone === ZoneId.BustR || zone === ZoneId.Torso) &&
      pz > 0.01
    ) {
      const absX = Math.abs(px);
      const bx = absX - bustCenterX;
      const by = py - bustCenterY;
      const bz = pz - bustCenterZ;
      const dist = Math.hypot(bx, by, bz * 0.7);
      const bustMask =
        (zone === ZoneId.BustL || zone === ZoneId.BustR)
          ? Math.max(0.45, gauss(dist, 0.075))
          : gauss(dist, 0.068) * clamp01((pz - 0.02) / 0.06);

      if (bustMask > 1e-4) {
        const sideSign = px >= 0 ? 1 : -1;
        dz += anatomy.bustSize * 0.042 * bustMask;
        dx += sideSign * anatomy.bustSize * 0.010 * bustMask;
        dy += anatomy.bustSize * (by < 0 ? -0.008 : 0.004) * bustMask;

        dy += anatomy.bustLift * 0.018 * bustMask;
        dx += sideSign * anatomy.bustSpacing * 0.016 * bustMask;

        // Underbust crease tuck on lower rim
        const underMask = gauss(by + 0.045, 0.025) * bustMask;
        dz -= (anatomy.underbustCrease - 0.5) * 0.018 * underMask;
      }
    }

    // 2. Waist Taper (Torso zone between Hips & Chest)
    if (anatomy.waistTaper !== 0 && zone === ZoneId.Torso) {
      const waistCenterY = spinePos[1] + 0.02;
      const waistMask = gauss(py - waistCenterY, 0.11) * jointProtect;
      // Positive waistTaper narrows waist (classic stylized anime taper)
      const factor = -anatomy.waistTaper * 0.16 * waistMask;
      dx += px * factor;
      dz += pz * factor * 0.75;
    }

    // 3. Glutes (posterior Pelvis)
    if (anatomy.gluteVolume !== 0 && (zone === ZoneId.Pelvis || zone === ZoneId.UpperLegL || zone === ZoneId.UpperLegR) && pz < 0) {
      const gluteY = hipsPos[1] - 0.06;
      const gMask =
        gauss(py - gluteY, 0.09) *
        clamp01(-pz / 0.08) *
        jointProtect;
      dz -= anatomy.gluteVolume * 0.032 * gMask;
      dy += anatomy.gluteVolume * 0.006 * gMask;
    }

    // 4. Thighs (quad / hamstring / outer thigh with strict inner-thigh clamp)
    if (anatomy.thighFullness !== 0 && (zone === ZoneId.UpperLegL || zone === ZoneId.UpperLegR)) {
      const tLen = Math.max(0.1, upperLegL[1] - lowerLegL[1]);
      const t = clamp01((upperLegL[1] - py) / tLen);
      const env = Math.sin(t * Math.PI) * jointProtect;
      const sideSign = px >= 0 ? 1 : -1;
      const legCx = sideSign * upperLegL[0];
      const rx = px - legCx;
      const rz = pz - upperLegL[2];
      const innerFace = rx * sideSign < 0;
      const radialScale = innerFace ? 0.35 : rz >= 0 ? 0.95 : 1.05;
      dx += rx * anatomy.thighFullness * 0.22 * env * radialScale;
      dz += rz * anatomy.thighFullness * 0.24 * env * (rz >= 0 ? 1.0 : 1.1);
    }

    // 5. Calves (directional gastrocnemius / Achilles / sleek shin)
    if (anatomy.calfDefinition !== 0 && (zone === ZoneId.LowerLegL || zone === ZoneId.LowerLegR)) {
      const cLen = Math.max(0.1, lowerLegL[1] - footL[1]);
      const t = clamp01((lowerLegL[1] - py) / cLen); // 0 = knee, 1 = ankle
      const gastroc = gauss(t - 0.34, 0.20) * jointProtect;
      const achilles = gauss(t - 0.80, 0.14) * jointProtect;
      const sideSign = px >= 0 ? 1 : -1;
      const legCx = sideSign * lowerLegL[0];
      const rx = px - legCx;
      const rz = pz - lowerLegL[2];

      if (rz < 0) {
        // Posterior gastroc bulge vs Achilles taper
        dz += rz * anatomy.calfDefinition * (0.34 * gastroc - 0.16 * achilles);
      } else {
        // Sleek anterior shin
        dz += rz * anatomy.calfDefinition * 0.06 * gastroc;
      }
      dx += rx * anatomy.calfDefinition * (0.24 * gastroc - 0.10 * achilles);
    }

    // 6. Upper Arm (deltoid / bicep / tricep radial profile)
    if (anatomy.upperArmTone !== 0 && (zone === ZoneId.UpperArmL || zone === ZoneId.UpperArmR)) {
      const sideSign = px >= 0 ? 1 : -1;
      const relX = Math.abs(px) - upperArmL[0];
      const relY = py - upperArmL[1];
      const relZ = pz - upperArmL[2];
      const along = relX * uaAx + relY * uaAy + relZ * uaAz;
      const t = clamp01(along / uaLen);
      const env = Math.sin(t * Math.PI) * jointProtect;
      const perpX = relX - along * uaAx;
      const perpY = relY - along * uaAy;
      const perpZ = relZ - along * uaAz;
      const gain = anatomy.upperArmTone * 0.22 * env;
      dx += sideSign * perpX * gain;
      dy += perpY * gain;
      dz += perpZ * gain;
    }

    // 7. Forearm (brachioradialis fullness near elbow tapering toward wrist)
    if (anatomy.forearmTone !== 0 && (zone === ZoneId.ForearmL || zone === ZoneId.ForearmR)) {
      const sideSign = px >= 0 ? 1 : -1;
      const relX = Math.abs(px) - lowerArmL[0];
      const relY = py - lowerArmL[1];
      const relZ = pz - lowerArmL[2];
      const along = relX * faAx + relY * faAy + relZ * faAz;
      const t = clamp01(along / faLen);
      const brachio = gauss(t - 0.28, 0.24) * jointProtect;
      const perpX = relX - along * faAx;
      const perpY = relY - along * faAy;
      const perpZ = relZ - along * faAz;
      const gain = anatomy.forearmTone * 0.22 * brachio;
      dx += sideSign * perpX * gain;
      dy += perpY * gain;
      dz += perpZ * gain;
    }

    if (isCenter) dx = 0;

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

  let minY = Infinity;
  for (let v = 0; v < mesh.vertCount; v++) {
    const o = v * 3;
    const isCenter =
      mesh.mirrorVert[v] === v || (mesh.vertFlags[v] & VertFlag.Centerline) !== 0;
    let nx = isCenter ? 0 : mesh.pos[o] + deltaX[v];
    const ny = mesh.pos[o + 1] + deltaY[v];
    const nz = mesh.pos[o + 2] + deltaZ[v];

    // Strict inner-thigh clamp so thighs never cross the x=0 midline
    const z = mesh.vertZone[v];
    if (z === ZoneId.UpperLegL && nx < INNER_THIGH_MIN_X && !isCenter) {
      nx = INNER_THIGH_MIN_X;
    } else if (z === ZoneId.UpperLegR && nx > -INNER_THIGH_MIN_X && !isCenter) {
      nx = -INNER_THIGH_MIN_X;
    }

    mesh.pos[o] = Math.fround(nx);
    mesh.pos[o + 1] = Math.fround(ny);
    mesh.pos[o + 2] = Math.fround(nz);
    if (ny < minY) minY = ny;
  }

  if (minY < -1e-5) {
    for (let v = 0; v < mesh.vertCount; v++) {
      mesh.pos[v * 3 + 1] -= minY;
    }
  }

  clampCenterline(mesh);
  if (mirrorBody) {
    symmetrizePositions(mesh, 'average');
  } else {
    computeVertexNormals(mesh);
  }
}
