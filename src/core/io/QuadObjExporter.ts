import { MaterialSlot, type QuadMesh } from '../types.ts';

export interface QuadObjLayerInput {
  name: string;
  materialName: string;
  positions: Float32Array;
  normals: Float32Array;
  uv0: Float32Array;
  quads: Uint32Array;
  extraTris?: Uint32Array;
  /** Per-vertex `MaterialSlot`s; when given, each quad takes its first corner's material. */
  materialSlots?: Float32Array;
}

export interface QuadObjExportInput {
  characterName: string;
  bodyMesh: QuadMesh;
  keptBodyFaceMask?: Uint8Array;
  extraLayers?: QuadObjLayerInput[];
}

export interface QuadObjValidationResult {
  ok: boolean;
  errors: string[];
  vertCount: number;
  uvCount: number;
  normalCount: number;
  quadFaceCount: number;
  triFaceCount: number;
}

function fmt(n: number): string {
  return Number.isFinite(n) ? n.toFixed(6) : '0.000000';
}

function slotMaterialName(slot: number): string {
  switch (slot) {
    case MaterialSlot.Face: return 'AnimeFace';
    case MaterialSlot.Eyes: return 'AnimeEyes';
    case MaterialSlot.Hair: return 'AnimeHair';
    case MaterialSlot.Clothing: return 'AnimeClothing';
    case MaterialSlot.ClothingSecondary: return 'AnimeClothingBottom';
    case MaterialSlot.EyeSclera: return 'AnimeEyeSclera';
    case MaterialSlot.EyeHighlight: return 'AnimeEyeHighlight';
    case MaterialSlot.Lash: return 'AnimeLash';
    case MaterialSlot.Brow: return 'AnimeBrow';
    case MaterialSlot.Lip: return 'AnimeLip';
    case MaterialSlot.MouthInterior: return 'AnimeMouthInterior';
    default: return 'AnimeBody';
  }
}

/**
 * Lossless all-quad Wavefront `.obj` exporter for DCC round-trips (Blender/Maya/ZBrush).
 * Emits body quads directly from `QuadMesh` (`heVert` / `heUv`) plus optional hair and
 * clothing quad layers.
 */
export function exportQuadObj(input: QuadObjExportInput): string {
  const lines: string[] = [
    '# Anime Body Studio All-Quad DCC Export',
    `o ${input.characterName}`,
  ];

  let vOffset = 1;
  let vtOffset = 1;
  let vnOffset = 1;

  // 1. Body mesh (lossless quads preserving seam-safe corner UVs)
  const bm = input.bodyMesh;
  lines.push(`g ${input.characterName}_Body`);

  for (let v = 0; v < bm.vertCount; v++) {
    const o = v * 3;
    lines.push(`v ${fmt(bm.pos[o])} ${fmt(bm.pos[o + 1])} ${fmt(bm.pos[o + 2])}`);
  }
  for (let v = 0; v < bm.vertCount; v++) {
    const o = v * 3;
    lines.push(`vn ${fmt(bm.normal[o])} ${fmt(bm.normal[o + 1])} ${fmt(bm.normal[o + 2])}`);
  }

  let curMat = '';
  let emittedUvs = 0;
  for (let f = 0; f < bm.faceCount; f++) {
    if (input.keptBodyFaceMask && input.keptBodyFaceMask[f] === 0) continue;
    const matName = slotMaterialName(bm.faceMaterial[f]);
    if (matName !== curMat) {
      curMat = matName;
      lines.push(`usemtl ${matName}`);
    }
    const b = f * 4;
    const tokens: string[] = [];
    for (let s = 0; s < 4; s++) {
      const h = b + s;
      const vi = bm.heVert[h];
      const u = bm.heUv[h * 2];
      const v = bm.heUv[h * 2 + 1];
      // Internal UVs have a top-left origin; OBJ is bottom-left.
      lines.push(`vt ${fmt(u)} ${fmt(1 - v)}`);
      const v1 = vOffset + vi;
      const vt1 = vtOffset + emittedUvs;
      const vn1 = vnOffset + vi;
      emittedUvs += 1;
      tokens.push(`${v1}/${vt1}/${vn1}`);
    }
    lines.push(`f ${tokens.join(' ')}`);
  }

  vOffset += bm.vertCount;
  vtOffset += emittedUvs;
  vnOffset += bm.vertCount;

  // 2. Extra layers (Hair, Clothing)
  for (const layer of input.extraLayers ?? []) {
    const vertCount = Math.floor(layer.positions.length / 3);
    if (vertCount === 0) continue;
    lines.push(`g ${layer.name}`);
    let layerMat = '';
    if (!layer.materialSlots) lines.push(`usemtl ${layer.materialName}`);

    const useSlotMaterial = (vert: number): void => {
      if (!layer.materialSlots) return;
      const matName = slotMaterialName(layer.materialSlots[vert]);
      if (matName !== layerMat) {
        layerMat = matName;
        lines.push(`usemtl ${matName}`);
      }
    };

    for (let v = 0; v < vertCount; v++) {
      const o = v * 3;
      lines.push(`v ${fmt(layer.positions[o])} ${fmt(layer.positions[o + 1])} ${fmt(layer.positions[o + 2])}`);
    }
    for (let v = 0; v < vertCount; v++) {
      const o = v * 2;
      lines.push(`vt ${fmt(layer.uv0[o])} ${fmt(1 - layer.uv0[o + 1])}`);
    }
    for (let v = 0; v < vertCount; v++) {
      const o = v * 3;
      lines.push(`vn ${fmt(layer.normals[o])} ${fmt(layer.normals[o + 1])} ${fmt(layer.normals[o + 2])}`);
    }

    for (let q = 0; q + 3 < layer.quads.length; q += 4) {
      const a = layer.quads[q];
      const b = layer.quads[q + 1];
      const c = layer.quads[q + 2];
      const d = layer.quads[q + 3];
      useSlotMaterial(a);
      lines.push(
        `f ${vOffset + a}/${vtOffset + a}/${vnOffset + a} ${vOffset + b}/${vtOffset + b}/${vnOffset + b} ${vOffset + c}/${vtOffset + c}/${vnOffset + c} ${vOffset + d}/${vtOffset + d}/${vnOffset + d}`,
      );
    }

    if (layer.extraTris) {
      for (let t = 0; t + 2 < layer.extraTris.length; t += 3) {
        const a = layer.extraTris[t];
        const b = layer.extraTris[t + 1];
        const c = layer.extraTris[t + 2];
        useSlotMaterial(a);
        lines.push(
          `f ${vOffset + a}/${vtOffset + a}/${vnOffset + a} ${vOffset + b}/${vtOffset + b}/${vnOffset + b} ${vOffset + c}/${vtOffset + c}/${vnOffset + c}`,
        );
      }
    }

    vOffset += vertCount;
    vtOffset += vertCount;
    vnOffset += vertCount;
  }

  return lines.join('\n') + '\n';
}

/**
 * Validates Wavefront `.obj` syntax, finite attributes, 1-based face index bounds,
 * and reports exact quad vs triangle counts.
 */
export function validateQuadObj(objText: string): QuadObjValidationResult {
  const errors: string[] = [];
  let vertCount = 0;
  let uvCount = 0;
  let normalCount = 0;
  let quadFaceCount = 0;
  let triFaceCount = 0;

  const lines = objText.split(/\r?\n/);
  for (let li = 0; li < lines.length; li++) {
    const raw = lines[li].trim();
    if (!raw || raw.startsWith('#')) continue;
    const parts = raw.split(/\s+/);
    const cmd = parts[0];

    if (cmd === 'v') {
      if (parts.length < 4) {
        errors.push(`Line ${li + 1}: invalid v record`);
      } else {
        for (let k = 1; k <= 3; k++) {
          if (!Number.isFinite(Number(parts[k]))) {
            errors.push(`Line ${li + 1}: non-finite v coordinate "${parts[k]}"`);
          }
        }
        vertCount += 1;
      }
    } else if (cmd === 'vt') {
      if (parts.length < 3) {
        errors.push(`Line ${li + 1}: invalid vt record`);
      } else {
        for (let k = 1; k <= 2; k++) {
          if (!Number.isFinite(Number(parts[k]))) {
            errors.push(`Line ${li + 1}: non-finite vt coordinate "${parts[k]}"`);
          }
        }
        uvCount += 1;
      }
    } else if (cmd === 'vn') {
      if (parts.length < 4) {
        errors.push(`Line ${li + 1}: invalid vn record`);
      } else {
        for (let k = 1; k <= 3; k++) {
          if (!Number.isFinite(Number(parts[k]))) {
            errors.push(`Line ${li + 1}: non-finite vn coordinate "${parts[k]}"`);
          }
        }
        normalCount += 1;
      }
    } else if (cmd === 'f') {
      const arity = parts.length - 1;
      if (arity === 4) quadFaceCount += 1;
      else if (arity === 3) triFaceCount += 1;
      else errors.push(`Line ${li + 1}: unexpected face arity ${arity}`);

      for (let k = 1; k < parts.length; k++) {
        const segs = parts[k].split('/');
        const vi = Number(segs[0]);
        if (!Number.isInteger(vi) || vi < 1 || vi > vertCount) {
          errors.push(`Line ${li + 1}: vertex index ${segs[0]} out of range [1, ${vertCount}]`);
        }
        if (segs[1]) {
          const ti = Number(segs[1]);
          if (!Number.isInteger(ti) || ti < 1 || ti > uvCount) {
            errors.push(`Line ${li + 1}: uv index ${segs[1]} out of range [1, ${uvCount}]`);
          }
        }
        if (segs[2]) {
          const ni = Number(segs[2]);
          if (!Number.isInteger(ni) || ni < 1 || ni > normalCount) {
            errors.push(`Line ${li + 1}: normal index ${segs[2]} out of range [1, ${normalCount}]`);
          }
        }
      }
    }
  }

  return {
    ok: errors.length === 0 && (quadFaceCount + triFaceCount > 0),
    errors,
    vertCount,
    uvCount,
    normalCount,
    quadFaceCount,
    triFaceCount,
  };
}
