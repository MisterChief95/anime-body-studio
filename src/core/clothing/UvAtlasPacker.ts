export interface UvIslandRect {
  id: string;
  width: number;
  height: number;
}

export interface PackedUvRect {
  id: string;
  uOffset: number;
  vOffset: number;
  uScale: number;
  vScale: number;
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface UvAtlasPackResult {
  placements: PackedUvRect[];
  atlasSize: number;
  occupancy: number;
}

interface SkylineNode {
  x: number;
  y: number;
  w: number;
}

/**
 * Deterministic Skyline Bottom-Left rectangle bin packer normalizing all UV islands
 * cleanly into `[0, 1]^2` with guaranteed padding gutters and zero pairwise overlap.
 */
export function packUvAtlasSkyline(
  islands: readonly UvIslandRect[],
  padding = 0.01,
): UvAtlasPackResult {
  if (islands.length === 0) {
    return { placements: [], atlasSize: 1, occupancy: 0 };
  }

  const pad = Math.max(0, padding);
  const sorted = [...islands]
    .map((item) => ({
      id: item.id,
      width: Math.max(1e-4, item.width),
      height: Math.max(1e-4, item.height),
    }))
    .sort((a, b) => {
      if (b.height !== a.height) return b.height - a.height;
      if (b.width !== a.width) return b.width - a.width;
      return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
    });

  let totalArea = 0;
  let maxDim = 0;
  for (const r of sorted) {
    const pw = r.width + pad;
    const ph = r.height + pad;
    totalArea += pw * ph;
    if (pw > maxDim) maxDim = pw;
    if (ph > maxDim) maxDim = ph;
  }

  let binSize = Math.max(maxDim + pad, Math.sqrt(totalArea / 0.82) + pad);

  const tryPack = (size: number): Array<{ id: string; x: number; y: number; width: number; height: number }> | null => {
    const skyline: SkylineNode[] = [{ x: pad, y: pad, w: size - pad * 2 }];
    const placed: Array<{ id: string; x: number; y: number; width: number; height: number }> = [];

    for (const item of sorted) {
      const rw = item.width + pad;
      const rh = item.height + pad;
      let bestIdx = -1;
      let bestY = Infinity;
      let bestX = Infinity;

      for (let i = 0; i < skyline.length; i++) {
        // Compute max height across skyline spans covering rw
        let x = skyline[i].x;
        if (x + rw > size - pad + 1e-6) continue;
        let maxY = skyline[i].y;
        let remaining = rw;
        let j = i;
        while (remaining > 1e-6 && j < skyline.length) {
          if (skyline[j].y > maxY) maxY = skyline[j].y;
          remaining -= skyline[j].w;
          j += 1;
        }
        if (remaining > 1e-6) continue;
        if (maxY + rh > size - pad + 1e-6) continue;
        if (maxY < bestY - 1e-6 || (Math.abs(maxY - bestY) <= 1e-6 && x < bestX)) {
          bestY = maxY;
          bestX = x;
          bestIdx = i;
        }
      }

      if (bestIdx === -1) return null;

      placed.push({
        id: item.id,
        x: bestX,
        y: bestY,
        width: item.width,
        height: item.height,
      });

      // Insert new skyline node and trim covered nodes
      const newNode: SkylineNode = { x: bestX, y: bestY + rh, w: rw };
      skyline.splice(bestIdx, 0, newNode);
      const endX = newNode.x + newNode.w;
      for (let k = bestIdx + 1; k < skyline.length; k++) {
        const node = skyline[k];
        if (node.x < endX) {
          const shrink = endX - node.x;
          node.x += shrink;
          node.w -= shrink;
          if (node.w <= 1e-6) {
            skyline.splice(k, 1);
            k -= 1;
          }
        } else {
          break;
        }
      }

      // Merge adjacent nodes with identical height
      for (let k = 0; k < skyline.length - 1; k++) {
        if (Math.abs(skyline[k].y - skyline[k + 1].y) <= 1e-6) {
          skyline[k].w += skyline[k + 1].w;
          skyline.splice(k + 1, 1);
          k -= 1;
        }
      }
    }

    return placed;
  };

  let rawPlaced = tryPack(binSize);
  let guard = 0;
  while (rawPlaced === null && guard < 24) {
    binSize *= 1.15;
    rawPlaced = tryPack(binSize);
    guard += 1;
  }

  if (rawPlaced === null) {
    // Unlikely fallback: simple vertical shelf
    const maxW = sorted.reduce((m, r) => Math.max(m, r.width), 0);
    const totalH = sorted.reduce((acc, r) => acc + r.height + pad, pad);
    binSize = Math.max(maxW + pad * 2, totalH);
    let cy = pad;
    rawPlaced = sorted.map((r) => {
      const entry = { id: r.id, x: pad, y: cy, width: r.width, height: r.height };
      cy += r.height + pad;
      return entry;
    });
  }

  let usedArea = 0;
  const invSize = 1 / binSize;
  const placements: PackedUvRect[] = rawPlaced.map((p) => {
    usedArea += p.width * p.height;
    return {
      id: p.id,
      uOffset: p.x * invSize,
      vOffset: p.y * invSize,
      uScale: p.width * invSize,
      vScale: p.height * invSize,
      x: p.x,
      y: p.y,
      width: p.width,
      height: p.height,
    };
  });

  return {
    placements,
    atlasSize: binSize,
    occupancy: usedArea / (binSize * binSize),
  };
}

/**
 * Remaps `[0, 1]^2` UV coordinates in-place into a packed atlas rectangle.
 */
export function remapUvsIntoRect(uvs: Float32Array, rect: PackedUvRect): void {
  for (let i = 0; i + 1 < uvs.length; i += 2) {
    const u = Math.min(1, Math.max(0, uvs[i]));
    const v = Math.min(1, Math.max(0, uvs[i + 1]));
    uvs[i] = rect.uOffset + u * rect.uScale;
    uvs[i + 1] = rect.vOffset + v * rect.vScale;
  }
}
