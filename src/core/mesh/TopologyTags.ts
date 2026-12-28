/**
 * Pure zero-dependency deterministic SHA-256 hashing for quad topology
 * and semantic tags. TopologyHash and TagsHash are strictly independent
 * so retagging never alters topologyHash.
 */

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

const SHA256_INIT = new Uint32Array([
  0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
  0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
]);

function rotr32(x: number, n: number): number {
  return (x >>> n) | (x << (32 - n));
}

export function sha256Hex(bytes: Uint8Array): string {
  const byteLen = bytes.length;
  const totalLen = Math.ceil((byteLen + 9) / 64) * 64;
  const padded = new Uint8Array(totalLen);
  padded.set(bytes, 0);
  padded[byteLen] = 0x80;

  // 64-bit big-endian bit length
  const bitLenHi = Math.floor(byteLen / 0x20000000); // byteLen * 8 >>> 32
  const bitLenLo = (byteLen << 3) >>> 0;
  const dv = new DataView(padded.buffer);
  dv.setUint32(totalLen - 8, bitLenHi, false);
  dv.setUint32(totalLen - 4, bitLenLo, false);

  const h = new Uint32Array(SHA256_INIT);
  const w = new Uint32Array(64);

  for (let offset = 0; offset < totalLen; offset += 64) {
    for (let i = 0; i < 16; i++) {
      w[i] = dv.getUint32(offset + i * 4, false);
    }
    for (let i = 16; i < 64; i++) {
      const s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >>> 3);
      const s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }

    let a = h[0];
    let b = h[1];
    let c = h[2];
    let d = h[3];
    let e = h[4];
    let f = h[5];
    let g = h[6];
    let hh = h[7];

    for (let i = 0; i < 64; i++) {
      const S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
      const ch = (e & f) ^ (~e & g);
      const temp1 = (hh + S1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;

      hh = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }

    h[0] = (h[0] + a) >>> 0;
    h[1] = (h[1] + b) >>> 0;
    h[2] = (h[2] + c) >>> 0;
    h[3] = (h[3] + d) >>> 0;
    h[4] = (h[4] + e) >>> 0;
    h[5] = (h[5] + f) >>> 0;
    h[6] = (h[6] + g) >>> 0;
    h[7] = (h[7] + hh) >>> 0;
  }

  let hex = '';
  for (let i = 0; i < 8; i++) {
    hex += h[i].toString(16).padStart(8, '0');
  }
  return hex;
}

/**
 * Deterministic topology hash computed strictly from vertex count and quad
 * corner connectivity. Independent of positions, UVs, and semantic tags.
 */
export function computeTopologyHash(vertCount: number, quads: Uint32Array): string {
  // 8-byte header ("TOPO_V1\0") + vertCount(4) + quads.length(4) + quads(4 * N)
  const totalBytes = 16 + quads.length * 4;
  const buf = new Uint8Array(totalBytes);
  // Domain tag "TOPO_V1\0"
  buf[0] = 0x54; buf[1] = 0x4f; buf[2] = 0x50; buf[3] = 0x4f;
  buf[4] = 0x5f; buf[5] = 0x56; buf[6] = 0x31; buf[7] = 0x00;

  const dv = new DataView(buf.buffer);
  dv.setUint32(8, vertCount >>> 0, true);
  dv.setUint32(12, quads.length >>> 0, true);
  let off = 16;
  for (let i = 0; i < quads.length; i++) {
    dv.setUint32(off, quads[i] >>> 0, true);
    off += 4;
  }

  return `sha256:${sha256Hex(buf)}`;
}

/**
 * Deterministic tags hash computed strictly from semantic zones, flags,
 * material slots, and creases. Independent of quad connectivity.
 */
export function computeTagsHash(
  vertZone: Uint8Array,
  vertFlags: Uint8Array,
  faceZone: Uint8Array,
  faceMaterial: Uint8Array,
  heCrease: Float32Array,
  heFlags: Uint8Array,
): string {
  // 8-byte tag + 6 length prefixes (24 bytes) + arrays
  const totalBytes =
    8 +
    24 +
    vertZone.length +
    vertFlags.length +
    faceZone.length +
    faceMaterial.length +
    heCrease.length * 4 +
    heFlags.length;

  const buf = new Uint8Array(totalBytes);
  // Domain tag "TAGS_V1\0"
  buf[0] = 0x54; buf[1] = 0x41; buf[2] = 0x47; buf[3] = 0x53;
  buf[4] = 0x5f; buf[5] = 0x56; buf[6] = 0x31; buf[7] = 0x00;

  const dv = new DataView(buf.buffer);
  let off = 8;

  const writeU8Array = (arr: Uint8Array): void => {
    dv.setUint32(off, arr.length >>> 0, true);
    off += 4;
    buf.set(arr, off);
    off += arr.length;
  };

  writeU8Array(vertZone);
  writeU8Array(vertFlags);
  writeU8Array(faceZone);
  writeU8Array(faceMaterial);

  dv.setUint32(off, heCrease.length >>> 0, true);
  off += 4;
  for (let i = 0; i < heCrease.length; i++) {
    // Normalize -0 to +0 for strict determinism
    const v = heCrease[i] === 0 ? 0 : Math.fround(heCrease[i]);
    dv.setFloat32(off, v, true);
    off += 4;
  }

  writeU8Array(heFlags);

  return `sha256:${sha256Hex(buf)}`;
}
