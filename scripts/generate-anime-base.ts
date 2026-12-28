import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildAnimeBaseArchetype } from '../src/core/archetypes/AnimeBaseBuilder.ts';
import { loadArchetype } from '../src/core/archetypes/ArchetypeLoader.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);
const repoRoot = resolve(__dirname, '..');
const outDir = resolve(repoRoot, 'assets', 'archetypes', 'anime_base_v1', '1.0.0');

const t0 = performance.now();
const { manifest, binary } = buildAnimeBaseArchetype();
const buildMs = performance.now() - t0;

const t1 = performance.now();
const bundle = loadArchetype(manifest, binary, { validateInvariants: true });
const loadMs = performance.now() - t1;

let minY = Infinity;
let maxY = -Infinity;
for (let v = 0; v < bundle.mesh.vertCount; v++) {
  const y = bundle.mesh.pos[v * 3 + 1]!;
  if (y < minY) minY = y;
  if (y > maxY) maxY = y;
}

mkdirSync(outDir, { recursive: true });
writeFileSync(resolve(outDir, 'archetype.arch.json'), JSON.stringify(manifest, null, 2) + '\n', 'utf8');
writeFileSync(resolve(outDir, 'archetype.arch.bin'), new Uint8Array(binary));

console.log(`Generated anime_base_v1@1.0.0 -> ${outDir}`);
console.log(`  verts: ${manifest.vertCount}, quads: ${manifest.faceCount}, tris: ${manifest.faceCount * 2}`);
console.log(`  joints: ${manifest.joints.length}, morphs: ${manifest.morphNames.length}`);
console.log(`  height: ${(maxY - minY).toFixed(4)}m (minY=${minY.toFixed(4)}, maxY=${maxY.toFixed(4)})`);
console.log(`  topologyHash: ${manifest.topologyHash}, tagsHash: ${manifest.tagsHash}`);
console.log(`  binarySize: ${(binary.byteLength / 1024).toFixed(1)} KB`);
console.log(`  buildMs: ${buildMs.toFixed(1)}ms, load+validateMs: ${loadMs.toFixed(1)}ms`);
