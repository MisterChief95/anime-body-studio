import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildPlaceholderArchetype } from '../src/core/archetypes/PlaceholderBuilder.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);
const repoRoot = resolve(__dirname, '..');

const { manifest, binary } = buildPlaceholderArchetype();
const outDir = resolve(repoRoot, 'assets', 'archetypes', manifest.id, manifest.version);
mkdirSync(outDir, { recursive: true });

const jsonPath = resolve(outDir, 'archetype.arch.json');
const binPath = resolve(outDir, 'archetype.arch.bin');

writeFileSync(jsonPath, `${JSON.stringify(manifest, null, 2)}\n`, 'utf8');
writeFileSync(binPath, Buffer.from(binary));

console.log(
  `Generated ${manifest.id}@${manifest.version}: ` +
    `${manifest.vertCount} verts, ${manifest.faceCount} quads, ` +
    `${manifest.joints.length} joints, ${manifest.morphNames.length} morphs ` +
    `(${binary.byteLength} bytes)\n` +
    `  topologyHash: ${manifest.topologyHash}\n` +
    `  tagsHash:     ${manifest.tagsHash}\n` +
    `  -> ${jsonPath}\n` +
    `  -> ${binPath}`,
);
