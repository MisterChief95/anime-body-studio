# AGENTS.md

Compact engineering guide for **Anime Body Studio**. Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete system design, data layouts, and milestone specifications.

## Architecture Boundaries
- **`src/core/`** — Strict data-oriented geometry, rig, and export engine running in a Web Worker.
  - **Zero npm dependencies, zero Three.js imports, zero DOM/window APIs.**
  - Use **erasable TypeScript** (`import type`, explicit `.ts` relative extensions, `as const` objects instead of `enum`, no constructor parameter properties) so `src/core/` executes natively under Node 22 (`node --test`) as well as Vite/TypeScript.
  - Use flat TypedArrays (`Float32Array`, `Uint32Array`, `Int32Array`, `Uint16Array`, `Uint8Array`), integer handles, pure functions, and `Math.fround()` on discrete thresholds for 32-bit Rust/C++/C# portability.
  - Shared cross-module contracts live in `src/core/types.ts`.
- **`src/renderer/`** — Thin Three.js `WebGPURenderer` (auto WebGL2 fallback) + TSL adapter. Uploads `RenderSnapshot` buffers from `CoreWorker` and recycles transferred `ArrayBuffer`s back to the worker pool.
- **`src/ui/`** — Thin stateless Svelte 5 panels dispatching recipe commands (one undo entry per slider drag).
- **`tools/blender/`** — Standalone Blender Python exporters/rig builders (`export_archetype.py`, `build_control_rig.py`).
- **`assets/archetypes/<id>/<version>/`** — Immutable versioned base archetypes (never overwrite released versions; migration projects from old surfaces).

## Critical Geometry & Export Invariants (Must Pass in `pnpm test`)
1. **All-Quad Manifold Integrity:** `heTwin[heTwin[h]] === h` for all interior half-edges; `vertHe[v]` points to a valid outgoing half-edge.
2. **Winding-Reversed Symmetry:** Reflection reverses winding, so every base half-edge must satisfy:
   `heVert[mirrorBaseHe[h]] === mirrorVert[heVert[nextHe(h)]]`
   and `mirrorVert[v] === v` strictly for centerline (`x = 0`), `-1` strictly for unmatched/asymmetric.
3. **Seam-Safe Vertex Splitting:** UVs live per half-edge (`heUv`). Build one shared `RenderVertexTable` (`renderVert -> { meshVert, heIndex }`) per topology change and reuse it identically across viewport, morphs, `.glb`, and `.vrm`.
4. **Separate Hashes:** Compute `topologyHash` (quad connectivity) and `tagsHash` (zone/crease tags) independently.
5. **Scale-Free Baked Export:** Bake all proportion scales into rest vertex positions, joint positions, and inverse bind matrices so exported skeleton nodes carry strictly unit scale `[1, 1, 1]`.
6. **Tangent-Space Outlines & glTF Compliance:** Pack smoothed outline normals in **tangent space** (oct-encoded in `TEXCOORD_1`) and width in `TEXCOORD_2.x`; never emit `COLOR_0` by default (glTF multiplies `COLOR_0` into base color). Verify V-axis polarity (`octY`) on round-trip.

## Commands & Workflow
- **Package manager:** Prefer **`pnpm`** over `npm` (`pnpm install`).
- **Tests:** `pnpm test` (`node --test tests/*.test.ts` using `node:test` + `node:assert/strict` — zero external deps!)
- **Typecheck (when node_modules installed):** `pnpm typecheck`
- **Build (when node_modules installed):** `pnpm build`
- **Dev server (when node_modules installed):** `pnpm dev`
- Work in clean feature branches / git worktrees, keep commits focused, and ensure `pnpm test` passes before merging into `main`.
