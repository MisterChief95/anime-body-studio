# Technical Design Document (v3 — Final): Anime Body Studio

> **Design Philosophy:** Build a **strictly structured, all-quad, game-ready anime character creation engine**—not a clay/triangle sculpting app. All geometry, rigging, hair, and clothing passes live in a zero-dependency, data-oriented TypeScript `src/core/` engine running inside a **Web Worker** (16 ms slider budget, ~1:1 portable to Rust, C++, or C#), while Three.js (`WebGPURenderer` + TSL) and **Svelte 5** serve strictly as a thin viewport and UI shell.

---

## 1. Executive Summary & Target Specifications

| Dimension | Specification |
| :--- | :--- |
| **Primary Target** | Modern stylized anime games: **15k–45k triangles total** (**Body: 6k–14k tris**, Hair: 6k–15k tris, Clothing: 5k–16k tris) |
| **Export Formats** | **glTF 2.0 (`.glb`)** + **VRM 1.0 (`.vrm`)** (basic humanoid/expressions/MToon in M2; `VRMC_springBone` + `VRMC_node_constraint` twist roll drivers in M7) + **all-quad `.obj`** for DCC editing |
| **Archetype Format** | Custom binary+JSON archetype bundle (`.arch.json` + `.arch.bin`) exported directly from Blender via `tools/blender/export_archetype.py`: quads, corner UVs (`heUv`), 4-bone weights, joints + IBMs, tags, creases, morphs, and separate `topologyHash` & `tagsHash` |
| **Bind Pose Policy** | Author in A-pose (better shoulders) or T-pose; bake A→T on VRM export (VRM 1.0 requires T-pose). Always bake all proportion scales into rest vertex positions, joint positions, and inverse bind matrices so exported bones carry strictly unit scale `[1, 1, 1]` |
| **Core Portability** | Strict data-oriented `src/core/` inside a **Web Worker** (2–3 recycled transferable buffers + latest-message coalescing): zero npm deps, zero Three.js/DOM imports, `Math.fround` thresholds, golden recipe-to-mesh fixtures |
| **Viewport & UI Stack** | Vite + TypeScript + Three.js `WebGPURenderer` (auto WebGL2 fallback) + TSL (`three/tsl`) + thin **Svelte 5** UI shell |
| **Project Format** | Portable, versioned JSON recipe pinned to `archetype.version`, `topologyHash`, and `tagsHash` + drag-coalesced undo/redo command stack |
| **Topology Strategy** | **Fixed denser quad base mesh validated first** (with optional uniform Catmull-Clark SubD); optional stateless topology-first `TopologyRefine` only if extreme stretch tests prove it necessary |

---

## 2. High-Level System Architecture

```mermaid
flowchart TD
    UI["Svelte 5 UI Layer (Stateless Panels, 1 Undo / Drag)"] -->|"Dispatches Commands"| CMD["Command Stack & Pinned JSON Recipe"]
    VP["Main Thread: Three.js WebGPU + TSL"] -->|"Recycled Buffers + Ray / Drag"| CMD
    CMD -->|"Coalesced Latest State"| WK["Web Worker: src/core/ (16ms Budget, 2-3 Buffer Pool)"]

    subgraph CoreEngine["src/core/ (Zero Deps, Portable SoA Engine)"]
        WK --> S1["1. Load Pinned .arch Base Archetype + Tags"]
        S1 --> S2["2. Topology Stage (Fixed Cage or Stateless Split Counts)"]
        S2 --> S3["3. Proportions (Affine Segment Scales + Rigid Joint Retarget -> Scale-Free Bake)"]
        S3 --> S4["4. Anatomy Profiles (Face, Limbs, Bust) + Per-Vertex Sculpt"]
        S4 --> S5["5. Hair & Clothing Passes (M3 / M5 / M6)"]
        S5 --> S6["6. Face Morph Adaptation + Optional SubD + Tangent-Space Outline Normals"]
        S6 --> S7["7. Shared RenderVertexTable Split + Deterministic Triangulation"]
    end

    S7 -->|"Transferable Recycled RenderSnapshot"| VP
    S7 -->|"Game-Ready .glb / .vrm / Quad .obj"| EXP["Exporters (GltfPacker / VrmPacker / QuadObj)"]
```

### Module Layout

```text
anime-body-studio/
├── AGENTS.md
├── docs/
│   └── ARCHITECTURE.md
├── assets/
│   └── archetypes/
│       └── placeholder_v1/
│           └── 1.0.0/             # Archived immutable releases (never overwrite; needed for migration)
│               ├── archetype.arch.json
│               └── archetype.arch.bin
├── src/
│   ├── core/                      # 0 npm dependencies, 0 DOM/WebGPU/Three.js imports
│   │   ├── types.ts               # Shared SoA structs, enums, recipe, worker protocol
│   │   ├── math/
│   │   │   ├── vec.ts             # Packed Vec2/Vec3/Vec4 ops + Math.fround guards
│   │   │   ├── mat4.ts            # Column-major 4x4 affine/transform matrices
│   │   │   └── dualquat.ts        # Quaternion + Dual Quaternion helpers (rigid transforms only)
│   │   ├── mesh/
│   │   │   ├── QuadMesh.ts        # Implicit-slot arena all-quad half-edge mesh
│   │   │   ├── TopologyTags.ts    # Semantic zones, creases, separate topologyHash & tagsHash
│   │   │   ├── Normals.ts         # Shading normals, face-normal transfer, tangent-space oct outline normals
│   │   │   ├── Triangulate.ts     # Deterministic mirror-consistent quad triangulation
│   │   │   ├── RenderVertexTable.ts # Shared renderVert -> { meshVert, heIndex } seam-splitting map
│   │   │   ├── LimbAnatomy.ts     # M4: Directional anatomical shaft profiles
│   │   │   ├── Symmetry.ts        # M4: Per-layer mirror rules, centerline clamp, mirrorBaseHe mirroring
│   │   │   ├── SculptField.ts     # M4: Per-vertex local displacements (grids only if TopologyRefine/SubD)
│   │   │   ├── Subdiv.ts          # M4: Catmull-Clark with creases
│   │   │   └── TopologyRefine.ts  # M4 (gated): Stateless topology-first split counts
│   │   ├── archetypes/
│   │   │   ├── ArchetypeFormat.ts # .arch.json + .arch.bin schema, binary reader/writer
│   │   │   ├── ArchetypeLoader.ts # Loads .arch into QuadMesh + Skeleton + validates invariants
│   │   │   └── PlaceholderBuilder.ts # Builds crude skinned, tagged, symmetric quad placeholder
│   │   ├── rig/
│   │   │   ├── Skeleton.ts        # Separated affine scale + rigid joint retarget -> scale-free bake + A->T bake
│   │   │   ├── Skinning.ts        # LBS (default game preview) + DQS toggle + test animation pose evaluator
│   │   │   ├── IK.ts              # M4: Analytical 2-Bone IK + Eye Aim
│   │   │   └── RigProfile.ts      # M4/M7: Export rig synthesis (twist, spine, eyes/jaw, bust/glute/thigh/hair/skirt)
│   │   ├── face/                  # M2: Adjustable eye pivots, eyelids/lashes/brows/mouth, tangent-space morphs
│   │   ├── hair/                  # M3/M6: Scalp cap -> flow dome, spline strands, braids/buns
│   │   ├── clothing/              # M5: Body-offset fitted shells, lofted skirts/pleats, layer order, occlusion cull
│   │   ├── io/
│   │   │   ├── RecipeSchema.ts    # Versioned JSON recipe + drag-coalesced undo/redo command stack
│   │   │   ├── GltfPacker.ts      # Pure binary glTF 2.0 (.glb) writer + extras.controlRigMeta
│   │   │   ├── VrmPacker.ts       # M2 (basic) / M7 (springBone + node_constraint) VRM 1.0 writer
│   │   │   └── QuadObjExporter.ts # M7: Lossless all-quad .obj exporter
│   │   └── pipeline/
│   │       ├── CharacterStack.ts  # Deterministic stage evaluator + dirty-stage caching
│   │       └── CoreWorker.ts      # Web Worker with 2-3 recycled buffer pool + latest-slider coalescing
│   ├── renderer/                  # Thin Three.js WebGPU + TSL adapter
│   │   ├── WebGPUViewport.ts      # WebGPURenderer (auto WebGL2 fallback), orbit camera, lighting
│   │   ├── MeshBridge.ts          # Uploads RenderSnapshot -> BufferGeometry & recycles buffers to worker
│   │   └── shaders/
│   │       └── AnimeToonTSL.ts    # Cel shading, shadow tint, tangent-space TEXCOORD_1/2 outline, V-flip diagnostic
│   └── ui/                        # Thin Svelte 5 shell
└── tools/
    └── blender/
        ├── export_archetype.py    # M1: Exports Blender quads, corner UVs, weights, joints, tags, morphs -> .arch
        └── build_control_rig.py   # M7: Standalone Rigify-free Blender Control Rig builder
```

---

## 3. Core Geometry Foundation & Custom Archetype Format

### 3.1 Custom Archetype Format (`.arch.json` + `.arch.bin`)

Neither `.obj` (loses skin weights/morphs) nor `.glb` (destroys quads via triangulation) can carry a rigged quad base mesh. `tools/blender/export_archetype.py` writes a compact two-file bundle stored under `assets/archetypes/<id>/<version>/`:

* **`archetype.arch.json`:** Version metadata (`id`, `version`, `bindPose: "a_pose" | "t_pose"`, `topologyHash`, `tagsHash`), `eyePivotOffset: [x, y, z]`, joint hierarchy (names, parent indices, rest local/world transforms, inverse bind matrices, optional A→T delta rotations), morph target names, semantic zone legend, and byte offsets into `.arch.bin`.
* **`archetype.arch.bin`:** Tightly packed little-endian TypedArrays:
  * `positions` (`Float32Array`, `vertCount * 3`)
  * `quads` (`Uint32Array`, `faceCount * 4` — CCW vertex indices)
  * `cornerUvs` (`Float32Array`, `faceCount * 4 * 2` — seam-safe corner UVs)
  * `boneIndices` (`Uint16Array`, `vertCount * 4`) + `boneWeights` (`Float32Array`, `vertCount * 4`)
  * `vertZone` (`Uint8Array`), `vertFlags` (`Uint8Array`), `faceZone` (`Uint8Array`), `faceMaterial` (`Uint8Array`)
  * `heCrease` (`Float32Array`, `faceCount * 4`), `heFlags` (`Uint8Array`, `faceCount * 4`)
  * `outlineWidth` (`Float32Array`, `vertCount`), `faceNormalBlend` (`Float32Array`, `vertCount`)
  * `morphDeltas` (`Float32Array` per morph target, `vertCount * 3`)

### 3.2 Implicit-Slot All-Quad Half-Edge `QuadMesh`

Packing the 4 half-edges of quad $f$ at $[4f, 4f+3]$ gives $O(1)$ bit-op navigation with zero `next`/`prev`/`face` arrays:
```ts
const faceOf = (he: number): number => he >>> 2;
const slotOf = (he: number): number => he & 3;
const nextHe = (he: number): number => (he & ~3) | ((he + 1) & 3);
const prevHe = (he: number): number => (he & ~3) | ((he + 3) & 3);
const oppHe  = (he: number): number => (he & ~3) | ((he + 2) & 3);
```
* **Open & Closed Ring Walks:** Walk forward via `heTwin[oppHe(cur)]`; on hitting `-1`, walk backward from `heTwin[startHe]` so open strips traverse completely.
* **`vertHe[v]`:** Stores one outgoing half-edge per vertex (preferring a boundary half-edge on borders) for $O(\text{valence})$ 1-ring traversal.
* **Per-Half-Edge UVs (`heUv`):** Seam-safe corner UVs (`faceCount * 4 * 2`).
* **Unambiguous Symmetry Sentinels:**
  * `mirrorVert[v] === v` strictly for `CENTERLINE` (`x = 0`).
  * `mirrorVert[v] === -1` strictly for unmatched/asymmetric.
  * `mirrorBaseHe[h]` maps every base half-edge to its exact reflected half-edge. Because reflection reverses winding, the **mandatory base-cage invariant** is:
    ```ts
    heVert[mirrorBaseHe[h]] === mirrorVert[heVert[nextHe(h)]]
    ```
* **Separate Hashes & Archetype Archive:** `topologyHash` hashes only quad connectivity (`quads` + `vertCount`), while `tagsHash` hashes semantic zones, creases, and flags—so retagging a zone never triggers geometric surface migration. Every released archetype stays archived under `assets/archetypes/<id>/<version>/`.

### 3.3 Shared Vertex-Splitting Step (`RenderVertexTable`)

GPUs and glTF require one UV/normal per vertex, whereas `QuadMesh` stores `heUv` per corner. Whenever topology changes, `buildRenderVertexTable(mesh)` groups incident corners of each `meshVert` by quantized `(u, v)` (and hard-crease splits) to emit:
* `renderVertCount`
* `renderToMeshVert: Uint32Array` (`renderVert -> meshVert`)
* `renderToHe: Uint32Array` (`renderVert -> representative half-edge`)
* `heToRenderVert: Uint32Array` (`halfEdge -> renderVert`)

This single table is shared identically by the WebGPU viewport, morph target evaluation, `GltfPacker`, and `VrmPacker`.

---

## 4. Bind Pose, Skeleton Proportions, Skinning & Worker Protocol

### 4.1 Bind Pose & Scale-Free Export Bake
* **Bind Pose:** Archetypes may be authored in **A-pose** (cleaner shoulders) or **T-pose**. For **VRM 1.0** export (which mandates T-pose), an explicit deterministic A→T pose-bake pass transforms rest vertices and joints into T-pose and recomputes inverse bind matrices.
* **Separated Scale & Scale-Free Bake:** Because unit dual quaternions cannot represent non-uniform scale, proportion sliders (height, leg length, shoulder width, hip width, head scale) apply **blended bone-local affine segment scaling** and rigid joint-position offsets directly to rest vertex positions and joint rest positions, then **recompute all inverse bind matrices with strictly unit `[1, 1, 1]` scale** on every exported bone!
* **LBS Default in Pose Test:** Live Pose Test defaults to **Linear Blend Skinning (LBS)**—matching Unity/Unreal/Godot's default glTF skinning so artists catch real in-game shoulder/elbow/hip collapse—with an LBS/DQS comparison toggle and analytical 2-Bone IK + Eye Aim (M4).

### 4.2 Web Worker Buffer Recycling & Undo Coalescing
* **Buffer Pool (2–3 Slots):** Because `postMessage(..., [buf])` detaches the `ArrayBuffer` from the worker, `CoreWorker` maintains a small pool of reusable `RenderSnapshot` buffers; once `MeshBridge` uploads to the GPU (or drops an old frame), it transfers the buffer back to the worker.
* **Latest-Message Coalescing:** If multiple slider updates arrive while the worker is evaluating a frame, intermediate states are discarded so only the newest slider state runs next (maintaining the `< 16 ms` budget).
* **Drag-Coalesced Undo:** The UI emits live preview updates during pointer-drag and commits **exactly one undo command on pointer-up** (capturing before/after recipe state).

---

## 5. Outline Normals, glTF 2.0 & VRM 1.0 Export Contract

> **Tangent-Space Rule & glTF `COLOR_0` Fix:**
> 1. Smoothed averaged outline normals are encoded in **tangent space** (octahedral 2D `(octX, octY)` mapped to `[0, 1]`) so they **rotate accurately with the skinned mesh** during skeletal animation. (Object-space normals stored in a `TEXCOORD` stay frozen when bones rotate.)
> 2. Standard glTF 2.0 multiplies `COLOR_0` into `baseColor`, so outline data lives in **`TEXCOORD_1`** (`octX, octY`) and **`TEXCOORD_2`** (`outlineWidth, aoBias`) by default (`COLOR_0` is strictly an opt-in custom shader preset).
> 3. **V-Flip Gate Check:** Because some engines/importers flip UV `V` (`1 - v`), the M1 exit gate explicitly verifies `octY` decoding round-trip polarity and provides a single `flipOutlineV` export/shader flag if an importer flips `TEXCOORD_1.y`.

* **Deterministic Mirror-Consistent Triangulation:** Each quad splits along a deterministic diagonal mirrored across `mirrorBaseHe` (preferring shortest / least-creased diagonal).
* **Dual Primary Exports + Quad DCC:**
  * **glTF 2.0 (`.glb`):** Scale-free deform skeleton, `TEXCOORD_1/2` tangent-space outline data, `TARGETS` morphs, and `extras.controlRigMeta`.
  * **VRM 1.0 (`.vrm`):** Basic humanoid + expressions + `VRMC_materials_mtoon` added at the end of **Milestone 2**; `VRMC_springBone` (bust, buttocks `Glute_L/R`, thigh soft-tissue `ThighSoft_L/R`, hair, skirts) + `VRMC_node_constraint` roll constraints (runtime twist bone drivers) added in **Milestone 7**.
  * **Quad `.obj` (M7):** Lossless all-quad DCC export.

---

## 6. Anatomy, Face, Hair, Clothing & Sculpting Specifications (M2–M7)

* **Face & Expressions (M2):** `FACE_LOCKED` stable mask, eyelids/lashes/brows/mouth interior (teeth/tongue), single `eyePivotOffset: [x, y, z]` positioned behind the shallow anime iris disc, base expression morph set (`blinkL/R`, `happy`, `angry`, `sad`, `relaxed`, `surprised`, `aa/ih/ou/ee/oh`) adapted via tangent-space delta transfer, and recipe `materials` color/shadow-ramp palette.
* **Basic Hair (M3) & Advanced Hair (M6):** Head-bound scalp cap + Bishop-frame 3D spline strands (V-fold/diamond/crescent/beveled profiles, blunt quad or triangulated anime tips) in M3; pulled-back flow-field scalp dome (hairline spline + `0..N` ponytail/twintail attractors → UV flow & tension ridges), procedural interlocking chevron-lobe quad braids, lofted buns/ponytails, and clustered hair bone chains in M6.
* **Body Anatomy, Symmetry & Sculpting (M4):**
  * Protected `JOINT_CLUSTER` hinges (elbows, knees, shoulders, wrists, ankles) + directional `SHAFT_ZONE` profiles (calf gastroc/Achilles/shin, forearm brachioradialis/wrist flatness/olecranon, upper arm deltoid/bicep/tricep, thigh quad/hamstring/inner clamp) + pole-free concentric bust dome with underbust crease.
  * **Fixed-Mesh Per-Vertex Sculpting First:** On a fixed mesh, vertices sit only at quad corners—so M4 stores **per-vertex local displacements** (avoiding 21 unused texels per $5 \times 5$ grid). Multi-texel canonical-owner grids are introduced *only* if `TopologyRefine` or post-SubD sculpting is enabled, converting texels to pre-sculpt object space before cross-face interpolation!
  * Per-layer Mirror Toggle (`Body`, `Face`, `Hair`, `Clothing`), centerline $x = 0$ single-application clamp, pose-safe `mirrorBaseHe` mirroring, `Symmetrize L↔R`.
  * **Fixed-Mesh Validation Gate:** Stress-test extreme proportions/bust/calves on the fixed base mesh; build stateless topology-first `TopologyRefine` only if silhouettes prove it necessary.
* **Clothing (M5):** Body-surface offset shells (`FittedShells`) for shirts/sleeves/pants/socks inheriting topology & weights + spline-guided `GarmentLofter` for skirts/flares/pleats/ruffles + explicit `layerIndex` stack + opening-margin-safe `OcclusionCuller` (Baked Outfit & Modular Body modes) + Skyline UV atlas repack.
* **Rig Tooling & Full VRM Physics (M7):** `RigProfile` synthesis (elbow-locked forearm twist + `VRMC_node_constraint` roll drivers, variable spine/neck, bust/buttocks/thigh/hair/skirt `VRMC_springBone` chains, root/IK helpers), `QuadObjExporter`, and standalone Rigify-free `tools/blender/build_control_rig.py`.

---

## 7. Phased Roadmap (De-Risked Execution Order)

* **Milestone 0 — Base Mesh Asset (Parallel Track):** Model, UV, weight, and tag the production anime base quad mesh in Blender (Body budget: **6k–14k tris**) exported via `export_archetype.py`. Unblocked immediately by a crude skinned, tagged, symmetric quad placeholder archetype in `assets/archetypes/placeholder_v1/1.0.0/`.
* **Milestone 1 — Vertical Slice (Start Here):**
  1. Custom `.arch` format + `tools/blender/export_archetype.py` + checked-in crude skinned, tagged, symmetric quad placeholder.
  2. `src/core/math/`, `QuadMesh`, `ArchetypeLoader`, `RenderVertexTable`, `Normals` (tangent-space oct outlines), `Triangulate`, and strict Vitest invariant suite (including `heVert[mirrorBaseHe[h]] === mirrorVert[heVert[nextHe(h)]]`).
  3. Pure binary `GltfPacker` (`.glb`, scale-free baked skeleton, `TEXCOORD_1/2` outlines) + glTF structural/animation round-trip validation & `octY` V-flip check.
  4. `CoreWorker` (2–3 recycled buffer pool + latest-message coalescing), 5 proportion sliders (height, leg length, shoulder width, hip width, head scale), drag-coalesced undo/redo, JSON recipe save/load, Three.js WebGPU/TSL toon+outline viewport, and thin Svelte 5 UI.
* **Milestone 2 — Face, Eyes, Expressions, Palettes & Basic VRM 1.0:** Face shape controls, adjustable behind-iris `eyePivotOffset`, eyelids/lashes/brows/mouth interior, tangent-space expression morphs, material color/ramp editor, and basic **VRM 1.0** export (`VRMC_vrm` + expressions + MToon) for immediate viewer validation.
* **Milestone 3 — Basic Hair:** Scalp cap + Bishop-frame 3D spline strands with blunt/triangulated tips.
* **Milestone 4 — Body Anatomy, Pose Test, Per-Vertex Sculpt & Fixed-Mesh Validation Gate:** `LimbAnatomy`, bust controls, LBS/DQS Live Pose Test + 2-Bone IK, per-vertex mirrored sculpting, and fixed-mesh silhouette gate (stateless `TopologyRefine` only if needed).
* **Milestone 5 — Clothing Engine:** Fitted body-offset shells + lofted skirts/pleats + `layerIndex` + occlusion culling & UV repacking.
* **Milestone 6 — Advanced Hair:** Flow-field pulled-back scalp dome (ponytails/twintails), interlocking quad braids, lofted buns/ponytails, clustered hair bone chains.
* **Milestone 7 — Rig Tooling & Full VRM Physics:** Full `RigProfile` (bust/buttocks/thigh/hair/skirt `VRMC_springBone` + `VRMC_node_constraint` twist drivers), `QuadObjExporter`, and standalone `tools/blender/build_control_rig.py`.
