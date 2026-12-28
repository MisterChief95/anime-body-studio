/**
 * Shared data-oriented contracts for src/core/, src/renderer/, and src/ui/.
 * Zero external dependencies — maps ~1:1 to Rust/C++/C# structs & flat buffers.
 */

export const ZoneId = {
  Body: 0,
  FaceMask: 1,
  Eyes: 2,
  Neck: 3,
  Head: 4,
  Torso: 5,
  BustL: 6,
  BustR: 7,
  ShoulderL: 8,
  ShoulderR: 9,
  UpperArmL: 10,
  UpperArmR: 11,
  ElbowL: 12,
  ElbowR: 13,
  ForearmL: 14,
  ForearmR: 15,
  WristL: 16,
  WristR: 17,
  HandL: 18,
  HandR: 19,
  Pelvis: 20,
  UpperLegL: 21,
  UpperLegR: 22,
  KneeL: 23,
  KneeR: 24,
  LowerLegL: 25,
  LowerLegR: 26,
  AnkleL: 27,
  AnkleR: 28,
  FootL: 29,
  FootR: 30,
} as const;
export type ZoneId = (typeof ZoneId)[keyof typeof ZoneId];

export const MaterialSlot = {
  Face: 0,
  Eyes: 1,
  Body: 2,
  Hair: 3,
  Clothing: 4,
  ClothingSecondary: 5,
  EyeSclera: 6,
  EyeHighlight: 7,
  Lash: 8,
  Brow: 9,
  Lip: 10,
  MouthInterior: 11,
} as const;
export type MaterialSlot = (typeof MaterialSlot)[keyof typeof MaterialSlot];

export const VertFlag = {
  None: 0,
  Centerline: 1 << 0,
  Boundary: 1 << 1,
  FaceLocked: 1 << 2,
  JointCluster: 1 << 3,
} as const;
export type VertFlag = number;

export const HeFlag = {
  None: 0,
  UvSeam: 1 << 0,
  UnderbustCrease: 1 << 1,
  JointCrease: 1 << 2,
} as const;
export type HeFlag = number;

export type BindPose = 'a_pose' | 't_pose';
export type OutlinePackingMode = 'texcoord' | 'color0';
export type SkinningMode = 'lbs' | 'dqs';

export type Vec3Tuple = [number, number, number];
export type QuatTuple = [number, number, number, number];

export interface JointDef {
  name: string;
  parentIndex: number; // -1 for root
  /** Local translation relative to parent in meters (right-handed Y-up, +Z forward) */
  restLocalPos: Vec3Tuple;
  /** Local unit quaternion [x, y, z, w] */
  restLocalRot: QuatTuple;
  /** World rest position in bind pose (derived or authored) */
  restWorldPos: Vec3Tuple;
  /** Column-major 4x4 inverse bind matrix (strictly unit scale) */
  inverseBindMatrix: number[];
  /** Optional local delta rotation [x, y, z, w] to bake A-pose -> T-pose */
  aToTRot?: QuatTuple;
}

export interface MorphTargetDef {
  name: string;
  /** Per-mesh-vertex position deltas (length = vertCount * 3) */
  deltas: Float32Array;
}

/**
 * Implicit-slot arena all-quad half-edge mesh.
 * Half-edges of quad f occupy contiguous indices [4*f, 4*f + 3].
 */
export interface QuadMesh {
  vertCount: number;
  faceCount: number;

  // Per-vertex arrays
  pos: Float32Array;            // vertCount * 3
  normal: Float32Array;         // vertCount * 3
  vertHe: Int32Array;           // vertCount (one outgoing half-edge per vertex; -1 if isolated)

  // Canonical provenance on the immutable Base Quad Cage
  baseFaceId: Uint32Array;      // vertCount (lowest incident base quad)
  baseU: Float32Array;          // vertCount
  baseV: Float32Array;          // vertCount

  // Skinning (4 influences per vertex, normalized)
  boneIndices: Uint16Array;     // vertCount * 4
  boneWeights: Float32Array;    // vertCount * 4

  // Unambiguous symmetry & zone metadata
  // mirrorVert[v] === v  -> strictly CENTERLINE (x = 0)
  // mirrorVert[v] === -1 -> strictly UNMATCHED / ASYMMETRIC
  // mirrorVert[v] >= 0   -> exact X-mirrored partner index
  mirrorVert: Int32Array;       // vertCount
  vertZone: Uint8Array;         // vertCount
  vertFlags: Uint8Array;        // vertCount
  outlineWidth: Float32Array;   // vertCount [0..1]
  faceNormalBlend: Float32Array; // vertCount [0..1]

  // Per-half-edge arrays (length = faceCount * 4, or * 8 for heUv)
  heVert: Uint32Array;          // faceCount * 4 (origin vertex)
  heTwin: Int32Array;           // faceCount * 4 (-1 on boundary)
  heUv: Float32Array;           // faceCount * 4 * 2 (seam-safe corner UVs)
  heCrease: Float32Array;       // faceCount * 4 [0..1]
  heFlags: Uint8Array;          // faceCount * 4

  // Per-face arrays (length = faceCount)
  faceZone: Uint8Array;         // faceCount
  faceMaterial: Uint8Array;     // faceCount
  faceParentBase: Uint32Array;  // faceCount

  // Immutable base-cage half-edge symmetry map (length = baseFaceCount * 4)
  // Must satisfy winding-reversal invariant:
  //   heVert[mirrorBaseHe[h]] === mirrorVert[heVert[nextHe(h)]]
  mirrorBaseHe: Int32Array;
}

/**
 * Shared vertex-splitting table mapping corner-indexed QuadMesh data
 * to flat GPU / glTF / VRM vertex streams.
 */
export interface RenderVertexTable {
  renderVertCount: number;
  /** renderVert -> QuadMesh vertex index */
  renderToMeshVert: Uint32Array;
  /** renderVert -> representative half-edge (for corner UV lookup) */
  renderToHe: Uint32Array;
  /** halfEdge -> renderVert index */
  heToRenderVert: Uint32Array;
}

export interface BinaryBufferSlice {
  byteOffset: number;
  byteLength: number;
  dtype: 'f32' | 'u32' | 'u16' | 'u8' | 'i32';
}

export interface ArchetypeManifest {
  formatVersion: 1;
  id: string;
  version: string;
  bindPose: BindPose;
  topologyHash: string;
  tagsHash: string;
  vertCount: number;
  faceCount: number;
  eyePivotOffset: Vec3Tuple;
  joints: JointDef[];
  morphNames: string[];
  buffers: {
    positions: BinaryBufferSlice;
    quads: BinaryBufferSlice;
    cornerUvs: BinaryBufferSlice;
    boneIndices: BinaryBufferSlice;
    boneWeights: BinaryBufferSlice;
    vertZone: BinaryBufferSlice;
    vertFlags: BinaryBufferSlice;
    faceZone: BinaryBufferSlice;
    faceMaterial: BinaryBufferSlice;
    heCrease: BinaryBufferSlice;
    heFlags: BinaryBufferSlice;
    outlineWidth: BinaryBufferSlice;
    faceNormalBlend: BinaryBufferSlice;
    morphDeltas?: BinaryBufferSlice;
  };
}

export interface ArchetypeBundle {
  manifest: ArchetypeManifest;
  mesh: QuadMesh;
  joints: JointDef[];
  morphs: MorphTargetDef[];
}

export interface ProportionParams {
  /** Global stature multiplier [0.75..1.25], 1.0 = base */
  height: number;
  /** Leg length multiplier [0.75..1.35], 1.0 = base */
  legLength: number;
  /** Shoulder breadth multiplier [0.75..1.30], 1.0 = base */
  shoulderWidth: number;
  /** Hip / pelvis width multiplier [0.75..1.35], 1.0 = base */
  hipWidth: number;
  /** Head scale multiplier [0.80..1.30], 1.0 = base */
  headScale: number;
}

export const STANDARD_EXPRESSION_NAMES = [
  'blinkLeft',
  'blinkRight',
  'happy',
  'angry',
  'sad',
  'relaxed',
  'surprised',
  'aa',
  'ih',
  'ou',
  'ee',
  'oh',
] as const;
export type ExpressionName = (typeof STANDARD_EXPRESSION_NAMES)[number];
export type ExpressionPreviewName = 'none' | 'blink' | ExpressionName;

export interface FaceShapeParams {
  jawWidth: number;       // [-1..1], 0 = neutral
  chinLength: number;     // [-1..1], 0 = neutral
  cheekFullness: number;  // [-1..1], 0 = neutral
  eyeSize: number;        // [-1..1], 0 = neutral
  eyeSpacing: number;     // [-1..1], 0 = neutral
  eyeHeight: number;      // [-1..1], 0 = neutral
  noseBridge: number;     // [-1..1], 0 = neutral
  mouthWidth: number;     // [-1..1], 0 = neutral
}

export interface EyeGazeParams {
  yaw: number;   // degrees [-25..25]
  pitch: number; // degrees [-20..20]
}

export interface ExpressionPreviewState {
  preset: ExpressionPreviewName;
  weight: number; // [0..1]
}

export interface FaceParams {
  shape: FaceShapeParams;
  eyePivotOffset: Vec3Tuple; // behind-iris offset relative to eye centroid [-0.05..0.05]
  eyeGaze: EyeGazeParams;
  expression: ExpressionPreviewState;
}

export const HAIR_PRESETS = [
  'none',
  'short_bob',
  'long_straight',
  'side_swept',
  'spiky',
  'ponytail',
  'twintails',
  'twin_braids',
  'single_braid',
  'twin_buns',
  'high_bun',
] as const;
export type HairPresetId = (typeof HAIR_PRESETS)[number];

export const HAIR_PROFILES = [
  'vfold',
  'diamond',
  'crescent',
  'beveled',
] as const;
export type HairProfileType = (typeof HAIR_PROFILES)[number];

export const HAIR_TIP_MODES = ['blunt', 'pointed'] as const;
export type HairTipMode = (typeof HAIR_TIP_MODES)[number];

export interface HairBoneChainNode {
  name: string;
  worldPos: Vec3Tuple;
  hitRadius: number;
}

export interface HairBoneChainDef {
  chainName: string;
  parentJointName: string;
  stiffness: number;
  dragForce: number;
  gravityPower: number;
  nodes: HairBoneChainNode[];
}

export interface HairParams {
  preset: HairPresetId;
  profile: HairProfileType;
  tipMode: HairTipMode;
  length: number;          // [0.4..2.0], default 1.0
  volume: number;          // [0.5..1.8], default 1.0
  bangsLength: number;     // [0.3..1.6], default 1.0
  strandWidth: number;     // [0.5..1.8], default 1.0
  strandCount: number;     // integer [8..48], default 20
  scalpOffset: number;     // meters [0.002..0.025], default 0.008
  mirrorSymmetry: boolean; // default true
  tieHeight: number;       // [-1..1], default 0.2
  tieSpread: number;       // [0.3..1.6], default 1.0
  braidSegments: number;   // integer [6..24], default 12
  bunSize: number;         // [0.5..1.6], default 1.0
  tensionRidges: number;   // [0..1], default 0.45
}

export const OUTFIT_PRESETS = [
  'none',
  'school_uniform',
  'casual_tee_pants',
  'athletic',
] as const;
export type OutfitPresetId = (typeof OUTFIT_PRESETS)[number];

export const TOP_STYLES = [
  'none',
  'shirt',
  'long_sleeve',
  'cropped_top',
] as const;
export type TopStyle = (typeof TOP_STYLES)[number];

export const BOTTOM_STYLES = [
  'none',
  'pleated_skirt',
  'flare_skirt',
  'pants',
] as const;
export type BottomStyle = (typeof BOTTOM_STYLES)[number];

export const SOCK_STYLES = ['none', 'ankle_socks', 'knee_socks'] as const;
export type SockStyle = (typeof SOCK_STYLES)[number];

export const OCCLUSION_MODES = ['modular_body', 'baked_outfit'] as const;
export type OcclusionMode = (typeof OCCLUSION_MODES)[number];

export interface ClothingParams {
  outfitPreset: OutfitPresetId;
  top: TopStyle;
  bottom: BottomStyle;
  socks: SockStyle;
  occlusionMode: OcclusionMode;
  repackUvAtlas: boolean;
  skirtLength: number;   // [0.20..0.85] m, default 0.36
  skirtFlare: number;    // [0.05..0.55] m, default 0.16
  pleatCount: number;    // integer [0..28], default 16
  pleatDepth: number;    // [0..0.03] m, default 0.014
  fabricOffset: number;  // [0.003..0.020] m, default 0.006
  topColor: string;      // hex, default '#F2F4F8'
  bottomColor: string;   // hex, default '#2F3B5C'
}

export interface MaterialPalette {
  skinBase: string;
  skinShadow: string;
  outlineColor: string;
  eyeColor: string;
  hairColor: string;
  lipColor: string;
  browColor: string;
  rimColor: string;
  shadeShift: number;
  shadeToony: number;
  rimIntensity: number;
  faceNormalTransfer: number;
}

export interface AnatomyParams {
  bustSize: number;         // [-1..1.5], 0 = neutral
  bustLift: number;         // [-1..1], 0 = neutral
  bustSpacing: number;      // [-1..1], 0 = neutral
  underbustCrease: number;  // [0..1], 0.5 = default
  waistTaper: number;       // [-1..1], 0 = neutral
  gluteVolume: number;      // [-1..1], 0 = neutral
  thighFullness: number;    // [-1..1], 0 = neutral
  calfDefinition: number;   // [-1..1], 0 = neutral
  upperArmTone: number;     // [-1..1], 0 = neutral
  forearmTone: number;      // [-1..1], 0 = neutral
}

export interface SymmetrySettings {
  body: boolean;
  face: boolean;
  hair: boolean;
  clothing: boolean;
}

export const SCULPT_BRUSH_MODES = ['inflate', 'grab', 'smooth', 'flatten'] as const;
export type SculptBrushMode = (typeof SCULPT_BRUSH_MODES)[number];
export type SparseSculptDelta = [number, number, number, number]; // [vertIdx, dx, dy, dz]

export interface SculptParams {
  /** Per-vertex local displacements on base quad corners. */
  deltas: SparseSculptDelta[];
}

export interface PoseIkState {
  enabled: boolean;
  handLTarget: Vec3Tuple;
  handRTarget: Vec3Tuple;
  eyeAimEnabled: boolean;
  eyeAimTarget: Vec3Tuple;
}

export interface PosePreviewState {
  enabled: boolean;
  skinningMode: SkinningMode;
  clipName: 'idle' | 'wave' | 'squat';
  timeSec: number;
  ik?: PoseIkState;
}

export interface ExportSettings {
  outlinePacking: OutlinePackingMode;
  flipOutlineV: boolean;
  bakeTPose: boolean;
  embedControlRigMeta: boolean;
  includeSpringBones?: boolean;
  includeTwistConstraints?: boolean;
}

export interface CharacterRecipe {
  schemaVersion: 2;
  archetype: {
    id: string;
    version: string;
    topologyHash: string;
    tagsHash: string;
    eyePivotOffset: Vec3Tuple;
  };
  proportions: ProportionParams;
  anatomy: AnatomyParams;
  face: FaceParams;
  hair: HairParams;
  clothing: ClothingParams;
  symmetry: SymmetrySettings;
  sculpt: SculptParams;
  subdivLevel: 0 | 1 | 2;
  materials: MaterialPalette;
  pose: PosePreviewState;
  export: ExportSettings;
}

export interface RenderSnapshot {
  frameId: number;
  topologyRevision: number;
  renderVertCount: number;
  indexCount: number;
  positions: Float32Array;     // renderVertCount * 3
  normals: Float32Array;       // renderVertCount * 3
  tangents: Float32Array;      // renderVertCount * 4 (xyz + handedness w)
  uv0: Float32Array;           // renderVertCount * 2
  outlineOct: Float32Array;    // renderVertCount * 2 (tangent-space oct-encoded TEXCOORD_1)
  outlineParams: Float32Array; // renderVertCount * 2 ([width, aoBias] TEXCOORD_2)
  indices: Uint32Array;        // indexCount (triangulated)
  evalTimeMs: number;
  /** Optional per-render-vertex MaterialSlot (not part of the 7-buffer recycle pool). */
  materialSlots?: Float32Array;
}

export interface ControlRigMeta {
  schemaVersion: 1;
  bindPose: BindPose;
  eyePivotOffset: Vec3Tuple;
  limbChains: {
    armL: string[];
    armR: string[];
    legL: string[];
    legR: string[];
  };
  poleHints: {
    elbowL: Vec3Tuple;
    elbowR: Vec3Tuple;
    kneeL: Vec3Tuple;
    kneeR: Vec3Tuple;
  };
  footRollPivots: {
    heelL: Vec3Tuple;
    toeL: Vec3Tuple;
    heelR: Vec3Tuple;
    toeR: Vec3Tuple;
  };
  morphNames: string[];
}

export type WorkerInMessage =
  | { type: 'init'; manifest: ArchetypeManifest; binary: ArrayBuffer; recipe: CharacterRecipe; requestId?: number }
  | { type: 'update'; recipe: CharacterRecipe }
  | { type: 'export_glb'; recipe: CharacterRecipe; requestId: number }
  | { type: 'export_vrm'; recipe: CharacterRecipe; requestId: number }
  | { type: 'export_obj'; recipe: CharacterRecipe; requestId: number }
  | {
      type: 'recycle';
      buffers: {
        positions: ArrayBuffer;
        normals: ArrayBuffer;
        tangents: ArrayBuffer;
        uv0: ArrayBuffer;
        outlineOct: ArrayBuffer;
        outlineParams: ArrayBuffer;
        indices: ArrayBuffer;
      };
    };

export type WorkerOutMessage =
  | { type: 'ready'; requestId?: number; vertCount: number; faceCount: number; jointCount: number; topologyHash: string; tagsHash: string }
  | { type: 'snapshot'; snapshot: RenderSnapshot }
  | { type: 'glb_ready'; requestId: number; glb: ArrayBuffer }
  | { type: 'vrm_ready'; requestId: number; vrm: ArrayBuffer }
  | { type: 'obj_ready'; requestId: number; objText: string }
  | { type: 'error'; message: string; requestId?: number };
