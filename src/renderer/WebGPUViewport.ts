import {
  Color,
  DirectionalLight,
  GridHelper,
  HemisphereLight,
  Mesh,
  NoToneMapping,
  PerspectiveCamera,
  Scene,
  SRGBColorSpace,
  WebGPURenderer,
} from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { MaterialPalette, RenderSnapshot } from '../core/types.ts';
import { DEFAULT_ANIME_PALETTE } from '../core/io/RecipeSchema.ts';
import type { RecyclePayload } from './BufferRecycleHelper.ts';
import { MeshBridge } from './MeshBridge.ts';
import {
  createAnimeOutlineMaterial,
  createAnimeToonMaterial,
  type AnimeOutlineMaterial,
  type AnimeToonMaterial,
  type ShadingMode,
} from './shaders/AnimeToonTSL.ts';

export type ViewportBackend = 'WebGPU' | 'WebGL2';

export interface WebGPUViewportOptions {
  canvas: HTMLCanvasElement;
  initialPalette?: MaterialPalette;
  initialOutlineThickness?: number;
}

const DEFAULT_CAMERA_POS = [0, 1.05, 2.65] as const;
const DEFAULT_CAMERA_TARGET = [0, 0.92, 0] as const;

/**
 * Thin Three.js WebGPURenderer (automatic WebGL2 fallback) viewport hosting
 * the primary anime cel-shaded character mesh and inverted-hull outline mesh.
 */
export class WebGPUViewport {
  private readonly canvas: HTMLCanvasElement;
  private readonly renderer: WebGPURenderer;
  private readonly scene: Scene;
  private readonly camera: PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly meshBridge: MeshBridge;
  private readonly toonMaterial: AnimeToonMaterial;
  private readonly outlineMaterial: AnimeOutlineMaterial;
  private readonly primaryMesh: Mesh;
  private readonly outlineMesh: Mesh;
  private readonly gridHelper: GridHelper;
  private readonly keyLight: DirectionalLight;
  private readonly fillLight: DirectionalLight;
  private readonly hemiLight: HemisphereLight;

  private resizeObserver: ResizeObserver | null = null;
  private initialized = false;
  private disposed = false;
  private hasGeometry = false;
  private outlineEnabled = true;

  constructor(options: WebGPUViewportOptions) {
    this.canvas = options.canvas;
    const palette = options.initialPalette ?? DEFAULT_ANIME_PALETTE;
    const initialThickness = options.initialOutlineThickness ?? 0.005;

    const width = Math.max(1, this.canvas.clientWidth || this.canvas.width || 800);
    const height = Math.max(1, this.canvas.clientHeight || this.canvas.height || 600);

    this.renderer = new WebGPURenderer({
      canvas: this.canvas,
      antialias: true,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height, false);
    this.renderer.outputColorSpace = SRGBColorSpace;
    this.renderer.toneMapping = NoToneMapping;

    this.scene = new Scene();
    this.scene.background = new Color('#13161f');

    this.camera = new PerspectiveCamera(36, width / height, 0.05, 50);
    this.camera.position.set(
      DEFAULT_CAMERA_POS[0],
      DEFAULT_CAMERA_POS[1],
      DEFAULT_CAMERA_POS[2],
    );

    this.controls = new OrbitControls(this.camera, this.canvas);
    this.controls.target.set(
      DEFAULT_CAMERA_TARGET[0],
      DEFAULT_CAMERA_TARGET[1],
      DEFAULT_CAMERA_TARGET[2],
    );
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.minDistance = 0.4;
    this.controls.maxDistance = 8.0;
    this.controls.update();

    // Studio key/fill lights + subtle hemisphere fill
    this.keyLight = new DirectionalLight(0xfff5ed, 1.4);
    this.keyLight.position.set(2.2, 3.6, 2.6);
    this.scene.add(this.keyLight);

    this.fillLight = new DirectionalLight(0x9fb8e8, 0.55);
    this.fillLight.position.set(-2.4, 1.6, -1.5);
    this.scene.add(this.fillLight);

    this.hemiLight = new HemisphereLight(0xdce6ff, 0x262936, 0.6);
    this.scene.add(this.hemiLight);

    // Subtle ground reference grid
    this.gridHelper = new GridHelper(4, 16, 0x3b4254, 0x232836);
    this.gridHelper.position.y = 0;
    this.scene.add(this.gridHelper);

    // Shared geometry + primary toon & inverted-hull outline meshes
    this.meshBridge = new MeshBridge();
    this.toonMaterial = createAnimeToonMaterial(palette);
    this.outlineMaterial = createAnimeOutlineMaterial(palette, initialThickness);

    this.primaryMesh = new Mesh(this.meshBridge.geometry, this.toonMaterial);
    this.primaryMesh.name = 'CharacterToonMesh';
    this.primaryMesh.frustumCulled = false;
    this.primaryMesh.visible = false;

    this.outlineMesh = new Mesh(this.meshBridge.geometry, this.outlineMaterial);
    this.outlineMesh.name = 'CharacterOutlineMesh';
    this.outlineMesh.frustumCulled = false;
    this.outlineMesh.visible = false;

    this.scene.add(this.primaryMesh);
    this.scene.add(this.outlineMesh);
  }

  async init(): Promise<ViewportBackend> {
    if (this.disposed) {
      return this.getBackendName();
    }
    if (!this.initialized) {
      await this.renderer.init();
      if (this.disposed) {
        return this.getBackendName();
      }
      this.initialized = true;
      this.attachResizeObserver();
      this.syncSize();
      this.renderer.setAnimationLoop(() => {
        if (this.disposed) return;
        this.controls.update();
        this.renderer.render(this.scene, this.camera);
      });
    }
    return this.getBackendName();
  }

  applySnapshot(snapshot: RenderSnapshot): RecyclePayload | null {
    if (this.disposed) {
      return null;
    }
    const recycled = this.meshBridge.applySnapshot(snapshot);
    this.primaryMesh.geometry = this.meshBridge.geometry;
    this.outlineMesh.geometry = this.meshBridge.geometry;
    this.hasGeometry = snapshot.renderVertCount > 0 && snapshot.indexCount > 0;
    this.primaryMesh.visible = this.hasGeometry;
    this.outlineMesh.visible = this.hasGeometry && this.outlineEnabled;
    return recycled;
  }

  setPalette(palette: MaterialPalette): void {
    this.toonMaterial.setPalette(palette);
    this.outlineMaterial.setPalette(palette);
  }

  setClothingColors(topHex: string, bottomHex: string): void {
    this.toonMaterial.setClothingColors(topHex, bottomHex);
  }

  setShadingMode(mode: ShadingMode): void {
    this.toonMaterial.setShadingMode(mode);
  }

  setOutlineEnabled(on: boolean): void {
    this.outlineEnabled = on;
    this.outlineMesh.visible = this.hasGeometry && on;
  }

  setOutlineThickness(val: number): void {
    this.outlineMaterial.setOutlineThickness(val);
  }

  setFlipOutlineV(flip: boolean): void {
    this.toonMaterial.setFlipOutlineV(flip);
    this.outlineMaterial.setFlipOutlineV(flip);
  }

  resetCamera(): void {
    this.camera.position.set(
      DEFAULT_CAMERA_POS[0],
      DEFAULT_CAMERA_POS[1],
      DEFAULT_CAMERA_POS[2],
    );
    this.controls.target.set(
      DEFAULT_CAMERA_TARGET[0],
      DEFAULT_CAMERA_TARGET[1],
      DEFAULT_CAMERA_TARGET[2],
    );
    this.controls.update();
  }

  getBackendName(): ViewportBackend {
    const backend = (this.renderer as unknown as {
      backend?: { isWebGPUBackend?: boolean };
    }).backend;
    return backend?.isWebGPUBackend === true ? 'WebGPU' : 'WebGL2';
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    if (this.resizeObserver) {
      this.resizeObserver.disconnect();
      this.resizeObserver = null;
    }
    if (this.initialized) {
      this.renderer.setAnimationLoop(null);
    }

    this.controls.dispose();
    this.meshBridge.dispose();
    this.toonMaterial.dispose();
    this.outlineMaterial.dispose();

    this.gridHelper.geometry.dispose();
    if (Array.isArray(this.gridHelper.material)) {
      for (const mat of this.gridHelper.material) {
        mat.dispose();
      }
    } else {
      this.gridHelper.material.dispose();
    }

    this.renderer.dispose();
  }

  private attachResizeObserver(): void {
    if (typeof ResizeObserver === 'undefined') return;
    const target = this.canvas.parentElement ?? this.canvas;
    this.resizeObserver = new ResizeObserver(() => {
      this.syncSize();
    });
    this.resizeObserver.observe(target);
  }

  private syncSize(): void {
    if (this.disposed) return;
    const host = this.canvas.parentElement ?? this.canvas;
    const width = Math.max(1, Math.floor(host.clientWidth || this.canvas.clientWidth));
    const height = Math.max(1, Math.floor(host.clientHeight || this.canvas.clientHeight));
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height, false);
  }
}
