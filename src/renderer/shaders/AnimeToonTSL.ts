import {
  BackSide,
  Color,
  FrontSide,
  MeshBasicNodeMaterial,
  Vector3,
} from 'three/webgpu';
import {
  Fn,
  abs,
  attribute,
  cameraPosition,
  clamp,
  cross,
  dot,
  float,
  floor,
  fract,
  mix,
  normalWorld,
  normalize,
  positionLocal,
  positionWorld,
  pow,
  sign,
  smoothstep,
  sqrt,
  uniform,
  uv,
  vec3,
} from 'three/tsl';
import type { MaterialPalette } from '../../core/types.ts';

export type ShadingMode = 'toon' | 'wireframe' | 'outlineNormals' | 'uvChecker';

export type AnimeToonMaterial = MeshBasicNodeMaterial & {
  setPalette: (palette: MaterialPalette) => void;
  setClothingColors: (topHex: string, bottomHex: string) => void;
  setShadingMode: (mode: ShadingMode) => void;
  setFlipOutlineV: (flip: boolean) => void;
  setLightDirection: (x: number, y: number, z: number) => void;
};

export type AnimeOutlineMaterial = MeshBasicNodeMaterial & {
  setPalette: (palette: MaterialPalette) => void;
  setOutlineThickness: (thickness: number) => void;
  setFlipOutlineV: (flip: boolean) => void;
};

function createFloatUniform(initial: number) {
  return uniform(initial);
}

type FloatUniformNode = ReturnType<typeof createFloatUniform>;

/**
 * Decodes oct-encoded tangent-space outline normal from TEXCOORD_1 (`uv(1)`)
 * and transforms it back to local object space via the vertex (T, B, N) frame.
 */
function createOutlineNormalLocalNode(uFlipOutlineV: FloatUniformNode) {
  return Fn(() => {
    const oct = uv(1);
    const flippedY = mix(oct.y, float(1.0).sub(oct.y), uFlipOutlineV);
    const ox = oct.x.mul(2.0).sub(1.0);
    const oy = flippedY.mul(2.0).sub(1.0);
    const oz = float(1.0).sub(abs(ox)).sub(abs(oy));

    // Branchless octahedral fold-back matching Normals.ts octDecode()
    const fold = clamp(oz.negate(), 0.0, 1.0);
    const sx = sign(ox).add(float(1.0).sub(abs(sign(ox))));
    const sy = sign(oy).add(float(1.0).sub(abs(sign(oy))));

    const tsNormal = normalize(
      vec3(ox.sub(fold.mul(sx)), oy.sub(fold.mul(sy)), oz),
    );

    const tangentAttr = attribute('tangent', 'vec4');
    const tVec = normalize(tangentAttr.xyz);
    const nVec = normalize(attribute('normal', 'vec3'));
    const bVec = normalize(cross(nVec, tVec)).mul(tangentAttr.w);

    return normalize(
      tVec.mul(tsNormal.x).add(bVec.mul(tsNormal.y)).add(nVec.mul(tsNormal.z)),
    );
  })();
}

/**
 * Creates the primary anime cel-shaded TSL material with stepped shadow terminator,
 * subtle fresnel rim highlight, UV checker, and tangent-space outline-normal
 * diagnostic mode (for catching octY V-flip issues).
 */
export function createAnimeToonMaterial(palette: MaterialPalette): AnimeToonMaterial {
  const uSkinBase = uniform(new Color(palette.skinBase));
  const uSkinShadow = uniform(new Color(palette.skinShadow));
  const uEyeColor = uniform(new Color(palette.eyeColor));
  const uHairColor = uniform(new Color(palette.hairColor));
  const uBrowColor = uniform(new Color(palette.browColor));
  const uLipColor = uniform(new Color(palette.lipColor));
  const uLashColor = uniform(new Color(palette.outlineColor));
  const uClothingTopColor = uniform(new Color('#F2F4F8'));
  const uClothingBottomColor = uniform(new Color('#2F3B5C'));
  const uRimColor = uniform(new Color(palette.rimColor));
  const uShadeShift = uniform(palette.shadeShift);
  const uShadeToony = uniform(palette.shadeToony);
  const uRimIntensity = uniform(palette.rimIntensity);
  const uLightDir = uniform(new Vector3(0.45, 0.72, 0.53).normalize());
  const uShadingMode = uniform(0);
  const uFlipOutlineV = uniform(0);

  const colorNode = Fn(() => {
    const N = normalize(normalWorld);
    const L = normalize(uLightDir);
    const ndotl = dot(N, L);

    // Per-vertex material slot selection:
    // 0=Face, 1=Eyes, 2=Body, 3=Hair, 4=Clothing, 5=ClothingSecondary,
    // 6=EyeSclera, 7=EyeHighlight, 8=Lash, 9=Brow, 10=Lip, 11=MouthInterior
    const slot = attribute('matSlot', 'float');
    const isEye = clamp(float(1.0).sub(abs(slot.sub(1.0))), 0.0, 1.0);
    const isHair = clamp(float(1.0).sub(abs(slot.sub(3.0))), 0.0, 1.0);
    const isClothTop = clamp(float(1.0).sub(abs(slot.sub(4.0))), 0.0, 1.0);
    const isClothBottom = clamp(float(1.0).sub(abs(slot.sub(5.0))), 0.0, 1.0);
    const isSclera = clamp(float(1.0).sub(abs(slot.sub(6.0))), 0.0, 1.0);
    const isHighlight = clamp(float(1.0).sub(abs(slot.sub(7.0))), 0.0, 1.0);
    const isLash = clamp(float(1.0).sub(abs(slot.sub(8.0))), 0.0, 1.0);
    const isBrow = clamp(float(1.0).sub(abs(slot.sub(9.0))), 0.0, 1.0);
    const isLip = clamp(float(1.0).sub(abs(slot.sub(10.0))), 0.0, 1.0);
    const isMouthInt = clamp(float(1.0).sub(abs(slot.sub(11.0))), 0.0, 1.0);

    // Endfield-style layered anime iris (radial limbal ring + upper shadow + lower bounce + pupil)
    const eyeUv = uv(0);
    const eyeDx = eyeUv.x.sub(0.5).mul(2.0);
    const eyeDy = eyeUv.y.sub(0.5).mul(2.0);
    const eyeR = sqrt(eyeDx.mul(eyeDx).add(eyeDy.mul(eyeDy)));
    const pupilDx = eyeDx.mul(1.18);
    const pupilDy = eyeDy.mul(0.92);
    const rPupil = sqrt(pupilDx.mul(pupilDx).add(pupilDy.mul(pupilDy)));

    const limbalRing = smoothstep(0.76, 0.92, eyeR);
    const upperLidShade = smoothstep(0.50, 0.82, eyeUv.y);
    const lowerGlow = smoothstep(0.50, 0.18, eyeUv.y);
    const pupilMask = float(1.0).sub(smoothstep(0.28, 0.36, rPupil));

    const irisLit = mix(uEyeColor, uEyeColor.mul(1.38).add(vec3(0.08, 0.10, 0.14)), lowerGlow.mul(0.65));
    const irisUpper = mix(irisLit, uEyeColor.mul(0.32), upperLidShade.mul(0.78));
    const irisRim = mix(irisUpper, uEyeColor.mul(0.16), limbalRing);
    const irisFinal = mix(irisRim, vec3(0.05, 0.04, 0.08), pupilMask);

    const scleraCol = vec3(0.96, 0.97, 0.99);
    const highlightCol = vec3(1.0, 1.0, 1.0);
    const mouthIntCol = vec3(0.35, 0.14, 0.20);

    let baseCol = mix(uSkinBase, irisFinal, isEye);
    baseCol = mix(baseCol, uHairColor, isHair);
    baseCol = mix(baseCol, uClothingTopColor, isClothTop);
    baseCol = mix(baseCol, uClothingBottomColor, isClothBottom);
    baseCol = mix(baseCol, scleraCol, isSclera);
    baseCol = mix(baseCol, highlightCol, isHighlight);
    baseCol = mix(baseCol, uLashColor, isLash);
    baseCol = mix(baseCol, uBrowColor, isBrow);
    baseCol = mix(baseCol, uLipColor, isLip);
    baseCol = mix(baseCol, mouthIntCol, isMouthInt);

    let shadowCol = mix(uSkinShadow, irisFinal.mul(0.88), isEye);
    shadowCol = mix(shadowCol, uHairColor.mul(0.7), isHair);
    shadowCol = mix(shadowCol, uClothingTopColor.mul(0.78), isClothTop);
    shadowCol = mix(shadowCol, uClothingBottomColor.mul(0.75), isClothBottom);
    shadowCol = mix(shadowCol, scleraCol.mul(0.86), isSclera);
    shadowCol = mix(shadowCol, highlightCol, isHighlight);
    shadowCol = mix(shadowCol, uLashColor.mul(0.82), isLash);
    shadowCol = mix(shadowCol, uBrowColor.mul(0.80), isBrow);
    shadowCol = mix(shadowCol, uLipColor.mul(0.76), isLip);
    shadowCol = mix(shadowCol, mouthIntCol.mul(0.65), isMouthInt);

    // Parameterized anime cel shadow terminator (driven by shadeShift & shadeToony)
    const halfWidth = mix(float(0.28), float(0.015), clamp(uShadeToony, 0.0, 1.0));
    const litMask = smoothstep(uShadeShift.sub(halfWidth), uShadeShift.add(halfWidth), ndotl);
    const celBase = mix(mix(shadowCol, baseCol, litMask), highlightCol, isHighlight);

    // Fresnel rim highlight (suppressed on eyes, sclera, highlight, mouth interior)
    const suppressRim = clamp(
      isEye.add(isSclera).add(isHighlight).add(isMouthInt),
      0.0,
      1.0,
    );
    const V = normalize(cameraPosition.sub(positionWorld));
    const ndotv = clamp(dot(N, V), 0.0, 1.0);
    const fresnel = pow(float(1.0).sub(ndotv), 4.0);
    const rimMask = smoothstep(0.45, 0.82, fresnel)
      .mul(smoothstep(-0.15, 0.35, ndotl))
      .mul(uRimIntensity)
      .mul(float(1.0).sub(suppressRim));
    const eyeSpec = smoothstep(0.94, 0.98, clamp(dot(N, normalize(L.add(V))), 0.0, 1.0))
      .mul(isEye)
      .mul(0.45);
    const hairUvY = uv(0).y;
    const hairBand = smoothstep(0.18, 0.34, hairUvY).mul(float(1.0).sub(smoothstep(0.38, 0.56, hairUvY)));
    const hairSpec = smoothstep(0.55, 0.82, clamp(dot(N, normalize(L.add(V))), 0.0, 1.0))
      .mul(hairBand)
      .mul(isHair)
      .mul(0.38);
    const toonColor = mix(
      celBase,
      uRimColor,
      clamp(rimMask.add(eyeSpec).add(hairSpec), 0.0, 1.0),
    );

    // Diagnostic 1: decoded tangent-space outline normal transformed to RGB
    const outlineLocal = createOutlineNormalLocalNode(uFlipOutlineV);
    const outlineDiagColor = outlineLocal.mul(0.5).add(0.5);

    // Diagnostic 2: procedural UV0 checkerboard
    const baseUv = uv(0);
    const grid = baseUv.mul(16.0);
    const parity = fract(floor(grid.x).add(floor(grid.y)).mul(0.5)).mul(2.0);
    const cellLight = vec3(0.84, 0.86, 0.9).mul(
      mix(vec3(0.85, 0.85, 1.0), vec3(baseUv.x, baseUv.y, 0.75), 0.25),
    );
    const cellDark = vec3(0.22, 0.25, 0.32);
    const uvCheckerColor = mix(cellDark, cellLight, parity);

    // Branchless mode mix: 0 = toon/wireframe, 1 = outlineNormals, 2 = uvChecker
    const wOutlineDiag = clamp(float(1.0).sub(abs(uShadingMode.sub(1.0))), 0.0, 1.0);
    const wUvChecker = clamp(float(1.0).sub(abs(uShadingMode.sub(2.0))), 0.0, 1.0);

    return mix(
      mix(toonColor, outlineDiagColor, wOutlineDiag),
      uvCheckerColor,
      wUvChecker,
    );
  })();

  const material = new MeshBasicNodeMaterial({
    side: FrontSide,
  });
  material.colorNode = colorNode;

  let isWireframe = false;

  const controller = material as AnimeToonMaterial;
  controller.setPalette = (next: MaterialPalette) => {
    uSkinBase.value.set(next.skinBase);
    uSkinShadow.value.set(next.skinShadow);
    uEyeColor.value.set(next.eyeColor);
    uHairColor.value.set(next.hairColor);
    uBrowColor.value.set(next.browColor);
    uLipColor.value.set(next.lipColor);
    uLashColor.value.set(next.outlineColor);
    uRimColor.value.set(next.rimColor);
    uShadeShift.value = next.shadeShift;
    uShadeToony.value = next.shadeToony;
    uRimIntensity.value = next.rimIntensity;
  };
  controller.setClothingColors = (topHex: string, bottomHex: string) => {
    uClothingTopColor.value.set(topHex);
    uClothingBottomColor.value.set(bottomHex);
  };
  controller.setShadingMode = (mode: ShadingMode) => {
    const nextWireframe = mode === 'wireframe';
    if (nextWireframe !== isWireframe) {
      isWireframe = nextWireframe;
      material.wireframe = nextWireframe;
      material.needsUpdate = true;
    }
    if (mode === 'outlineNormals') {
      uShadingMode.value = 1;
    } else if (mode === 'uvChecker') {
      uShadingMode.value = 2;
    } else {
      uShadingMode.value = 0;
    }
  };
  controller.setFlipOutlineV = (flip: boolean) => {
    uFlipOutlineV.value = flip ? 1 : 0;
  };
  controller.setLightDirection = (x: number, y: number, z: number) => {
    uLightDir.value.set(x, y, z);
    if (uLightDir.value.lengthSq() > 1e-8) {
      uLightDir.value.normalize();
    } else {
      uLightDir.value.set(0.45, 0.72, 0.53).normalize();
    }
  };

  return controller;
}

/**
 * Creates an inverted-hull (BackSide) TSL outline material that extrudes vertices
 * along decoded tangent-space smoothed outline normals (`TEXCOORD_1` / `uv1`)
 * scaled by `TEXCOORD_2.x` (`uv2.x`) * `uOutlineThickness`.
 */
export function createAnimeOutlineMaterial(
  palette: MaterialPalette,
  initialThickness = 0.005,
): AnimeOutlineMaterial {
  const uOutlineColor = uniform(new Color(palette.outlineColor));
  const uOutlineThickness = uniform(initialThickness);
  const uFlipOutlineV = uniform(0);

  const positionNode = Fn(() => {
    const outlineDirLocal = createOutlineNormalLocalNode(uFlipOutlineV);
    const widthFactor = uv(2).x;
    return positionLocal.add(
      outlineDirLocal.mul(widthFactor.mul(uOutlineThickness)),
    );
  })();

  const material = new MeshBasicNodeMaterial({
    side: BackSide,
  });
  material.positionNode = positionNode;
  material.colorNode = uOutlineColor;

  const controller = material as AnimeOutlineMaterial;
  controller.setPalette = (next: MaterialPalette) => {
    uOutlineColor.value.set(next.outlineColor);
  };
  controller.setOutlineThickness = (thickness: number) => {
    uOutlineThickness.value = Number.isFinite(thickness) ? Math.max(0, thickness) : 0;
  };
  controller.setFlipOutlineV = (flip: boolean) => {
    uFlipOutlineV.value = flip ? 1 : 0;
  };

  return controller;
}
