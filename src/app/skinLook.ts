// Skin looks for the embedded render skin (decision log 29). Every look takes its colour
// from the same albedo in the MediaPipe UV chart (src/sim/appearance.ts) and is lit by the
// scene's own lights through MeshStandardMaterial, so they differ only in how colour is
// carried to the screen:
//  - 'shaded'  : the existing flat skin colour (default; nothing here is used);
//  - 'texture' : the albedo as a texture on the render skin;
//  - 'baked'   : the adaptive splats rendered once into a texture (same picture as
//                'splats', no per-frame cost; splats are the compact stored form);
//  - 'splats'  : adaptive 2D Gaussians bound to render triangles, splatted every frame into
//                a half-float buffer with the skin's own depth as the visibility proxy
//                (order-independent normalised accumulation, no sorting), then read back
//                by the skin's material in screen space;
//  - 'dense'   : 3DGS-style baseline: one isotropic tangent Gaussian per render vertex,
//                alpha-blended back to front after a CPU counting sort, no mesh;
//  - 'rects'   : opaque tangent rectangles (the adaptive kd cells) instead of a mesh.

import * as THREE from 'three';
import { BASE_SKIN, bindSplats, renderSplats, splatFrames, type BoundSplats, type Img, type Splat2 } from '../sim/appearance';

export type LookMode = 'shaded' | 'texture' | 'baked' | 'splats' | 'dense' | 'rects';

const toLin = (c: number) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const BASE_LIN = new THREE.Vector3(...BASE_SKIN.map(toLin));

/** RGBA8 sRGB texture of an image (rows bottom-up, as Img stores them). */
export function imgTexture(img: Img): THREE.DataTexture {
  const n = img.w * img.h, d = new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 3; k++) d[i * 4 + k] = Math.round(Math.max(0, Math.min(1, img.data[i * 3 + k])) * 255);
    d[i * 4 + 3] = 255;
  }
  const t = new THREE.DataTexture(d, img.w, img.h, THREE.RGBAFormat, THREE.UnsignedByteType);
  t.colorSpace = THREE.SRGBColorSpace;
  t.generateMipmaps = true;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.magFilter = THREE.LinearFilter;
  t.anisotropy = 4;
  t.needsUpdate = true;
  return t;
}

const FACE_W_VS = (s: string) => s
  .replace('#include <common>', '#include <common>\nattribute float faceW;\nvarying float vFaceW;')
  .replace('#include <begin_vertex>', '#include <begin_vertex>\nvFaceW = faceW;');

/** Gaussian falloff for a 2x2 instanced quad whose corners are at 3 sigma. */
const QUAD_VS = (s: string) => s
  .replace('#include <common>', '#include <common>\nvarying vec2 vQuad;')
  .replace('#include <begin_vertex>', '#include <begin_vertex>\nvQuad = position.xy * 3.0;');

/** Counting sort (16-bit keys) of instance order by view depth, far to near. */
function depthOrder(n: number, cen: (i: number) => number, order: Uint32Array, keys: Uint32Array, counts: Uint32Array) {
  let lo = Infinity, hi = -Infinity;
  const z = new Float32Array(n);
  for (let i = 0; i < n; i++) { z[i] = cen(i); lo = Math.min(lo, z[i]); hi = Math.max(hi, z[i]); }
  const s = 65535 / Math.max(1e-9, hi - lo);
  counts.fill(0);
  for (let i = 0; i < n; i++) { keys[i] = ((z[i] - lo) * s) | 0; counts[keys[i]]++; }
  for (let k = 1; k < 65536; k++) counts[k] += counts[k - 1];
  for (let i = n - 1; i >= 0; i--) order[--counts[keys[i]]] = i; // ascending view-space z = far first
}

export class SkinLook {
  mode: LookMode = 'shaded';
  /** objects that replace the skin mesh ('dense', 'rects'); add to the main scene */
  readonly group = new THREE.Group();
  readonly texMat = new THREE.MeshStandardMaterial({ roughness: 0.7, metalness: 0 });
  readonly bakedMat = new THREE.MeshStandardMaterial({ roughness: 0.7, metalness: 0 });
  readonly splatMat = new THREE.MeshStandardMaterial({ roughness: 0.7, metalness: 0 });
  /** rectangles are inflated by this factor so neighbours overlap over curved skin (1 = exact kd cells) */
  rectScale = 1.25;
  /** per-frame CPU time of the last update (instance frames, sorting), ms */
  cpuMs = 0;
  private ruv?: Float32Array;
  private tris?: Uint32Array;
  private texture?: THREE.DataTexture;
  private bakedTexture?: THREE.DataTexture;
  /** time to bake the splats into a texture, ms */
  bakeMs = 0;
  private bound?: BoundSplats;
  private splatMesh?: THREE.InstancedMesh;
  private rectMesh?: THREE.InstancedMesh;
  private denseMesh?: THREE.InstancedMesh;
  private denseSigma?: Float32Array;
  private denseColor?: Float32Array;
  private frames = new Float32Array(0);
  private acc?: THREE.WebGLRenderTarget;
  private accScene = new THREE.Scene();
  private depthMesh?: THREE.Mesh;
  private accUniforms = { accTex: { value: null as THREE.Texture | null }, invRes: { value: new THREE.Vector2(1, 1) }, base: { value: BASE_LIN } };
  private sortBuf?: { order: Uint32Array; keys: Uint32Array; counts: Uint32Array };

  constructor(private renderer: THREE.WebGLRenderer) {
    const u = this.accUniforms;
    for (const m of [this.texMat, this.bakedMat]) m.onBeforeCompile = (sh) => {
      sh.uniforms.base = u.base;
      sh.vertexShader = FACE_W_VS(sh.vertexShader);
      sh.fragmentShader = sh.fragmentShader
        .replace('#include <common>', '#include <common>\nuniform vec3 base;\nvarying float vFaceW;')
        .replace('#include <map_fragment>', 'vec4 sampledDiffuseColor = texture2D( map, vMapUv );\ndiffuseColor.rgb = mix( base, sampledDiffuseColor.rgb, clamp( vFaceW, 0.0, 1.0 ) );');
    };
    this.splatMat.onBeforeCompile = (sh) => {
      Object.assign(sh.uniforms, u);
      sh.vertexShader = FACE_W_VS(sh.vertexShader);
      sh.fragmentShader = sh.fragmentShader
        .replace('#include <common>', '#include <common>\nuniform vec3 base;\nuniform sampler2D accTex;\nuniform vec2 invRes;\nvarying float vFaceW;')
        .replace('#include <color_fragment>', '#include <color_fragment>\nvec4 acc = texture2D( accTex, gl_FragCoord.xy * invRes );\nvec3 alb = acc.a > 1e-5 ? acc.rgb / acc.a : base;\ndiffuseColor.rgb = mix( base, alb, clamp( vFaceW, 0.0, 1.0 ) );');
    };
  }

  /** The render skin: geometry (positions updated by the caller every frame), its UV + face weight per vertex and triangles. */
  setSkin(geo: THREE.BufferGeometry, ruv: Float32Array, tris: Uint32Array) {
    this.ruv = ruv; this.tris = tris;
    const n = ruv.length / 3, uv = new Float32Array(n * 2), fw = new Float32Array(n);
    for (let i = 0; i < n; i++) { uv[i * 2] = ruv[i * 3]; uv[i * 2 + 1] = ruv[i * 3 + 1]; fw[i] = ruv[i * 3 + 2]; }
    geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
    geo.setAttribute('faceW', new THREE.BufferAttribute(fw, 1));
    if (this.depthMesh) this.accScene.remove(this.depthMesh);
    this.depthMesh = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ colorWrite: false }));
    this.depthMesh.frustumCulled = false;
    this.accScene.add(this.depthMesh);
    this.denseSigma = undefined;
  }

  private albedo?: Img;
  /** Albedo (for 'texture' and 'dense') and fitted splats (for 'splats' and 'rects'). */
  setAppearance(albedo: Img, splats: Splat2[], fitSize: number, bakeSize = 1024) {
    this.albedo = albedo;
    this.texture?.dispose();
    this.texture = imgTexture(albedo);
    this.texMat.map = this.texture;
    this.texMat.needsUpdate = true;
    if (splats.length) {
      const t0 = performance.now();
      this.bakedTexture?.dispose();
      this.bakedTexture = imgTexture(renderSplats(splats, fitSize, bakeSize));
      this.bakeMs = performance.now() - t0;
      this.bakedMat.map = this.bakedTexture;
      this.bakedMat.needsUpdate = true;
    }
    if (!this.ruv || !this.tris) return;
    this.bound = bindSplats(splats, fitSize, this.ruv, this.tris);
    this.frames = new Float32Array(this.bound.n * 12);
    this.buildInstanced();
    this.denseColor = undefined;
  }

  get splatCount() { return this.bound?.n ?? 0; }
  get denseCount() { return this.ruv ? this.ruv.length / 3 : 0; }

  private buildInstanced() {
    const b = this.bound!;
    for (const m of [this.splatMesh, this.rectMesh]) if (m) { m.parent?.remove(m); m.dispose(); }
    const quad = new THREE.PlaneGeometry(2, 2);
    // live splats: (w * colour, w) accumulated with additive blending
    const sg = quad.clone();
    const col = new Float32Array(b.n * 3);
    for (let i = 0; i < b.n * 3; i++) col[i] = toLin(b.color[i]);
    sg.setAttribute('splatColor', new THREE.InstancedBufferAttribute(col, 3));
    const sm = new THREE.ShaderMaterial({
      uniforms: { eps: { value: 0.0015 } },
      vertexShader: `
        attribute vec3 splatColor;
        uniform float eps;
        varying vec2 vQ; varying vec3 vC;
        void main() {
          vQ = position.xy * 3.0; vC = splatColor;
          vec4 mv = modelViewMatrix * instanceMatrix * vec4(position, 1.0);
          vec3 n = normalize(mat3(modelViewMatrix) * vec3(instanceMatrix[2]));
          if (dot(n, normalize(-mv.xyz)) < -0.3) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
          mv.xyz += normalize(-mv.xyz) * eps; // pull toward the camera so the skin depth does not cut the splat
          gl_Position = projectionMatrix * mv;
        }`,
      fragmentShader: `
        varying vec2 vQ; varying vec3 vC;
        void main() {
          float r2 = dot(vQ, vQ);
          if (r2 > 9.0) discard;
          float w = exp(-0.5 * r2);
          gl_FragColor = vec4(vC * w, w);
        }`,
      blending: THREE.CustomBlending,
      blendEquation: THREE.AddEquation, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor,
      blendEquationAlpha: THREE.AddEquation, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneFactor,
      depthTest: true, depthWrite: false, side: THREE.DoubleSide,
    });
    this.splatMesh = new THREE.InstancedMesh(sg, sm, b.n);
    this.splatMesh.frustumCulled = false;
    this.accScene.add(this.splatMesh);
    // rectangles: opaque, flat colour per cell
    this.rectMesh = new THREE.InstancedMesh(quad, new THREE.MeshStandardMaterial({ roughness: 0.7, metalness: 0 }), b.n);
    const c = new THREE.Color();
    for (let i = 0; i < b.n; i++) this.rectMesh.setColorAt(i, c.setRGB(b.color[i * 3], b.color[i * 3 + 1], b.color[i * 3 + 2], THREE.SRGBColorSpace));
    this.rectMesh.frustumCulled = false;
    this.rectMesh.visible = false; // identity matrices until the first update()
    this.splatMesh.visible = false;
    this.group.add(this.rectMesh);
  }

  private buildDense(pos: ArrayLike<number>) {
    const ruv = this.ruv!, tris = this.tris!, img = this.albedo!;
    const n = ruv.length / 3;
    // sigma from the mean incident edge length at rest (0.6 x, so neighbours overlap)
    const sum = new Float32Array(n), cnt = new Float32Array(n);
    for (let f = 0; f < tris.length; f += 3) for (let e = 0; e < 3; e++) {
      const a = tris[f + e], b = tris[f + ((e + 1) % 3)];
      const l = Math.hypot(pos[a * 3] - pos[b * 3], pos[a * 3 + 1] - pos[b * 3 + 1], pos[a * 3 + 2] - pos[b * 3 + 2]);
      sum[a] += l; cnt[a]++; sum[b] += l; cnt[b]++;
    }
    this.denseSigma = new Float32Array(n);
    for (let i = 0; i < n; i++) this.denseSigma[i] = 0.6 * (cnt[i] ? sum[i] / cnt[i] : 0.001);
    // colour = albedo at the vertex UV (bilinear), base tone off the face
    this.denseColor = new Float32Array(n * 3);
    const W = img.w;
    for (let i = 0; i < n; i++) {
      const x = Math.max(0, Math.min(W - 1.001, ruv[i * 3] * W - 0.5)), y = Math.max(0, Math.min(W - 1.001, ruv[i * 3 + 1] * W - 0.5));
      const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0;
      for (let k = 0; k < 3; k++) {
        const p = (yy: number, xx: number) => img.data[(yy * W + xx) * 3 + k];
        const v = (p(y0, x0) * (1 - fx) + p(y0, x0 + 1) * fx) * (1 - fy) + (p(y0 + 1, x0) * (1 - fx) + p(y0 + 1, x0 + 1) * fx) * fy;
        this.denseColor[i * 3 + k] = BASE_SKIN[k] + (v - BASE_SKIN[k]) * ruv[i * 3 + 2];
      }
    }
    if (this.denseMesh) { this.group.remove(this.denseMesh); this.denseMesh.dispose(); }
    const mat = new THREE.MeshStandardMaterial({ roughness: 0.7, metalness: 0, transparent: true, depthWrite: false });
    mat.onBeforeCompile = (sh) => {
      sh.vertexShader = QUAD_VS(sh.vertexShader);
      sh.fragmentShader = sh.fragmentShader
        .replace('#include <common>', '#include <common>\nvarying vec2 vQuad;')
        .replace('#include <color_fragment>', '#include <color_fragment>\nfloat r2 = dot( vQuad, vQuad );\nif ( r2 > 9.0 ) discard;\ndiffuseColor.a *= exp( -0.5 * r2 );');
    };
    this.denseMesh = new THREE.InstancedMesh(new THREE.PlaneGeometry(2, 2), mat, n);
    this.denseMesh.frustumCulled = false;
    this.sortBuf = { order: new Uint32Array(n), keys: new Uint32Array(n), counts: new Uint32Array(65536) };
    this.denseMesh.visible = false;
    this.group.add(this.denseMesh);
  }

  /** Per-frame CPU work for the current mode: pos/normals = current render-skin vertices. */
  update(pos: ArrayLike<number>, normals: ArrayLike<number>, camera: THREE.Camera) {
    const t0 = performance.now();
    this.syncVisibility();
    if ((this.mode === 'splats' || this.mode === 'rects') && this.bound) {
      const m = this.mode === 'splats' ? this.splatMesh! : this.rectMesh!;
      splatFrames(this.bound, pos, this.frames, this.mode === 'splats' ? 3 : this.rectScale, this.mode === 'splats' ? 'axes' : 'rect');
      const a = m.instanceMatrix.array as Float32Array, f = this.frames;
      for (let i = 0; i < this.bound.n; i++) {
        const o = i * 12, q = i * 16;
        a[q] = f[o + 3]; a[q + 1] = f[o + 4]; a[q + 2] = f[o + 5]; a[q + 3] = 0;
        a[q + 4] = f[o + 6]; a[q + 5] = f[o + 7]; a[q + 6] = f[o + 8]; a[q + 7] = 0;
        a[q + 8] = f[o + 9]; a[q + 9] = f[o + 10]; a[q + 10] = f[o + 11]; a[q + 11] = 0;
        a[q + 12] = f[o]; a[q + 13] = f[o + 1]; a[q + 14] = f[o + 2]; a[q + 15] = 1;
      }
      m.instanceMatrix.needsUpdate = true;
    } else if (this.mode === 'dense' && this.albedo) {
      if (!this.denseSigma || !this.denseColor || !this.denseMesh) this.buildDense(pos);
      const m = this.denseMesh!, n = this.denseCount, sb = this.sortBuf!;
      const e = camera.matrixWorldInverse.elements;
      depthOrder(n, (i) => e[2] * pos[i * 3] + e[6] * pos[i * 3 + 1] + e[10] * pos[i * 3 + 2], sb.order, sb.keys, sb.counts);
      const a = m.instanceMatrix.array as Float32Array;
      const col = (m.instanceColor ??= new THREE.InstancedBufferAttribute(new Float32Array(n * 3), 3)).array as Float32Array;
      for (let j = 0; j < n; j++) {
        const i = sb.order[j], s = 3 * this.denseSigma![i];
        let nx = normals[i * 3], ny = normals[i * 3 + 1], nz = normals[i * 3 + 2];
        const l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
        // tangent basis t1, t2 = n x t1
        let tx = ny, ty = -nx, tz = 0; // n x z; n x x when n is along z
        if (tx * tx + ty * ty < 1e-6) { tx = 0; ty = nz; tz = -ny; }
        const tl = Math.hypot(tx, ty, tz); tx /= tl; ty /= tl; tz /= tl;
        const bx = ny * tz - nz * ty, by = nz * tx - nx * tz, bz = nx * ty - ny * tx;
        const q = j * 16;
        a[q] = tx * s; a[q + 1] = ty * s; a[q + 2] = tz * s; a[q + 3] = 0;
        a[q + 4] = bx * s; a[q + 5] = by * s; a[q + 6] = bz * s; a[q + 7] = 0;
        a[q + 8] = nx; a[q + 9] = ny; a[q + 10] = nz; a[q + 11] = 0;
        a[q + 12] = pos[i * 3]; a[q + 13] = pos[i * 3 + 1]; a[q + 14] = pos[i * 3 + 2]; a[q + 15] = 1;
        for (let k = 0; k < 3; k++) col[j * 3 + k] = toLin(this.denseColor![i * 3 + k]);
      }
      m.instanceMatrix.needsUpdate = true;
      m.instanceColor!.needsUpdate = true;
    }
    this.cpuMs = performance.now() - t0;
  }

  /** For 'splats': accumulate the splats into the screen-sized buffer the skin material reads. Call before rendering the scene. */
  prepass(camera: THREE.Camera) {
    if (this.mode !== 'splats' || !this.splatMesh) return;
    const r = this.renderer, size = r.getDrawingBufferSize(new THREE.Vector2());
    if (!this.acc || this.acc.width !== size.x || this.acc.height !== size.y) {
      this.acc?.dispose();
      this.acc = new THREE.WebGLRenderTarget(size.x, size.y, { type: THREE.HalfFloatType, depthBuffer: true, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
    }
    this.accUniforms.accTex.value = this.acc.texture;
    this.accUniforms.invRes.value.set(1 / size.x, 1 / size.y);
    const prevTarget = r.getRenderTarget(), prevColor = r.getClearColor(new THREE.Color()), prevAlpha = r.getClearAlpha();
    r.setRenderTarget(this.acc);
    r.setClearColor(0x000000, 0);
    r.clear(true, true, false);
    r.render(this.accScene, camera);
    r.setRenderTarget(prevTarget);
    r.setClearColor(prevColor, prevAlpha);
  }

  /** Only the current mode's instanced primitives are drawn (they are not placed until update() runs). */
  syncVisibility() {
    if (this.splatMesh) this.splatMesh.visible = this.mode === 'splats';
    if (this.rectMesh) this.rectMesh.visible = this.mode === 'rects';
    if (this.denseMesh) this.denseMesh.visible = this.mode === 'dense';
  }

  /** Material for the skin mesh in the current mode (undefined = keep the default look). */
  material(): THREE.Material | undefined {
    return this.mode === 'texture' ? this.texMat : this.mode === 'baked' ? this.bakedMat : this.mode === 'splats' ? this.splatMat : undefined;
  }
  /** The materials that draw the skin mesh (for opacity changes). */
  get meshMaterials() { return [this.texMat, this.bakedMat, this.splatMat]; }
  /** Whether the skin mesh itself is drawn in this mode. */
  get meshVisible() { return this.mode !== 'dense' && this.mode !== 'rects'; }
}
