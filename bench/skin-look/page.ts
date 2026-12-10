// Browser half of bench/skin-look.ts: renders every skin look of src/app/skinLook.ts on
// the same posed render skin, with the app's lights, and measures image quality against
// the full-resolution textured skin and frame time.
import * as THREE from 'three';
import { SkinLook, type LookMode } from '../../src/app/skinLook';
import { FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';
import { BASE_SKIN, chartMask, demoAlbedo, fitSplats, mediapipeUV, psnr, renderSplats, resample, ssim, unwrapPhoto, delight, type Img, type Splat2 } from '../../src/sim/appearance';

const S = 768;
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setSize(S, S);
renderer.setPixelRatio(1);
document.body.appendChild(renderer.domElement);
const gl = renderer.getContext();
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x15171c);
scene.add(new THREE.HemisphereLight(0xffffff, 0x404050, 1.4));
const key = new THREE.DirectionalLight(0xffffff, 1.6);
key.position.set(0.4, 0.6, 1);
scene.add(key);
const camera = new THREE.PerspectiveCamera(30, 1, 0.01, 10);

const VIEWS: Record<string, { pos: number[]; tgt: number[] }> = {
  front: { pos: [0, 0, 0.45], tgt: [0, 0, 0.02] },
  'yaw 40°': { pos: [0.43 * Math.sin(0.698), 0, 0.02 + 0.43 * Math.cos(0.698)], tgt: [0, 0, 0.02] },
  'mouth close-up': { pos: [0.02, -0.05, 0.26], tgt: [0, -0.045, 0.05] },
};
function setView(v: string) {
  const { pos, tgt } = VIEWS[v];
  camera.position.set(pos[0], pos[1], pos[2]);
  camera.lookAt(tgt[0], tgt[1], tgt[2]);
  camera.updateMatrixWorld();
}

interface Variant { name: string; look: SkinLook; mode: LookMode | 'vertex'; prims: string; bytes: number; note: string }
let geo: THREE.BufferGeometry, skin: THREE.Mesh, poses: Record<string, Float32Array>;
const variants: Variant[] = [];
const vcMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.7, metalness: 0 });
// mask = pixels of the face chart (face weight 1), so the head cap, which every look draws in the base tone, does not count
const maskMat = new THREE.ShaderMaterial({
  vertexShader: 'attribute float faceW; varying float vF; void main() { vF = faceW; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
  fragmentShader: 'varying float vF; void main() { gl_FragColor = vec4(vec3(vF > 0.999 ? 1.0 : 0.0), 1.0); }',
});
const info: Record<string, unknown> = {};
let GT: Img, UV: { uv: Float32Array; tris: Uint32Array };

function setPose(p: string) {
  (geo.attributes.position.array as Float32Array).set(poses[p]);
  geo.attributes.position.needsUpdate = true;
  geo.computeVertexNormals();
}

let active: Variant | undefined;
function activate(v: Variant | 'mask') {
  if (active && active.look.group.parent) scene.remove(active.look.group);
  if (v === 'mask') { skin.material = maskMat; skin.visible = true; active = undefined; return; }
  active = v;
  if (v.mode === 'vertex') { skin.material = vcMat; skin.visible = true; return; }
  v.look.mode = v.mode;
  skin.material = v.look.material() ?? vcMat;
  skin.visible = v.look.meshVisible;
  scene.add(v.look.group);
}
function draw() {
  if (active && active.mode !== 'vertex') {
    active.look.update(geo.attributes.position.array as Float32Array, geo.attributes.normal.array as Float32Array, camera);
    active.look.prepass(camera);
  }
  renderer.render(scene, camera);
}
function pixels(): Uint8Array {
  const px = new Uint8Array(S * S * 4);
  gl.readPixels(0, 0, S, S, gl.RGBA, gl.UNSIGNED_BYTE, px);
  return px;
}
const toF = (px: Uint8Array) => { const f = new Float32Array(S * S * 3); for (let i = 0; i < S * S; i++) for (let k = 0; k < 3; k++) f[i * 3 + k] = px[i * 4 + k] / 255; return f; };

(window as any).setup = async (d: { rest: number[]; tris: number[]; ruv: number[]; poses: Record<string, number[]>; albedoSize: number; fitSize: number }) => {
  const obj = await (await fetch('/data/canonical_face_model.obj')).text();
  const { uv, tris: faceTris } = mediapipeUV(obj);
  let t = performance.now();
  const gt = demoAlbedo(d.albedoSize, uv, faceTris);
  GT = gt; UV = { uv, tris: faceTris };
  info.albedoMs = performance.now() - t;
  const fitImg: Img = { ...resample(gt, d.fitSize).small, mask: chartMask(d.fitSize, uv, faceTris) };
  geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(d.rest), 3));
  geo.setIndex(new THREE.BufferAttribute(Uint32Array.from(d.tris), 1));
  const ruv = Float32Array.from(d.ruv);
  // vertex colours: albedo at each render vertex (bilinear), base tone off the face
  const nV = ruv.length / 3, vc = new Float32Array(nV * 3);
  for (let i = 0; i < nV; i++) {
    const W = gt.w, x = Math.min(W - 1, Math.floor(ruv[i * 3] * W)), y = Math.min(W - 1, Math.floor(ruv[i * 3 + 1] * W));
    for (let k = 0; k < 3; k++) { const c = BASE_SKIN[k] + (gt.data[(y * W + x) * 3 + k] - BASE_SKIN[k]) * ruv[i * 3 + 2]; vc[i * 3 + k] = c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; }
  }
  geo.setAttribute('color', new THREE.BufferAttribute(vc, 3));
  poses = Object.fromEntries(Object.entries(d.poses).map(([k, v]) => [k, Float32Array.from(v)]));
  skin = new THREE.Mesh(geo, vcMat);
  skin.frustumCulled = false;
  scene.add(skin);
  const fits: Record<string, { splats: Splat2[]; ms: number }> = {};
  for (const [name, k, layout] of [['A1k', 1024, 'adaptive'], ['A4k', 4096, 'adaptive'], ['A16k', 16384, 'adaptive'], ['U4k', 4096, 'uniform']] as const) {
    t = performance.now();
    const splats = fitSplats(fitImg, k, { layout, overlap: 0.4, maxAspect: 4 });
    fits[name] = { splats, ms: performance.now() - t };
  }
  info.fitMs = Object.fromEntries(Object.entries(fits).map(([k, v]) => [k, v.ms]));
  const mk = (name: string, img: Img, splats: Splat2[], mode: LookMode | 'vertex', prims: string, bytes: number, note = '') => {
    const look = new SkinLook(renderer);
    look.setSkin(geo, ruv, Uint32Array.from(d.tris));
    look.setAppearance(img, splats, d.fitSize);
    variants.push({ name, look, mode, prims, bytes, note });
  };
  const empty: Splat2[] = [];
  mk(`texture ${d.albedoSize}² (reference)`, gt, empty, 'texture', `${nV} vertices`, d.albedoSize ** 2 * 3);
  for (const s of [256, 128, 64]) mk(`texture ${s}²`, resample(gt, s).small, empty, 'texture', `${nV} vertices`, s * s * 3);
  mk('vertex colours', gt, empty, 'vertex', `${nV} vertices`, nV * 3);
  for (const f of ['A1k', 'A4k', 'A16k'] as const) {
    const sp = fits[f].splats;
    mk(`adaptive splats ${sp.length}, live (sort-free)`, gt, sp, 'splats', `${sp.length} splats`, sp.length * 9);
  }
  for (const f of ['A4k', 'U4k'] as const) {
    const sp = fits[f].splats;
    mk(`${f === 'A4k' ? 'adaptive' : 'uniform'} splats ${sp.length}, baked to ${d.albedoSize}² texture`, renderSplats(sp, d.fitSize, d.albedoSize), empty, 'texture', `${nV} vertices`, sp.length * 9, 'texture built once at load');
  }
  mk(`dense sorted splats (3DGS-style, 1 per vertex)`, gt, empty, 'dense', `${nV} splats`, nV * 3);
  mk(`tangent rectangles ${fits.A4k.splats.length} (adaptive cells x1.25, no mesh)`, gt, fits.A4k.splats, 'rects', `${fits.A4k.splats.length} quads`, fits.A4k.splats.length * 9);
  for (const v of variants) if (v.mode === 'splats' || v.mode === 'rects') v.prims = `${v.look.splatCount} bound of ${v.prims}`;
  (window as any).ready = true;
  return info;
};

/** Image metrics of every variant vs the reference, per pose and view; PNGs of chosen shots. */
(window as any).quality = (shots: string[]) => {
  const out: { variant: string; pose: string; view: string; psnr: number; ssim: number; coverage: number }[] = [];
  const pngs: Record<string, string> = {};
  for (const pose of Object.keys(poses)) for (const view of Object.keys(VIEWS)) {
    setPose(pose); setView(view);
    activate('mask'); scene.background = new THREE.Color(0); draw();
    const m = pixels(), mask = new Uint8Array(S * S);
    for (let i = 0; i < S * S; i++) mask[i] = m[i * 4] > 128 ? 1 : 0;
    scene.background = new THREE.Color(0x15171c);
    let ref: Float32Array | undefined;
    for (const v of variants) {
      activate(v); draw(); draw();
      const px = pixels(), f = toF(px);
      if (!ref) ref = f;
      // coverage: masked pixels that differ from the background colour
      let cov = 0, n = 0;
      for (let i = 0; i < S * S; i++) if (mask[i]) { n++; if (Math.abs(px[i * 4] - 0x15) + Math.abs(px[i * 4 + 1] - 0x17) + Math.abs(px[i * 4 + 2] - 0x1c) > 6) cov++; }
      out.push({ variant: v.name, pose, view, psnr: v === variants[0] ? Infinity : psnr(f, ref, S * S, mask), ssim: ssim(f, ref, S, S, mask), coverage: cov / n });
      const key = `${pose}|${view}`;
      if (shots.includes(key)) pngs[`${v.name}|${key}`] = renderer.domElement.toDataURL('image/png');
    }
  }
  return { out, pngs };
};

/** Frame time: median of n frames (per-frame CPU update + prepass + draw + glFinish). */
const one = new Uint8Array(4);
(window as any).timing = (n: number, view: string) => {
  setView(view);
  const res: { variant: string; frameMs: number; cpuMs: number }[] = [];
  const poseNames = Object.keys(poses);
  for (const v of variants) {
    activate(v);
    const ft: number[] = [], ct: number[] = [];
    for (let i = 0; i < n + 3; i++) {
      setPose(poseNames[i % poseNames.length]); // the skin moves every frame, as in the app
      const t0 = performance.now();
      draw();
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, one); // waits for the frame (glFinish alone does not block in Chromium)
      const t1 = performance.now();
      if (i >= 3) { ft.push(t1 - t0); ct.push(v.mode === 'vertex' ? 0 : v.look.cpuMs); }
    }
    const med = (a: number[]) => [...a].sort((x, y) => x - y)[a.length >> 1];
    res.push({ variant: v.name, frameMs: med(ft), cpuMs: med(ct) });
  }
  return res;
};
/**
 * Photo loop: "photograph" the reference-textured face (front view, rendered), detect the
 * landmarks with MediaPipe, unwrap the photo into the chart and compare with the true demo
 * skin. Lighting is baked into a photo, so this bounds what a single photo can give.
 */
(window as any).photoLoop = async (views: string[]) => {
  const files = await FilesetResolver.forVisionTasks('/mediapipe');
  const lm = await FaceLandmarker.createFromOptions(files, { baseOptions: { modelAssetPath: '/models/face_landmarker.task', delegate: 'CPU' }, runningMode: 'IMAGE', numFaces: 1 });
  const res: { view: string; detected: boolean; unwrapMs: number; psnr: number; ssim: number; psnrCentre: number; gain?: number[]; psnrGain?: number; psnrGainCentre?: number; ssimGain?: number; delit?: { psnr: number; ssim: number; rawSkin: number; rawSkinGain: number; delitGain: number }; png: string; photo: string }[] = [];
  for (const view of views) {
    setPose('neutral'); setView(view); activate(variants[0]); draw();
    const px = pixels(), flipped = new Uint8ClampedArray(S * S * 4);
    for (let y = 0; y < S; y++) flipped.set(px.subarray((S - 1 - y) * S * 4, (S - y) * S * 4), y * S * 4);
    const image = new ImageData(flipped, S, S);
    const photo = renderer.domElement.toDataURL('image/png');
    const det = lm.detect(image).faceLandmarks[0];
    if (!det) { res.push({ view, detected: false, unwrapMs: 0, psnr: NaN, ssim: NaN, psnrCentre: NaN, png: '', photo }); continue; }
    const t = performance.now();
    const un = unwrapPhoto({ width: S, height: S, data: flipped }, det, UV.uv, UV.tris, GT.w);
    const ms = performance.now() - t;
    // centre = the chart within 0.3 of its middle (eyes, nose, mouth, inner cheeks)
    const W = GT.w, centre = new Uint8Array(W * W);
    for (let y = 0; y < W; y++) for (let x = 0; x < W; x++) centre[y * W + x] = GT.mask![y * W + x] && Math.abs(x / W - 0.5) < 0.3 && Math.abs(y / W - 0.5) < 0.3 ? 1 : 0;
    const c = document.createElement('canvas'); c.width = W; c.height = W;
    const g = c.getContext('2d')!, id = g.createImageData(W, W);
    for (let y = 0; y < W; y++) for (let x = 0; x < W; x++) { const i = ((W - 1 - y) * W + x) * 3, o = (y * W + x) * 4; id.data[o] = un.data[i] * 255; id.data[o + 1] = un.data[i + 1] * 255; id.data[o + 2] = un.data[i + 2] * 255; id.data[o + 3] = 255; }
    g.putImageData(id, 0, 0);
    const dl = delight(un, un.seen, 24 * (W / 1024));
    const skinPx = new Uint8Array(W * W); // chart pixels showing skin (not the background through the eye and mouth holes of the rendered face)
    for (let i = 0; i < W * W; i++) skinPx[i] = GT.mask![i] && Math.max(un.data[i * 3], un.data[i * 3 + 1], un.data[i * 3 + 2]) > 0.15 ? 1 : 0;
    const fitGain = (im: Img) => { const g = [0, 1, 2].map((k) => { let ab = 0, bb = 0; for (let i = 0; i < W * W; i++) if (skinPx[i]) { ab += GT.data[i * 3 + k] * im.data[i * 3 + k]; bb += im.data[i * 3 + k] ** 2; } return ab / bb; }); return im.data.map((v, i) => Math.min(1, v * g[i % 3])); };
    const delit = { psnr: psnr(dl.data, GT.data, W * W, skinPx), ssim: ssim(dl.data, GT.data, W, W, skinPx), rawSkin: psnr(un.data, GT.data, W * W, skinPx), rawSkinGain: psnr(fitGain(un), GT.data, W * W, skinPx), delitGain: psnr(fitGain(dl), GT.data, W * W, skinPx) };
    // best per-channel gain (exposure / white balance): the rendered photo is lit, the albedo is not
    const gain = [0, 1, 2].map((k) => { let ab = 0, bb = 0; for (let i = 0; i < W * W; i++) if (GT.mask![i]) { ab += GT.data[i * 3 + k] * un.data[i * 3 + k]; bb += un.data[i * 3 + k] ** 2; } return ab / bb; });
    const gained = un.data.map((v, i) => Math.min(1, v * gain[i % 3]));
    res.push({ view, detected: true, unwrapMs: ms, psnr: psnr(un.data, GT.data, W * W, GT.mask), ssim: ssim(un.data, GT.data, W, W, GT.mask), psnrCentre: psnr(un.data, GT.data, W * W, centre), gain, psnrGain: psnr(gained, GT.data, W * W, GT.mask), psnrGainCentre: psnr(gained, GT.data, W * W, centre), ssimGain: ssim(gained, GT.data, W, W, GT.mask), delit, png: c.toDataURL('image/png'), photo });
  }
  return res;
};
(window as any).variantInfo = () => variants.map((v) => ({ name: v.name, mode: v.mode, prims: v.prims, bytes: v.bytes, note: v.note }));
(window as any).loaded = true;
