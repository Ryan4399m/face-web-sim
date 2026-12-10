// Skin appearance for the simulated face (decision log 29): colour lives in the
// MediaPipe UV chart of the face, so a photo, a procedural demo skin and every
// splat representation share one parameterisation that the FEM skin carries.
//
// Pieces (all pure TypeScript, no WebGL, so they run in tests and benches):
//  - mediapipeUV: per-landmark UV from the canonical model's `vt` records;
//  - skinRenderUV: UV + "on the face" weight for each vertex of the embedded
//    render skin (same vertex order as layers.ts makeRender);
//  - demoAlbedo: a procedural skin (tone, lips, brows, lash line, blush,
//    freckles, pores) used when no photo is loaded and as benchmark ground truth;
//  - unwrapPhoto: photo + 468 detected landmarks -> albedo in the UV chart;
//  - fitSplats: training-free adaptive 2D Gaussians (kd split on colour error,
//    closed-form colours + a few normalised-residual sweeps);
//  - renderSplats: order-independent normalised splatting into an image (the
//    "baked" form; Botsch et al. 2005 normalisation);
//  - bindSplats / splatFrames: bind each Gaussian to a render triangle so it
//    follows the simulated skin with that triangle's full affine deformation;
//  - psnr / ssim on images.

import { subdivide } from './embed';

/** RGB image, values 0..1 (sRGB-encoded). Row y holds v = (y + 0.5) / h (bottom-up, like GL). */
export interface Img { w: number; h: number; data: Float32Array; mask?: Uint8Array }

export const N_FACE = 468;
/** sRGB base skin tone used off the face chart (cap, scalp) and to fill photo holes */
export const BASE_SKIN: [number, number, number] = [0.878, 0.706, 0.604]; // = the default skin material colour 0xe0b49a

export function makeImg(w: number, h: number, fill?: readonly number[]): Img {
  const data = new Float32Array(w * h * 3);
  if (fill) for (let i = 0; i < w * h; i++) data.set(fill, i * 3);
  return { w, h, data };
}

/** Per-landmark UV (2 per id) and the face triangles (vertex ids) of the canonical MediaPipe model. */
export function mediapipeUV(objText: string): { uv: Float32Array; tris: Uint32Array } {
  const vt: number[] = [];
  const uv = new Float32Array(N_FACE * 2).fill(NaN);
  const tris: number[] = [];
  for (const line of objText.split('\n')) {
    const s = line.trim().split(/\s+/);
    if (s[0] === 'vt') vt.push(+s[1], +s[2]);
    else if (s[0] === 'f') {
      const c = s.slice(1).map((t) => t.split('/').map((q) => parseInt(q, 10) - 1));
      for (const [v, t] of c) if (t >= 0) { uv[v * 2] = vt[t * 2]; uv[v * 2 + 1] = vt[t * 2 + 1]; }
      for (let i = 1; i + 1 < c.length; i++) tris.push(c[0][0], c[i][0], c[i + 1][0]);
    }
  }
  return { uv, tris: Uint32Array.from(tris) };
}

/**
 * UV and face weight (u, v, w) per render-skin vertex. Skin nodes 0..467 are MediaPipe
 * landmarks (w = 1); head-cap nodes take the UV of the nearest landmark and w = 0, so the
 * renderer blends to the base tone there. Values are carried through the same midpoint
 * subdivision as the render mesh's offset field, which has the render mesh's vertex order.
 */
export function skinRenderUV(rest: ArrayLike<number>, skinTris: ArrayLike<number>, uv: Float32Array, subdivisions = 2): Float32Array {
  const ids = [...new Set(Array.from(skinTris))].sort((a, b) => a - b);
  const map = new Map<number, number>(ids.map((v, i) => [v, i]));
  const face = ids.filter((v) => v < N_FACE);
  const val: number[] = [];
  for (const v of ids) {
    let src = v;
    if (v >= N_FACE) {
      let best = Infinity;
      for (const f of face) {
        const d = (rest[v * 3] - rest[f * 3]) ** 2 + (rest[v * 3 + 1] - rest[f * 3 + 1]) ** 2 + (rest[v * 3 + 2] - rest[f * 3 + 2]) ** 2;
        if (d < best) { best = d; src = f; }
      }
    }
    val.push(uv[src * 2], uv[src * 2 + 1], v < N_FACE ? 1 : 0);
  }
  let s = { pos: val, tris: Array.from(skinTris, (v) => map.get(v)!) };
  for (let i = 0; i < subdivisions; i++) s = subdivide(s.pos, s.tris);
  return Float32Array.from(s.pos);
}

// ------------------------------------------------------------------ rasterising helpers

/** Calls fn(x, y, b0, b1, b2) for pixel centres inside the triangle (pixel coords). */
function rasterTri(ax: number, ay: number, bx: number, by: number, cx: number, cy: number, w: number, h: number, fn: (x: number, y: number, b0: number, b1: number, b2: number) => void) {
  const det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
  if (Math.abs(det) < 1e-12) return;
  const x0 = Math.max(0, Math.floor(Math.min(ax, bx, cx))), x1 = Math.min(w - 1, Math.ceil(Math.max(ax, bx, cx)));
  const y0 = Math.max(0, Math.floor(Math.min(ay, by, cy))), y1 = Math.min(h - 1, Math.ceil(Math.max(ay, by, cy)));
  for (let y = y0; y <= y1; y++)
    for (let x = x0; x <= x1; x++) {
      const px = x + 0.5, py = y + 0.5;
      const b1 = ((px - ax) * (cy - ay) - (cx - ax) * (py - ay)) / det;
      const b2 = ((bx - ax) * (py - ay) - (px - ax) * (by - ay)) / det;
      const b0 = 1 - b1 - b2;
      if (b0 >= -1e-6 && b1 >= -1e-6 && b2 >= -1e-6) fn(x, y, b0, b1, b2);
    }
}

/** Pixels covered by the MediaPipe face triangles in the UV chart. */
export function chartMask(size: number, uv: Float32Array, tris: Uint32Array): Uint8Array {
  const m = new Uint8Array(size * size);
  for (let f = 0; f < tris.length; f += 3) {
    const [a, b, c] = [tris[f], tris[f + 1], tris[f + 2]];
    rasterTri(uv[a * 2] * size, uv[a * 2 + 1] * size, uv[b * 2] * size, uv[b * 2 + 1] * size, uv[c * 2] * size, uv[c * 2 + 1] * size, size, size, (x, y) => (m[y * size + x] = 1));
  }
  return m;
}

/** Signed distance (pixels, negative inside) from a point to a closed polygon. */
function polyDist(px: number, py: number, P: number[][]): number {
  let d = Infinity, inside = false;
  for (let i = 0, j = P.length - 1; i < P.length; j = i++) {
    const [xi, yi] = P[i], [xj, yj] = P[j];
    if (yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) inside = !inside;
    const ex = xi - xj, ey = yi - yj, l2 = ex * ex + ey * ey;
    const t = l2 > 0 ? Math.max(0, Math.min(1, ((px - xj) * ex + (py - yj) * ey) / l2)) : 0;
    d = Math.min(d, Math.hypot(px - xj - t * ex, py - yj - t * ey));
  }
  return inside ? -d : d;
}

function hash2(x: number, y: number, seed: number): number {
  let h = (x * 374761393 + y * 668265263 + seed * 1442695041) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}
/** smooth value noise in [0, 1], cell size 1 */
function vnoise(x: number, y: number, seed: number): number {
  const xi = Math.floor(x), yi = Math.floor(y), fx = x - xi, fy = y - yi;
  const sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
  const a = hash2(xi, yi, seed), b = hash2(xi + 1, yi, seed), c = hash2(xi, yi + 1, seed), d = hash2(xi + 1, yi + 1, seed);
  return a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy;
}
const smooth01 = (e0: number, e1: number, x: number) => { const t = Math.max(0, Math.min(1, (x - e0) / (e1 - e0))); return t * t * (3 - 2 * t); };
const mix3 = (a: number[], b: readonly number[], t: number) => { for (let k = 0; k < 3; k++) a[k] += (b[k] - a[k]) * t; };

// MediaPipe contours used by the demo skin
const LIPS_OUT = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185];
const LIPS_IN = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191];
const BROW_R = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46];
const BROW_L = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276];
const EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
const EYE_L = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466];

/**
 * Procedural demo skin in the UV chart (sRGB). Deterministic for a seed. Not a model of
 * real skin: it has the structure that matters for the benchmark (large smooth areas on
 * cheeks and forehead; sharp, small features at lips, brows and lash lines; pore- and
 * freckle-scale noise), and it gives the app a non-flat skin without shipping a photo.
 */
export function demoAlbedo(size: number, uv: Float32Array, tris: Uint32Array, seed = 7): Img {
  const img = makeImg(size, size);
  img.mask = chartMask(size, uv, tris);
  const poly = (ids: number[]) => ids.map((i) => [uv[i * 2] * size, uv[i * 2 + 1] * size]);
  const lipsO = poly(LIPS_OUT), lipsI = poly(LIPS_IN), browR = poly(BROW_R), browL = poly(BROW_L), eyeR = poly(EYE_R), eyeL = poly(EYE_L);
  const at = (i: number) => [uv[i * 2] * size, uv[i * 2 + 1] * size];
  const cheekR = at(50), cheekL = at(280), nose = at(4), chin = at(152), forehead = at(151);
  const px = size / 1024; // features are designed at 1024 px
  const bbox = (P: number[][], pad: number) => [Math.min(...P.map((p) => p[0])) - pad, Math.max(...P.map((p) => p[0])) + pad, Math.min(...P.map((p) => p[1])) - pad, Math.max(...P.map((p) => p[1])) + pad];
  const inBox = (b: number[], x: number, y: number) => x >= b[0] && x <= b[1] && y >= b[2] && y <= b[3];
  const bLips = bbox(lipsO, 12 * px), bBrowR = bbox(browR, 12 * px), bBrowL = bbox(browL, 12 * px), bEyeR = bbox(eyeR, 14 * px), bEyeL = bbox(eyeL, 14 * px);
  const c = [0, 0, 0];
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      const X = x + 0.5, Y = y + 0.5, u = X / size, v = Y / size;
      c[0] = BASE_SKIN[0]; c[1] = BASE_SKIN[1]; c[2] = BASE_SKIN[2];
      // low-frequency tone: lighter forehead, warmer lower face, mottling
      mix3(c, [0.9, 0.72, 0.62], smooth01(0.55, 0.95, v) * 0.6);
      mix3(c, [0.8, 0.57, 0.48], smooth01(0.45, 0.1, v) * 0.35);
      const mott = vnoise(u * 9, v * 9, seed) - 0.5;
      for (let k = 0; k < 3; k++) c[k] += mott * 0.05;
      // blush on cheeks and nose tip, slight shadow under the chin line
      for (const [cx, cy, r, a] of [[cheekR[0], cheekR[1], 70, 0.35], [cheekL[0], cheekL[1], 70, 0.35], [nose[0], nose[1], 40, 0.25], [chin[0], chin[1], 60, 0.12]] as number[][]) {
        const d2 = ((X - cx) ** 2 + (Y - cy) ** 2) / (r * px) ** 2;
        if (d2 < 9) mix3(c, [0.86, 0.5, 0.48], a * Math.exp(-0.5 * d2));
      }
      { const d2 = ((X - forehead[0]) ** 2 + (Y - forehead[1]) ** 2) / (160 * px) ** 2; if (d2 < 9) mix3(c, [0.93, 0.78, 0.68], 0.25 * Math.exp(-0.5 * d2)); }
      // freckles over nose and cheeks: sparse small dots on a jittered grid
      {
        const g = 9 * px, gx = Math.floor(X / g), gy = Math.floor(Y / g);
        for (let oy = -1; oy <= 1; oy++) for (let ox = -1; ox <= 1; ox++) {
          const hx = gx + ox, hy = gy + oy;
          if (hash2(hx, hy, seed + 3) > 0.13) continue;
          const fx = (hx + hash2(hx, hy, seed + 4)) * g, fy = (hy + hash2(hx, hy, seed + 5)) * g;
          const dn = Math.min(Math.hypot(fx - nose[0], fy - nose[1] + 30 * px), Math.hypot(fx - cheekR[0], fy - cheekR[1]) * 1.3, Math.hypot(fx - cheekL[0], fy - cheekL[1]) * 1.3);
          if (dn > 120 * px) continue;
          const r = (1.4 + 1.6 * hash2(hx, hy, seed + 6)) * px;
          const d2 = ((X - fx) ** 2 + (Y - fy) ** 2) / (r * r);
          if (d2 < 9) mix3(c, [0.62, 0.4, 0.3], 0.55 * Math.exp(-0.5 * d2) * (1 - dn / (120 * px)));
        }
      }
      // pores: fine high-frequency noise
      const pore = vnoise(X / (2.2 * px), Y / (2.2 * px), seed + 1) - 0.5;
      for (let k = 0; k < 3; k++) c[k] += pore * 0.05;
      // lips: vermilion with vertical texture lines, darker inner line
      if (inBox(bLips, X, Y)) {
        const d = polyDist(X, Y, lipsO), di = polyDist(X, Y, lipsI);
        const w = smooth01(2.5 * px, -2.5 * px, d);
        if (w > 0) {
          const lines = 0.5 + 0.5 * Math.sin((X / px) * 0.9 + 3 * vnoise(X / (8 * px), Y / (8 * px), seed + 2));
          mix3(c, [0.74 - 0.06 * lines, 0.36 - 0.04 * lines, 0.38 - 0.03 * lines], w * 0.92);
        }
        if (di < 4 * px) mix3(c, [0.35, 0.12, 0.13], smooth01(4 * px, -1 * px, di) * 0.85);
      }
      // brows: hair strokes along the brow (anisotropic noise), soft edge
      for (const [P, b, dir] of [[browR, bBrowR, 1], [browL, bBrowL, -1]] as [number[][], number[], number][]) {
        if (!inBox(b, X, Y)) continue;
        const d = polyDist(X, Y, P);
        const w = smooth01(3 * px, -3 * px, d);
        if (w <= 0) continue;
        const a = 0.35 * dir; // hairs slope up and outwards
        const s = (X * Math.cos(a) + Y * Math.sin(a)) / px, t = (-X * Math.sin(a) + Y * Math.cos(a)) / px;
        const hair = vnoise(s / 14, t / 1.6, seed + 9);
        mix3(c, [0.24, 0.16, 0.12], w * (0.45 + 0.5 * hair));
      }
      // lash line and darker upper lid crease around each eye
      for (const [P, b] of [[eyeR, bEyeR], [eyeL, bEyeL]] as [number[][], number[]][]) {
        if (!inBox(b, X, Y)) continue;
        const d = polyDist(X, Y, P);
        if (d < 0) mix3(c, [0.95, 0.93, 0.9], 0.7); // eyeball area of the chart (covered by the eyes in the app)
        else {
          mix3(c, [0.17, 0.11, 0.1], 0.85 * Math.exp(-0.5 * (d / (1.6 * px)) ** 2));
          mix3(c, [0.62, 0.46, 0.42], 0.35 * Math.exp(-0.5 * ((d - 9 * px) / (4 * px)) ** 2));
        }
      }
      const o = (y * size + x) * 3;
      for (let k = 0; k < 3; k++) img.data[o + k] = Math.max(0, Math.min(1, c[k]));
    }
  return img;
}

/**
 * Photo -> albedo in the UV chart. `lms` are the detector's normalised landmarks (x, y in
 * [0, 1] image coordinates, y down). Each face triangle that faces the camera (same winding
 * in the image as in the chart and not grazing) is resampled with bilinear filtering;
 * chart pixels that no visible triangle covers are filled by pull-push from their
 * neighbours (Gortler et al. 1996), then the base tone. Lighting in the photo stays baked in
 * (see delight).
 */
export function unwrapPhoto(photo: { width: number; height: number; data: ArrayLike<number> }, lms: ArrayLike<{ x: number; y: number }>, uv: Float32Array, tris: Uint32Array, size: number, minAreaRatio = 0.4): Img & { seen: Uint8Array } {
  const img = makeImg(size, size);
  const mask = chartMask(size, uv, tris);
  const got = new Uint8Array(size * size);
  const W = photo.width, H = photo.height, D = photo.data;
  const sample = (x: number, y: number, out: number[]) => {
    x = Math.max(0, Math.min(W - 1.001, x - 0.5)); y = Math.max(0, Math.min(H - 1.001, y - 0.5));
    const x0 = Math.floor(x), y0 = Math.floor(y), fx = x - x0, fy = y - y0;
    for (let k = 0; k < 3; k++) {
      const p = (yy: number, xx: number) => D[(yy * W + xx) * 4 + k];
      out[k] = ((p(y0, x0) * (1 - fx) + p(y0, x0 + 1) * fx) * (1 - fy) + (p(y0 + 1, x0) * (1 - fx) + p(y0 + 1, x0 + 1) * fx) * fy) / 255;
    }
  };
  const c = [0, 0, 0];
  const area = (P: number[][]) => (P[1][0] - P[0][0]) * (P[2][1] - P[0][1]) - (P[2][0] - P[0][0]) * (P[1][1] - P[0][1]);
  const ratio: number[] = [];
  for (let f = 0; f < tris.length; f += 3) {
    const t = [tris[f], tris[f + 1], tris[f + 2]];
    const r = -area(t.map((i) => [lms[i].x * W, lms[i].y * H])) / (area(t.map((i) => [uv[i * 2] * size, uv[i * 2 + 1] * size])) || 1e-12);
    ratio.push(r);
  }
  const med = [...ratio].filter((r) => r > 0).sort((a, b) => a - b)[Math.floor(ratio.filter((r) => r > 0).length / 2)] ?? 1;
  for (let f = 0; f < tris.length; f += 3) {
    const t = [tris[f], tris[f + 1], tris[f + 2]];
    const P = t.map((i) => [lms[i].x * W, lms[i].y * H]);
    const U = t.map((i) => [uv[i * 2] * size, uv[i * 2 + 1] * size]);
    // image y points down, chart v points up, so a visible triangle has a positive ratio;
    // reject back-facing and grazing ones (image/chart area ratio below minAreaRatio x the median):
    // near the silhouette they pick up background and hair
    if (!(ratio[f / 3] > minAreaRatio * med)) continue;
    rasterTri(U[0][0], U[0][1], U[1][0], U[1][1], U[2][0], U[2][1], size, size, (x, y, b0, b1, b2) => {
      sample(b0 * P[0][0] + b1 * P[1][0] + b2 * P[2][0], b0 * P[0][1] + b1 * P[1][1] + b2 * P[2][1], c);
      img.data.set(c, (y * size + x) * 3);
      got[y * size + x] = 1;
    });
  }
  pullPush(img, got, mask);
  img.mask = mask;
  return { ...img, seen: got };
}

/** Gaussian blur (three box passes per axis) of a scalar field, normalised by the blurred weights. */
function blurNormalised(v: Float32Array, wt: Float32Array, w: number, h: number, sigma: number): Float32Array {
  const r = Math.max(1, Math.round(Math.sqrt((12 * sigma * sigma) / 3 + 1) / 2)); // box half-width for 3 passes
  const pass = (a: Float32Array) => {
    const tmp = new Float32Array(a.length), out = new Float32Array(a.length);
    for (let y = 0; y < h; y++) { let s = 0; for (let x = -r; x <= r; x++) s += a[y * w + Math.min(w - 1, Math.max(0, x))]; for (let x = 0; x < w; x++) { tmp[y * w + x] = s; s += a[y * w + Math.min(w - 1, x + r + 1)] - a[y * w + Math.max(0, x - r)]; } }
    for (let x = 0; x < w; x++) { let s = 0; for (let y = -r; y <= r; y++) s += tmp[Math.min(h - 1, Math.max(0, y)) * w + x]; for (let y = 0; y < h; y++) { out[y * w + x] = s; s += tmp[Math.min(h - 1, y + r + 1) * w + x] - tmp[Math.max(0, y - r) * w + x]; } }
    return out;
  };
  let a = v.map((x, i) => x * wt[i]), b = wt.slice();
  for (let k = 0; k < 3; k++) { a = pass(a); b = pass(b); }
  return a.map((x, i) => (b[i] > 1e-6 ? x / b[i] : 0));
}

/**
 * Cheap de-lighting of an unwrapped photo (self-quotient image, Wang et al. 2004): divide by
 * the photo's own low-frequency luminance (Gaussian, `sigma` chart pixels, over the seen
 * pixels) and rescale to the mean luminance, so the renderer's lights do not shade the face
 * a second time. Removes smooth albedo changes too (e.g. blush) at scales above sigma.
 */
export function delight(img: Img, seen: Uint8Array, sigma: number): Img {
  const n = img.w * img.h, L = new Float32Array(n), wt = new Float32Array(n);
  let mean = 0, cnt = 0;
  for (let i = 0; i < n; i++) {
    L[i] = 0.299 * img.data[i * 3] + 0.587 * img.data[i * 3 + 1] + 0.114 * img.data[i * 3 + 2];
    if (seen[i]) { wt[i] = 1; mean += L[i]; cnt++; }
  }
  mean /= Math.max(1, cnt);
  const S = blurNormalised(L, wt, img.w, img.h, sigma);
  const out = makeImg(img.w, img.h);
  out.mask = img.mask;
  for (let i = 0; i < n; i++) {
    const g = S[i] > 0.02 ? mean / S[i] : 1;
    for (let k = 0; k < 3; k++) out.data[i * 3 + k] = Math.min(1, img.data[i * 3 + k] * g);
  }
  return out;
}

/** Fill pixels with got = 0 (inside mask) from a mip pyramid of the known ones. */
function pullPush(img: Img, got: Uint8Array, mask: Uint8Array) {
  const levels: { w: number; c: Float32Array; a: Float32Array }[] = [];
  let w = img.w, c = new Float32Array(img.data), a = Float32Array.from(got);
  for (let i = 0; i < w * w; i++) if (!a[i]) c.fill(0, i * 3, i * 3 + 3);
  levels.push({ w, c, a });
  while (w > 1) {
    const n = w >> 1, nc = new Float32Array(n * n * 3), na = new Float32Array(n * n);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      let s = 0;
      for (const [dx, dy] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
        const j = (y * 2 + dy) * w + x * 2 + dx, aj = a[j];
        s += aj;
        for (let k = 0; k < 3; k++) nc[(y * n + x) * 3 + k] += c[j * 3 + k] * aj;
      }
      if (s > 0) for (let k = 0; k < 3; k++) nc[(y * n + x) * 3 + k] /= s;
      na[y * n + x] = Math.min(1, s);
    }
    w = n; c = nc; a = na;
    levels.push({ w, c, a });
  }
  for (let l = levels.length - 2; l >= 0; l--) {
    const L = levels[l], U = levels[l + 1];
    for (let y = 0; y < L.w; y++) for (let x = 0; x < L.w; x++) {
      const i = y * L.w + x, j = Math.min(U.w - 1, y >> 1) * U.w + Math.min(U.w - 1, x >> 1);
      const t = 1 - L.a[i];
      if (t <= 0) continue;
      const src = U.a[j] > 0 ? U.c.subarray(j * 3, j * 3 + 3) : BASE_SKIN;
      for (let k = 0; k < 3; k++) L.c[i * 3 + k] = L.c[i * 3 + k] * (1 - t) + src[k] * t;
      L.a[i] = 1;
    }
  }
  for (let i = 0; i < img.w * img.w; i++) if (mask[i] && !got[i]) img.data.set(levels[0].c.subarray(i * 3, i * 3 + 3), i * 3);
}

// ------------------------------------------------------------------ adaptive Gaussians

/** An axis-aligned 2D Gaussian in the UV chart (pixel units of the image it was fitted on). */
export interface Splat2 {
  x: number; y: number; // centre
  sx: number; sy: number; // standard deviations
  hw: number; hh: number; // half size of its kd cell (used by the rectangle variant)
  c: [number, number, number]; // sRGB colour
}

export interface FitOptions {
  /** 'adaptive' = kd split on colour error (larger splats where colour is flat); 'uniform' = regular grid */
  layout?: 'adaptive' | 'uniform';
  /** sigma as a fraction of the cell size (0.5 = std is half the cell width) */
  overlap?: number;
  /** normalised-residual colour sweeps after the cell means */
  sweeps?: number;
  /** smallest cell side, pixels */
  minCell?: number;
  /** cells longer than this ratio are always split across their long side (limits streaks) */
  maxAspect?: number;
}

/**
 * Training-free splat fit: cells of a kd-tree are split where the colour's sum of squared
 * deviation is largest (O(1) per cell from summed-area tables) until there are `k` cells
 * inside the chart; each cell becomes one axis-aligned Gaussian with the cell's mean
 * colour; then `sweeps` Jacobi-style corrections c_i += sum_p w_ip (I_p - R_p) / sum_p w_ip
 * against the normalised splat image R. No gradient descent, no camera, about a second
 * for 4k splats on a 512 px chart in Node.
 */
export function fitSplats(img: Img, k: number, opts: FitOptions = {}): Splat2[] {
  const { layout = 'adaptive', overlap = 0.5, sweeps = 4, minCell = 1, maxAspect = Infinity } = opts;
  const W = img.w, H = img.h, M = img.mask;
  const S = (W + 1) * (H + 1);
  const sat = Array.from({ length: 5 }, () => new Float64Array(S)); // n, r, g, b, sum of squares
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x, m = M ? M[i] : 1, j = (y + 1) * (W + 1) + x + 1;
    const r = img.data[i * 3], g = img.data[i * 3 + 1], b = img.data[i * 3 + 2];
    const v = [m, m * r, m * g, m * b, m * (r * r + g * g + b * b)];
    for (let q = 0; q < 5; q++) sat[q][j] = v[q] + sat[q][j - 1] + sat[q][j - W - 1] - sat[q][j - W - 2];
  }
  const box = (q: number, x0: number, y0: number, x1: number, y1: number) => { const s = sat[q], w = W + 1; return s[y1 * w + x1] - s[y0 * w + x1] - s[y1 * w + x0] + s[y0 * w + x0]; };
  interface Cell { x0: number; y0: number; x1: number; y1: number; n: number; sse: number }
  const cell = (x0: number, y0: number, x1: number, y1: number): Cell => {
    const n = box(0, x0, y0, x1, y1);
    if (n <= 0) return { x0, y0, x1, y1, n: 0, sse: 0 };
    const r = box(1, x0, y0, x1, y1), g = box(2, x0, y0, x1, y1), b = box(3, x0, y0, x1, y1);
    return { x0, y0, x1, y1, n, sse: box(4, x0, y0, x1, y1) - (r * r + g * g + b * b) / n };
  };
  let leaves: Cell[] = [];
  if (layout === 'uniform') {
    // largest square grid with at most k occupied cells
    let lo = 1, hi = W;
    const count = (s: number) => { let c = 0; for (let y = 0; y < H; y += s) for (let x = 0; x < W; x += s) if (box(0, x, y, Math.min(W, x + s), Math.min(H, y + s)) > 0) c++; return c; };
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (count(m) > k) lo = m; else hi = m; }
    for (let y = 0; y < H; y += hi) for (let x = 0; x < W; x += hi) { const c = cell(x, y, Math.min(W, x + hi), Math.min(H, y + hi)); if (c.n > 0) leaves.push(c); }
  } else {
    // max-heap on sse
    const heap: Cell[] = [];
    const push = (c: Cell) => { heap.push(c); let i = heap.length - 1; while (i > 0) { const p = (i - 1) >> 1; if (heap[p].sse >= heap[i].sse) break; [heap[p], heap[i]] = [heap[i], heap[p]]; i = p; } };
    const pop = () => { const top = heap[0], last = heap.pop()!; if (heap.length) { heap[0] = last; let i = 0; for (;;) { const l = 2 * i + 1, r = l + 1; let m = i; if (l < heap.length && heap[l].sse > heap[m].sse) m = l; if (r < heap.length && heap[r].sse > heap[m].sse) m = r; if (m === i) break; [heap[m], heap[i]] = [heap[i], heap[m]]; i = m; } } return top; };
    const done: Cell[] = [];
    const root = cell(0, 0, W, H);
    push(root);
    let count = 1;
    while (count < k && heap.length) {
      const c = pop();
      const w = c.x1 - c.x0, h = c.y1 - c.y0;
      const opts2: Cell[][] = [];
      if (w >= 2 * minCell && h <= (maxAspect * w) / 2) { const m = (c.x0 + c.x1) >> 1; opts2.push([cell(c.x0, c.y0, m, c.y1), cell(m, c.y0, c.x1, c.y1)]); }
      if (h >= 2 * minCell && w <= (maxAspect * h) / 2) { const m = (c.y0 + c.y1) >> 1; opts2.push([cell(c.x0, c.y0, c.x1, m), cell(c.x0, m, c.x1, c.y1)]); }
      if (!opts2.length) { done.push(c); continue; }
      // the split with the larger error reduction; prefer the longer side on ties (keeps cells squarish)
      let best = opts2[0], bestScore = -Infinity;
      for (const o of opts2) {
        const longer = (o[0].x1 - o[0].x0 < w) === (w >= h);
        const score = c.sse - o[0].sse - o[1].sse + (longer ? 1e-9 * c.sse + 1e-12 : 0);
        if (score > bestScore) { bestScore = score; best = o; }
      }
      const kids = best.filter((q) => q.n > 0);
      count += kids.length - 1;
      for (const q of kids) push(q);
    }
    leaves = [...heap, ...done].filter((c) => c.n > 0);
  }
  const splats: Splat2[] = leaves.map((c) => {
    const n = c.n;
    const w = c.x1 - c.x0, h = c.y1 - c.y0;
    return {
      x: (c.x0 + c.x1) / 2, y: (c.y0 + c.y1) / 2, sx: Math.max(0.35, overlap * w), sy: Math.max(0.35, overlap * h), hw: w / 2, hh: h / 2,
      c: [box(1, c.x0, c.y0, c.x1, c.y1) / n, box(2, c.x0, c.y0, c.x1, c.y1) / n, box(3, c.x0, c.y0, c.x1, c.y1) / n],
    };
  });
  for (let s = 0; s < sweeps; s++) sweep(splats, img);
  return splats;
}

const CUT = 3; // kernels are cut at 3 sigma

function forFootprint(sp: Splat2, scale: number, w: number, h: number, fn: (i: number, wt: number) => void) {
  const cx = sp.x * scale, cy = sp.y * scale, sx = sp.sx * scale, sy = sp.sy * scale;
  const x0 = Math.max(0, Math.floor(cx - CUT * sx)), x1 = Math.min(w - 1, Math.ceil(cx + CUT * sx));
  const y0 = Math.max(0, Math.floor(cy - CUT * sy)), y1 = Math.min(h - 1, Math.ceil(cy + CUT * sy));
  for (let y = y0; y <= y1; y++) {
    const dy = (y + 0.5 - cy) / sy;
    if (Math.abs(dy) > CUT) continue;
    for (let x = x0; x <= x1; x++) {
      const dx = (x + 0.5 - cx) / sx;
      const r2 = dx * dx + dy * dy;
      if (r2 <= CUT * CUT) fn(y * w + x, Math.exp(-0.5 * r2));
    }
  }
}

function sweep(splats: Splat2[], img: Img) {
  const R = renderSplats(splats, img.w, img.w);
  const num = new Float64Array(splats.length * 3), den = new Float64Array(splats.length);
  splats.forEach((sp, s) => forFootprint(sp, 1, img.w, img.h, (i, wt) => {
    if (img.mask && !img.mask[i]) return;
    den[s] += wt;
    for (let k = 0; k < 3; k++) num[s * 3 + k] += wt * (img.data[i * 3 + k] - R.data[i * 3 + k]);
  }));
  splats.forEach((sp, s) => { if (den[s] > 0) for (let k = 0; k < 3; k++) sp.c[k] = Math.max(0, Math.min(1, sp.c[k] + num[s * 3 + k] / den[s])); });
}

/**
 * Order-independent normalised splatting: R_p = sum_i w_ip c_i / sum_i w_ip, rendered at
 * `size` px (splats were fitted at `fitSize`). Pixels no splat reaches stay 0 and unmasked.
 */
export function renderSplats(splats: Splat2[], fitSize: number, size: number): Img {
  const img = makeImg(size, size);
  const acc = new Float64Array(size * size);
  const sc = size / fitSize;
  for (const sp of splats) forFootprint(sp, sc, size, size, (i, wt) => {
    acc[i] += wt;
    img.data[i * 3] += wt * sp.c[0]; img.data[i * 3 + 1] += wt * sp.c[1]; img.data[i * 3 + 2] += wt * sp.c[2];
  });
  img.mask = new Uint8Array(size * size);
  for (let i = 0; i < size * size; i++) if (acc[i] > 1e-8) { img.mask[i] = 1; for (let k = 0; k < 3; k++) img.data[i * 3 + k] /= acc[i]; }
  return img;
}

/** Box-filter downsample to `size`, then bilinear upsample back to the original size. */
export function resample(img: Img, size: number): { small: Img; back: Img } {
  const f = img.w / size;
  const small = makeImg(size, size);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    let n = 0; const c = [0, 0, 0];
    for (let yy = Math.floor(y * f); yy < Math.floor((y + 1) * f); yy++) for (let xx = Math.floor(x * f); xx < Math.floor((x + 1) * f); xx++) {
      const i = (yy * img.w + xx) * 3; n++;
      for (let k = 0; k < 3; k++) c[k] += img.data[i + k];
    }
    for (let k = 0; k < 3; k++) small.data[(y * size + x) * 3 + k] = c[k] / n;
  }
  const back = makeImg(img.w, img.h);
  for (let y = 0; y < img.h; y++) for (let x = 0; x < img.w; x++) {
    const sx = Math.max(0, Math.min(size - 1.0001, (x + 0.5) / f - 0.5)), sy = Math.max(0, Math.min(size - 1.0001, (y + 0.5) / f - 0.5));
    const x0 = Math.floor(sx), y0 = Math.floor(sy), fx = sx - x0, fy = sy - y0;
    for (let k = 0; k < 3; k++) {
      const p = (yy: number, xx: number) => small.data[(yy * size + xx) * 3 + k];
      back.data[(y * img.w + x) * 3 + k] = (p(y0, x0) * (1 - fx) + p(y0, x0 + 1) * fx) * (1 - fy) + (p(y0 + 1, x0) * (1 - fx) + p(y0 + 1, x0 + 1) * fx) * fy;
    }
  }
  return { small, back };
}

// ------------------------------------------------------------------ binding to the simulated skin

/**
 * A splat bound to a render-skin triangle: centre by barycentric coordinates, and its two
 * axes as combinations of the triangle's edges (e1 = P1 - P0, e2 = P2 - P0). The triangle's
 * affine map UV -> 3D carries the Gaussian, so it stretches and shears with the simulated
 * skin (full in-plane deformation gradient; GaussianAvatars uses rotation + one scale).
 */
export interface BoundSplats {
  n: number;
  tri: Uint32Array; // 3 vertex ids per splat
  bary: Float32Array; // 3 per splat
  axes: Float32Array; // 4 per splat: axis1 = a*e1 + b*e2, axis2 = c*e1 + d*e2 (axes are 1 sigma)
  rect: Float32Array; // 4 per splat: same for the half extents of the kd cell (rectangle variant)
  color: Float32Array; // 3 per splat, sRGB
}

export function bindSplats(splats: Splat2[], fitSize: number, ruv: Float32Array, tris: Uint32Array): BoundSplats {
  // uniform grid over the chart for point location; only triangles fully on the face
  const G = 96;
  const grid: number[][] = Array.from({ length: G * G }, () => []);
  const nt = tris.length / 3;
  for (let t = 0; t < nt; t++) {
    const v = [tris[t * 3], tris[t * 3 + 1], tris[t * 3 + 2]];
    if (v.some((i) => ruv[i * 3 + 2] < 0.999)) continue;
    const us = v.map((i) => ruv[i * 3]), vs = v.map((i) => ruv[i * 3 + 1]);
    const gx0 = Math.max(0, Math.floor(Math.min(...us) * G)), gx1 = Math.min(G - 1, Math.floor(Math.max(...us) * G));
    const gy0 = Math.max(0, Math.floor(Math.min(...vs) * G)), gy1 = Math.min(G - 1, Math.floor(Math.max(...vs) * G));
    for (let y = gy0; y <= gy1; y++) for (let x = gx0; x <= gx1; x++) grid[y * G + x].push(t);
  }
  const tri: number[] = [], bary: number[] = [], axes: number[] = [], rect: number[] = [], color: number[] = [];
  for (const sp of splats) {
    const u = sp.x / fitSize, v = sp.y / fitSize;
    const gx = Math.min(G - 1, Math.max(0, Math.floor(u * G))), gy = Math.min(G - 1, Math.max(0, Math.floor(v * G)));
    for (const t of grid[gy * G + gx]) {
      const a = tris[t * 3], b = tris[t * 3 + 1], c = tris[t * 3 + 2];
      const e1u = ruv[b * 3] - ruv[a * 3], e1v = ruv[b * 3 + 1] - ruv[a * 3 + 1];
      const e2u = ruv[c * 3] - ruv[a * 3], e2v = ruv[c * 3 + 1] - ruv[a * 3 + 1];
      const det = e1u * e2v - e2u * e1v;
      if (Math.abs(det) < 1e-14) continue;
      const pu = u - ruv[a * 3], pv = v - ruv[a * 3 + 1];
      const b1 = (pu * e2v - e2u * pv) / det, b2 = (e1u * pv - pu * e1v) / det;
      if (b1 < -1e-6 || b2 < -1e-6 || b1 + b2 > 1 + 1e-6) continue;
      // inverse of [e1 e2] (UV) maps a UV vector to edge coefficients
      const inv = (du: number, dv: number) => [(du * e2v - e2u * dv) / det, (e1u * dv - du * e1v) / det];
      tri.push(a, b, c);
      bary.push(1 - b1 - b2, b1, b2);
      axes.push(...inv(sp.sx / fitSize, 0), ...inv(0, sp.sy / fitSize));
      rect.push(...inv(sp.hw / fitSize, 0), ...inv(0, sp.hh / fitSize));
      color.push(...sp.c);
      break;
    }
  }
  return { n: tri.length / 3, tri: Uint32Array.from(tri), bary: Float32Array.from(bary), axes: Float32Array.from(axes), rect: Float32Array.from(rect), color: Float32Array.from(color) };
}

/**
 * Per-frame 3D frames of bound splats from the current render-skin positions:
 * out = 12 floats per splat (centre, axis1, axis2, unit normal = axis1 x axis2), axes
 * multiplied by `scale` (3 = the 3-sigma quad). `which` picks Gaussian axes or cell halves.
 */
export function splatFrames(b: BoundSplats, pos: ArrayLike<number>, out: Float32Array, scale = CUT, which: 'axes' | 'rect' = 'axes'): void {
  const A = which === 'axes' ? b.axes : b.rect;
  for (let s = 0; s < b.n; s++) {
    const i0 = b.tri[s * 3] * 3, i1 = b.tri[s * 3 + 1] * 3, i2 = b.tri[s * 3 + 2] * 3;
    const w0 = b.bary[s * 3], w1 = b.bary[s * 3 + 1], w2 = b.bary[s * 3 + 2];
    const a = A[s * 4] * scale, bb = A[s * 4 + 1] * scale, c = A[s * 4 + 2] * scale, d = A[s * 4 + 3] * scale;
    const o = s * 12;
    for (let k = 0; k < 3; k++) {
      const p0 = pos[i0 + k], e1 = pos[i1 + k] - p0, e2 = pos[i2 + k] - p0;
      out[o + k] = w0 * p0 + w1 * pos[i1 + k] + w2 * pos[i2 + k];
      out[o + 3 + k] = a * e1 + bb * e2;
      out[o + 6 + k] = c * e1 + d * e2;
    }
    const ax = out[o + 3], ay = out[o + 4], az = out[o + 5], bx = out[o + 6], by = out[o + 7], bz = out[o + 8];
    let nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
    const l = Math.hypot(nx, ny, nz) || 1;
    nx /= l; ny /= l; nz /= l;
    out[o + 9] = nx; out[o + 10] = ny; out[o + 11] = nz;
  }
}

// ------------------------------------------------------------------ image metrics

/** PSNR (dB) over pixels where mask is set (both images same size, values 0..1). */
export function psnr(a: ArrayLike<number>, b: ArrayLike<number>, n: number, mask?: ArrayLike<number>, stride = 3): number {
  let se = 0, cnt = 0;
  for (let i = 0; i < n; i++) {
    if (mask && !mask[i]) continue;
    for (let k = 0; k < 3; k++) { const d = a[i * stride + k] - b[i * stride + k]; se += d * d; }
    cnt += 3;
  }
  return cnt ? 10 * Math.log10(1 / Math.max(1e-12, se / cnt)) : NaN;
}

/**
 * Mean SSIM (Wang et al. 2004) of luma, 8 x 8 windows with stride 4, constants for range 1,
 * over windows whose pixels are all in the mask.
 */
export function ssim(a: ArrayLike<number>, b: ArrayLike<number>, w: number, h: number, mask?: ArrayLike<number>, stride = 3): number {
  const L = (d: ArrayLike<number>, i: number) => 0.299 * d[i * stride] + 0.587 * d[i * stride + 1] + 0.114 * d[i * stride + 2];
  const C1 = 0.01 ** 2, C2 = 0.03 ** 2;
  let sum = 0, cnt = 0;
  for (let y = 0; y + 8 <= h; y += 4)
    for (let x = 0; x + 8 <= w; x += 4) {
      let ok = true, ma = 0, mb = 0;
      for (let yy = y; yy < y + 8 && ok; yy++) for (let xx = x; xx < x + 8; xx++) { const i = yy * w + xx; if (mask && !mask[i]) { ok = false; break; } ma += L(a, i); mb += L(b, i); }
      if (!ok) continue;
      ma /= 64; mb /= 64;
      let va = 0, vb = 0, cov = 0;
      for (let yy = y; yy < y + 8; yy++) for (let xx = x; xx < x + 8; xx++) { const i = yy * w + xx; const da = L(a, i) - ma, db = L(b, i) - mb; va += da * da; vb += db * db; cov += da * db; }
      va /= 63; vb /= 63; cov /= 63;
      sum += ((2 * ma * mb + C1) * (2 * cov + C2)) / ((ma * ma + mb * mb + C1) * (va + vb + C2));
      cnt++;
    }
  return cnt ? sum / cnt : NaN;
}
