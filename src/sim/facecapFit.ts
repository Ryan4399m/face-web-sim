// Registration of the Face Cap head (three.js example model facecap.glb, the face the
// Ideavibes site shows) onto the simulation's rest face, so it can be embedded in the
// simulation tets as the visible skin (decision log section 21). Same idea as the lab
// paper's template skin registered over its anatomy.
//
// Correspondences: MediaPipe landmark ids found on the Face Cap head by running the
// MediaPipe Face Landmarker on a rendering of it (tools/facecap/register.mjs ->
// facecapLandmarks.ts). Fit: similarity (Umeyama) on all correspondences, then a
// smoothing radial-basis warp (kernel |r|, plus affine) of the residuals, held at zero
// on anchors over the back of the head (> 60 mm from every landmark).

import { fitSimilarity, applySimilarity } from './photoPose';
import { FACECAP_LANDMARKS } from './facecapLandmarks';

const ANCHOR = 0.06, MAX_ANCHORS = 200; // m, count

export interface FacecapFit {
  /** warped points, same layout as the input */
  out: Float64Array[];
  /** rms landmark distance after the similarity (m) */
  rmsSimilarity: number;
  /** rms landmark distance after the warp, at the landmark points (m) */
  rmsWarp: number;
  /** uniform scale of the similarity */
  scale: number;
  used: number;
  /** back-of-head anchors held at the similarity fit */
  anchors: number;
}

/** Point of every correspondence on the head (indexed by landmark id, NaN where missing). */
export function facecapLandmarkPoints(head: ArrayLike<number>, n = 468): Float64Array {
  const q = new Float64Array(n * 3).fill(NaN);
  for (const [k, h] of Object.entries(FACECAP_LANDMARKS)) {
    const id = Number(k);
    if (id >= n) continue;
    for (let c = 0; c < 3; c++) q[id * 3 + c] = h[3] * head[h[0] * 3 + c] + h[4] * head[h[1] * 3 + c] + h[5] * head[h[2] * 3 + c];
  }
  return q;
}

/** Solve A x = b (dense, partial pivoting); A is n x n row-major, b has m columns. */
function solveDense(A: Float64Array, b: Float64Array, n: number, m: number): void {
  for (let k = 0; k < n; k++) {
    let p = k;
    for (let i = k + 1; i < n; i++) if (Math.abs(A[i * n + k]) > Math.abs(A[p * n + k])) p = i;
    if (p !== k) {
      for (let j = 0; j < n; j++) { const t = A[k * n + j]; A[k * n + j] = A[p * n + j]; A[p * n + j] = t; }
      for (let j = 0; j < m; j++) { const t = b[k * m + j]; b[k * m + j] = b[p * m + j]; b[p * m + j] = t; }
    }
    const d = A[k * n + k];
    for (let i = k + 1; i < n; i++) {
      const f = A[i * n + k] / d;
      if (f === 0) continue;
      for (let j = k; j < n; j++) A[i * n + j] -= f * A[k * n + j];
      for (let j = 0; j < m; j++) b[i * m + j] -= f * b[k * m + j];
    }
  }
  for (let k = n - 1; k >= 0; k--) {
    for (let j = 0; j < m; j++) {
      let s = b[k * m + j];
      for (let i = k + 1; i < n; i++) s -= A[k * n + i] * b[i * m + j];
      b[k * m + j] = s / A[k * n + k];
    }
  }
}

/**
 * Register the head (and any extra point sets in the same frame, e.g. the eyes) to the
 * simulation rest positions `rest` (node ids = MediaPipe ids for the face).
 * minCos: drop correspondences seen at a grazing angle in the registration render.
 * smooth: RBF regularisation (m), larger = smoother warp that fits landmarks less exactly.
 */
export function fitFacecap(head: ArrayLike<number>, extra: ArrayLike<number>[], rest: ArrayLike<number>, o: { minCos?: number; smooth?: number } = {}): FacecapFit {
  const minCos = o.minCos ?? 0.1, smooth = o.smooth ?? 2e-3;
  const q = facecapLandmarkPoints(head);
  const ids = Object.entries(FACECAP_LANDMARKS).filter(([k, h]) => Number(k) < 468 && h[6] >= minCos).map(([k]) => Number(k));
  const sim = fitSimilarity(q, rest, ids);
  const qs = applySimilarity(sim, q);
  // RBF on residuals, f(x) = sum w_i |x - c_i| + a0 + A x, smoothing on the diagonal.
  // Centres: the landmarks (value = residual) and anchors on the back of the head, more
  // than ANCHOR from every landmark (value 0), so the warp settles smoothly to the
  // similarity fit there instead of growing (|r| kernels) away from the face.
  const C: number[] = [], D: number[] = [];
  for (const id of ids) {
    for (let c = 0; c < 3; c++) { C.push(qs[id * 3 + c]); D.push(rest[id * 3 + c] - qs[id * 3 + c]); }
  }
  const hs = applySimilarity(sim, head);
  const far: number[] = [];
  for (let v = 0; v < hs.length / 3; v++) {
    let near = Infinity;
    for (const id of ids) near = Math.min(near, Math.hypot(hs[v * 3] - qs[id * 3], hs[v * 3 + 1] - qs[id * 3 + 1], hs[v * 3 + 2] - qs[id * 3 + 2]));
    if (near > ANCHOR) far.push(v);
  }
  const stride = Math.max(1, Math.ceil(far.length / MAX_ANCHORS));
  for (let k = 0; k < far.length; k += stride) for (let c = 0; c < 3; c++) { C.push(hs[far[k] * 3 + c]); D.push(0); }
  const n = C.length / 3, N = n + 4;
  const A = new Float64Array(N * N), b = new Float64Array(N * 3);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) A[i * N + j] = Math.hypot(C[i * 3] - C[j * 3], C[i * 3 + 1] - C[j * 3 + 1], C[i * 3 + 2] - C[j * 3 + 2]);
    A[i * N + i] -= smooth; // |r| is conditionally negative definite: regularise with -lambda (Wahba 1990)
    const P = [1, C[i * 3], C[i * 3 + 1], C[i * 3 + 2]];
    for (let k = 0; k < 4; k++) { A[i * N + n + k] = P[k]; A[(n + k) * N + i] = P[k]; }
    for (let c = 0; c < 3; c++) b[i * 3 + c] = D[i * 3 + c];
  }
  solveDense(A, b, N, 3);
  const warp = (p: ArrayLike<number>): Float64Array => {
    const s = applySimilarity(sim, p);
    const out = new Float64Array(s.length);
    for (let v = 0; v < s.length; v += 3) {
      const x = s[v], y = s[v + 1], z = s[v + 2];
      const d = [0, 0, 0];
      for (let c = 0; c < 3; c++) d[c] = b[n * 3 + c] + b[(n + 1) * 3 + c] * x + b[(n + 2) * 3 + c] * y + b[(n + 3) * 3 + c] * z;
      for (let i = 0; i < n; i++) {
        const r = Math.hypot(x - C[i * 3], y - C[i * 3 + 1], z - C[i * 3 + 2]);
        d[0] += b[i * 3] * r; d[1] += b[i * 3 + 1] * r; d[2] += b[i * 3 + 2] * r;
      }
      out[v] = x + d[0]; out[v + 1] = y + d[1]; out[v + 2] = z + d[2];
    }
    return out;
  };
  const out = [warp(head), ...extra.map(warp)];
  const qw = warp(q.map((v) => (Number.isNaN(v) ? 0 : v)));
  let e = 0;
  for (const id of ids) e += (qw[id * 3] - rest[id * 3]) ** 2 + (qw[id * 3 + 1] - rest[id * 3 + 1]) ** 2 + (qw[id * 3 + 2] - rest[id * 3 + 2]) ** 2;
  return { out, rmsSimilarity: sim.rms, rmsWarp: Math.sqrt(e / ids.length), scale: sim.s, used: ids.length, anchors: n - ids.length };
}

/** Inner lip line of the simulation face (MediaPipe ids 13/14 centre, 78/308 corners). */
export interface InnerLip { yc: number; zc: number; xk: number; zk: number }
export function innerLip(simRest: ArrayLike<number>): InnerLip {
  const g = (id: number, k: number) => simRest[id * 3 + k];
  return {
    yc: (g(13, 1) + g(14, 1)) / 2,
    zc: (g(13, 2) + g(14, 2)) / 2,
    xk: (g(308, 0) - g(78, 0)) / 2,
    zk: (g(78, 2) + g(308, 2)) / 2,
  };
}

/**
 * Vertices of the Face Cap's mouth bag: behind the simulation's inner lip line (a parabola
 * in x through the inner lip centre and the inner corners, minus `behind`), within the
 * mouth's width plus `side`, from `bandDown` below to `bandUp` above the lip line (the chin's
 * mentolabial fold, 12 mm below the line, is behind the parabola too but is skin).
 * Decision log 22: the
 * previous test (deeper than 2 mm under the skin, within 35 mm of the mouth) also caught
 * the deep commissure folds of the asset, outside the mouth, and those tore when the jaw
 * opened.
 */
export function mouthBag(rest: ArrayLike<number>, lip: InnerLip, behind = 0.001, side = 0.004, bandUp = 0.02, bandDown = 0.01): Uint32Array {
  const a = (lip.zc - lip.zk) / (lip.xk * lip.xk), out: number[] = [];
  for (let v = 0; v < rest.length / 3; v++) {
    const x = rest[v * 3], y = rest[v * 3 + 1], z = rest[v * 3 + 2];
    if (Math.abs(x) < lip.xk + side && y - lip.yc < bandUp && lip.yc - y < bandDown && z < lip.zc - a * x * x - behind) out.push(v);
  }
  return Uint32Array.from(out);
}

/**
 * Whether a Face Cap vertex must bind to one lip only (`true` near the lip line: within the
 * mouth's width plus `side` and `band` of the line). Elsewhere the nearest skin triangle is
 * used whichever side of the line it is on: the asset's jawOpen blendshape also moves the
 * cheeks above the corners, and forcing those onto the lower lip tore the corners open.
 */
export function nearLipLine(x: number, y: number, lip: InnerLip, side = 0.004, band = 0.006): boolean {
  return Math.abs(x) < lip.xk + side && Math.abs(y - lip.yc) < band;
}
