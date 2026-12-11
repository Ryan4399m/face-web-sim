// Photo / webcam -> ARKit shape weights fitted to the detected landmarks (decision log 31).
//
// Combines the two webcam signals:
//  - the measured landmark motion u_i = aligned_i - neutral_i (photoPose.ts) of the
//    MediaPipe landmarks some expression shape moves, mostly reliable in the image
//    plane (x, y) and weak in depth (z);
//  - MediaPipe's expression scores s_k (blendshapePose.ts), used as a prior.
// Model: skin motion of landmark i = sum_k w_k D_k,i + jaw carry, with D_k,i the Face Cap
// ARKit shape offsets (arkitShapesFull.data.ts) and the jaw carry linearised at rest:
// jaw = sum_k w_k J_k, carry_i ~ jaw * (dcarrier_i / djaw).
// Weights: min_w sum_i |W (M_i w - g u_i)|^2 + alpha * n_ids * sum_k (w_k - s_k)^2, 0 <= w_k <= 1,
// W = diag(1, 1, depthWeight); solved by projected coordinate descent on the normal equations.

import type { Pose } from './faceSim';
import { arkitPose, type Weights } from './arkit';
import { ARKIT_SHAPES_FULL } from './arkitShapesFull.data';

export interface FitOptions {
  /** weight of the depth (z) residual relative to x, y (default 0.25) */
  depthWeight?: number;
  /** pull toward the MediaPipe scores (default 0.005, chosen on Multiface person 1 only; 0 = landmarks only) */
  alpha?: number;
  /** scale on the measured landmark motion (detector under-reads, default 1) */
  gain?: number;
  /** landmark ids used in the fit (default: every id in the shape table) */
  ids?: number[];
  sweeps?: number;
}

export interface ShapeBasis {
  names: string[];
  ids: number[];
  /** per id, per shape: 3 values (m), flat [id][shape][c] */
  M: Float64Array;
}

/** Build the linear basis once per rig (rest positions, TMJ pivot, mouth-line height). */
export function shapeBasis(rest: ArrayLike<number>, pivot: ArrayLike<number>, mouthY: number, ids?: number[]): ShapeBasis {
  const names = Object.keys(ARKIT_SHAPES_FULL);
  const use = ids ?? [...new Set(names.flatMap((n) => Object.keys(ARKIT_SHAPES_FULL[n].d).map(Number)))].sort((a, b) => a - b);
  const K = names.length;
  const M = new Float64Array(use.length * K * 3);
  use.forEach((id, r) => {
    // derivative of the jaw carrier at rest: rotation about x through the pivot, d/da (c y - s z, s y + c z) = (-z, y)
    const below = rest[id * 3 + 1] < mouthY - 0.001;
    const dy = below ? -(rest[id * 3 + 2] - pivot[2]) : 0, dz = below ? rest[id * 3 + 1] - pivot[1] : 0;
    names.forEach((n, k) => {
      const s = ARKIT_SHAPES_FULL[n], d = s.d[id] ?? [0, 0, 0];
      const jaw = (s.jaw * Math.PI) / 180;
      const o = (r * K + k) * 3;
      M[o] = d[0] * 1e-3;
      M[o + 1] = d[1] * 1e-3 + jaw * dy;
      M[o + 2] = d[2] * 1e-3 + jaw * dz;
    });
  });
  return { names, ids: use, M };
}

/** Fit shape weights to measured landmark motion `u` (flat xyz by landmark id, m), with score prior `prior`. */
export function fitWeights(B: ShapeBasis, u: ArrayLike<number>, prior: Weights = {}, o: FitOptions = {}): Weights {
  const K = B.names.length, dw = (o.depthWeight ?? 0.25) ** 2, g = o.gain ?? 1;
  const ids = o.ids ? B.ids.filter((id) => o.ids!.includes(id)) : B.ids;
  const rows = ids.map((id) => B.ids.indexOf(id));
  const G = new Float64Array(K * K), b = new Float64Array(K);
  rows.forEach((r, j) => {
    const id = ids[j];
    for (let c = 0; c < 3; c++) {
      const wc = c === 2 ? dw : 1, uc = g * u[id * 3 + c];
      for (let k = 0; k < K; k++) {
        const mk = B.M[(r * K + k) * 3 + c];
        if (!mk) continue;
        b[k] += wc * mk * uc;
        for (let l = 0; l < K; l++) G[k * K + l] += wc * mk * B.M[(r * K + l) * 3 + c];
      }
    }
  });
  // prior, scaled by the mean diagonal so alpha is unitless
  let tr = 0;
  for (let k = 0; k < K; k++) tr += G[k * K + k] / K;
  const a = (o.alpha ?? 0.005) * tr * 10;
  const s = B.names.map((n) => prior[n] ?? 0);
  for (let k = 0; k < K; k++) { G[k * K + k] += a; b[k] += a * s[k]; }
  const w = Float64Array.from(s);
  for (let it = 0; it < (o.sweeps ?? 200); it++) {
    for (let k = 0; k < K; k++) {
      let r = b[k];
      for (let l = 0; l < K; l++) r -= G[k * K + l] * w[l];
      const nk = w[k] + r / G[k * K + k];
      w[k] = Math.min(1, Math.max(0, nk));
    }
  }
  const out: Weights = {};
  B.names.forEach((n, k) => (out[n] = w[k]));
  return out;
}

/** Skin pose at `ids` from fitted weights (the full table has every lab landmark). */
export function fittedPose(w: Weights, ids: readonly number[]): Pose {
  const lm: Pose['landmarks'] = {};
  for (const id of ids) lm[id] = [0, 0, 0];
  let jaw = 0;
  for (const [n, k] of Object.entries(w)) {
    if (!k) continue;
    const s = ARKIT_SHAPES_FULL[n];
    jaw += k * s.jaw;
    for (const id of ids) {
      const d = s.d[id];
      if (!d) continue;
      lm[id][0] += k * d[0] * 1e-3; lm[id][1] += k * d[1] * 1e-3; lm[id][2] += k * d[2] * 1e-3;
    }
  }
  return { jaw: (jaw * Math.PI) / 180, landmarks: lm, muscles: {} };
}

export { arkitPose };
export { arkitMusclePose } from './arkitMuscle';
