// Fit the generic head to one person's face (identity), before simulating.
//
// Input: that person's NEUTRAL face as 468 MediaPipe landmarks already aligned into
// the simulation frame (photoPose.alignDetection: similarity fit on bony points, so
// the generic face size is kept unless a metric scale is given).
// Output: a smooth space warp W(x) = x + sum_j w_j |x - c_j| + A x + b (3-D
// biharmonic radial basis + affine; Carr et al. 2001 use the same kernel for
// surface fitting) that maps the generic rest landmarks c_j onto the person's.
// The same warp is applied to every tet node (skin, muscle layers, head cap), the
// skull, jaw, teeth and the TMJ pivot, so tissue thickness and the jaw hinge follow
// the new face (a wider jaw moves the mandible and the masseter region with it).
// Muscle regions are assigned on the generic mesh first (anatomy.ts paths are drawn
// on the canonical face), then carried by the warp.
//
// Noise handling (MediaPipe depth is the weakest axis, decision log 14):
//  - displacements are smoothed over the skin graph (umbrella operator) before fitting;
//  - optional mirror averaging with the opposite-side landmark (default on: a single
//    webcam frame's asymmetry is mostly pose/lighting error, not anatomy);
//  - each displacement is capped (default 15 mm) and the RBF is regularised
//    (lambda on the kernel diagonal, a smoothing spline).

export interface ShapeWarp {
  /** RBF centres (generic rest positions, m), flat xyz */
  centers: Float64Array;
  /** kernel weights, flat xyz per centre */
  w: Float64Array;
  /** affine part: x' = x + A x + b, A row-major 3x3 */
  A: Float64Array;
  b: [number, number, number];
}

export interface ShapeFitOptions {
  /** average each displacement with its mirror-image landmark (default true) */
  symmetric?: boolean;
  /** umbrella smoothing passes over the landmark graph (default 2) */
  smooth?: number;
  /** cap on each landmark displacement (m, default 0.015) */
  maxOffset?: number;
  /** 0..1 blend between the generic (0) and the fitted (1) shape (default 1) */
  strength?: number;
  /** RBF regulariser (m, default 1e-4) */
  lambda?: number;
  /** extra uniform scale about the face centre, e.g. from the iris (default 1) */
  scale?: number;
}

/** Mirror partner of every landmark: nearest rest point to (-x, y, z). */
export function mirrorMap(rest: ArrayLike<number>, n = 468): Int32Array {
  const m = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    let best = -1, bd = Infinity;
    for (let j = 0; j < n; j++) {
      const d = (rest[j * 3] + rest[i * 3]) ** 2 + (rest[j * 3 + 1] - rest[i * 3 + 1]) ** 2 + (rest[j * 3 + 2] - rest[i * 3 + 2]) ** 2;
      if (d < bd) { bd = d; best = j; }
    }
    m[i] = best;
  }
  return m;
}

/** Neighbour lists of the 468 landmarks from the skin triangles (ids < n only). */
export function landmarkNeighbours(tris: ArrayLike<number>, n = 468): number[][] {
  const nb: Set<number>[] = Array.from({ length: n }, () => new Set());
  for (let t = 0; t < tris.length; t += 3)
    for (let k = 0; k < 3; k++) {
      const a = tris[t + k], b = tris[t + ((k + 1) % 3)];
      if (a < n && b < n) { nb[a].add(b); nb[b].add(a); }
    }
  return nb.map((s) => [...s]);
}

/**
 * Landmark displacements (generic -> person) after mirror averaging, smoothing and capping.
 * `aligned`: the person's neutral in the sim frame (from alignDetection), `rest`: generic rest.
 */
export function shapeOffsets(aligned: ArrayLike<number>, rest: ArrayLike<number>, nb: number[][], o: ShapeFitOptions = {}, mirror?: Int32Array): Float64Array {
  const n = nb.length;
  let d = new Float64Array(n * 3);
  for (let i = 0; i < n * 3; i++) d[i] = aligned[i] - rest[i];
  if (o.symmetric ?? true) {
    const mm = mirror ?? mirrorMap(rest, n);
    const s = new Float64Array(n * 3);
    for (let i = 0; i < n; i++) {
      const j = mm[i];
      s[i * 3] = (d[i * 3] - d[j * 3]) / 2; // x flips sign in the mirror image
      s[i * 3 + 1] = (d[i * 3 + 1] + d[j * 3 + 1]) / 2;
      s[i * 3 + 2] = (d[i * 3 + 2] + d[j * 3 + 2]) / 2;
    }
    d = s;
  }
  for (let it = 0; it < (o.smooth ?? 2); it++) {
    const s = new Float64Array(n * 3);
    for (let i = 0; i < n; i++) {
      const k = nb[i].length;
      for (let c = 0; c < 3; c++) {
        let a = 0;
        for (const j of nb[i]) a += d[j * 3 + c];
        s[i * 3 + c] = k ? 0.5 * d[i * 3 + c] + (0.5 * a) / k : d[i * 3 + c];
      }
    }
    d = s;
  }
  const cap = o.maxOffset ?? 0.015, st = o.strength ?? 1;
  for (let i = 0; i < n; i++) {
    const m = Math.hypot(d[i * 3], d[i * 3 + 1], d[i * 3 + 2]);
    const f = st * (m > cap ? cap / m : 1);
    for (let c = 0; c < 3; c++) d[i * 3 + c] *= f;
  }
  return d;
}

/** Fit the warp that moves `centers` by `offsets` (both flat xyz, m). */
export function fitShapeWarp(centers: ArrayLike<number>, offsets: ArrayLike<number>, lambda = 1e-4, scale = 1): ShapeWarp {
  const n = centers.length / 3, N = n + 4;
  // [K + lambda I, P; P^T, 0] [w; a] = [d; 0], P = [x y z 1]
  const M = new Float64Array(N * N);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const r = Math.hypot(centers[i * 3] - centers[j * 3], centers[i * 3 + 1] - centers[j * 3 + 1], centers[i * 3 + 2] - centers[j * 3 + 2]);
      M[i * N + j] = r + (i === j ? lambda : 0);
    }
    const p = [centers[i * 3], centers[i * 3 + 1], centers[i * 3 + 2], 1];
    for (let k = 0; k < 4; k++) { M[i * N + n + k] = p[k]; M[(n + k) * N + i] = p[k]; }
  }
  // centroid for the optional uniform scale
  const cm = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) cm[c] += centers[i * 3 + c] / n;
  const rhs = new Float64Array(N * 3);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) {
    const target = cm[c] + scale * (centers[i * 3 + c] + offsets[i * 3 + c] - cm[c]);
    rhs[i * 3 + c] = target - centers[i * 3 + c];
  }
  const sol = solveDense(M, rhs, N, 3);
  const w = sol.slice(0, n * 3);
  const A = new Float64Array(9);
  const b: [number, number, number] = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    for (let k = 0; k < 3; k++) A[c * 3 + k] = sol[(n + k) * 3 + c];
    b[c] = sol[(n + 3) * 3 + c];
  }
  return { centers: Float64Array.from(centers), w, A, b };
}

/** Apply the warp to a flat xyz array (in place unless `out` is given). */
export function warpPoints(W: ShapeWarp, p: Float64Array | Float32Array, out: Float64Array | Float32Array = p): Float64Array | Float32Array {
  const n = W.centers.length / 3, C = W.centers, w = W.w, A = W.A;
  for (let i = 0; i < p.length; i += 3) {
    const x = p[i], y = p[i + 1], z = p[i + 2];
    let dx = A[0] * x + A[1] * y + A[2] * z + W.b[0];
    let dy = A[3] * x + A[4] * y + A[5] * z + W.b[1];
    let dz = A[6] * x + A[7] * y + A[8] * z + W.b[2];
    for (let j = 0; j < n; j++) {
      const r = Math.hypot(x - C[j * 3], y - C[j * 3 + 1], z - C[j * 3 + 2]);
      dx += w[j * 3] * r; dy += w[j * 3 + 1] * r; dz += w[j * 3 + 2] * r;
    }
    out[i] = x + dx; out[i + 1] = y + dy; out[i + 2] = z + dz;
  }
  return out;
}

export function warpPoint(W: ShapeWarp, p: ArrayLike<number>): [number, number, number] {
  const o = warpPoints(W, Float64Array.from([p[0], p[1], p[2]]));
  return [o[0], o[1], o[2]];
}

/** Gaussian elimination with partial pivoting, several right-hand sides (column-interleaved: rhs[i*m + k]). */
function solveDense(M: Float64Array, rhs: Float64Array, n: number, m: number): Float64Array {
  const a = M.slice(), b = rhs.slice();
  for (let k = 0; k < n; k++) {
    let p = k, pv = Math.abs(a[k * n + k]);
    for (let i = k + 1; i < n; i++) if (Math.abs(a[i * n + k]) > pv) { pv = Math.abs(a[i * n + k]); p = i; }
    if (pv < 1e-300) throw new Error('singular shape-warp system');
    if (p !== k) {
      for (let j = 0; j < n; j++) { const t = a[k * n + j]; a[k * n + j] = a[p * n + j]; a[p * n + j] = t; }
      for (let j = 0; j < m; j++) { const t = b[k * m + j]; b[k * m + j] = b[p * m + j]; b[p * m + j] = t; }
    }
    const inv = 1 / a[k * n + k];
    for (let i = k + 1; i < n; i++) {
      const f = a[i * n + k] * inv;
      if (f === 0) continue;
      for (let j = k; j < n; j++) a[i * n + j] -= f * a[k * n + j];
      for (let j = 0; j < m; j++) b[i * m + j] -= f * b[k * m + j];
    }
  }
  const x = new Float64Array(n * m);
  for (let i = n - 1; i >= 0; i--)
    for (let j = 0; j < m; j++) {
      let s = b[i * m + j];
      for (let k = i + 1; k < n; k++) s -= a[i * n + k] * x[k * m + j];
      x[i * m + j] = s / a[i * n + i];
    }
  return x;
}

import type { SkullGeometry } from './skull';
import type { FaceMesh } from './faceMesh';

/** Warped copy of the skull, jaw and teeth (and the hinge points). */
export function warpSkull(W: ShapeWarp, g: SkullGeometry, strength = 1): SkullGeometry {
  const wp = (p: ArrayLike<number>) => warpPoint(W, p).map((v, c) => p[c] + strength * (v - p[c])) as [number, number, number];
  return {
    meta: { ...g.meta, jawPivot: wp(g.meta.jawPivot), condyles: [wp(g.meta.condyles[0]), wp(g.meta.condyles[1])] },
    parts: g.parts.map((p) => {
      const q = warpPoints(W, p.positions, new Float32Array(p.positions.length));
      for (let i = 0; i < q.length; i++) q[i] = p.positions[i] + strength * (q[i] - p.positions[i]);
      return { ...p, positions: q as Float32Array };
    }),
  };
}

function tetVol(x: ArrayLike<number>, t: ArrayLike<number>, e: number): number {
  const a = t[e * 4] * 3, b = t[e * 4 + 1] * 3, c = t[e * 4 + 2] * 3, d = t[e * 4 + 3] * 3;
  const u0 = x[b] - x[a], u1 = x[b + 1] - x[a + 1], u2 = x[b + 2] - x[a + 2];
  const v0 = x[c] - x[a], v1 = x[c + 1] - x[a + 1], v2 = x[c + 2] - x[a + 2];
  const w0 = x[d] - x[a], w1 = x[d + 1] - x[a + 1], w2 = x[d + 2] - x[a + 2];
  return (u0 * (v1 * w2 - v2 * w1) - u1 * (v0 * w2 - v2 * w0) + u2 * (v0 * w1 - v1 * w0)) / 6;
}

/**
 * Warp a built mesh in place: every node, the mouth centre and the TMJ pivot.
 * The generic mesh has sliver tets (smallest ~0.01 mm^3 vs median 60 mm^3) that a smooth
 * warp can flip. Tets that would keep less than MIN_VOL_RATIO of their volume get the
 * warp displacement of their nodes replaced by the mean of the neighbouring nodes
 * (repeated), and if that is not enough the whole warp is scaled down.
 * Returns the number of nodes whose displacement was relaxed and the strength used.
 */
export const MIN_VOL_RATIO = 0.25;
export function warpMesh(W: ShapeWarp, m: FaceMesh): { relaxed: number; strength: number } {
  const n = m.nNodes, T = m.tets, nt = T.length / 4, X0 = m.rest;
  const v0 = new Float64Array(nt);
  for (let e = 0; e < nt; e++) v0[e] = tetVol(X0, T, e);
  const D = warpPoints(W, Float64Array.from(X0), new Float64Array(X0.length));
  for (let i = 0; i < D.length; i++) D[i] -= X0[i];
  const nb: Set<number>[] = Array.from({ length: n }, () => new Set());
  for (let e = 0; e < nt; e++) for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) if (a !== b) nb[T[e * 4 + a]].add(T[e * 4 + b]);
  const X = new Float64Array(X0.length);
  const relaxedSet = new Set<number>();
  let strength = 1;
  for (let round = 0; round < 6; round++) {
    for (let it = 0; it < 60; it++) {
      for (let i = 0; i < X.length; i++) X[i] = X0[i] + strength * D[i];
      const bad = new Set<number>();
      for (let e = 0; e < nt; e++) if (tetVol(X, T, e) < MIN_VOL_RATIO * v0[e]) for (let k = 0; k < 4; k++) bad.add(T[e * 4 + k]);
      if (!bad.size) {
        m.rest.set(X);
        m.mouthCenter = warpPoint(W, m.mouthCenter).map((v, c) => m.mouthCenter[c] + strength * (v - m.mouthCenter[c])) as [number, number, number];
        m.jawPivot = warpPoint(W, m.jawPivot).map((v, c) => m.jawPivot[c] + strength * (v - m.jawPivot[c])) as [number, number, number];
        return { relaxed: relaxedSet.size, strength };
      }
      for (const i of bad) {
        relaxedSet.add(i);
        const k = nb[i].size;
        for (let c = 0; c < 3; c++) { let a = 0; for (const j of nb[i]) a += D[j * 3 + c]; D[i * 3 + c] = a / k; }
      }
    }
    strength *= 0.7;
  }
  return { relaxed: relaxedSet.size, strength: 0 }; // gave up: generic mesh kept
}
