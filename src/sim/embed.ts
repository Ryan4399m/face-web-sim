// Embedded rendering: a detailed render mesh is bound to the coarse simulation
// tets by barycentric coordinates at rest and deformed with them every frame
// (the standard embedding used by e.g. Ziva's embedded meshes and Sifakis et al.
// 2005). Cost per frame: 4 weighted node reads per render vertex.

import type { TetModel } from './model';

export interface Embedding {
  ids: Uint32Array; // 4 per vertex
  w: Float32Array; // 4 per vertex, sum to 1 (may be slightly outside [0,1] when extrapolating)
}

/** Midpoint subdivision (each triangle -> 4). */
export function subdivide(pos: number[], tris: number[]): { pos: number[]; tris: number[] } {
  const P = pos.slice();
  const mid = new Map<string, number>();
  const m = (a: number, b: number) => {
    const k = a < b ? `${a},${b}` : `${b},${a}`;
    let id = mid.get(k);
    if (id === undefined) {
      id = P.length / 3;
      P.push((P[a * 3] + P[b * 3]) / 2, (P[a * 3 + 1] + P[b * 3 + 1]) / 2, (P[a * 3 + 2] + P[b * 3 + 2]) / 2);
      mid.set(k, id);
    }
    return id;
  };
  const T: number[] = [];
  for (let f = 0; f < tris.length; f += 3) {
    const [a, b, c] = [tris[f], tris[f + 1], tris[f + 2]];
    const ab = m(a, b), bc = m(b, c), ca = m(c, a);
    T.push(a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca);
  }
  return { pos: P, tris: T };
}

/**
 * Taubin lambda|mu smoothing (Taubin 1995): removes faceting without the
 * shrinkage of plain Laplacian smoothing. Boundary vertices stay fixed.
 */
export function taubinSmooth(pos: number[], tris: number[], iters: number, lambda = 0.5, mu = -0.53): number[] {
  const n = pos.length / 3;
  const nb: Set<number>[] = Array.from({ length: n }, () => new Set());
  const edgeCount = new Map<string, number>();
  for (let f = 0; f < tris.length; f += 3)
    for (let e = 0; e < 3; e++) {
      const a = tris[f + e], b = tris[f + ((e + 1) % 3)];
      nb[a].add(b);
      nb[b].add(a);
      const k = a < b ? `${a},${b}` : `${b},${a}`;
      edgeCount.set(k, (edgeCount.get(k) ?? 0) + 1);
    }
  const fixed = new Uint8Array(n);
  for (const [k, c] of edgeCount) if (c === 1) for (const v of k.split(',')) fixed[+v] = 1;
  let P = pos.slice();
  for (let it = 0; it < iters; it++)
    for (const f of [lambda, mu]) {
      const Q = P.slice();
      for (let v = 0; v < n; v++) {
        if (fixed[v] || nb[v].size === 0) continue;
        let sx = 0, sy = 0, sz = 0;
        for (const u of nb[v]) { sx += P[u * 3]; sy += P[u * 3 + 1]; sz += P[u * 3 + 2]; }
        const k = nb[v].size;
        Q[v * 3] += f * (sx / k - P[v * 3]);
        Q[v * 3 + 1] += f * (sy / k - P[v * 3 + 1]);
        Q[v * 3 + 2] += f * (sz / k - P[v * 3 + 2]);
      }
      P = Q;
    }
  return P;
}

/** Barycentric coordinates of p in tet e (rest pose), from the shape-function gradients. */
function bary(m: TetModel, e: number, p: ArrayLike<number>, o: number, out: number[]): void {
  const x0 = m.tets[e * 4] * 3;
  const dx = p[o] - m.rest[x0], dy = p[o + 1] - m.rest[x0 + 1], dz = p[o + 2] - m.rest[x0 + 2];
  let s = 0;
  for (let a = 1; a < 4; a++) {
    const g = e * 12 + a * 3;
    out[a] = m.grad[g] * dx + m.grad[g + 1] * dy + m.grad[g + 2] * dz;
    s += out[a];
  }
  out[0] = 1 - s;
}

/** Bind points (rest positions) to the tets containing them, or the nearest tet if outside. */
export function embedPoints(m: TetModel, pts: ArrayLike<number>): Embedding {
  const np = pts.length / 3;
  // uniform grid over tet bounding boxes
  let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < m.n; i++) for (let c = 0; c < 3; c++) { lo[c] = Math.min(lo[c], m.rest[i * 3 + c]); hi[c] = Math.max(hi[c], m.rest[i * 3 + c]); }
  const pad = 0.01;
  lo = lo.map((v) => v - pad); hi = hi.map((v) => v + pad);
  const h = 0.006;
  const dims = [0, 1, 2].map((c) => Math.max(1, Math.ceil((hi[c] - lo[c]) / h)));
  const cell = (x: number, c: number) => Math.min(dims[c] - 1, Math.max(0, Math.floor((x - lo[c]) / h)));
  const grid = new Map<number, number[]>();
  const key = (i: number, j: number, k: number) => i + dims[0] * (j + dims[1] * k);
  for (let e = 0; e < m.nt; e++) {
    const b0 = [Infinity, Infinity, Infinity], b1 = [-Infinity, -Infinity, -Infinity];
    for (let a = 0; a < 4; a++) for (let c = 0; c < 3; c++) { const v = m.rest[m.tets[e * 4 + a] * 3 + c]; b0[c] = Math.min(b0[c], v); b1[c] = Math.max(b1[c], v); }
    for (let i = cell(b0[0], 0); i <= cell(b1[0], 0); i++)
      for (let j = cell(b0[1], 1); j <= cell(b1[1], 1); j++)
        for (let k = cell(b0[2], 2); k <= cell(b1[2], 2); k++) {
          const kk = key(i, j, k);
          (grid.get(kk) ?? grid.set(kk, []).get(kk)!).push(e);
        }
  }
  const ids = new Uint32Array(np * 4), w = new Float32Array(np * 4);
  const b = [0, 0, 0, 0];
  for (let p = 0; p < np; p++) {
    let best = -1, bestScore = -Infinity;
    const bb = [0, 0, 0, 0];
    const ci = [cell(pts[p * 3], 0), cell(pts[p * 3 + 1], 1), cell(pts[p * 3 + 2], 2)];
    for (let r = 0; r <= 3 && bestScore < -1e-9; r++) {
      // search growing shells of cells until a containing (or, at r=3, nearest) tet is found
      for (let i = ci[0] - r; i <= ci[0] + r; i++)
        for (let j = ci[1] - r; j <= ci[1] + r; j++)
          for (let k = ci[2] - r; k <= ci[2] + r; k++) {
            if (i < 0 || j < 0 || k < 0 || i >= dims[0] || j >= dims[1] || k >= dims[2]) continue;
            if (Math.max(Math.abs(i - ci[0]), Math.abs(j - ci[1]), Math.abs(k - ci[2])) !== r) continue;
            for (const e of grid.get(key(i, j, k)) ?? []) {
              bary(m, e, pts, p * 3, b);
              const score = Math.min(b[0], b[1], b[2], b[3]); // >= 0 inside
              if (score > bestScore) { bestScore = score; best = e; bb[0] = b[0]; bb[1] = b[1]; bb[2] = b[2]; bb[3] = b[3]; }
            }
          }
    }
    if (best < 0) throw new Error(`render vertex ${p} is far outside the simulation mesh`);
    for (let a = 0; a < 4; a++) { ids[p * 4 + a] = m.tets[best * 4 + a]; w[p * 4 + a] = bb[a]; }
  }
  return { ids, w };
}

/** out = embedded positions for current node positions x. */
export function deformEmbedded(emb: Embedding, x: ArrayLike<number>, out: Float32Array): void {
  const { ids, w } = emb;
  const np = out.length / 3;
  for (let p = 0; p < np; p++) {
    let sx = 0, sy = 0, sz = 0;
    for (let a = 0; a < 4; a++) {
      const q = ids[p * 4 + a] * 3, ww = w[p * 4 + a];
      sx += ww * x[q]; sy += ww * x[q + 1]; sz += ww * x[q + 2];
    }
    out[p * 3] = sx; out[p * 3 + 1] = sy; out[p * 3 + 2] = sz;
  }
}
