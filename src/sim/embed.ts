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
 * Loop subdivision (Loop 1987), each triangle -> 4, with the usual boundary rules
 * (boundary edges and vertices follow the cubic B-spline of the boundary curve). Unlike
 * midpoint subdivision it converges to a smooth (C2 almost everywhere) surface instead of
 * keeping the coarse facets (decision log 28). It slightly shrinks convex regions, like
 * every approximating scheme; the embedding carries the result, so this only changes the
 * drawn rest shape.
 */
export function loopSubdivide(pos: number[], tris: number[]): { pos: number[]; tris: number[] } {
  const n = pos.length / 3;
  const nb: Set<number>[] = Array.from({ length: n }, () => new Set());
  const opp = new Map<string, number[]>(); // edge -> opposite vertices
  const key = (a: number, b: number) => (a < b ? `${a},${b}` : `${b},${a}`);
  for (let f = 0; f < tris.length; f += 3)
    for (let e = 0; e < 3; e++) {
      const a = tris[f + e], b = tris[f + ((e + 1) % 3)], c = tris[f + ((e + 2) % 3)];
      nb[a].add(b); nb[b].add(a);
      const k = key(a, b);
      (opp.get(k) ?? opp.set(k, []).get(k)!).push(c);
    }
  const bnb: number[][] = Array.from({ length: n }, () => []);
  for (const [k, o] of opp) if (o.length === 1) { const [a, b] = k.split(',').map(Number); bnb[a].push(b); bnb[b].push(a); }
  const P: number[] = new Array(n * 3);
  for (let v = 0; v < n; v++) {
    const ns = [...nb[v]];
    if (bnb[v].length === 2) {
      const [a, b] = bnb[v];
      for (let c = 0; c < 3; c++) P[v * 3 + c] = 0.75 * pos[v * 3 + c] + 0.125 * (pos[a * 3 + c] + pos[b * 3 + c]);
    } else if (bnb[v].length > 0 || ns.length < 3) {
      for (let c = 0; c < 3; c++) P[v * 3 + c] = pos[v * 3 + c]; // corner / non-manifold: keep
    } else {
      const k = ns.length, beta = k === 3 ? 3 / 16 : 3 / (8 * k);
      for (let c = 0; c < 3; c++) P[v * 3 + c] = (1 - k * beta) * pos[v * 3 + c] + beta * ns.reduce((s, u) => s + pos[u * 3 + c], 0);
    }
  }
  const mid = new Map<string, number>();
  const m = (a: number, b: number) => {
    const k = key(a, b);
    let id = mid.get(k);
    if (id === undefined) {
      id = P.length / 3;
      const o = opp.get(k)!;
      for (let c = 0; c < 3; c++)
        P.push(o.length === 2 ? 0.375 * (pos[a * 3 + c] + pos[b * 3 + c]) + 0.125 * (pos[o[0] * 3 + c] + pos[o[1] * 3 + c]) : 0.5 * (pos[a * 3 + c] + pos[b * 3 + c]));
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

/**
 * Wrap binding (like Maya's wrap deformer): each point is bound to its closest triangle
 * of a surface, with barycentrics b and a signed offset h along the interpolated vertex
 * normal; deformed p = sum b_i (x_i + h n_i) + r, where r is the rest residual (zero when
 * the closest point is inside the triangle). Unlike a tet embedding this does not
 * extrapolate, so points well outside the simulation mesh (a render head's ears or
 * hair line) move with the surface under them.
 */
export interface Wrap {
  tri: Uint32Array; // 3 per point (vertex ids)
  b: Float32Array; // 3 per point
  h: Float32Array; // 1 per point
  r: Float32Array; // 3 per point
}

export function vertexNormals(x: ArrayLike<number>, tris: ArrayLike<number>, n: Float32Array): void {
  n.fill(0);
  for (let t = 0; t < tris.length; t += 3) {
    const a = tris[t] * 3, b = tris[t + 1] * 3, c = tris[t + 2] * 3;
    const ux = x[b] - x[a], uy = x[b + 1] - x[a + 1], uz = x[b + 2] - x[a + 2];
    const vx = x[c] - x[a], vy = x[c + 1] - x[a + 1], vz = x[c + 2] - x[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx; // area-weighted
    for (const q of [a, b, c]) { n[q] += nx; n[q + 1] += ny; n[q + 2] += nz; }
  }
  for (let i = 0; i < n.length; i += 3) {
    const l = Math.hypot(n[i], n[i + 1], n[i + 2]) || 1;
    n[i] /= l; n[i + 1] /= l; n[i + 2] /= l;
  }
}

/** closest point on triangle (a, b, c) to p: barycentrics (Ericson 5.1.5) */
function closestBary(p: number[], a: number[], b: number[], c: number[]): [number, number, number] {
  const sub = (u: number[], v: number[]) => [u[0] - v[0], u[1] - v[1], u[2] - v[2]];
  const dot = (u: number[], v: number[]) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  const ab = sub(b, a), ac = sub(c, a), ap = sub(p, a);
  const d1 = dot(ab, ap), d2 = dot(ac, ap);
  if (d1 <= 0 && d2 <= 0) return [1, 0, 0];
  const bp = sub(p, b), d3 = dot(ab, bp), d4 = dot(ac, bp);
  if (d3 >= 0 && d4 <= d3) return [0, 1, 0];
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) { const v = d1 / (d1 - d3); return [1 - v, v, 0]; }
  const cp = sub(p, c), d5 = dot(ab, cp), d6 = dot(ac, cp);
  if (d6 >= 0 && d5 <= d6) return [0, 0, 1];
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) { const w = d2 / (d2 - d6); return [1 - w, 0, w]; }
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { const w = (d4 - d3) / (d4 - d3 + (d5 - d6)); return [0, 1 - w, w]; }
  const den = 1 / (va + vb + vc), v = vb * den, w = vc * den;
  return [1 - v - w, v, w];
}

/** allowed(p, t): may point p bind to triangle t (e.g. keep upper-lip points off the lower lip) */
export function wrapPoints(rest: ArrayLike<number>, tris: ArrayLike<number>, pts: ArrayLike<number>, allowed?: (p: number, t: number) => boolean): Wrap {
  const np = pts.length / 3, nt = tris.length / 3;
  const n = new Float32Array(rest.length);
  vertexNormals(rest, tris, n);
  const V = (i: number) => [rest[i * 3], rest[i * 3 + 1], rest[i * 3 + 2]];
  const cen = new Float64Array(nt * 3), rad = new Float64Array(nt);
  for (let t = 0; t < nt; t++) {
    const a = V(tris[t * 3]), b = V(tris[t * 3 + 1]), c = V(tris[t * 3 + 2]);
    for (let k = 0; k < 3; k++) cen[t * 3 + k] = (a[k] + b[k] + c[k]) / 3;
    rad[t] = Math.max(...[a, b, c].map((v) => Math.hypot(v[0] - cen[t * 3], v[1] - cen[t * 3 + 1], v[2] - cen[t * 3 + 2])));
  }
  const out: Wrap = { tri: new Uint32Array(np * 3), b: new Float32Array(np * 3), h: new Float32Array(np), r: new Float32Array(np * 3) };
  for (let p = 0; p < np; p++) {
    const P = [pts[p * 3], pts[p * 3 + 1], pts[p * 3 + 2]];
    let best = Infinity, reach = Infinity, bt = 0, bb: [number, number, number] = [1, 0, 0];
    for (let t = 0; t < nt; t++) {
      // lower bound of the distance to the triangle: skip far ones
      const dx = P[0] - cen[t * 3], dy = P[1] - cen[t * 3 + 1], dz = P[2] - cen[t * 3 + 2], far = reach + rad[t];
      if (dx * dx + dy * dy + dz * dz >= far * far || (allowed && !allowed(p, t))) continue;
      const a = V(tris[t * 3]), b = V(tris[t * 3 + 1]), c = V(tris[t * 3 + 2]);
      const w = closestBary(P, a, b, c);
      const q = [0, 1, 2].map((k) => w[0] * a[k] + w[1] * b[k] + w[2] * c[k]);
      const d2 = (P[0] - q[0]) ** 2 + (P[1] - q[1]) ** 2 + (P[2] - q[2]) ** 2;
      if (d2 < best) { best = d2; reach = Math.sqrt(d2); bt = t; bb = w; }
    }
    const ids = [tris[bt * 3], tris[bt * 3 + 1], tris[bt * 3 + 2]];
    const q = [0, 1, 2].map((k) => bb[0] * rest[ids[0] * 3 + k] + bb[1] * rest[ids[1] * 3 + k] + bb[2] * rest[ids[2] * 3 + k]);
    const nn = [0, 1, 2].map((k) => bb[0] * n[ids[0] * 3 + k] + bb[1] * n[ids[1] * 3 + k] + bb[2] * n[ids[2] * 3 + k]);
    const h = (P[0] - q[0]) * nn[0] + (P[1] - q[1]) * nn[1] + (P[2] - q[2]) * nn[2];
    for (let k = 0; k < 3; k++) { out.tri[p * 3 + k] = ids[k]; out.b[p * 3 + k] = bb[k]; out.r[p * 3 + k] = P[k] - q[k] - h * nn[k]; }
    out.h[p] = h;
  }
  return out;
}

/** out = wrapped positions for current surface positions x and vertex normals n. */
export function deformWrap(w: Wrap, x: ArrayLike<number>, n: ArrayLike<number>, out: Float32Array): void {
  const np = w.h.length;
  for (let p = 0; p < np; p++) {
    const h = w.h[p];
    for (let k = 0; k < 3; k++) {
      let s = w.r[p * 3 + k];
      for (let j = 0; j < 3; j++) {
        const v = w.tri[p * 3 + j] * 3;
        s += w.b[p * 3 + j] * (x[v + k] + h * n[v + k]);
      }
      out[p * 3 + k] = s;
    }
  }
}

/**
 * Smoothing of the embedded DISPLACEMENT field (decision log 24). A barycentric tet
 * embedding moves a render surface piecewise-linearly, so every coarse tet face it crosses
 * becomes a kink when the tets deform: the "tinfoil" look. Low-pass filtering the
 * displacement u = x - X (Taubin lambda|mu passes, which do not shrink u the way plain
 * Laplacian passes do) removes kinks on the scale of a few render edges while keeping the
 * rest shape's own detail, since X is untouched. Cost: iters * 2 sweeps over the edges.
 */
export interface DisplacementSmoother {
  off: Uint32Array; // CSR offsets into nb
  nb: Uint32Array;
  rest: Float32Array;
  u: Float64Array;
  t: Float64Array;
  iters: number;
}

export function displacementSmoother(rest: ArrayLike<number>, tris: ArrayLike<number>, iters: number): DisplacementSmoother {
  const n = rest.length / 3;
  const sets: Set<number>[] = Array.from({ length: n }, () => new Set());
  for (let f = 0; f < tris.length; f += 3)
    for (let e = 0; e < 3; e++) {
      const a = tris[f + e], b = tris[f + ((e + 1) % 3)];
      sets[a].add(b);
      sets[b].add(a);
    }
  const off = new Uint32Array(n + 1);
  for (let v = 0; v < n; v++) off[v + 1] = off[v] + sets[v].size;
  const nb = new Uint32Array(off[n]);
  for (let v = 0; v < n; v++) nb.set([...sets[v]], off[v]);
  return { off, nb, rest: Float32Array.from(rest), u: new Float64Array(n * 3), t: new Float64Array(n * 3), iters };
}

/** In place: out (deformed positions) -> rest + smoothed(out - rest). */
export function smoothDisplacement(s: DisplacementSmoother, out: Float32Array, lambda = 0.5, mu = -0.53): void {
  const { off, nb, rest } = s;
  const n = rest.length / 3;
  let u = s.u, t = s.t;
  for (let i = 0; i < n * 3; i++) u[i] = out[i] - rest[i];
  for (let pass = 0; pass < 2 * s.iters; pass++) {
    const f = pass & 1 ? mu : lambda;
    for (let v = 0, a = off[0]; v < n; v++) {
      const b = off[v + 1], v3 = v * 3;
      const ux = u[v3], uy = u[v3 + 1], uz = u[v3 + 2];
      if (a === b) { t[v3] = ux; t[v3 + 1] = uy; t[v3 + 2] = uz; continue; }
      let sx = 0, sy = 0, sz = 0;
      for (let k = a; k < b; k++) { const q = nb[k] * 3; sx += u[q]; sy += u[q + 1]; sz += u[q + 2]; }
      const g = f / (b - a);
      t[v3] = ux + g * sx - f * ux;
      t[v3 + 1] = uy + g * sy - f * uy;
      t[v3 + 2] = uz + g * sz - f * uz;
      a = b;
    }
    const w = u; u = t; t = w;
  }
  for (let i = 0; i < n * 3; i++) out[i] = rest[i] + u[i];
}
