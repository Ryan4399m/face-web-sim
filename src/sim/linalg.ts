// Sparse scalar SPD matrices on the node graph and an envelope (skyline) LDL^T
// factorisation with reverse Cuthill-McKee ordering (Cuthill & McKee 1969;
// George & Liu, "Computer Solution of Large Sparse Positive Definite Systems", 1981).
// Used for the constant system matrices of projective dynamics / L-BFGS
// and as a preconditioner for Newton-CG. Vector-valued systems with a matrix of
// the form (L (x) I3) are solved per coordinate.

import type { Pairs, TetModel } from './model';

export interface NodeGraph {
  n: number;
  ptr: Uint32Array; // CSR adjacency including the diagonal
  idx: Uint32Array;
}

export function nodeGraph(m: TetModel, pairs?: Pairs): NodeGraph {
  const sets: Set<number>[] = Array.from({ length: m.n }, (_, i) => new Set([i]));
  for (let e = 0; e < m.nt; e++)
    for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) sets[m.tets[e * 4 + a]].add(m.tets[e * 4 + b]);
  if (pairs) for (let q = 0; q < pairs.a.length; q++) { sets[pairs.a[q]].add(pairs.b[q]); sets[pairs.b[q]].add(pairs.a[q]); }
  const ptr = new Uint32Array(m.n + 1);
  for (let i = 0; i < m.n; i++) ptr[i + 1] = ptr[i] + sets[i].size;
  const idx = new Uint32Array(ptr[m.n]);
  for (let i = 0; i < m.n; i++) idx.set([...sets[i]].sort((a, b) => a - b), ptr[i]);
  return { n: m.n, ptr, idx };
}

/** Scalar matrix  sum_e w_e V_e d_a . d_b  +  diag  in CSR on the node graph. */
export function weightedLaplacian(m: TetModel, gph: NodeGraph, w: Float64Array, diag: Float64Array, pairs?: Pairs): Float64Array {
  const val = new Float64Array(gph.idx.length);
  const find = (i: number, j: number) => {
    let lo = gph.ptr[i], hi = gph.ptr[i + 1] - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const v = gph.idx[mid];
      if (v === j) return mid;
      if (v < j) lo = mid + 1;
      else hi = mid - 1;
    }
    throw new Error('entry not in graph');
  };
  for (let e = 0; e < m.nt; e++) {
    const s = w[e] * m.vol[e];
    for (let a = 0; a < 4; a++)
      for (let b = 0; b < 4; b++) {
        const da = e * 12 + a * 3, db = e * 12 + b * 3;
        const g = m.grad;
        val[find(m.tets[e * 4 + a], m.tets[e * 4 + b])] += s * (g[da] * g[db] + g[da + 1] * g[db + 1] + g[da + 2] * g[db + 2]);
      }
  }
  for (let i = 0; i < m.n; i++) val[find(i, i)] += diag[i];
  if (pairs)
    for (let q = 0; q < pairs.a.length; q++) {
      const i = pairs.a[q], j = pairs.b[q], k = pairs.k[q];
      val[find(i, i)] += k; val[find(j, j)] += k;
      val[find(i, j)] -= k; val[find(j, i)] -= k;
    }
  return val;
}

export function rcmOrder(g: NodeGraph): Uint32Array {
  const n = g.n;
  const deg = new Uint32Array(n);
  for (let i = 0; i < n; i++) deg[i] = g.ptr[i + 1] - g.ptr[i];
  const visited = new Uint8Array(n);
  const order: number[] = [];
  while (order.length < n) {
    let start = -1;
    for (let i = 0; i < n; i++) if (!visited[i] && (start < 0 || deg[i] < deg[start])) start = i;
    const queue = [start];
    visited[start] = 1;
    for (let h = 0; h < queue.length; h++) {
      const v = queue[h];
      order.push(v);
      const nb: number[] = [];
      for (let p = g.ptr[v]; p < g.ptr[v + 1]; p++) {
        const u = g.idx[p];
        if (!visited[u]) { visited[u] = 1; nb.push(u); }
      }
      nb.sort((a, b) => deg[a] - deg[b]);
      queue.push(...nb);
    }
  }
  return Uint32Array.from(order.reverse());
}

/** Envelope LDL^T factor of a scalar SPD matrix given in CSR on a node graph. */
export class EnvelopeLDL {
  readonly n: number;
  readonly perm: Uint32Array; // new -> old
  readonly first: Uint32Array; // first column in row (new numbering)
  readonly rowPtr: Uint32Array; // start of row in env
  readonly env: Float64Array; // strictly-lower row entries, then diag stored in d
  readonly d: Float64Array;
  private tmp: Float64Array;
  private tmp3?: Float64Array;

  constructor(g: NodeGraph, val: Float64Array, perm?: Uint32Array) {
    const n = g.n;
    this.n = n;
    this.perm = perm ?? rcmOrder(g);
    const inv = new Uint32Array(n);
    for (let i = 0; i < n; i++) inv[this.perm[i]] = i;
    this.first = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
      const old = this.perm[i];
      let f = i;
      for (let p = g.ptr[old]; p < g.ptr[old + 1]; p++) f = Math.min(f, inv[g.idx[p]]);
      this.first[i] = f;
    }
    this.rowPtr = new Uint32Array(n + 1);
    for (let i = 0; i < n; i++) this.rowPtr[i + 1] = this.rowPtr[i] + (i - this.first[i]);
    this.env = new Float64Array(this.rowPtr[n]);
    this.d = new Float64Array(n);
    this.tmp = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const old = this.perm[i];
      for (let p = g.ptr[old]; p < g.ptr[old + 1]; p++) {
        const j = inv[g.idx[p]];
        if (j === i) this.d[i] = val[p];
        else if (j < i) this.env[this.rowPtr[i] + (j - this.first[i])] = val[p];
      }
    }
    this.factor();
  }

  private factor(): void {
    const { n, first, rowPtr, env, d } = this;
    for (let i = 0; i < n; i++) {
      const fi = first[i], ri = rowPtr[i];
      for (let j = fi; j < i; j++) {
        // L_ij d_j = A_ij - sum_k L_ik d_k L_jk
        const fj = first[j], rj = rowPtr[j];
        const k0 = Math.max(fi, fj);
        let s = env[ri + (j - fi)];
        for (let k = k0; k < j; k++) s -= env[ri + (k - fi)] * d[k] * env[rj + (k - fj)];
        env[ri + (j - fi)] = s / d[j];
      }
      let s = d[i];
      for (let k = fi; k < i; k++) {
        const l = env[ri + (k - fi)];
        s -= l * l * d[k];
      }
      if (!(s > 0)) throw new Error(`matrix not positive definite at row ${i}`);
      d[i] = s;
    }
  }

  /** Solve A x = b for a vector with `stride` interleaved components (component c). */
  solveStrided(b: Float64Array, x: Float64Array, stride = 1, c = 0): void {
    const { n, first, rowPtr, env, d, perm } = this;
    const y = this.tmp;
    for (let i = 0; i < n; i++) y[i] = b[perm[i] * stride + c];
    for (let i = 0; i < n; i++) {
      let s = y[i];
      const fi = first[i], ri = rowPtr[i];
      for (let k = fi; k < i; k++) s -= env[ri + (k - fi)] * y[k];
      y[i] = s;
    }
    for (let i = 0; i < n; i++) y[i] /= d[i];
    for (let i = n - 1; i >= 0; i--) {
      const yi = y[i];
      const fi = first[i], ri = rowPtr[i];
      for (let k = fi; k < i; k++) y[k] -= env[ri + (k - fi)] * yi;
    }
    for (let i = 0; i < n; i++) x[perm[i] * stride + c] = y[i];
  }

  /**
   * Solve (A (x) I3) x = b for interleaved xyz vectors. The three components are
   * processed in one sweep over the factor (one pass over memory instead of three).
   */
  solve3(b: Float64Array, x: Float64Array): void {
    const { n, first, rowPtr, env, d, perm } = this;
    const y = this.tmp3 ??= new Float64Array(3 * n);
    for (let i = 0; i < n; i++) { const p = perm[i] * 3; y[i * 3] = b[p]; y[i * 3 + 1] = b[p + 1]; y[i * 3 + 2] = b[p + 2]; }
    for (let i = 0; i < n; i++) {
      let s0 = y[i * 3], s1 = y[i * 3 + 1], s2 = y[i * 3 + 2];
      const fi = first[i], ri = rowPtr[i] - fi;
      for (let k = fi; k < i; k++) { const l = env[ri + k]; s0 -= l * y[k * 3]; s1 -= l * y[k * 3 + 1]; s2 -= l * y[k * 3 + 2]; }
      y[i * 3] = s0; y[i * 3 + 1] = s1; y[i * 3 + 2] = s2;
    }
    for (let i = 0; i < n; i++) { const di = 1 / d[i]; y[i * 3] *= di; y[i * 3 + 1] *= di; y[i * 3 + 2] *= di; }
    for (let i = n - 1; i >= 0; i--) {
      const y0 = y[i * 3], y1 = y[i * 3 + 1], y2 = y[i * 3 + 2];
      const fi = first[i], ri = rowPtr[i] - fi;
      for (let k = fi; k < i; k++) { const l = env[ri + k]; y[k * 3] -= l * y0; y[k * 3 + 1] -= l * y1; y[k * 3 + 2] -= l * y2; }
    }
    for (let i = 0; i < n; i++) { const p = perm[i] * 3; x[p] = y[i * 3]; x[p + 1] = y[i * 3 + 1]; x[p + 2] = y[i * 3 + 2]; }
  }

  /** Reference implementation: three independent scalar solves (kept for the benchmark). */
  solve3Separate(b: Float64Array, x: Float64Array): void {
    for (let c = 0; c < 3; c++) this.solveStrided(b, x, 3, c);
  }

  get envelopeSize(): number {
    return this.env.length;
  }
}

/**
 * Greedy minimum-degree elimination of the node graph: the order, and for each eliminated
 * node its neighbours at that moment, which are the rows of its column of L.
 */
function minDegree(g: NodeGraph): { order: Uint32Array; cols: Uint32Array[] } {
  const n = g.n, adj: Set<number>[] = [], deg = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const s = new Set<number>();
    for (let p = g.ptr[i]; p < g.ptr[i + 1]; p++) if (g.idx[p] !== i) s.add(g.idx[p]);
    adj.push(s); deg[i] = s.size;
  }
  const order = new Uint32Array(n), cols: Uint32Array[] = [];
  for (let q = 0; q < n; q++) {
    let b = -1, db = Infinity;
    for (let i = 0; i < n; i++) if (deg[i] < db) { b = i; db = deg[i]; }
    const nb = Uint32Array.from(adj[b]);
    for (const u of nb) {
      const s = adj[u];
      s.delete(b);
      for (const v of nb) if (v !== u) s.add(v);
      deg[u] = s.size;
    }
    deg[b] = 0x7fffffff;
    adj[b] = new Set();
    order[q] = b;
    cols.push(nb);
  }
  return { order, cols };
}

/**
 * Sparse LDL^T factor with a minimum-degree order (Davis, "Direct Methods for Sparse Linear
 * Systems", 2006, ch. 4 and 7). On the face L has 50 thousand entries where the envelope of
 * EnvelopeLDL has several times more, and each solve passes over them twice (decision log 59).
 */
export class SparseLDL {
  readonly n: number;
  private order: Uint32Array; // new -> old
  private ptr: Uint32Array; // columns of L without the unit diagonal
  private row: Uint32Array;
  private val: Float64Array;
  private d: Float64Array;
  private y: Float64Array;

  constructor(g: NodeGraph, val: Float64Array) {
    const n = (this.n = g.n), { order, cols } = minDegree(g);
    this.order = order;
    const inv = new Uint32Array(n);
    for (let i = 0; i < n; i++) inv[order[i]] = i;
    const ptr = (this.ptr = new Uint32Array(n + 1)), count = new Uint32Array(n + 1);
    for (let j = 0; j < n; j++) ptr[j + 1] = ptr[j] + cols[j].length;
    const row = (this.row = new Uint32Array(ptr[n])), L = (this.val = new Float64Array(ptr[n]));
    for (let j = 0; j < n; j++) {
      const c = cols[j].map((v) => inv[v]).sort();
      row.set(c, ptr[j]);
      for (const i of c) count[i + 1]++;
    }
    // columns of each row, ascending
    for (let i = 0; i < n; i++) count[i + 1] += count[i];
    const fill = count.slice(), rowCols = new Uint32Array(ptr[n]);
    for (let j = 0; j < n; j++) for (let p = ptr[j]; p < ptr[j + 1]; p++) rowCols[fill[row[p]]++] = j;
    // up-looking factorisation, one row at a time
    const d = (this.d = new Float64Array(n)), y = new Float64Array(n), end = ptr.slice(0, n);
    for (let k = 0; k < n; k++) {
      const old = order[k];
      let dk = 0;
      for (let p = g.ptr[old]; p < g.ptr[old + 1]; p++) {
        const j = inv[g.idx[p]];
        if (j === k) dk = val[p];
        else if (j < k) y[j] = val[p];
      }
      for (let q = count[k]; q < count[k + 1]; q++) {
        const j = rowCols[q], yj = y[j];
        y[j] = 0;
        for (let p = ptr[j]; p < end[j]; p++) y[row[p]] -= L[p] * yj;
        const l = yj / d[j];
        dk -= l * yj;
        L[end[j]++] = l;
      }
      if (!(dk > 0)) throw new Error(`matrix not positive definite at row ${k}`);
      d[k] = dk;
    }
    this.y = new Float64Array(3 * n);
  }

  /** Solve (A (x) I3) x = b for interleaved xyz vectors (x may be b). */
  solve3(b: Float64Array, x: Float64Array): void {
    const { n, order, ptr, row, val, d, y } = this;
    for (let i = 0; i < n; i++) { const p = order[i] * 3; y[i * 3] = b[p]; y[i * 3 + 1] = b[p + 1]; y[i * 3 + 2] = b[p + 2]; }
    for (let j = 0; j < n; j++) {
      const y0 = y[j * 3], y1 = y[j * 3 + 1], y2 = y[j * 3 + 2];
      for (let p = ptr[j], e = ptr[j + 1]; p < e; p++) { const i = row[p] * 3, l = val[p]; y[i] -= l * y0; y[i + 1] -= l * y1; y[i + 2] -= l * y2; }
    }
    for (let j = n - 1; j >= 0; j--) {
      const s = 1 / d[j];
      let y0 = y[j * 3] * s, y1 = y[j * 3 + 1] * s, y2 = y[j * 3 + 2] * s;
      for (let p = ptr[j], e = ptr[j + 1]; p < e; p++) { const i = row[p] * 3, l = val[p]; y0 -= l * y[i]; y1 -= l * y[i + 1]; y2 -= l * y[i + 2]; }
      y[j * 3] = y0; y[j * 3 + 1] = y1; y[j * 3 + 2] = y2;
    }
    for (let i = 0; i < n; i++) { const p = order[i] * 3; x[p] = y[i * 3]; x[p + 1] = y[i * 3 + 1]; x[p + 2] = y[i * 3 + 2]; }
  }

  /** stored entries of L */
  get envelopeSize(): number {
    return this.val.length;
  }
}
