// Candidate minimisers of the incremental potential E(x) (see model.ts).
// All solvers share the same model, attachments and stopping rule so that the
// benchmark compares like with like.
//
//  newton  : projected/truncated Newton with preconditioned CG (Nocedal & Wright 2006, Alg. 7.1)
//  lbfgs   : L-BFGS with a constant Laplacian as initial Hessian (Liu, Bouaziz & Kavan 2017)
//  vbd     : Vertex Block Descent, Gauss-Seidel 3x3 Newton per vertex (Chen et al. 2024)
//  pd      : Projective Dynamics, ARAP + volume constraints (Bouaziz et al. 2014).
//            PD minimises its own quadratic-projective energy, NOT neo-Hookean; it is
//            included because it is the most common fast alternative.

import { hingeBend } from './bending';
import { contactHits, contactStepBound, type ContactPre } from './contact';
import { addExternalGradient, addFiberDPdF, defGrad, energy, externalDiag, externalEnergy, fiberPsi, gradient, snhDPdF, snhPsi, type Pairs, type StepState, type TetModel } from './model';
import { allElementHessians, diagBlocks, hessVec } from './hessian';
import { EnvelopeLDL, nodeGraph, weightedLaplacian, type NodeGraph } from './linalg';
import { rotationSVD, solveSPD3 } from './math3';

export interface SolveOptions {
  maxIters: number;
  /** stop when max-norm of the gradient (net nodal force, N) is below this */
  gradTol: number;
  /** wall-clock budget in ms (solver compute time only) */
  timeBudgetMs?: number;
  /** called after each outer iteration; its own run time is excluded from timing */
  onIter?: (x: Float64Array, iter: number, computeMs: number) => void;
}

export interface SolveResult {
  iters: number;
  computeMs: number;
  energy: number;
  gradInf: number;
  converged: boolean;
  innerIters?: number;
}

const now = () => performance.now();

function infNorm(v: Float64Array): number {
  let s = 0;
  for (let i = 0; i < v.length; i++) s = Math.max(s, Math.abs(v[i]));
  return s;
}
function dot(a: Float64Array, b: Float64Array): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** Shared cache: node graph and factored constant matrices, keyed by weights. */
/** A factored constant system matrix (L (x) I3); fixed nodes, if any, are eliminated. */
export interface Factor {
  solve3(b: Float64Array, x: Float64Array): void;
  readonly envelopeSize: number;
}

/**
 * Factor over the free nodes only: rows and columns of fixed (bone) nodes are
 * removed before the factorisation, so they cost nothing in each solve.
 * The fixed entries of the result are zero (those nodes do not move).
 */
class ReducedFactor implements Factor {
  private ldl: EnvelopeLDL;
  private free: Uint32Array;
  private bt: Float64Array;
  private xt: Float64Array;
  constructor(g: NodeGraph, val: Float64Array, fixed: Uint8Array) {
    const n = g.n, inv = new Int32Array(n).fill(-1), free: number[] = [];
    for (let i = 0; i < n; i++) if (!fixed[i]) { inv[i] = free.length; free.push(i); }
    const ptr = new Uint32Array(free.length + 1), idx: number[] = [], v: number[] = [];
    free.forEach((old, r) => {
      for (let p = g.ptr[old]; p < g.ptr[old + 1]; p++) {
        const j = inv[g.idx[p]];
        if (j >= 0) { idx.push(j); v.push(val[p]); }
      }
      ptr[r + 1] = idx.length;
    });
    this.ldl = new EnvelopeLDL({ n: free.length, ptr, idx: Uint32Array.from(idx) }, Float64Array.from(v));
    this.free = Uint32Array.from(free);
    this.bt = new Float64Array(free.length * 3);
    this.xt = new Float64Array(free.length * 3);
  }
  solve3(b: Float64Array, x: Float64Array): void {
    const f = this.free, bt = this.bt, xt = this.xt;
    for (let r = 0; r < f.length; r++) { const p = f[r] * 3; bt[r * 3] = b[p]; bt[r * 3 + 1] = b[p + 1]; bt[r * 3 + 2] = b[p + 2]; }
    this.ldl.solve3(bt, xt);
    x.fill(0);
    for (let r = 0; r < f.length; r++) { const p = f[r] * 3; x[p] = xt[r * 3]; x[p + 1] = xt[r * 3 + 1]; x[p + 2] = xt[r * 3 + 2]; }
  }
  get envelopeSize(): number {
    return this.ldl.envelopeSize;
  }
}

export class SolverCache {
  graph: NodeGraph;
  private factors = new Map<string, Factor>();
  /** pairs: node-node springs whose stiffness is folded into the constant matrices */
  constructor(readonly m: TetModel, readonly pairs?: Pairs) {
    this.graph = nodeGraph(m, pairs);
  }
  /** Factor of  sum_e w_e V_e d_a.d_b + ext (+ pair springs)  (ext = M/h^2 + attachment k). */
  /** number of factorisations done (for benchmarks) */
  factorizations = 0;
  laplacian(key: string, w: Float64Array, ext: Float64Array, fixed?: Uint8Array): Factor {
    let f = this.factors.get(key);
    if (!f) {
      const val = weightedLaplacian(this.m, this.graph, w, ext, this.pairs);
      f = fixed && fixed.some((v) => v) ? new ReducedFactor(this.graph, val, fixed) : new EnvelopeLDL(this.graph, val);
      this.factorizations++;
      this.factors.set(key, f);
      // contact active sets can create many keys: keep the 12 most recent factors
      if (this.factors.size > 12) this.factors.delete(this.factors.keys().next().value!);
    } else {
      this.factors.delete(key); // move to most recent
      this.factors.set(key, f);
    }
    return f;
  }
  clear(): void {
    this.factors.clear();
  }
}

/** Key describing the constant (x-independent) part of the system matrix. */
function extKey(st: StepState): string {
  let h = 0;
  for (let a = 0; a < st.att.node.length; a++) h = (h * 31 + st.att.node[a] * 7 + Math.round(st.att.k[a])) % 1e9;
  let nf = 0;
  if (st.fixed) for (let i = 0; i < st.fixed.length; i++) if (st.fixed[i]) nf = (nf * 31 + i + 1) % 1e9;
  return `${st.h}|v${st.visc?.c ?? 0}|${st.att.node.length}|${h}|f${nf}`;
}

// ------------------------------------------------- contact term of the initial Hessian
/** Sparse column of A^{-1} (truncated, see WoodburyFactor). */
interface Col { idx: Uint32Array; val: Float64Array }
/** Columns A^{-1} e_i, cached per factor and node. */
const contactColumns = new WeakMap<Factor, Map<number, Col>>();
/** entries of a column below this fraction of its largest entry are dropped */
export const WOODBURY_DROP = { tol: 1e-3 };

/**
 * Initial Hessian with the contact term: (A + k U U^T)^{-1} by the Sherman-Morrison-
 * Woodbury identity, where A is the scalar Laplacian factor and U selects the nodes in
 * or near contact (same k on x, y, z):
 *   (A + k U U^T)^{-1} b = y - Z C^{-1} U^T y,  y = A^{-1} b,  Z = A^{-1} U,  C = I/k + U^T Z.
 * Z columns are cached per node, so a changing contact set costs one solve per NEW node
 * and an m x m Cholesky instead of a refactorisation of A. A^{-1} e_i decays fast away
 * from node i (mass and attachment terms), so columns are truncated to entries above
 * WOODBURY_DROP.tol of their peak; this is a preconditioner, so the truncation only
 * changes the step, never the converged answer (decision log section 18).
 */
/** dense Cholesky (row-major n x n, lower factor in place of the lower triangle) */
function cholesky(L: Float64Array, m: number): Float64Array {
  for (let j = 0; j < m; j++) {
    let d = L[j * m + j];
    for (let p = 0; p < j; p++) d -= L[j * m + p] ** 2;
    d = Math.sqrt(Math.max(d, 1e-300));
    L[j * m + j] = d;
    for (let i = j + 1; i < m; i++) {
      let v = L[i * m + j];
      for (let p = 0; p < j; p++) v -= L[i * m + p] * L[j * m + p];
      L[i * m + j] = v / d;
    }
  }
  return L;
}

export class WoodburyFactor implements Factor {
  private Z: Col[];
  private L: Float64Array; // Cholesky of C (row-major m x m, lower)
  private r: Float64Array;
  /** with cols: k J J^T per contact (ContactPre.cols); without: k I on each node (three columns per node) */
  constructor(readonly base: Factor, readonly nodes: Uint32Array, k: number, n: number, readonly cols?: ContactPre['cols']) {
    let cache = contactColumns.get(base);
    if (!cache) contactColumns.set(base, (cache = new Map()));
    const m = nodes.length;
    // missing columns, three per solve (one unit vector in each of the x, y, z slots)
    const missing = [...nodes].filter((i) => !cache!.has(i));
    if (cache.size + missing.length > 4000) cache.clear(), missing.splice(0, missing.length, ...nodes);
    const e = new Float64Array(n * 3), y = new Float64Array(n * 3);
    for (let s0 = 0; s0 < missing.length; s0 += 3) {
      e.fill(0);
      const batch = missing.slice(s0, s0 + 3);
      batch.forEach((i, q) => (e[i * 3 + q] = 1));
      base.solve3(e, y);
      batch.forEach((i, q) => {
        let mx = 0;
        for (let j = 0; j < n; j++) mx = Math.max(mx, Math.abs(y[j * 3 + q]));
        const idx: number[] = [], val: number[] = [];
        for (let j = 0; j < n; j++) if (Math.abs(y[j * 3 + q]) > WOODBURY_DROP.tol * mx) { idx.push(j); val.push(y[j * 3 + q]); }
        cache!.set(i, { idx: Uint32Array.from(idx), val: Float64Array.from(val) });
      });
    }
    this.Z = Array.from(nodes, (i) => cache!.get(i)!);
    // C = I/k + U^T Z (symmetrised: the truncated columns are not exactly symmetric)
    const L = new Float64Array(m * m), pos = new Map<number, number>();
    nodes.forEach((v, a) => pos.set(v, a));
    if (cols) {
      // one column per contact: Z_c = A^-1 J_c = w_c (x) dir_c with w_c = sum_e w_e z_{node_e} (scalar Laplacian columns);
      // C_ab = J_a^T Z_b = (dir_a . dir_b) sum_{e in a} w_e w_b[node_e]
      const nc = cols.start.length - 1, Zc: Col[] = [];
      // merge each contact's (at most four) cached columns through a dense scratch vector
      const acc = new Float64Array(n), mark = new Uint8Array(n), touched: number[] = [];
      for (let c = 0; c < nc; c++) {
        touched.length = 0;
        for (let e = cols.start[c]; e < cols.start[c + 1]; e++) {
          const z = cache.get(cols.node[e])!, we = cols.w[e];
          for (let q = 0; q < z.idx.length; q++) {
            const j = z.idx[q];
            if (!mark[j]) { mark[j] = 1; touched.push(j); }
            acc[j] += we * z.val[q];
          }
        }
        const idx = Uint32Array.from(touched), val = new Float64Array(touched.length);
        touched.forEach((j, q) => { val[q] = acc[j]; acc[j] = 0; mark[j] = 0; });
        Zc.push({ idx, val });
      }
      this.Z = Zc;
      // node -> the column entries (contact a, weight) that read it
      const headE = new Int32Array(n).fill(-1), nextE = new Int32Array(cols.node.length), colOf = new Int32Array(cols.node.length);
      for (let c = 0; c < nc; c++) for (let e = cols.start[c]; e < cols.start[c + 1]; e++) { colOf[e] = c; nextE[e] = headE[cols.node[e]]; headE[cols.node[e]] = e; }
      const C = new Float64Array(nc * nc), d = cols.dir;
      for (let b = 0; b < nc; b++) {
        const z = Zc[b];
        for (let q = 0; q < z.idx.length; q++)
          for (let e = headE[z.idx[q]]; e >= 0; e = nextE[e]) {
            const a = colOf[e];
            const v = 0.5 * cols.w[e] * z.val[q] * (d[a * 3] * d[b * 3] + d[a * 3 + 1] * d[b * 3 + 1] + d[a * 3 + 2] * d[b * 3 + 2]);
            C[a * nc + b] += v; C[b * nc + a] += v;
          }
      }
      for (let a = 0; a < nc; a++) C[a * nc + a] += 1 / k;
      this.L = cholesky(C, nc);
      this.r = new Float64Array(nc);
      return;
    }
    for (let b = 0; b < m; b++) {
        const z = this.Z[b];
        for (let q = 0; q < z.idx.length; q++) {
          const a = pos.get(z.idx[q]);
          if (a !== undefined) L[a * m + b] += 0.5 * z.val[q], L[b * m + a] += 0.5 * z.val[q];
        }
      }
    for (let a = 0; a < m; a++) L[a * m + a] += 1 / k;
    for (let j = 0; j < m; j++) {
      let d = L[j * m + j];
      for (let p = 0; p < j; p++) d -= L[j * m + p] ** 2;
      d = Math.sqrt(Math.max(d, 1e-300));
      L[j * m + j] = d;
      for (let i = j + 1; i < m; i++) {
        let v = L[i * m + j];
        for (let p = 0; p < j; p++) v -= L[i * m + p] * L[j * m + p];
        L[i * m + j] = v / d;
      }
    }
    this.L = L;
    this.r = new Float64Array(3 * m);
  }
  /** stored nonzeros of Z (benchmarks) */
  get nnz(): number {
    return this.Z.reduce((s, z) => s + z.idx.length, 0);
  }
  solve3(b: Float64Array, x: Float64Array): void {
    this.base.solve3(b, x);
    const m = this.nodes.length, L = this.L, r = this.r, Z = this.Z, cols = this.cols;
    if (cols) {
      // r = J^T x, s = C^-1 r, x -= sum_c w_c (x) dir_c s_c
      const nc = cols.start.length - 1, d = cols.dir;
      for (let c = 0; c < nc; c++) {
        let v = 0;
        for (let e = cols.start[c]; e < cols.start[c + 1]; e++) { const p = cols.node[e] * 3; v += cols.w[e] * (d[c * 3] * x[p] + d[c * 3 + 1] * x[p + 1] + d[c * 3 + 2] * x[p + 2]); }
        r[c] = v;
      }
      for (let a = 0; a < nc; a++) { let v = r[a]; for (let p = 0; p < a; p++) v -= L[a * nc + p] * r[p]; r[a] = v / L[a * nc + a]; }
      for (let a = nc - 1; a >= 0; a--) { let v = r[a]; for (let p = a + 1; p < nc; p++) v -= L[p * nc + a] * r[p]; r[a] = v / L[a * nc + a]; }
      for (let c = 0; c < nc; c++) {
        const { idx, val } = Z[c], s0 = r[c] * d[c * 3], s1 = r[c] * d[c * 3 + 1], s2 = r[c] * d[c * 3 + 2];
        for (let q = 0; q < idx.length; q++) {
          const p = idx[q] * 3, zj = val[q];
          x[p] -= zj * s0; x[p + 1] -= zj * s1; x[p + 2] -= zj * s2;
        }
      }
      return;
    }
    for (let c = 0; c < 3; c++) {
      const o = c * m;
      for (let a = 0; a < m; a++) r[o + a] = x[this.nodes[a] * 3 + c];
      for (let a = 0; a < m; a++) { let v = r[o + a]; for (let p = 0; p < a; p++) v -= L[a * m + p] * r[o + p]; r[o + a] = v / L[a * m + a]; }
      for (let a = m - 1; a >= 0; a--) { let v = r[o + a]; for (let p = a + 1; p < m; p++) v -= L[p * m + a] * r[o + p]; r[o + a] = v / L[a * m + a]; }
    }
    for (let a = 0; a < m; a++) {
      const { idx, val } = Z[a], s0 = r[a], s1 = r[m + a], s2 = r[2 * m + a];
      for (let q = 0; q < idx.length; q++) {
        const p = idx[q] * 3, zj = val[q];
        x[p] -= zj * s0; x[p + 1] -= zj * s1; x[p + 2] -= zj * s2;
      }
    }
  }
  get envelopeSize(): number {
    return this.base.envelopeSize;
  }
}

export const woodStats = { ms: 0, n: 0, cols: 0 };
function withContact(base: Factor, st: StepState, n: number): Factor {
  const pre = st.contactPre;
  if (!pre || !pre.nodes.length) return base;
  const t = now();
  const f = new WoodburyFactor(base, pre.nodes, pre.k, n, pre.cols);
  woodStats.ms += now() - t; woodStats.n++; woodStats.cols += pre.cols ? pre.cols.start.length - 1 : pre.nodes.length;
  return f;
}

// ---------------------------------------------------------------- line search
/** line-search counters (benchmarks only) */
export const lineSearchStats = { calls: 0, evals: 0, fails: 0 };
function armijo(m: TetModel, st: StepState, x: Float64Array, p: Float64Array, g: Float64Array, E0: number, xNew: Float64Array, alpha0 = 1): { alpha: number; E: number } {
  const slope = dot(g, p);
  let alpha = alpha0;
  lineSearchStats.calls++;
  for (let k = 0; k < 30; k++) {
    for (let i = 0; i < x.length; i++) xNew[i] = x[i] + alpha * p[i];
    const E = energy(m, st, xNew);
    lineSearchStats.evals++;
    if (E <= E0 + 1e-4 * alpha * slope || Math.abs(E - E0) < 1e-14 * Math.abs(E0)) return { alpha, E };
    alpha *= 0.5;
  }
  xNew.set(x);
  lineSearchStats.fails++;
  return { alpha: 0, E: E0 };
}

// ---------------------------------------------------------------- Newton-PCG
export interface NewtonOptions extends SolveOptions {
  project: boolean;
  precond: 'jacobi' | 'laplacian';
  maxCG?: number;
}

export function solveNewton(m: TetModel, st: StepState, x: Float64Array, o: NewtonOptions, cache?: SolverCache): SolveResult {
  const n3 = m.n * 3;
  const g = new Float64Array(n3), p = new Float64Array(n3), r = new Float64Array(n3), z = new Float64Array(n3);
  const q = new Float64Array(n3), Ap = new Float64Array(n3), xNew = new Float64Array(n3);
  const K = new Float64Array(m.nt * 144);
  const ext = externalDiag(m, st);
  const blocks = new Float64Array(m.n * 9);
  let ldl: Factor | undefined;
  let t = 0;
  let t0 = now();
  if (o.precond === 'laplacian') {
    cache ??= new SolverCache(m);
    const w = new Float64Array(m.nt);
    for (let e = 0; e < m.nt; e++) w[e] = 2 * m.mu[e];
    ldl = withContact(cache.laplacian('newton-pre|' + extKey(st), w, ext, st.fixed), st, m.n);
  }
  let E = gradient(m, st, x, g);
  let iters = 0, innerTotal = 0;
  let gi = infNorm(g);
  let converged = gi < o.gradTol;
  t += now() - t0;
  const xs = new Float64Array(3);
  while (!converged && iters < o.maxIters && !(o.timeBudgetMs && t > o.timeBudgetMs)) {
    t0 = now();
    allElementHessians(m, x, K, o.project);
    const precond = (src: Float64Array, dst: Float64Array) => {
      if (ldl) ldl.solve3(src, dst);
      else
        for (let i = 0; i < m.n; i++) {
          if (!solveSPD3(blocks.subarray(i * 9, i * 9 + 9), src.subarray(i * 3, i * 3 + 3), xs)) {
            const dd = Math.abs(blocks[i * 9]) + Math.abs(blocks[i * 9 + 4]) + Math.abs(blocks[i * 9 + 8]) + 1e-12;
            xs[0] = (3 * src[i * 3]) / dd; xs[1] = (3 * src[i * 3 + 1]) / dd; xs[2] = (3 * src[i * 3 + 2]) / dd;
          }
          dst[i * 3] = xs[0]; dst[i * 3 + 1] = xs[1]; dst[i * 3 + 2] = xs[2];
        }
    };
    if (!ldl) diagBlocks(m, K, ext, blocks, st, x);
    // PCG on H p = -g with Eisenstat-Walker forcing and negative-curvature exit
    const gnorm = Math.sqrt(dot(g, g));
    const eta = Math.min(0.5, Math.sqrt(gnorm));
    p.fill(0);
    for (let i = 0; i < n3; i++) r[i] = -g[i];
    precond(r, z);
    q.set(z);
    let rz = dot(r, z);
    const stop = eta * gnorm;
    let k = 0;
    for (; k < (o.maxCG ?? 300); k++) {
      hessVec(m, K, ext, q, Ap, st, x);
      const qAq = dot(q, Ap);
      if (qAq <= 0) {
        if (k === 0) p.set(z); // steepest-descent (preconditioned) direction
        break;
      }
      const alpha = rz / qAq;
      for (let i = 0; i < n3; i++) { p[i] += alpha * q[i]; r[i] -= alpha * Ap[i]; }
      if (Math.sqrt(dot(r, r)) < stop) { k++; break; }
      precond(r, z);
      const rzNew = dot(r, z);
      const beta = rzNew / rz;
      rz = rzNew;
      for (let i = 0; i < n3; i++) q[i] = z[i] + beta * q[i];
    }
    innerTotal += k;
    if (st.fixed) for (let i = 0; i < m.n; i++) if (st.fixed[i]) p[i * 3] = p[i * 3 + 1] = p[i * 3 + 2] = 0;
    if (st.contact && st.contactStepFilter) {
      const a = contactStepBound(st.contact, x, p);
      if (a < 1) for (let i = 0; i < n3; i++) p[i] *= a;
    }
    const ls = armijo(m, st, x, p, g, E, xNew);
    x.set(xNew);
    E = gradient(m, st, x, g);
    gi = infNorm(g);
    iters++;
    converged = gi < o.gradTol;
    t += now() - t0;
    o.onIter?.(x, iters, t);
    if (ls.alpha === 0) break;
  }
  return { iters, computeMs: t, energy: E, gradInf: gi, converged, innerIters: innerTotal };
}

// ---------------------------------------------------------------- L-BFGS
export interface LbfgsOptions extends SolveOptions {
  history: number;
  /** stiffness weight of the initial-Hessian Laplacian per tet: 'mu2' => 2 mu, 'mu2lam' => 2 mu + lambda */
  h0: 'mu2' | 'mu2lam';
}

export function solveLbfgs(m: TetModel, st: StepState, x: Float64Array, o: LbfgsOptions, cache?: SolverCache): SolveResult {
  const n3 = m.n * 3;
  cache ??= new SolverCache(m);
  let t = 0;
  let t0 = now();
  const ext = externalDiag(m, st);
  const w = new Float64Array(m.nt);
  for (let e = 0; e < m.nt; e++) w[e] = (o.h0 === 'mu2' ? 2 * m.mu[e] : 2 * m.mu[e] + (m.lambda[e] - m.mu[e])) + 1.5 * m.mu[e] * (st.visc?.c ?? 0);
  const base = cache.laplacian(`lbfgs-${o.h0}|` + extKey(st), w, ext, st.fixed);
  let ldl = withContact(base, st, m.n);
  const S: Float64Array[] = [], Y: Float64Array[] = [], rho: number[] = [];
  const g = new Float64Array(n3), gNew = new Float64Array(n3), d = new Float64Array(n3), xNew = new Float64Array(n3);
  const alphaK = new Float64Array(o.history);
  let E = gradient(m, st, x, g);
  let gi = infNorm(g);
  let iters = 0;
  let converged = gi < o.gradTol;
  t += now() - t0;
  while (!converged && iters < o.maxIters && !(o.timeBudgetMs && t > o.timeBudgetMs)) {
    t0 = now();
    if (st.contactPreAt && iters > 0 && iters % 10 === 0) {
      // long solves (quasi-static): every 10 iterations re-pick the contact set of H0
      // (a cheap low-rank update of the same factor) and restart the history if it changed
      const pre = st.contactPreAt(x);
      if (pre.key !== st.contactPre?.key) {
        st.contactPre = pre;
        ldl = withContact(base, st, m.n);
        S.length = 0; Y.length = 0; rho.length = 0;
      }
    }
    // two-loop recursion
    for (let i = 0; i < n3; i++) d[i] = -g[i];
    for (let k = S.length - 1; k >= 0; k--) {
      alphaK[k] = rho[k] * dot(S[k], d);
      const yk = Y[k];
      for (let i = 0; i < n3; i++) d[i] -= alphaK[k] * yk[i];
    }
    ldl.solve3(d, d);
    for (let k = 0; k < S.length; k++) {
      const beta = rho[k] * dot(Y[k], d);
      const sk = S[k];
      for (let i = 0; i < n3; i++) d[i] += (alphaK[k] - beta) * sk[i];
    }
    if (dot(d, g) >= 0) {
      // not a descent direction: reset history
      S.length = 0; Y.length = 0; rho.length = 0;
      for (let i = 0; i < n3; i++) d[i] = -g[i];
      ldl.solve3(d, d);
    }
    if (st.fixed) for (let i = 0; i < m.n; i++) if (st.fixed[i]) d[i * 3] = d[i * 3 + 1] = d[i * 3 + 2] = 0;
    if (st.contact && st.contactStepFilter) {
      const a = contactStepBound(st.contact, x, d);
      if (a < 1) for (let i = 0; i < n3; i++) d[i] *= a;
    }
    // Full step first, evaluating energy and gradient together (L-BFGS with this H0
    // accepts alpha = 1 almost always, so the separate energy-only trial is skipped);
    // fall back to backtracking only if the full step fails the Armijo test.
    for (let i = 0; i < n3; i++) xNew[i] = x[i] + d[i];
    let Enew = gradient(m, st, xNew, gNew);
    if (!(Enew <= E + 1e-4 * dot(g, d) || Math.abs(Enew - E) < 1e-14 * Math.abs(E))) {
      const ls = armijo(m, st, x, d, g, E, xNew, 0.5);
      if (ls.alpha === 0) { t += now() - t0; break; }
      Enew = gradient(m, st, xNew, gNew);
    }
    const s = new Float64Array(n3), y = new Float64Array(n3);
    for (let i = 0; i < n3; i++) { s[i] = xNew[i] - x[i]; y[i] = gNew[i] - g[i]; }
    const sy = dot(s, y);
    if (sy > 1e-16) {
      S.push(s); Y.push(y); rho.push(1 / sy);
      if (S.length > o.history) { S.shift(); Y.shift(); rho.shift(); }
    }
    x.set(xNew);
    g.set(gNew);
    E = Enew;
    gi = infNorm(g);
    iters++;
    converged = gi < o.gradTol;
    t += now() - t0;
    o.onIter?.(x, iters, t);
  }
  return { iters, computeMs: t, energy: E, gradInf: gi, converged };
}

// ---------------------------------------------------------------- Vertex Block Descent
const Fv = new Float64Array(9), Pv = new Float64Array(9), Av = new Float64Array(81);

export function solveVBD(m: TetModel, st: StepState, x: Float64Array, o: SolveOptions): SolveResult {
  const n3 = m.n * 3;
  const g = new Float64Array(n3);
  const ih2 = Number.isFinite(st.h) ? 1 / (st.h * st.h) : 0;
  // attachment lookup
  const attK = new Float64Array(m.n), attT = new Float64Array(n3);
  for (let a = 0; a < st.att.node.length; a++) {
    const i = st.att.node[a];
    // combine multiple attachments on one node into one equivalent spring
    const k0 = attK[i], k1 = st.att.k[a];
    for (let c = 0; c < 3; c++) attT[i * 3 + c] = (k0 * attT[i * 3 + c] + k1 * st.att.target[a * 3 + c]) / (k0 + k1);
    attK[i] = k0 + k1;
  }
  const H = new Float64Array(9), f = new Float64Array(3), dx = new Float64Array(3);
  // fibres, hinges and contacts (decision log 54). Contact pairs are searched once per sweep; within the sweep
  // each pair keeps its closest point (fixed barycentrics) and its distance follows the moving nodes.
  if (st.contact?.wall) throw new Error('solveVBD: teeth wall not supported');
  const bend = st.bend, gh = new Float64Array(12), hingesOf: number[][] = [];
  if (bend) for (let q = 0; q < bend.k.length; q++) for (let a = 0; a < 4; a++) (hingesOf[bend.h[q * 4 + a]] ??= []).push(q * 4 + a);
  type Pair = { ids: number[]; w: number[]; p?: number[]; t: number };
  let t = 0, iters = 0, converged = false, E = 0, gi = Infinity;
  const [gx, gy, gz] = st.gravity;
  while (iters < o.maxIters && !(o.timeBudgetMs && t > o.timeBudgetMs)) {
    const t0 = now();
    const pairsOf: { c: Pair; w: number }[][] = [];
    if (st.contact)
      contactHits(st.contact, x, 0.0005, (node, thr, rigid, hit) => {
        const c: Pair = rigid
          ? { ids: [node], w: [1], t: thr, p: [0, 1, 2].map((q) => x[node * 3 + q] - hit.d * hit.u[q]) }
          : { ids: [node, ...hit.t], w: [1, -hit.b[0], -hit.b[1], -hit.b[2]], t: thr };
        c.ids.forEach((id, r) => { if (c.w[r] !== 0) (pairsOf[id] ??= []).push({ c, w: c.w[r] }); });
      });
    for (let i = 0; i < m.n; i++) {
      if (st.fixed?.[i]) continue;
      const mi = m.mass[i];
      const p = i * 3;
      const kd = mi * ih2 + attK[i];
      H.fill(0);
      H[0] = kd; H[4] = kd; H[8] = kd;
      f[0] = (ih2 ? -mi * ih2 * (x[p] - st.xt[p]) : 0) + mi * gx - attK[i] * (x[p] - attT[p]);
      f[1] = (ih2 ? -mi * ih2 * (x[p + 1] - st.xt[p + 1]) : 0) + mi * gy - attK[i] * (x[p + 1] - attT[p + 1]);
      f[2] = (ih2 ? -mi * ih2 * (x[p + 2] - st.xt[p + 2]) : 0) + mi * gz - attK[i] * (x[p + 2] - attT[p + 2]);
      for (let q = m.nodeTetPtr[i]; q < m.nodeTetPtr[i + 1]; q++) {
        const code = m.nodeTetIdx[q];
        const e = code >> 2, a = code & 3;
        defGrad(m, x, e, Fv);
        snhPsi(Fv, m.mu[e], m.lambda[e], Pv);
        fiberPsi(m, e, Fv, Pv);
        snhDPdF(Fv, m.mu[e], m.lambda[e], Av);
        addFiberDPdF(m, e, Fv, Av);
        const V = m.vol[e];
        const d0 = m.grad[e * 12 + a * 3], d1 = m.grad[e * 12 + a * 3 + 1], d2 = m.grad[e * 12 + a * 3 + 2];
        for (let r = 0; r < 3; r++) f[r] -= V * (Pv[r * 3] * d0 + Pv[r * 3 + 1] * d1 + Pv[r * 3 + 2] * d2);
        const dd = [d0, d1, d2];
        for (let r = 0; r < 3; r++)
          for (let c = 0; c < 3; c++) {
            let s = 0;
            for (let j = 0; j < 3; j++) for (let l = 0; l < 3; l++) s += Av[(r * 3 + j) * 9 + c * 3 + l] * dd[j] * dd[l];
            H[r * 3 + c] += V * s;
          }
      }
      for (const qa of hingesOf[i] ?? []) {
        const q = qa >> 2, a = (qa & 3) * 3, k2 = 2 * bend!.k[q], d = hingeBend(bend!, x, q, gh);
        for (let r = 0; r < 3; r++) { f[r] -= k2 * d * gh[a + r]; for (let c = 0; c < 3; c++) H[r * 3 + c] += k2 * gh[a + r] * gh[a + c]; }
      }
      for (const { c, w } of pairsOf[i] ?? []) {
        let ux = 0, uy = 0, uz = 0;
        c.ids.forEach((id, r) => { ux += c.w[r] * x[id * 3]; uy += c.w[r] * x[id * 3 + 1]; uz += c.w[r] * x[id * 3 + 2]; });
        if (c.p) { ux -= c.p[0]; uy -= c.p[1]; uz -= c.p[2]; }
        const d = Math.hypot(ux, uy, uz), k = st.contact!.k;
        if (d >= c.t || d < 1e-12) continue;
        const u = [ux / d, uy / d, uz / d];
        for (let r = 0; r < 3; r++) { f[r] += k * (c.t - d) * w * u[r]; for (let s = 0; s < 3; s++) H[r * 3 + s] += k * w * w * u[r] * u[s]; }
      }
      if (!solveSPD3(H, f, dx)) {
        // indefinite local block: fall back to a scaled gradient step
        const tr = Math.abs(H[0]) + Math.abs(H[4]) + Math.abs(H[8]) + 1e-12;
        dx[0] = (3 * f[0]) / tr; dx[1] = (3 * f[1]) / tr; dx[2] = (3 * f[2]) / tr;
      }
      x[p] += dx[0]; x[p + 1] += dx[1]; x[p + 2] += dx[2];
    }
    iters++;
    t += now() - t0;
    E = gradient(m, st, x, g); // convergence check excluded from timing (diagnostic only)
    gi = infNorm(g);
    o.onIter?.(x, iters, t);
    if (gi < o.gradTol) { converged = true; break; }
  }
  return { iters, computeMs: t, energy: E, gradInf: gi, converged };
}

// ---------------------------------------------------------------- Projective Dynamics
export function solvePD(m: TetModel, st: StepState, x: Float64Array, o: SolveOptions, cache?: SolverCache): SolveResult {
  cache ??= new SolverCache(m);
  const n3 = m.n * 3;
  let t = 0;
  let t0 = now();
  const ext = externalDiag(m, st);
  const w1 = new Float64Array(m.nt), w2 = new Float64Array(m.nt), w = new Float64Array(m.nt);
  for (let e = 0; e < m.nt; e++) {
    w1[e] = 2 * m.mu[e];
    w2[e] = 3 * (m.lambda[e] - m.mu[e]); // linear Lame lambda, see header
    w[e] = w1[e] + w2[e];
  }
  const ldl = cache.laplacian('pd|' + extKey(st), w, ext);
  const ih2 = Number.isFinite(st.h) ? 1 / (st.h * st.h) : 0;
  const base = new Float64Array(n3);
  const [gx, gy, gz] = st.gravity;
  for (let i = 0; i < m.n; i++) {
    const mi = m.mass[i];
    base[i * 3] = (ih2 ? mi * ih2 * st.xt[i * 3] : 0) + mi * gx;
    base[i * 3 + 1] = (ih2 ? mi * ih2 * st.xt[i * 3 + 1] : 0) + mi * gy;
    base[i * 3 + 2] = (ih2 ? mi * ih2 * st.xt[i * 3 + 2] : 0) + mi * gz;
  }
  for (let a = 0; a < st.att.node.length; a++)
    for (let c = 0; c < 3; c++) base[st.att.node[a] * 3 + c] += st.att.k[a] * st.att.target[a * 3 + c];
  const rhs = new Float64Array(n3), g = new Float64Array(n3);
  const F = new Float64Array(9), R = new Float64Array(9), sig = new Float64Array(3), T = new Float64Array(9);
  t += now() - t0;
  let iters = 0, gi = Infinity, E = 0, converged = false;
  while (iters < o.maxIters && !(o.timeBudgetMs && t > o.timeBudgetMs)) {
    t0 = now();
    rhs.set(base);
    for (let e = 0; e < m.nt; e++) {
      defGrad(m, x, e, F);
      rotationSVD(F, R, sig);
      // volume projection: scale singular values to unit product (keeps orientation)
      const J = Math.abs(sig[0] * sig[1] * sig[2]);
      const sJ = J > 1e-12 ? Math.cbrt(J) : 1;
      const V = m.vol[e];
      for (let k = 0; k < 9; k++) T[k] = w1[e] * R[k] + w2[e] * (sig[2] < 0 ? R[k] : F[k] / sJ);
      for (let a = 0; a < 4; a++) {
        const p = m.tets[e * 4 + a] * 3;
        const d0 = m.grad[e * 12 + a * 3], d1 = m.grad[e * 12 + a * 3 + 1], d2 = m.grad[e * 12 + a * 3 + 2];
        for (let i = 0; i < 3; i++) rhs[p + i] += V * (T[i * 3] * d0 + T[i * 3 + 1] * d1 + T[i * 3 + 2] * d2);
      }
    }
    ldl.solve3(rhs, x);
    iters++;
    t += now() - t0;
    o.onIter?.(x, iters, t);
  }
  // report NH gradient for comparability
  E = gradient(m, st, x, g);
  gi = infNorm(g);
  converged = gi < o.gradTol;
  return { iters, computeMs: t, energy: E, gradInf: gi, converged };
}

export { energy, externalEnergy, addExternalGradient };
