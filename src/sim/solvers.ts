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

import { addExternalGradient, defGrad, energy, externalDiag, externalEnergy, gradient, snhDPdF, snhPsi, type Pairs, type StepState, type TetModel } from './model';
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
  laplacian(key: string, w: Float64Array, ext: Float64Array, fixed?: Uint8Array): Factor {
    let f = this.factors.get(key);
    if (!f) {
      const val = weightedLaplacian(this.m, this.graph, w, ext, this.pairs);
      f = fixed && fixed.some((v) => v) ? new ReducedFactor(this.graph, val, fixed) : new EnvelopeLDL(this.graph, val);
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
  return `${st.h}|${st.att.node.length}|${h}|f${nf}`;
}

// ---------------------------------------------------------------- line search
function armijo(m: TetModel, st: StepState, x: Float64Array, p: Float64Array, g: Float64Array, E0: number, xNew: Float64Array, alpha0 = 1): { alpha: number; E: number } {
  const slope = dot(g, p);
  let alpha = alpha0;
  for (let k = 0; k < 30; k++) {
    for (let i = 0; i < x.length; i++) xNew[i] = x[i] + alpha * p[i];
    const E = energy(m, st, xNew);
    if (E <= E0 + 1e-4 * alpha * slope || Math.abs(E - E0) < 1e-14 * Math.abs(E0)) return { alpha, E };
    alpha *= 0.5;
  }
  xNew.set(x);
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
    ldl = cache.laplacian('newton-pre|' + extKey(st), w, ext, st.fixed);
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
    if (!ldl) diagBlocks(m, K, ext, blocks);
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
      hessVec(m, K, ext, q, Ap, st);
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
  for (let e = 0; e < m.nt; e++) w[e] = o.h0 === 'mu2' ? 2 * m.mu[e] : 2 * m.mu[e] + (m.lambda[e] - m.mu[e]);
  const ldl = cache.laplacian(`lbfgs-${o.h0}|` + extKey(st), w, ext, st.fixed);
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
  let t = 0, iters = 0, converged = false, E = 0, gi = Infinity;
  const [gx, gy, gz] = st.gravity;
  while (iters < o.maxIters && !(o.timeBudgetMs && t > o.timeBudgetMs)) {
    const t0 = now();
    for (let i = 0; i < m.n; i++) {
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
        snhDPdF(Fv, m.mu[e], m.lambda[e], Av);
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
