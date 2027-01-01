import { contactHessVec, contactHits } from './contact';
import { bendingHessVec, hingeBend } from './bending';
import { addFiberDPdF, defGrad, snhDPdF, tetAt, tetCount, type Pairs, type StepState, type TetModel } from './model';
import { projectPSD } from './math3';

const F = new Float64Array(9);
const A = new Float64Array(81);
const T = new Float64Array(108);

/**
 * Element stiffness K_e (12x12, row-major, index a*3+i) of the elastic energy at x.
 * K[(a,i),(b,k)] = V sum_{j,l} dP_ij/dF_kl d_a[j] d_b[l].
 * project = true clamps negative eigenvalues of dP/dF (9x9) to zero first, which
 * makes K_e PSD (Teran et al. 2005 use the same idea per element).
 */
export function elementHessian(m: TetModel, x: ArrayLike<number>, e: number, K: Float64Array, off: number, project: boolean): void {
  defGrad(m, x, e, F);
  snhDPdF(F, m.mu[e], m.lambda[e], A);
  addFiberDPdF(m, e, F, A);
  if (project) projectPSD(A, 9);
  const d = m.grad;
  const o = e * 12;
  // T[(i,j),(b,k)] = sum_l A[(i,j),(k,l)] d_b[l]
  for (let p = 0; p < 9; p++)
    for (let b = 0; b < 4; b++) {
      const d0 = d[o + b * 3], d1 = d[o + b * 3 + 1], d2 = d[o + b * 3 + 2];
      for (let k = 0; k < 3; k++) {
        const r = p * 9 + k * 3;
        T[p * 12 + b * 3 + k] = A[r] * d0 + A[r + 1] * d1 + A[r + 2] * d2;
      }
    }
  const V = m.vol[e];
  for (let a = 0; a < 4; a++) {
    const a0 = d[o + a * 3], a1 = d[o + a * 3 + 1], a2 = d[o + a * 3 + 2];
    for (let i = 0; i < 3; i++) {
      const row = off + (a * 3 + i) * 12;
      const t0 = (i * 3) * 12, t1 = (i * 3 + 1) * 12, t2 = (i * 3 + 2) * 12;
      for (let c = 0; c < 12; c++) K[row + c] = V * (a0 * T[t0 + c] + a1 * T[t1 + c] + a2 * T[t2 + c]);
    }
  }
}

/** Assemble all element Hessians into one flat buffer (nt * 144). */
export function allElementHessians(m: TetModel, x: ArrayLike<number>, K: Float64Array, project: boolean): void {
  // skipped (inactive) tets keep K = 0 from allocation; the active set is fixed per model
  for (let q = 0, nq = tetCount(m); q < nq; q++) { const e = tetAt(m, q); elementHessian(m, x, e, K, e * 144, project); }
}

/**
 * y = (sum_e K_e + diag(ext) (x) I3 + pair springs) v  (matrix-free).
 * With st.fixed, the rows and columns of fixed nodes are replaced by the identity
 * (the Hessian of the problem with those nodes eliminated).
 */
export function hessVec(m: TetModel, K: Float64Array, ext: Float64Array, v: Float64Array, y: Float64Array, st?: Pick<StepState, 'fixed' | 'pairs' | 'contact' | 'bend'>, x?: ArrayLike<number>): void {
  const fx = st?.fixed;
  if (fx) {
    const vin = v;
    v = vin.slice();
    for (let i = 0; i < m.n; i++) if (fx[i]) v[i * 3] = v[i * 3 + 1] = v[i * 3 + 2] = 0;
    hessVecCore(m, K, ext, v, y, st?.pairs);
    if (st?.contact && x) contactHessVec(st.contact, x, v, y);
    if (st?.bend && x) bendingHessVec(st.bend, x, v, y);
    for (let i = 0; i < m.n; i++) if (fx[i]) { y[i * 3] = vin[i * 3]; y[i * 3 + 1] = vin[i * 3 + 1]; y[i * 3 + 2] = vin[i * 3 + 2]; }
    return;
  }
  hessVecCore(m, K, ext, v, y, st?.pairs);
  if (st?.contact && x) contactHessVec(st.contact, x, v, y);
  if (st?.bend && x) bendingHessVec(st.bend, x, v, y);
}

function hessVecCore(m: TetModel, K: Float64Array, ext: Float64Array, v: Float64Array, y: Float64Array, pairs?: Pairs): void {
  for (let i = 0; i < m.n; i++) {
    y[i * 3] = ext[i] * v[i * 3];
    y[i * 3 + 1] = ext[i] * v[i * 3 + 1];
    y[i * 3 + 2] = ext[i] * v[i * 3 + 2];
  }
  if (pairs)
    for (let q = 0; q < pairs.a.length; q++) {
      const i = pairs.a[q] * 3, j = pairs.b[q] * 3, k = pairs.k[q];
      for (let c = 0; c < 3; c++) {
        const f = k * (v[i + c] - v[j + c]);
        y[i + c] += f;
        y[j + c] -= f;
      }
    }
  const t = m.tets;
  const ve = new Float64Array(12);
  for (let q = 0, nq = tetCount(m); q < nq; q++) {
    const e = tetAt(m, q);
    for (let a = 0; a < 4; a++) {
      const p = t[e * 4 + a] * 3;
      ve[a * 3] = v[p]; ve[a * 3 + 1] = v[p + 1]; ve[a * 3 + 2] = v[p + 2];
    }
    const o = e * 144;
    for (let a = 0; a < 4; a++) {
      const p = t[e * 4 + a] * 3;
      for (let i = 0; i < 3; i++) {
        const r = o + (a * 3 + i) * 12;
        let s = 0;
        for (let c = 0; c < 12; c++) s += K[r + c] * ve[c];
        y[p + i] += s;
      }
    }
  }
}

/** 3x3 diagonal blocks of the assembled Hessian (n * 9); with st and x, contact and bending included (Gauss-Newton). */
export function diagBlocks(m: TetModel, K: Float64Array, ext: Float64Array, out: Float64Array, st?: Pick<StepState, 'contact' | 'bend'>, x?: ArrayLike<number>): void {
  out.fill(0);
  for (let i = 0; i < m.n; i++) {
    out[i * 9] = ext[i]; out[i * 9 + 4] = ext[i]; out[i * 9 + 8] = ext[i];
  }
  for (let e = 0; e < m.nt; e++)
    for (let a = 0; a < 4; a++) {
      const node = m.tets[e * 4 + a];
      for (let i = 0; i < 3; i++)
        for (let k = 0; k < 3; k++) out[node * 9 + i * 3 + k] += K[e * 144 + (a * 3 + i) * 12 + a * 3 + k];
    }
  const add = (node: number, k: number, a: number, b: number, c: number) => {
    const u = [a, b, c];
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) out[node * 9 + i * 3 + j] += k * u[i] * u[j];
  };
  if (st?.contact && x) {
    const c = st.contact;
    contactHits(c, x, 0, (node, _t, rigid, h) => {
      add(node, c.k, h.u[0], h.u[1], h.u[2]);
      if (!rigid) for (let r = 0; r < 3; r++) add(h.t[r], c.k * h.b[r] * h.b[r], h.u[0], h.u[1], h.u[2]);
    });
  }
  if (st?.bend && x) {
    const g = new Float64Array(12);
    for (let q = 0; q < st.bend.k.length; q++) {
      hingeBend(st.bend, x, q, g);
      for (let a = 0; a < 4; a++) add(st.bend.h[q * 4 + a], 2 * st.bend.k[q], g[a * 3], g[a * 3 + 1], g[a * 3 + 2]);
    }
  }
}
