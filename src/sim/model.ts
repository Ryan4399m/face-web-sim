// Incremental-potential formulation of soft-tissue dynamics (SI units throughout).
//
//   E(x) = sum_i m_i/(2h^2) |x_i - xt_i|^2           inertia (backward Euler; Kane et al. 2000)
//        + sum_e V_e Psi(F_e)                         stable neo-Hookean (Smith, de Goes & Kim 2018)
//        - sum_i m_i g . x_i                          gravity
//        + sum_a k_a/2 |x_a - t_a|^2                  bone & landmark attachments (soft, like zAttachment)
//
// Minimising E over x gives one backward-Euler step with xt = x_n + h v_n.
// With h = Infinity the inertia term vanishes and the minimiser is the quasi-static
// equilibrium (what Ziva's static solve computes per frame).

import type { FaceMesh } from './faceMesh';

export interface Material {
  youngs: number; // Pa
  poisson: number; // -
  density: number; // kg/m^3
}

export const DEFAULT_MATERIAL: Material = { youngs: 15e3, poisson: 0.49, density: 1050 }; // nearly incompressible soft tissue (section 26; was 0.45)

/** Stable neo-Hookean parameters consistent with linear elasticity (Smith et al. 2018, Sec. 3.4). */
export function snhParams(m: Material): { mu: number; lambda: number } {
  const mu = m.youngs / (2 * (1 + m.poisson));
  const lame = (m.youngs * m.poisson) / ((1 + m.poisson) * (1 - 2 * m.poisson));
  return { mu, lambda: lame + mu };
}

export interface TetModel {
  n: number; // nodes
  nt: number; // tets
  tets: Uint32Array;
  rest: Float64Array;
  vol: Float64Array; // rest volume per tet
  /** per tet, shape-function gradients d_a (a = 0..3), 12 numbers: dN_a/dX */
  grad: Float64Array;
  mass: Float64Array; // lumped, per node (kg)
  mu: Float64Array; // per tet
  lambda: Float64Array; // per tet
  /** incident tets per node in CSR form (for vertex block descent) */
  nodeTetPtr: Uint32Array;
  nodeTetIdx: Uint32Array; // tet * 4 + local index
  /** optional muscle fibres (active contractile tension) */
  fiber?: Fibers;
  /**
   * optional list of tets to evaluate. Tets whose 4 nodes are all held fixed
   * (hard bone constraints) add only a constant to the energy and nothing to the
   * free gradient, so they can be skipped exactly.
   */
  active?: Uint32Array;
}

/** Number of tets to loop over and the tet at loop position q. */
import { contactEnergy, type Contact, type ContactPre } from './contact';
import { bendingEnergy, type Bending } from './bending';

export const tetCount = (m: TetModel) => (m.active ? m.active.length : m.nt);
export const tetAt = (m: TetModel, q: number) => (m.active ? m.active[q] : q);

/**
 * Active muscle fibres (Hill-type active element). For a tet with muscle m, unit
 * rest fibre direction d and fibre stretch l = |F d|:
 *   tension  T(l)   = a_m * sigma_m * fL(l),   fL(l) = exp(-((l - 1) / w)^2)
 *   energy   Psi(l) = integral_1^l T(s) ds = a sigma w sqrt(pi)/2 erf((l - 1) / w)
 * fL is the Gaussian active force-length curve (Hill 1938; Zajac 1989), which
 * limits how far a muscle can shorten. The force-velocity factor is not modelled
 * (quasi-static assumption; the lab paper, App. D, restricts it to concentric
 * contraction).
 */
export const FIBER_FL_WIDTH = 0.45;

/** erf with |error| < 1.2e-7 (Numerical Recipes erfc Chebyshev fit, Press et al. 2007, Sec. 6.2). */
export function erf(x: number): number {
  const z = Math.abs(x);
  const t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? 1 - r : r - 1;
}

export interface Fibers {
  dir: Float64Array; // 3 * nt (zeros where no muscle)
  muscle: Int16Array; // nt, -1 = passive tissue
  act: Float64Array; // per muscle activation in [0, 1]
  sigma: Float64Array; // per muscle max active stress (Pa)
  names: string[];
  /**
   * Optional soft membership (decision log 38): volume fraction of the tet that is muscle
   * `muscle` (default 1), and a second overlapping muscle per tet (`muscle2`, -1 = none)
   * with its own fibre direction and fraction, e.g. zygomaticus major over buccinator.
   */
  w?: Float64Array;
  muscle2?: Int16Array;
  dir2?: Float64Array;
  w2?: Float64Array;
  /** drawn shape of each muscle instance (anatomy.ts muscleRibbons) */
  ribbons?: import('./anatomy').Ribbon[];
}

export function buildTetModel(rest: Float64Array, tets: Uint32Array, mat: Material): TetModel {
  const n = rest.length / 3;
  const nt = tets.length / 4;
  const vol = new Float64Array(nt);
  const grad = new Float64Array(nt * 12);
  const mass = new Float64Array(n);
  const mu = new Float64Array(nt);
  const lambda = new Float64Array(nt);
  const { mu: m0, lambda: l0 } = snhParams(mat);
  for (let e = 0; e < nt; e++) {
    const i0 = tets[e * 4] * 3, i1 = tets[e * 4 + 1] * 3, i2 = tets[e * 4 + 2] * 3, i3 = tets[e * 4 + 3] * 3;
    // Dm columns = X1-X0, X2-X0, X3-X0
    const a = rest[i1] - rest[i0], b = rest[i2] - rest[i0], c = rest[i3] - rest[i0];
    const d = rest[i1 + 1] - rest[i0 + 1], ee = rest[i2 + 1] - rest[i0 + 1], f = rest[i3 + 1] - rest[i0 + 1];
    const g = rest[i1 + 2] - rest[i0 + 2], h = rest[i2 + 2] - rest[i0 + 2], k = rest[i3 + 2] - rest[i0 + 2];
    const det = a * (ee * k - f * h) - b * (d * k - f * g) + c * (d * h - ee * g);
    if (!(det > 0)) throw new Error(`tet ${e} is inverted or degenerate in rest pose (det=${det})`);
    const id = 1 / det;
    // B = Dm^{-1}; rows of B are d_1, d_2, d_3
    const B = [
      (ee * k - f * h) * id, (c * h - b * k) * id, (b * f - c * ee) * id,
      (f * g - d * k) * id, (a * k - c * g) * id, (c * d - a * f) * id,
      (d * h - ee * g) * id, (b * g - a * h) * id, (a * ee - b * d) * id,
    ];
    for (let j = 0; j < 3; j++) {
      grad[e * 12 + 3 + j] = B[0 * 3 + j];
      grad[e * 12 + 6 + j] = B[1 * 3 + j];
      grad[e * 12 + 9 + j] = B[2 * 3 + j];
      grad[e * 12 + j] = -(B[j] + B[3 + j] + B[6 + j]);
    }
    vol[e] = det / 6;
    const mq = (mat.density * vol[e]) / 4;
    for (let q = 0; q < 4; q++) mass[tets[e * 4 + q]] += mq;
    mu[e] = m0;
    lambda[e] = l0;
  }
  const cnt = new Uint32Array(n + 1);
  for (let i = 0; i < tets.length; i++) cnt[tets[i] + 1]++;
  for (let i = 0; i < n; i++) cnt[i + 1] += cnt[i];
  const fill = cnt.slice(0, n);
  const idx = new Uint32Array(tets.length);
  for (let e = 0; e < nt; e++) for (let q = 0; q < 4; q++) idx[fill[tets[e * 4 + q]]++] = e * 4 + q;
  return { n, nt, tets, rest, vol, grad, mass, mu, lambda, nodeTetPtr: cnt, nodeTetIdx: idx };
}

export function faceTetModel(mesh: FaceMesh, mat: Material = DEFAULT_MATERIAL): TetModel {
  return buildTetModel(mesh.rest, mesh.tets, mat);
}

/** Soft positional attachments (bone and landmark targets). */
export interface Attachments {
  node: Uint32Array;
  k: Float64Array; // N/m
  target: Float64Array; // 3 * count, metres
}

/**
 * Zero-length springs between pairs of nodes (N/m). This is how separate tissue
 * meshes are glued together (the role of Ziva's tissue-to-tissue zAttachment).
 */
export interface Pairs {
  a: Uint32Array;
  b: Uint32Array;
  k: Float64Array;
}

export interface StepState {
  /**
   * tissue viscosity (Kelvin-Voigt, decision log 56): stress 2 mu (tau / h) D in every tet, D = symmetric part of the
   * change of the deformation gradient since the last frame, Fp. c = tau / h. L-BFGS only (not in the Newton Hessian).
   */
  visc?: { c: number; Fp: Float64Array };
  h: number; // time step (s); Infinity => quasi-static
  xt: Float64Array; // inertial prediction x_n + h v_n
  gravity: [number, number, number]; // m/s^2
  att: Attachments;
  /** optional node-node springs (separate tissues glued together) */
  pairs?: Pairs;
  /**
   * optional hard (Dirichlet) constraints: nodes with fixed[i] = 1 keep their
   * current position (the caller places them on the bone). Their gradient rows are
   * zeroed, which removes them from the minimisation.
   */
  fixed?: Uint8Array;
  /** optional lip collisions (penalty contacts, see contact.ts) */
  contact?: Contact;
  /** optional skin bending stiffness (bending.ts, decision log 25) */
  bend?: Bending;
  /**
   * contacts active (or within a band of becoming active), folded into the L-BFGS
   * initial Hessian as diagonal stiffness k on `nodes`; `key` names the set
   * (factor cache key).
   */
  contactPre?: ContactPre;
  /** recompute contactPre at x (long solves refresh the initial Hessian when the set changes) */
  contactPreAt?: (x: ArrayLike<number>) => ContactPre;
  /** limit each step so no contact node can reach the other surface (quasi-static solves) */
  contactStepFilter?: boolean;
}

/** Diagonal stand-in for an eliminated (fixed) node in constant system matrices. */
export const FIXED_DIAG = 1e12;

/** Deformation gradient of tet e into f (row-major); F = sum_a x_a (x) d_a. */
export function defGrad(m: TetModel, x: ArrayLike<number>, e: number, f: Float64Array): void {
  f.fill(0);
  const g = m.grad;
  for (let a = 0; a < 4; a++) {
    const p = m.tets[e * 4 + a] * 3;
    const dx = g[e * 12 + a * 3], dy = g[e * 12 + a * 3 + 1], dz = g[e * 12 + a * 3 + 2];
    for (let i = 0; i < 3; i++) {
      const xi = x[p + i];
      f[i * 3] += xi * dx;
      f[i * 3 + 1] += xi * dy;
      f[i * 3 + 2] += xi * dz;
    }
  }
}

/** Stable neo-Hookean energy density and first Piola-Kirchhoff stress (P optional). */
export function snhPsi(F: Float64Array, mu: number, lambda: number, P?: Float64Array): number {
  const c00 = F[4] * F[8] - F[5] * F[7], c01 = F[5] * F[6] - F[3] * F[8], c02 = F[3] * F[7] - F[4] * F[6];
  const c10 = F[2] * F[7] - F[1] * F[8], c11 = F[0] * F[8] - F[2] * F[6], c12 = F[1] * F[6] - F[0] * F[7];
  const c20 = F[1] * F[5] - F[2] * F[4], c21 = F[2] * F[3] - F[0] * F[5], c22 = F[0] * F[4] - F[1] * F[3];
  const J = F[0] * c00 + F[1] * c01 + F[2] * c02;
  let Ic = 0;
  for (let i = 0; i < 9; i++) Ic += F[i] * F[i];
  if (P) {
    const s = lambda * (J - 1) - mu;
    P[0] = mu * F[0] + s * c00; P[1] = mu * F[1] + s * c01; P[2] = mu * F[2] + s * c02;
    P[3] = mu * F[3] + s * c10; P[4] = mu * F[4] + s * c11; P[5] = mu * F[5] + s * c12;
    P[6] = mu * F[6] + s * c20; P[7] = mu * F[7] + s * c21; P[8] = mu * F[8] + s * c22;
  }
  return 0.5 * mu * (Ic - 3) - mu * (J - 1) + 0.5 * lambda * (J - 1) * (J - 1);
}

/**
 * dP/dF (9x9, index i*3+j for F_ij) of stable neo-Hookean:
 *   mu I + lambda vec(cof F) vec(cof F)^T + (lambda (J-1) - mu) d2J/dF2
 */
export function snhDPdF(F: Float64Array, mu: number, lambda: number, A: Float64Array): void {
  const C = [
    F[4] * F[8] - F[5] * F[7], F[5] * F[6] - F[3] * F[8], F[3] * F[7] - F[4] * F[6],
    F[2] * F[7] - F[1] * F[8], F[0] * F[8] - F[2] * F[6], F[1] * F[6] - F[0] * F[7],
    F[1] * F[5] - F[2] * F[4], F[2] * F[3] - F[0] * F[5], F[0] * F[4] - F[1] * F[3],
  ];
  const J = F[0] * C[0] + F[1] * C[1] + F[2] * C[2];
  const s = lambda * (J - 1) - mu;
  for (let p = 0; p < 9; p++) for (let q = 0; q < 9; q++) A[p * 9 + q] = lambda * C[p] * C[q] + (p === q ? mu : 0);
  // d2J/dF_ij dF_kl = eps_{ikm} eps_{jln} F_mn
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++)
      for (let k = 0; k < 3; k++) {
        if (k === i) continue;
        const m = 3 - i - k;
        const eik = (k - i + 3) % 3 === 1 ? 1 : -1;
        for (let l = 0; l < 3; l++) {
          if (l === j) continue;
          const nn = 3 - j - l;
          const ejl = (l - j + 3) % 3 === 1 ? 1 : -1;
          A[(i * 3 + j) * 9 + k * 3 + l] += s * eik * ejl * F[m * 3 + nn];
        }
      }
}

const Ftmp = new Float64Array(9);
const Ptmp = new Float64Array(9);

/** Fibre energy density of one slot (muscle mi, unit rest direction d0..d2, volume fraction wv); adds its stress to P. */
function slotPsi(fb: Fibers, mi: number, d0: number, d1: number, d2: number, wv: number, F: Float64Array, P?: Float64Array): number {
  const T0 = fb.act[mi] * fb.sigma[mi] * wv;
  if (T0 === 0) return 0;
  const f0 = F[0] * d0 + F[1] * d1 + F[2] * d2;
  const f1 = F[3] * d0 + F[4] * d1 + F[5] * d2;
  const f2 = F[6] * d0 + F[7] * d1 + F[8] * d2;
  const len = Math.sqrt(f0 * f0 + f1 * f1 + f2 * f2);
  const w = FIBER_FL_WIDTH;
  const u = (len - 1) / w;
  if (P && len > 1e-12) {
    const c = (T0 * Math.exp(-u * u)) / len;
    const fa = f0 * c, fbb = f1 * c, fc = f2 * c;
    P[0] += fa * d0; P[1] += fa * d1; P[2] += fa * d2;
    P[3] += fbb * d0; P[4] += fbb * d1; P[5] += fbb * d2;
    P[6] += fc * d0; P[7] += fc * d1; P[8] += fc * d2;
  }
  return T0 * w * 0.886226925452758 * erf(u); // sqrt(pi)/2
}

/** Active fibre energy density of tet e; adds its stress to P if given. */
export function fiberPsi(m: TetModel, e: number, F: Float64Array, P?: Float64Array): number {
  const fb = m.fiber;
  if (!fb) return 0;
  let E = 0;
  const mi = fb.muscle[e];
  if (mi >= 0) E += slotPsi(fb, mi, fb.dir[e * 3], fb.dir[e * 3 + 1], fb.dir[e * 3 + 2], fb.w ? fb.w[e] : 1, F, P);
  const m2 = fb.muscle2 ? fb.muscle2[e] : -1;
  if (m2 >= 0) E += slotPsi(fb, m2, fb.dir2![e * 3], fb.dir2![e * 3 + 1], fb.dir2![e * 3 + 2], fb.w2![e], F, P);
  return E;
}

function addSlotDPdF(fb: Fibers, mi: number, d: number[], wv: number, F: Float64Array, A: Float64Array): void {
  const T0 = fb.act[mi] * fb.sigma[mi] * wv;
  if (T0 === 0) return;
  const f = [0, 1, 2].map((i) => F[i * 3] * d[0] + F[i * 3 + 1] * d[1] + F[i * 3 + 2] * d[2]);
  const len = Math.sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
  if (len < 1e-12) return;
  const w = FIBER_FL_WIDTH;
  const u = (len - 1) / w;
  const T = T0 * Math.exp(-u * u);
  const dT = (-2 * u * T) / w;
  for (let i = 0; i < 3; i++)
    for (let k = 0; k < 3; k++) {
      const ff = (f[i] * f[k]) / (len * len);
      const c = (T / len) * ((i === k ? 1 : 0) - ff) + dT * ff;
      if (c === 0) continue;
      for (let j = 0; j < 3; j++) for (let l = 0; l < 3; l++) A[(i * 3 + j) * 9 + k * 3 + l] += c * d[j] * d[l];
    }
}

/** Adds the fibre tangent to A (9x9): T/l (I - fh fh^T) (x) dd^T + T'(l) fh fh^T (x) dd^T, per slot. */
export function addFiberDPdF(m: TetModel, e: number, F: Float64Array, A: Float64Array): void {
  const fb = m.fiber;
  if (!fb) return;
  const mi = fb.muscle[e];
  if (mi >= 0) addSlotDPdF(fb, mi, [fb.dir[e * 3], fb.dir[e * 3 + 1], fb.dir[e * 3 + 2]], fb.w ? fb.w[e] : 1, F, A);
  const m2 = fb.muscle2 ? fb.muscle2[e] : -1;
  if (m2 >= 0) addSlotDPdF(fb, m2, [fb.dir2![e * 3], fb.dir2![e * 3 + 1], fb.dir2![e * 3 + 2]], fb.w2![e], F, A);
}

/** Dissipation potential of the viscosity per volume, mu c |D|^2; adds its stress to P (row-major). */
function viscPsi(m: TetModel, v: { c: number; Fp: Float64Array }, e: number, F: Float64Array, P?: Float64Array): number {
  const o = e * 9, k = m.mu[e] * v.c, Q = v.Fp;
  const xx = F[0] - Q[o], yy = F[4] - Q[o + 4], zz = F[8] - Q[o + 8];
  const xy = 0.5 * (F[1] - Q[o + 1] + F[3] - Q[o + 3]), xz = 0.5 * (F[2] - Q[o + 2] + F[6] - Q[o + 6]), yz = 0.5 * (F[5] - Q[o + 5] + F[7] - Q[o + 7]);
  if (P) {
    P[0] += 2 * k * xx; P[4] += 2 * k * yy; P[8] += 2 * k * zz;
    P[1] += 2 * k * xy; P[3] += 2 * k * xy; P[2] += 2 * k * xz; P[6] += 2 * k * xz; P[5] += 2 * k * yz; P[7] += 2 * k * yz;
  }
  return k * (xx * xx + yy * yy + zz * zz + 2 * (xy * xy + xz * xz + yz * yz));
}

/** Deformation gradients of all tets at x (for StepState.visc). */
export function allDefGrads(m: TetModel, x: ArrayLike<number>, out: Float64Array): Float64Array {
  for (let e = 0; e < m.nt; e++) { defGrad(m, x, e, Ftmp); out.set(Ftmp, e * 9); }
  return out;
}

/** Total incremental potential. */
export function energy(m: TetModel, st: StepState, x: ArrayLike<number>): number {
  let E = 0;
  const nq = tetCount(m);
  for (let q = 0; q < nq; q++) {
    const e = tetAt(m, q);
    defGrad(m, x, e, Ftmp);
    E += m.vol[e] * (snhPsi(Ftmp, m.mu[e], m.lambda[e]) + fiberPsi(m, e, Ftmp));
    if (st.visc) E += m.vol[e] * viscPsi(m, st.visc, e, Ftmp);
  }
  E += externalEnergy(m, st, x);
  return E;
}

export function externalEnergy(m: TetModel, st: StepState, x: ArrayLike<number>, withContact = true, withBend = true): number {
  let E = 0;
  const [gx, gy, gz] = st.gravity;
  const ih2 = Number.isFinite(st.h) ? 1 / (st.h * st.h) : 0;
  for (let i = 0; i < m.n; i++) {
    const p = i * 3;
    const mi = m.mass[i];
    if (ih2) {
      const a = x[p] - st.xt[p], b = x[p + 1] - st.xt[p + 1], c = x[p + 2] - st.xt[p + 2];
      E += 0.5 * mi * ih2 * (a * a + b * b + c * c);
    }
    E -= mi * (gx * x[p] + gy * x[p + 1] + gz * x[p + 2]);
  }
  const at = st.att;
  for (let a = 0; a < at.node.length; a++) {
    const p = at.node[a] * 3;
    const dx = x[p] - at.target[a * 3], dy = x[p + 1] - at.target[a * 3 + 1], dz = x[p + 2] - at.target[a * 3 + 2];
    E += 0.5 * at.k[a] * (dx * dx + dy * dy + dz * dz);
  }
  const pr = st.pairs;
  if (pr)
    for (let q = 0; q < pr.a.length; q++) {
      const i = pr.a[q] * 3, j = pr.b[q] * 3;
      const dx = x[i] - x[j], dy = x[i + 1] - x[j + 1], dz = x[i + 2] - x[j + 2];
      E += 0.5 * pr.k[q] * (dx * dx + dy * dy + dz * dz);
    }
  if (st.bend && withBend) E += bendingEnergy(st.bend, x);
  if (st.contact && withContact) E += contactEnergy(st.contact, x);
  return E;
}

/** Gradient of the total incremental potential; returns energy. */
export function gradient(m: TetModel, st: StepState, x: ArrayLike<number>, g: Float64Array): number {
  g.fill(0);
  let E = 0;
  const G = m.grad, T = m.tets, F = Ftmp, P = Ptmp, visc = st.visc;
  const nq = tetCount(m);
  for (let q = 0; q < nq; q++) {
    const e = tetAt(m, q);
    // defGrad and the force loop written out (decision log 59): the same sums in the same order
    const a = T[e * 4] * 3, b = T[e * 4 + 1] * 3, c = T[e * 4 + 2] * 3, d = T[e * 4 + 3] * 3, o = e * 12;
    const ax = G[o], ay = G[o + 1], az = G[o + 2], bx = G[o + 3], by = G[o + 4], bz = G[o + 5];
    const cx = G[o + 6], cy = G[o + 7], cz = G[o + 8], dx = G[o + 9], dy = G[o + 10], dz = G[o + 11];
    for (let i = 0; i < 3; i++) {
      const xa = x[a + i], xb = x[b + i], xc = x[c + i], xd = x[d + i];
      F[i * 3] = xa * ax + xb * bx + xc * cx + xd * dx;
      F[i * 3 + 1] = xa * ay + xb * by + xc * cy + xd * dy;
      F[i * 3 + 2] = xa * az + xb * bz + xc * cz + xd * dz;
    }
    const V = m.vol[e];
    E += V * (snhPsi(F, m.mu[e], m.lambda[e], P) + fiberPsi(m, e, F, P));
    if (visc) E += V * viscPsi(m, visc, e, F, P);
    for (let i = 0; i < 3; i++) {
      const p0 = P[i * 3], p1 = P[i * 3 + 1], p2 = P[i * 3 + 2];
      g[a + i] += V * (p0 * ax + p1 * ay + p2 * az);
      g[b + i] += V * (p0 * bx + p1 * by + p2 * bz);
      g[c + i] += V * (p0 * cx + p1 * cy + p2 * cz);
      g[d + i] += V * (p0 * dx + p1 * dy + p2 * dz);
    }
  }
  E += externalEnergy(m, st, x, false, false);
  E += addExternalGradient(m, st, x, g, true);
  const fx = st.fixed;
  if (fx) for (let i = 0; i < m.n; i++) if (fx[i]) g[i * 3] = g[i * 3 + 1] = g[i * 3 + 2] = 0;
  return E;
}

/** Adds the external gradient; returns the contact energy, which externalEnergy(..., false) leaves out (withBend: and the bending energy). */
export function addExternalGradient(m: TetModel, st: StepState, x: ArrayLike<number>, g: Float64Array, withBend = false): number {
  const [gx, gy, gz] = st.gravity;
  const ih2 = Number.isFinite(st.h) ? 1 / (st.h * st.h) : 0;
  for (let i = 0; i < m.n; i++) {
    const p = i * 3, mi = m.mass[i];
    g[p] -= mi * gx;
    g[p + 1] -= mi * gy;
    g[p + 2] -= mi * gz;
    if (ih2) {
      g[p] += mi * ih2 * (x[p] - st.xt[p]);
      g[p + 1] += mi * ih2 * (x[p + 1] - st.xt[p + 1]);
      g[p + 2] += mi * ih2 * (x[p + 2] - st.xt[p + 2]);
    }
  }
  const at = st.att;
  for (let a = 0; a < at.node.length; a++) {
    const p = at.node[a] * 3;
    for (let c = 0; c < 3; c++) g[p + c] += at.k[a] * (x[p + c] - at.target[a * 3 + c]);
  }
  const pr = st.pairs;
  if (pr)
    for (let q = 0; q < pr.a.length; q++) {
      const i = pr.a[q] * 3, j = pr.b[q] * 3;
      for (let c = 0; c < 3; c++) {
        const f = pr.k[q] * (x[i + c] - x[j + c]);
        g[i + c] += f;
        g[j + c] -= f;
      }
    }
  const Eb = st.bend ? bendingEnergy(st.bend, x, g) : 0;
  return (st.contact ? contactEnergy(st.contact, x, g) : 0) + (withBend ? Eb : 0);
}

/** Per-node diagonal of the external (inertia + attachment) Hessian: scalar * I3. */
export function externalDiag(m: TetModel, st: StepState): Float64Array {
  const d = new Float64Array(m.n);
  const ih2 = Number.isFinite(st.h) ? 1 / (st.h * st.h) : 0;
  for (let i = 0; i < m.n; i++) d[i] = m.mass[i] * ih2;
  for (let a = 0; a < st.att.node.length; a++) d[st.att.node[a]] += st.att.k[a];
  if (st.fixed) for (let i = 0; i < m.n; i++) if (st.fixed[i]) d[i] += FIXED_DIAG;
  return d;
}
