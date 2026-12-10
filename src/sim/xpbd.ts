// XPBD (extended position-based dynamics; Macklin, Mueller & Chentanez 2016) on the same
// tet model, for the comparison in decision log section 23. Not used by the app.
//
// Material: the constraint form of stable neo-Hookean (Macklin & Mueller 2021,
// "A Constraint-based Formulation of Stable Neo-Hookean Materials"), per tet
//   deviatoric   C_D = ||F||_F            compliance 1 / (mu V)
//   hydrostatic  C_H = det F - gamma,     gamma = 1 + mu / lambda, compliance 1 / (lambda V)
// i.e. the energy  V (mu/2 ||F||^2 + lambda/2 (J - gamma)^2). Up to a constant this is exactly
// the energy the FEM solvers minimise (model.ts snhPsi: mu/2 (I_C - 3) - mu (J - 1) +
// lambda/2 (J - 1)^2), so the two methods share one material and differ only in the solver. Attachments and
// landmark springs: zero-length distance constraints, compliance 1 / k. Gravity in the
// prediction. One call = one frame: `substeps` substeps of h / substeps, each with `iters`
// Gauss-Seidel sweeps over all constraints (the lambdas restart every substep).
import type { StepState, TetModel } from './model';

export interface XpbdOptions { substeps: number; iters: number }
export interface XpbdResult { computeMs: number }

export function stepXPBD(m: TetModel, st: StepState, xPrev: Float64Array, vPrev: Float64Array, out: Float64Array, o: XpbdOptions): XpbdResult {
  const t0 = performance.now();
  const n3 = m.n * 3, h = st.h / o.substeps, [gx, gy, gz] = st.gravity;
  const w = new Float64Array(m.n);
  for (let i = 0; i < m.n; i++) w[i] = st.fixed?.[i] ? 0 : 1 / m.mass[i];
  const x = out, xs = new Float64Array(n3), v = vPrev.slice();
  x.set(xPrev);
  const nt = m.nt, lamD = new Float64Array(nt), lamH = new Float64Array(nt), lamA = new Float64Array(st.att.node.length);
  const F = new Float64Array(9), gC = new Float64Array(12), gH = new Float64Array(12), P = new Float64Array(9), ids = [0, 0, 0, 0];
  for (let s = 0; s < o.substeps; s++) {
    xs.set(x);
    for (let i = 0; i < m.n; i++) {
      if (!w[i]) continue;
      x[i * 3] += h * v[i * 3] + h * h * gx;
      x[i * 3 + 1] += h * v[i * 3 + 1] + h * h * gy;
      x[i * 3 + 2] += h * v[i * 3 + 2] + h * h * gz;
    }
    lamD.fill(0); lamH.fill(0); lamA.fill(0);
    const ih2 = 1 / (h * h);
    for (let it = 0; it < o.iters; it++) {
      for (let e = 0; e < nt; e++) {
        const t = m.tets, g = m.grad, b = e * 12;
        const a0 = t[e * 4], a1 = t[e * 4 + 1], a2 = t[e * 4 + 2], a3 = t[e * 4 + 3];
        ids[0] = a0; ids[1] = a1; ids[2] = a2; ids[3] = a3;
        if (!w[a0] && !w[a1] && !w[a2] && !w[a3]) continue;
        // the two constraints of a tet solved together (2x2 system, Macklin & Mueller 2021,
        // Sec. 5): at rest the deviatoric one is not zero (||I|| = sqrt 3) and only the pair
        // balances, so solving them one after the other makes every tet collapse and re-expand
        F.fill(0);
        for (let a = 0; a < 4; a++) for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) F[i * 3 + j] += x[ids[a] * 3 + i] * g[b + a * 3 + j];
        let r = 0;
        for (let q = 0; q < 9; q++) r += F[q] * F[q];
        r = Math.sqrt(r);
        if (r < 1e-12) continue;
        P[0] = F[4] * F[8] - F[5] * F[7]; P[1] = F[5] * F[6] - F[3] * F[8]; P[2] = F[3] * F[7] - F[4] * F[6];
        P[3] = F[2] * F[7] - F[1] * F[8]; P[4] = F[0] * F[8] - F[2] * F[6]; P[5] = F[1] * F[6] - F[0] * F[7];
        P[6] = F[1] * F[5] - F[2] * F[4]; P[7] = F[2] * F[3] - F[0] * F[5]; P[8] = F[0] * F[4] - F[1] * F[3];
        const J = F[0] * P[0] + F[1] * P[1] + F[2] * P[2];
        const CD = r, CH = J - (1 + m.mu[e] / m.lambda[e]);
        const aD = ih2 / (m.mu[e] * m.vol[e]), aH = ih2 / (m.lambda[e] * m.vol[e]);
        let k11 = aD, k12 = 0, k22 = aH;
        for (let a = 0; a < 4; a++) {
          const wa = w[ids[a]];
          for (let i = 0; i < 3; i++) {
            let gd = 0, gh = 0;
            for (let j = 0; j < 3; j++) { gd += F[i * 3 + j] * g[b + a * 3 + j]; gh += P[i * 3 + j] * g[b + a * 3 + j]; }
            gd /= r;
            gC[a * 3 + i] = gd; gH[a * 3 + i] = gh;
            k11 += wa * gd * gd; k12 += wa * gd * gh; k22 += wa * gh * gh;
          }
        }
        const r1 = -CD - aD * lamD[e], r2 = -CH - aH * lamH[e], det = k11 * k22 - k12 * k12;
        if (Math.abs(det) < 1e-300) continue;
        const dD = (r1 * k22 - r2 * k12) / det, dH = (k11 * r2 - k12 * r1) / det;
        lamD[e] += dD; lamH[e] += dH;
        for (let a = 0; a < 4; a++) { const wa = w[ids[a]]; for (let i = 0; i < 3; i++) x[ids[a] * 3 + i] += wa * (gC[a * 3 + i] * dD + gH[a * 3 + i] * dH); }
      }
      // attachments and landmark springs: zero-length, compliance 1 / k
      const att = st.att;
      for (let q = 0; q < att.node.length; q++) {
        const i = att.node[q];
        if (!w[i] || att.k[q] <= 0) continue;
        const dx = x[i * 3] - att.target[q * 3], dy = x[i * 3 + 1] - att.target[q * 3 + 1], dz = x[i * 3 + 2] - att.target[q * 3 + 2];
        const C = Math.hypot(dx, dy, dz);
        if (C < 1e-14) continue;
        const at = ih2 / att.k[q], dl = (-C - at * lamA[q]) / (w[i] + at);
        lamA[q] += dl;
        const f = (w[i] * dl) / C;
        x[i * 3] += f * dx; x[i * 3 + 1] += f * dy; x[i * 3 + 2] += f * dz;
      }
    }
    for (let i = 0; i < n3; i++) v[i] = (x[i] - xs[i]) / h;
  }
  return { computeMs: performance.now() - t0 };
}
