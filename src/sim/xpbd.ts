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
//
// The rest of the current model (decision log 54) enters by the same rule, every energy as 1/2 C^2 / compliance:
//   fibres     C = sqrt(2 V Psi'), compliance 1, with Psi' the fibre energy of model.ts shifted to be >= 0
//              (Psi' = a sigma w sqrt(pi)/2 (1 + erf((l - 1) / w))); solved together with the tet's other constraints
//   bending    C = theta - theta0, compliance 1 / (2 k)
//   contact    C = t - d while d < t, compliance 1 / k; pairs searched once per sweep
import { FIBER_FL_WIDTH, erf, type StepState, type TetModel } from './model';
import { contactHits, type Hit } from './contact';
import { hingeBend } from './bending';

export interface XpbdOptions { substeps: number; iters: number }
/** v: velocity after the last substep */
export interface XpbdResult { computeMs: number; v: Float64Array }

export function stepXPBD(m: TetModel, st: StepState, xPrev: Float64Array, vPrev: Float64Array, out: Float64Array, o: XpbdOptions): XpbdResult {
  const t0 = performance.now();
  const n3 = m.n * 3, h = st.h / o.substeps, [gx, gy, gz] = st.gravity;
  const w = new Float64Array(m.n);
  for (let i = 0; i < m.n; i++) w[i] = st.fixed?.[i] ? 0 : 1 / m.mass[i];
  const x = out, xs = new Float64Array(n3), v = vPrev.slice();
  x.set(xPrev);
  const nt = m.nt, lam = new Float64Array(nt * 4), lamB = new Float64Array(st.bend?.k.length ?? 0), lamC = new Map<string, number>(), lamA = new Float64Array(st.att.node.length);
  const F = new Float64Array(9), G = [0, 1, 2, 3].map(() => new Float64Array(12)), P = new Float64Array(9), ids = [0, 0, 0, 0];
  const K = new Float64Array(16), dl = new Float64Array(4), gB = new Float64Array(12), fb = m.fiber;
  const pairs: { node: number; t: number; rigid: boolean; hit: Hit; p?: number[] }[] = [];
  if (st.contact?.wall || st.bend?.rim || st.pairs) throw new Error('stepXPBD: teeth wall, lip-rim wire and glued tissues not supported');
  /** adds the fibre constraint of muscle mi in tet e (at F) to the tet's system */
  const fiberC = (e: number, mi: number, dir: Float64Array, frac: number, C: number[], al: number[], ih2: number) => {
    const T0 = mi >= 0 ? fb!.act[mi] * fb!.sigma[mi] * frac * m.vol[e] : 0;
    if (T0 <= 0) return;
    const d0 = dir[e * 3], d1 = dir[e * 3 + 1], d2 = dir[e * 3 + 2];
    const f = [0, 1, 2].map((i) => F[i * 3] * d0 + F[i * 3 + 1] * d1 + F[i * 3 + 2] * d2), l = Math.hypot(f[0], f[1], f[2]), u = (l - 1) / FIBER_FL_WIDTH;
    const c = Math.sqrt(2 * T0 * FIBER_FL_WIDTH * 0.886226925452758 * (1 + erf(u)));
    if (l < 1e-9 || c < 1e-12) return;
    const s = (T0 * Math.exp(-u * u)) / (l * c), g = m.grad, o = G[C.length];
    for (let a = 0; a < 4; a++) { const q = e * 12 + a * 3, dn = d0 * g[q] + d1 * g[q + 1] + d2 * g[q + 2]; for (let i = 0; i < 3; i++) o[a * 3 + i] = s * f[i] * dn; }
    C.push(c); al.push(ih2);
  };
  for (let s = 0; s < o.substeps; s++) {
    xs.set(x);
    for (let i = 0; i < m.n; i++) {
      if (!w[i]) continue;
      x[i * 3] += h * v[i * 3] + h * h * gx;
      x[i * 3 + 1] += h * v[i * 3 + 1] + h * h * gy;
      x[i * 3 + 2] += h * v[i * 3 + 2] + h * h * gz;
    }
    lam.fill(0); lamB.fill(0); lamC.clear(); lamA.fill(0);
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
        const C = [r, J - (1 + m.mu[e] / m.lambda[e])], al = [ih2 / (m.mu[e] * m.vol[e]), ih2 / (m.lambda[e] * m.vol[e])];
        for (let a = 0; a < 4; a++)
          for (let i = 0; i < 3; i++) {
            let gd = 0, gh = 0;
            for (let j = 0; j < 3; j++) { gd += F[i * 3 + j] * g[b + a * 3 + j]; gh += P[i * 3 + j] * g[b + a * 3 + j]; }
            G[0][a * 3 + i] = gd / r; G[1][a * 3 + i] = gh;
          }
        if (fb) {
          fiberC(e, fb.muscle[e], fb.dir, fb.w ? fb.w[e] : 1, C, al, ih2);
          if (fb.muscle2) fiberC(e, fb.muscle2[e], fb.dir2!, fb.w2![e], C, al, ih2);
        }
        // small symmetric system (A + compliance) dlambda = -C - compliance lambda
        const n = C.length;
        for (let p = 0; p < n; p++) {
          for (let q = p; q < n; q++) {
            let k = 0;
            for (let a = 0; a < 4; a++) { const wa = w[ids[a]]; if (wa) k += wa * (G[p][a * 3] * G[q][a * 3] + G[p][a * 3 + 1] * G[q][a * 3 + 1] + G[p][a * 3 + 2] * G[q][a * 3 + 2]); }
            K[p * 4 + q] = K[q * 4 + p] = k;
          }
          K[p * 4 + p] += al[p];
          dl[p] = -C[p] - al[p] * lam[e * 4 + p];
        }
        for (let p = 0; p < n; p++)
          for (let q = p + 1; q < n; q++) {
            const f = K[q * 4 + p] / K[p * 4 + p];
            for (let c = p; c < n; c++) K[q * 4 + c] -= f * K[p * 4 + c];
            dl[q] -= f * dl[p];
          }
        for (let p = n - 1; p >= 0; p--) { for (let q = p + 1; q < n; q++) dl[p] -= K[p * 4 + q] * dl[q]; dl[p] /= K[p * 4 + p]; }
        for (let p = 0; p < n; p++) {
          lam[e * 4 + p] += dl[p];
          for (let a = 0; a < 4; a++) { const wa = w[ids[a]]; for (let i = 0; i < 3; i++) x[ids[a] * 3 + i] += wa * G[p][a * 3 + i] * dl[p]; }
        }
      }
      if (st.bend) {
        const bd = st.bend;
        for (let q = 0; q < bd.k.length; q++) {
          const C = hingeBend(bd, x, q, gB), at = ih2 / (2 * bd.k[q]);
          let k = at;
          for (let a = 0; a < 4; a++) k += w[bd.h[q * 4 + a]] * (gB[a * 3] ** 2 + gB[a * 3 + 1] ** 2 + gB[a * 3 + 2] ** 2);
          const d = (-C - at * lamB[q]) / k;
          lamB[q] += d;
          for (let a = 0; a < 4; a++) { const i = bd.h[q * 4 + a]; for (let c = 0; c < 3; c++) x[i * 3 + c] += w[i] * gB[a * 3 + c] * d; }
        }
      }
      if (st.contact) {
        const at = ih2 / st.contact.k;
        pairs.length = 0;
        contactHits(st.contact, x, 0.0005, (node, t, rigid, hit) => pairs.push({ node, t, rigid, hit, p: rigid ? [0, 1, 2].map((q) => x[node * 3 + q] - hit.d * hit.u[q]) : undefined }));
        for (const { node, t, rigid, hit, p } of pairs) {
          let ux = x[node * 3], uy = x[node * 3 + 1], uz = x[node * 3 + 2], ww = w[node];
          if (p) { ux -= p[0]; uy -= p[1]; uz -= p[2]; }
          else for (let r = 0; r < 3; r++) { const v3 = hit.t[r] * 3, br = hit.b[r]; ux -= br * x[v3]; uy -= br * x[v3 + 1]; uz -= br * x[v3 + 2]; ww += w[hit.t[r]] * br * br; }
          const d = Math.hypot(ux, uy, uz), key = `${node},${rigid ? 'r' : 'l'}${hit.t}`, l0 = lamC.get(key) ?? 0;
          if (d < 1e-12 || ww === 0) continue;
          // C = d - t <= 0 with lambda >= 0
          const l1 = Math.max(0, l0 + (t - d - at * l0) / (ww + at)), dlc = l1 - l0;
          if (dlc === 0) continue;
          lamC.set(key, l1);
          const f = dlc / d;
          x[node * 3] += w[node] * f * ux; x[node * 3 + 1] += w[node] * f * uy; x[node * 3 + 2] += w[node] * f * uz;
          if (!rigid) for (let r = 0; r < 3; r++) { const v = hit.t[r], q = -hit.b[r] * w[v] * f; x[v * 3] += q * ux; x[v * 3 + 1] += q * uy; x[v * 3 + 2] += q * uz; }
        }
      }
      // attachments and landmark springs: zero-length, compliance 1 / k
      const att = st.att;
      for (let q = 0; q < att.node.length; q++) {
        const i = att.node[q];
        if (!w[i] || att.k[q] <= 0) continue;
        const dx = x[i * 3] - att.target[q * 3], dy = x[i * 3 + 1] - att.target[q * 3 + 1], dz = x[i * 3 + 2] - att.target[q * 3 + 2];
        const C = Math.hypot(dx, dy, dz);
        if (C < 1e-14) continue;
        const at = ih2 / att.k[q], da = (-C - at * lamA[q]) / (w[i] + at);
        lamA[q] += da;
        const f = (w[i] * da) / C;
        x[i * 3] += f * dx; x[i * 3 + 1] += f * dy; x[i * 3 + 2] += f * dz;
      }
    }
    for (let i = 0; i < n3; i++) v[i] = (x[i] - xs[i]) / h;
  }
  return { computeMs: performance.now() - t0, v };
}
