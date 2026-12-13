import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { addFiberDPdF, buildTetModel, erf, externalDiag, fiberPsi, gradient, energy, type StepState, type TetModel } from '../src/sim/model';
import { allElementHessians, hessVec } from '../src/sim/hessian';
import { boxMesh } from '../src/sim/boxMesh';
import { solveNewton } from '../src/sim/solvers';
import { FaceSim } from '../src/sim/faceSim';
import { GENERIC_MUSCLES } from '../src/sim/anatomy';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');

function oneTetWithFiber(): TetModel {
  const m = buildTetModel(new Float64Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1]), Uint32Array.from([0, 1, 2, 3]), { youngs: 1e4, poisson: 0.3, density: 1000 });
  const d = [0.3, 0.5, 0.81];
  const n = Math.hypot(...d);
  m.fiber = { dir: Float64Array.from(d.map((v) => v / n)), muscle: Int16Array.from([0]), act: Float64Array.from([0.7]), sigma: Float64Array.from([2e4]), names: ['m'] };
  return m;
}

describe('Hill-type active fibre', () => {
  it('erf matches reference values to 1.2e-7', () => {
    for (const [x, v] of [[0, 0], [0.5, 0.5204998778], [1, 0.8427007929], [-1.5, -0.9661051465], [2.5, 0.9995930480]])
      expect(Math.abs(erf(x) - v)).toBeLessThan(1.2e-7);
  });

  it('fibre stress and tangent match finite differences', () => {
    const m = oneTetWithFiber();
    const F = new Float64Array([0.9, 0.1, -0.05, 0.02, 0.85, 0.1, -0.03, 0.05, 0.95]);
    const P = new Float64Array(9), A = new Float64Array(81);
    fiberPsi(m, 0, F, P);
    addFiberDPdF(m, 0, F, A);
    const h = 1e-6;
    for (let k = 0; k < 9; k++) {
      const Fp = F.slice(), Fm = F.slice();
      Fp[k] += h; Fm[k] -= h;
      expect(Math.abs((fiberPsi(m, 0, Fp) - fiberPsi(m, 0, Fm)) / (2 * h) - P[k])).toBeLessThan(1e-6 * 0.7 * 2e4); // relative 1e-6: limited by the 1.2e-7 erf fit
      const Pp = new Float64Array(9), Pm = new Float64Array(9);
      fiberPsi(m, 0, Fp, Pp); fiberPsi(m, 0, Fm, Pm);
      for (let q = 0; q < 9; q++) expect(Math.abs((Pp[q] - Pm[q]) / (2 * h) - A[q * 9 + k])).toBeLessThan(1e-3);
    }
  });

  it('isolated muscle bar contracts by sigma_active / E (small strain, nu = 0) within 2 %', () => {
    const L = 0.05, E = 150e3, T = 1.5e3; // expected strain ~ -1 %
    const box = boxMesh([0.01, 0.01, L], [2, 2, 10]);
    const m = buildTetModel(box.rest, box.tets, { youngs: E, poisson: 0, density: 1000 });
    const nt = m.nt;
    m.fiber = { dir: new Float64Array(nt * 3).map((_, i) => (i % 3 === 2 ? 1 : 0)), muscle: new Int16Array(nt), act: Float64Array.from([1]), sigma: Float64Array.from([T]), names: ['bar'] };
    const fixed: number[] = [];
    for (let j = 0; j <= 2; j++) for (let i = 0; i <= 2; i++) fixed.push(box.nodeIndex(i, j, 0));
    const target = new Float64Array(fixed.length * 3);
    fixed.forEach((n, a) => target.set(box.rest.subarray(n * 3, n * 3 + 3), a * 3));
    const st: StepState = { h: Infinity, xt: new Float64Array(0), gravity: [0, 0, 0], att: { node: Uint32Array.from(fixed), k: new Float64Array(fixed.length).fill(1e7), target } };
    const x = box.rest.slice();
    expect(solveNewton(m, st, x, { maxIters: 50, gradTol: 1e-10, project: false, precond: 'laplacian', maxCG: 2000 }).converged).toBe(true);
    let u = 0;
    for (let j = 0; j <= 2; j++) for (let i = 0; i <= 2; i++) { const n = box.nodeIndex(i, j, 10); u += (x[n * 3 + 2] - box.rest[n * 3 + 2]) / 9; }
    // equilibrium E*eps = -T * fL(1 + eps), solved by fixed point
    let eps = -T / E;
    for (let k = 0; k < 50; k++) eps = (-T / E) * Math.exp(-((eps / 0.45) ** 2));
    expect(Math.abs(u / (eps * L) - 1)).toBeLessThan(0.02);
  });

  it('gradient and Hessian-vector product stay consistent on the face with muscles active', () => {
    // skin bending off: its Hessian-vector product is the Gauss-Newton part only (bending.ts;
    // its gradient is checked in test/bending.test.ts); lip-rim wire off for the same reason
    const sim = new FaceSim(obj, { h: 1 / 60, muscles: GENERIC_MUSCLES, skinBending: 0, rimK: 0 });
    const acts: Record<string, number> = {};
    sim.muscleNames.forEach((n, i) => (acts[n] = (i % 3) / 2));
    sim.setPose({ jaw: 0.05, landmarks: { 61: [0.002, 0.002, 0] }, muscles: acts });
    const st = sim.stepState();
    const m = sim.model;
    let s = 3;
    const r = () => ((s = (s * 16807) % 2147483647) / 2147483647) * 2 - 1;
    const x = sim.x.map((v) => v + 3e-4 * r());
    const g = new Float64Array(x.length);
    gradient(m, st, x, g);
    for (const i of [5, 600, 1400, 3000]) {
      const xp = x.slice(), xm = x.slice();
      xp[i] += 1e-7; xm[i] -= 1e-7;
      expect(Math.abs((energy(m, st, xp) - energy(m, st, xm)) / 2e-7 - g[i])).toBeLessThan(1e-4 * Math.max(1e-3, Math.abs(g[i])) + 1e-7);
    }
    const K = new Float64Array(m.nt * 144);
    allElementHessians(m, x, K, false);
    // directions that keep bone nodes on the bone (they are eliminated unknowns)
    const v = x.map((_, i) => (st.fixed?.[Math.floor(i / 3)] ? 0 : r()));
    const Hv = new Float64Array(x.length);
    hessVec(m, K, externalDiag(m, st), v, Hv, st);
    const gp = new Float64Array(x.length), gm = new Float64Array(x.length);
    gradient(m, st, x.map((xi, i) => xi + 1e-8 * v[i]), gp);
    gradient(m, st, x.map((xi, i) => xi - 1e-8 * v[i]), gm);
    let num = 0, den = 0;
    for (let i = 0; i < x.length; i++) { if (st.fixed?.[Math.floor(i / 3)]) continue; num += ((gp[i] - gm[i]) / 2e-8 - Hv[i]) ** 2; den += Hv[i] ** 2; }
    expect(Math.sqrt(num / den)).toBeLessThan(1e-4);
  });

  it('by default only the lab regions are actuated: forehead, around the eyes, around the lips', () => {
    expect(new FaceSim(obj).muscleNames.sort()).toEqual(['frontalis L', 'frontalis R', 'orbicularis oculi L', 'orbicularis oculi R', 'orbicularis oris']);
  });

  it('full zygomaticus activation lifts both mouth corners by 3-10 mm (quasi-static)', () => {
    const sim = new FaceSim(obj, { h: Infinity, maxIters: 2000, gradTol: 1e-7, muscles: GENERIC_MUSCLES });
    sim.step();
    const base = sim.x.slice();
    sim.setPose({ jaw: 0, landmarks: {}, muscles: { 'zygomaticus major R': 1, 'zygomaticus major L': 1 } });
    expect(sim.step().converged).toBe(true);
    for (const id of [61, 291]) {
      const d = Math.hypot(sim.x[id * 3] - base[id * 3], sim.x[id * 3 + 1] - base[id * 3 + 1], sim.x[id * 3 + 2] - base[id * 3 + 2]) * 1e3;
      expect(d).toBeGreaterThan(3);
      expect(d).toBeLessThan(10);
      expect(sim.x[id * 3 + 1]).toBeGreaterThan(base[id * 3 + 1]); // upward
    }
  });
});
