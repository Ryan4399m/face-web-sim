import { describe, expect, it } from 'vitest';
import { boxMesh } from '../src/sim/boxMesh';
import { buildBending } from '../src/sim/bending';
import { buildTetModel, type StepState } from '../src/sim/model';
import { solveNewton } from '../src/sim/solvers';
import { stepXPBD } from '../src/sim/xpbd';

// XPBD approximates backward Euler but drops the geometric-stiffness terms of the constraint
// Hessian (Macklin et al. 2016, Sec. 4); the gap closes as the step shrinks. With 100 substeps it
// must match 100 Newton backward-Euler steps of the same stable neo-Hookean energy (decision log 23).
describe('XPBD (comparison only)', () => {
  it.each([['a hanging column', false], ['a column with two contracting fibres per tet and a bending skin (decision log 54)', true]])('matches Newton backward Euler at small steps on %s', (_n, muscle) => {
    const box = boxMesh([0.01, 0.01, 0.02], [1, 1, 4]);
    const m = buildTetModel(box.rest, box.tets, { youngs: 15e3, poisson: 0.45, density: 1050 });
    if (muscle) {
      const each = (v: number[]) => Float64Array.from({ length: m.nt * v.length }, (_, i) => v[i % v.length]);
      m.fiber = { dir: each([0, 0, 1]), muscle: new Int16Array(m.nt), act: Float64Array.of(0.05), sigma: Float64Array.of(3e5), names: ['a'], w: each([0.6]), muscle2: new Int16Array(m.nt), dir2: each([0, 0.6, 0.8]), w2: each([0.4]) };
    }
    const side: number[] = [];
    for (let k = 0; k < 4; k++) { const a = box.nodeIndex(0, 0, k), b = box.nodeIndex(1, 0, k), c = box.nodeIndex(0, 0, k + 1), d = box.nodeIndex(1, 0, k + 1); side.push(a, b, d, a, d, c); }
    const bend = muscle ? buildBending(side, box.rest, 1e-3) : undefined;
    const top: number[] = [];
    for (let j = 0; j <= 1; j++) for (let i = 0; i <= 1; i++) top.push(box.nodeIndex(i, j, 4));
    const target = new Float64Array(top.length * 3);
    top.forEach((n, a) => target.set(box.rest.subarray(n * 3, n * 3 + 3), a * 3));
    const att = { node: Uint32Array.from(top), k: new Float64Array(top.length).fill(2000), target };
    const H = 1 / 60, N = 100;
    let x = box.rest.slice(), v = new Float64Array(x.length);
    for (let s = 0; s < N; s++) {
      const h = H / N, xt = x.map((xi, i) => xi + h * v[i]);
      const y = x.slice();
      solveNewton(m, { h, xt, gravity: [0, -9.81, 0], att, bend }, y, { maxIters: 50, gradTol: 1e-12, project: false, precond: 'laplacian', maxCG: 500 });
      v = y.map((yi, i) => (yi - x[i]) / h);
      x = y;
    }
    const st: StepState = { h: H, xt: box.rest.slice(), gravity: [0, -9.81, 0], att, bend };
    const xp = new Float64Array(x.length);
    stepXPBD(m, st, box.rest, new Float64Array(x.length), xp, { substeps: N, iters: 10 });
    let err = 0, mov = 0;
    for (let i = 0; i < xp.length; i++) { err = Math.max(err, Math.abs(xp[i] - x[i])); mov = Math.max(mov, Math.abs(x[i] - box.rest[i])); }
    expect(mov).toBeGreaterThan(5e-4);
    expect(err / mov).toBeLessThan(1e-2);
  });
});
