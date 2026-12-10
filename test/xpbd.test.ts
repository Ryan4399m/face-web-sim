import { describe, expect, it } from 'vitest';
import { boxMesh } from '../src/sim/boxMesh';
import { buildTetModel, type StepState } from '../src/sim/model';
import { solveNewton } from '../src/sim/solvers';
import { stepXPBD } from '../src/sim/xpbd';

// XPBD approximates backward Euler but drops the geometric-stiffness terms of the constraint
// Hessian (Macklin et al. 2016, Sec. 4); the gap closes as the step shrinks. With 100 substeps it
// must match 100 Newton backward-Euler steps of the same stable neo-Hookean energy (decision log 23).
describe('XPBD (comparison only)', () => {
  it('matches Newton backward Euler at small steps on a hanging column', () => {
    const box = boxMesh([0.01, 0.01, 0.02], [1, 1, 4]);
    const m = buildTetModel(box.rest, box.tets, { youngs: 15e3, poisson: 0.45, density: 1050 });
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
      solveNewton(m, { h, xt, gravity: [0, -9.81, 0], att }, y, { maxIters: 50, gradTol: 1e-12, project: false, precond: 'laplacian', maxCG: 500 });
      v = y.map((yi, i) => (yi - x[i]) / h);
      x = y;
    }
    const st: StepState = { h: H, xt: box.rest.slice(), gravity: [0, -9.81, 0], att };
    const xp = new Float64Array(x.length);
    stepXPBD(m, st, box.rest, new Float64Array(x.length), xp, { substeps: N, iters: 10 });
    let err = 0, mov = 0;
    for (let i = 0; i < xp.length; i++) { err = Math.max(err, Math.abs(xp[i] - x[i])); mov = Math.max(mov, Math.abs(x[i] - box.rest[i])); }
    expect(mov).toBeGreaterThan(5e-4);
    expect(err / mov).toBeLessThan(1e-2);
  });
});
