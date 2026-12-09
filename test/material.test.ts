import { describe, expect, it } from 'vitest';
import { snhDPdF, snhParams, snhPsi } from '../src/sim/model';

const mu = 5000, lambda = 50000;
function randF(seed: number, amp = 0.3): Float64Array {
  let s = seed;
  const r = () => ((s = (s * 16807) % 2147483647) / 2147483647) * 2 - 1;
  const F = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  for (let i = 0; i < 9; i++) F[i] += amp * r();
  return F;
}

describe('stable neo-Hookean (Smith et al. 2018)', () => {
  it('is zero energy and stress-free at rest', () => {
    const P = new Float64Array(9);
    expect(snhPsi(new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]), mu, lambda, P)).toBe(0);
    for (const v of P) expect(Math.abs(v)).toBeLessThan(1e-12);
  });

  it('is invariant to rotation (frame indifference)', () => {
    const F = randF(3);
    const c = Math.cos(0.7), s = Math.sin(0.7);
    const R = [c, -s, 0, s, c, 0, 0, 0, 1];
    const RF = new Float64Array(9);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) RF[i * 3 + j] += R[i * 3 + k] * F[k * 3 + j];
    expect(snhPsi(RF, mu, lambda)).toBeCloseTo(snhPsi(F, mu, lambda), 6);
  });

  it('P and dP/dF match central finite differences (rel err < 1e-6)', () => {
    for (const seed of [1, 7, 42]) {
      const F = randF(seed);
      const P = new Float64Array(9), A = new Float64Array(81);
      snhPsi(F, mu, lambda, P);
      snhDPdF(F, mu, lambda, A);
      const h = 1e-6;
      for (let k = 0; k < 9; k++) {
        const Fp = F.slice(), Fm = F.slice();
        Fp[k] += h; Fm[k] -= h;
        const fd = (snhPsi(Fp, mu, lambda) - snhPsi(Fm, mu, lambda)) / (2 * h);
        expect(Math.abs(fd - P[k])).toBeLessThan(1e-6 * (Math.abs(P[k]) + mu));
        const Pp = new Float64Array(9), Pm = new Float64Array(9);
        snhPsi(Fp, mu, lambda, Pp); snhPsi(Fm, mu, lambda, Pm);
        for (let q = 0; q < 9; q++) {
          const fdA = (Pp[q] - Pm[q]) / (2 * h);
          expect(Math.abs(fdA - A[q * 9 + k])).toBeLessThan(1e-5 * (lambda + mu));
        }
      }
    }
  });

  it("reproduces the input Young's modulus and Poisson ratio at small strain", () => {
    for (const [E, nu] of [[15e3, 0.45], [1e4, 0.3], [2e4, 0.0]] as const) {
      const p = snhParams({ youngs: E, poisson: nu, density: 1000 });
      const eps = 1e-4;
      // uniaxial stress: minimise Psi over lateral stretch t
      const psi = (t: number) => snhPsi(new Float64Array([t, 0, 0, 0, t, 0, 0, 0, 1 + eps]), p.mu, p.lambda);
      let lo = 1 - 2 * eps, hi = 1 + eps;
      for (let it = 0; it < 200; it++) {
        const a = lo + (hi - lo) / 3, b = hi - (hi - lo) / 3;
        if (psi(a) < psi(b)) hi = b; else lo = a;
      }
      const t = (lo + hi) / 2;
      const nuEff = -(t - 1) / eps;
      const Eeff = (2 * psi(t)) / (eps * eps);
      expect(Math.abs(nuEff - nu)).toBeLessThan(2e-3);
      expect(Math.abs(Eeff / E - 1)).toBeLessThan(1e-3);
    }
  });
});
