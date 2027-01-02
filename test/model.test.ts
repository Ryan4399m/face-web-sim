import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { boxMesh } from '../src/sim/boxMesh';
import { boundaryLoops, buildFaceMesh, signedVolume, BONE_JAW, BONE_SKULL } from '../src/sim/faceMesh';
import { allDefGrads, buildTetModel, energy, externalDiag, gradient, type StepState } from '../src/sim/model';
import { allElementHessians, hessVec } from '../src/sim/hessian';
import { EnvelopeLDL, nodeGraph, SparseLDL, weightedLaplacian } from '../src/sim/linalg';
import { solveNewton } from '../src/sim/solvers';
import { CONTROL_LANDMARKS } from '../src/sim/landmarks';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');

function perturbed(x: Float64Array, amp: number, seed = 5): Float64Array {
  let s = seed;
  const r = () => ((s = (s * 16807) % 2147483647) / 2147483647) * 2 - 1;
  return x.map((v) => v + amp * r());
}

describe('face mesh', () => {
  const mesh = buildFaceMesh(obj);
  it('has the MediaPipe surface plus cut mouth and eye openings', () => {
    expect(mesh.nSurf).toBe(468);
    const loops = boundaryLoops(mesh.skinTris).map((l) => l.length).sort((a, b) => b - a);
    expect(loops).toEqual([36, 20, 16, 16]); // face rim, mouth slit, two eyes
  });
  it('has only positively oriented tets', () => {
    for (let t = 0; t < mesh.tets.length; t += 4) expect(signedVolume(mesh.rest, mesh.tets.subarray(t, t + 4))).toBeGreaterThan(0);
  });
  it('has adult-face dimensions in metres and both skull and jaw attachments', () => {
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (let i = 0; i < mesh.nSurf; i++) {
      minX = Math.min(minX, mesh.rest[i * 3]); maxX = Math.max(maxX, mesh.rest[i * 3]);
      minY = Math.min(minY, mesh.rest[i * 3 + 1]); maxY = Math.max(maxY, mesh.rest[i * 3 + 1]);
    }
    expect(maxX - minX).toBeGreaterThan(0.12); expect(maxX - minX).toBeLessThan(0.2);
    expect(maxY - minY).toBeGreaterThan(0.14); expect(maxY - minY).toBeLessThan(0.25);
    expect(mesh.bone.filter((b) => b === BONE_JAW).length).toBeGreaterThan(20);
    expect(mesh.bone.filter((b) => b === BONE_SKULL).length).toBeGreaterThan(100);
    for (const l of CONTROL_LANDMARKS) expect(l.id).toBeLessThan(mesh.nSurf);
  });
});

describe('incremental potential on the face mesh', () => {
  const mesh = buildFaceMesh(obj);
  const m = buildTetModel(mesh.rest, mesh.tets, { youngs: 15e3, poisson: 0.45, density: 1050 });
  const x = perturbed(mesh.rest, 5e-4);
  const st: StepState = {
    h: 1 / 60,
    xt: perturbed(mesh.rest, 3e-4, 9),
    gravity: [0, -9.81, 0],
    att: { node: Uint32Array.from([0, 13, 14]), k: Float64Array.from([2000, 300, 300]), target: perturbed(new Float64Array(9), 0.003) },
  };

  it('gradient matches central differences of the energy', () => {
    const g = new Float64Array(x.length);
    gradient(m, st, x, g);
    const h = 1e-7;
    for (const i of [0, 39, 400, 1500, 4000, 5600]) {
      const xp = x.slice(), xm = x.slice();
      xp[i] += h; xm[i] -= h;
      const fd = (energy(m, st, xp) - energy(m, st, xm)) / (2 * h);
      expect(Math.abs(fd - g[i])).toBeLessThan(1e-5 * Math.max(1e-3, Math.abs(g[i])) + 1e-8);
    }
  });

  it('with viscosity (decision log 56) the gradient still matches the energy, and tissue that does not move is not resisted', () => {
    const before = perturbed(m.rest, 2e-4, 9), v: StepState = { ...st, visc: { c: 1.8, Fp: allDefGrads(m, before, new Float64Array(m.nt * 9)) } };
    const g = new Float64Array(x.length), h = 1e-8;
    gradient(m, v, x, g);
    for (let i = 0; i < x.length; i += 7) {
      const a = x.slice(), b = x.slice(); a[i] += h; b[i] -= h;
      const d = (energy(m, v, a) - energy(m, v, b)) / (2 * h);
      expect(Math.abs(d - g[i])).toBeLessThan(1e-4 * Math.max(1e-2, Math.abs(d)) + 1e-6);
    }
    expect(energy(m, v, before)).toBeCloseTo(energy(m, st, before), 12);
    expect(energy(m, v, x)).toBeGreaterThan(energy(m, st, x));
  });
  it('Hessian-vector product matches central differences of the gradient', () => {
    const K = new Float64Array(m.nt * 144);
    allElementHessians(m, x, K, false);
    const ext = externalDiag(m, st);
    const v = perturbed(new Float64Array(x.length), 1, 3);
    const Hv = new Float64Array(x.length);
    hessVec(m, K, ext, v, Hv);
    const h = 1e-8;
    const gp = new Float64Array(x.length), gm = new Float64Array(x.length);
    gradient(m, st, x.map((xi, i) => xi + h * v[i]), gp);
    gradient(m, st, x.map((xi, i) => xi - h * v[i]), gm);
    let num = 0, den = 0;
    for (let i = 0; i < x.length; i++) {
      const fd = (gp[i] - gm[i]) / (2 * h);
      num += (fd - Hv[i]) ** 2; den += Hv[i] ** 2;
    }
    expect(Math.sqrt(num / den)).toBeLessThan(1e-5);
  });

  it('envelope LDL^T solves the scalar system to machine precision', () => {
    const gph = nodeGraph(m);
    const w = new Float64Array(m.nt).fill(1e4);
    const d = externalDiag(m, st);
    const val = weightedLaplacian(m, gph, w, d);
    const ldl = new EnvelopeLDL(gph, val);
    const xTrue = perturbed(new Float64Array(m.n), 1, 17);
    const b = new Float64Array(m.n);
    for (let i = 0; i < m.n; i++) for (let p = gph.ptr[i]; p < gph.ptr[i + 1]; p++) b[i] += val[p] * xTrue[gph.idx[p]];
    const xs = new Float64Array(m.n);
    ldl.solveStrided(b, xs);
    let err = 0;
    for (let i = 0; i < m.n; i++) err = Math.max(err, Math.abs(xs[i] - xTrue[i]));
    expect(err).toBeLessThan(1e-8);
  });

  it('sparse LDL^T gives the envelope factor\'s solution with fewer entries, in place too (decision log 59)', () => {
    const gph = nodeGraph(m), val = weightedLaplacian(m, gph, new Float64Array(m.nt).fill(1e4), externalDiag(m, st));
    const env = new EnvelopeLDL(gph, val), sp = new SparseLDL(gph, val);
    const b = perturbed(new Float64Array(m.n * 3), 1, 23), xe = new Float64Array(m.n * 3), xs = b.slice();
    env.solve3(b, xe);
    sp.solve3(xs, xs);
    let err = 0, size = 0;
    for (let i = 0; i < xe.length; i++) { err = Math.max(err, Math.abs(xs[i] - xe[i])); size = Math.max(size, Math.abs(xe[i])); }
    expect(err / size).toBeLessThan(1e-10);
    expect(sp.envelopeSize).toBeLessThan(env.envelopeSize);
  });
});

describe('analytic acceptance: hanging column under gravity', () => {
  it('tip displacement = rho g L^2 / (2E) within 0.5 % (nu = 0, small strain)', () => {
    const L = 0.1, E = 150e3, rho = 1050, g = 9.81;
    const box = boxMesh([0.02, 0.02, L], [2, 2, 20]);
    const m = buildTetModel(box.rest, box.tets, { youngs: E, poisson: 0, density: rho });
    // clamp the top face (z = L) with stiff springs, gravity along -z
    const top: number[] = [];
    for (let j = 0; j <= 2; j++) for (let i = 0; i <= 2; i++) top.push(box.nodeIndex(i, j, 20));
    const target = new Float64Array(top.length * 3);
    top.forEach((n, a) => target.set(box.rest.subarray(n * 3, n * 3 + 3), a * 3));
    const st: StepState = {
      h: Infinity, xt: new Float64Array(0), gravity: [0, 0, -g],
      att: { node: Uint32Array.from(top), k: new Float64Array(top.length).fill(1e7), target },
    };
    const x = box.rest.slice();
    const r = solveNewton(m, st, x, { maxIters: 50, gradTol: 1e-10, project: false, precond: 'laplacian', maxCG: 2000 });
    expect(r.converged).toBe(true);
    let tip = 0;
    for (let j = 0; j <= 2; j++) for (let i = 0; i <= 2; i++) { const n = box.nodeIndex(i, j, 0); tip += box.rest[n * 3 + 2] - x[n * 3 + 2]; }
    tip /= 9;
    const analytic = (rho * g * L * L) / (2 * E);
    expect(Math.abs(tip / analytic - 1)).toBeLessThan(0.005);
  });
});
