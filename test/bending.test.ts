// Decision log 25: skin bending hinge energy and the blended landmark field.
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { bendingEnergy, bendingHessVec, bendingPairs, buildBending, buildRim } from '../src/sim/bending';
import { LIP_LINES } from '../src/sim/lipLines';
import { FaceSim } from '../src/sim/faceSim';
import { decodeSkull, setBackTeeth } from '../src/sim/skull';

describe('skin bending energy', () => {
  const rest = [0, 1, 0.1, 0, -1, -0.2, -0.5, 0, 0, 0.6, 0.1, 0];
  const tris = [0, 2, 3, 1, 3, 2];
  const b = buildBending(tris, rest, 1);
  it('is zero at rest and under a rigid rotation', () => {
    expect(bendingEnergy(b, rest)).toBeCloseTo(0, 12);
    const c = Math.cos(0.7), s = Math.sin(0.7);
    const rot = rest.map((_, i) => { const p = i - (i % 3); const [x, y, z] = [rest[p], rest[p + 1], rest[p + 2]]; return [c * x - s * z + 0.3, y, s * x + c * z][i % 3]; });
    expect(bendingEnergy(b, rot)).toBeCloseTo(0, 12);
  });
  it('gradient matches central differences', () => {
    const x = rest.map((v, i) => v + 0.2 * Math.sin(i * 1.7));
    const g = new Float64Array(12);
    bendingEnergy(b, x, g);
    for (let i = 0; i < 12; i++) {
      const xp = x.slice(), xm = x.slice();
      xp[i] += 1e-6; xm[i] -= 1e-6;
      expect((bendingEnergy(b, xp) - bendingEnergy(b, xm)) / 2e-6).toBeCloseTo(g[i], 6);
    }
  });
  it('Gauss-Newton Hessian is positive semidefinite', () => {
    const x = rest.map((v, i) => v + 0.1 * Math.cos(i));
    for (let t = 0; t < 5; t++) {
      const v = Float64Array.from({ length: 12 }, (_, i) => Math.sin(i * (t + 1.3)));
      const y = new Float64Array(12);
      bendingHessVec(b, x, v, y);
      expect(v.reduce((s, vi, i) => s + vi * y[i], 0)).toBeGreaterThanOrEqual(-1e-12);
    }
  });
});

describe('blended landmark field', () => {
  const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
  it('moves every attached node by the same offset when all landmarks move together', () => {
    const sim = new FaceSim(obj, { landmarkBlend: 'blend' });
    const d: [number, number, number] = [0.001, 0.002, -0.0005];
    const ids = [61, 291, 13, 14, 0, 17];
    sim.setPose({ jaw: 0, landmarks: Object.fromEntries(ids.map((id) => [id, d])) });
    const att = (sim as unknown as { att: { node: Uint32Array; target: Float64Array } }).att;
    const R = sim.mesh.rest;
    let n = 0;
    for (let a = 0; a < att.node.length; a++) {
      if (sim.mesh.bone[att.node[a]] !== 0) continue;
      for (let c = 0; c < 3; c++) expect(att.target[a * 3 + c] - R[att.node[a] * 3 + c]).toBeCloseTo(d[c], 9);
      n++;
    }
    expect(n).toBeGreaterThan(ids.length);
  });
});

// Decision log 35: lip-rim wire (second difference along the lip lines)
describe('lip-rim wire', () => {
  const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
  it('lip lines are chains of mesh neighbours', () => {
    const edges = new Set<string>();
    for (const l of obj.split('\n')) { const p = l.trim().split(/\s+/); if (p[0] !== 'f') continue; const f = p.slice(1).map((q) => +q.split('/')[0] - 1); for (let a = 0; a < 3; a++) { const u = f[a], v = f[(a + 1) % 3]; edges.add(`${Math.min(u, v)},${Math.max(u, v)}`); } }
    for (const c of Object.values(LIP_LINES)) for (let i = 1; i < c.length; i++) expect(edges.has(`${Math.min(c[i - 1], c[i])},${Math.max(c[i - 1], c[i])}`)).toBe(true);
  });
  for (const order of [2, 4] as const) {
    const rest = Array.from({ length: 21 }, (_, i) => [Math.sin(i), Math.cos(1.3 * i), 0.1 * i][i % 3] + i * 0.01);
    const b = { h: new Uint32Array(0), k: new Float64Array(0), theta0: new Float64Array(0), rim: buildRim([[0, 1, 2, 3, 4, 5, 6]], rest, 7, order) };
    it(`order ${order}: zero at rest and under translation, gradient and Hessian match differences, H0 pairs = Hessian`, () => {
      expect(bendingEnergy(b, rest)).toBeCloseTo(0, 12);
      expect(bendingEnergy(b, rest.map((v, i) => v + [0.3, -0.2, 0.1][i % 3]))).toBeCloseTo(0, 12);
      const x = rest.map((v, i) => v + 0.2 * Math.sin(i * 1.7));
      const g = new Float64Array(21);
      bendingEnergy(b, x, g);
      const v = Float64Array.from({ length: 21 }, (_, i) => Math.cos(i * 0.9));
      const y = new Float64Array(21);
      bendingHessVec(b, x, v, y);
      const gp = new Float64Array(21), gm = new Float64Array(21);
      bendingEnergy(b, x.map((xi, i) => xi + 1e-6 * v[i]), gp);
      bendingEnergy(b, x.map((xi, i) => xi - 1e-6 * v[i]), gm);
      for (let i = 0; i < 21; i++) {
        const xp = x.slice(), xm = x.slice();
        xp[i] += 1e-6; xm[i] -= 1e-6;
        expect((bendingEnergy(b, xp) - bendingEnergy(b, xm)) / 2e-6).toBeCloseTo(g[i], 6);
        expect((gp[i] - gm[i]) / 2e-6).toBeCloseTo(y[i], 6);
      }
      // the initial-Hessian pairs reproduce the (exact, constant) Hessian: v^T H v = sum w (v_a - v_b)^2
      const pr = bendingPairs(b, rest);
      let q = 0;
      for (let p = 0; p < pr.k.length; p++) for (let d = 0; d < 3; d++) q += pr.k[p] * (v[pr.a[p] * 3 + d] - v[pr.b[p] * 3 + d]) ** 2;
      expect(q).toBeCloseTo(v.reduce((s, vi, i) => s + vi * y[i], 0), 9);
    });
  }
});

describe('lip-rim wire at run time and teeth setback (decision log 37)', () => {
  const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
  it('setRimK turns the wire off and on', () => {
    const sim = new FaceSim(obj, { collision: false });
    expect(sim.bend?.rim).toBeDefined();
    sim.setRimK(0);
    expect(sim.bend?.rim).toBeUndefined();
    sim.setRimK(1000);
    expect(sim.bend?.rim?.k).toBe(1000);
    sim.setPose({ jaw: 0, landmarks: {} });
    expect(sim.step().iters).toBeGreaterThan(0);
  });
  it('setBackTeeth moves only the teeth back', () => {
    const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
    const s = setBackTeeth(skull, 0.006);
    skull.parts.forEach((p, i) => {
      const q = s.parts[i];
      expect(q.positions[2] - p.positions[2]).toBeCloseTo(p.kind === 'teeth' ? -0.006 : 0, 6);
      expect(q.positions[1]).toBe(p.positions[1]);
    });
  });
});
