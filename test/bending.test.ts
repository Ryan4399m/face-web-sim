// Decision log 25: skin bending hinge energy and the blended landmark field.
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { bendingEnergy, bendingHessVec, buildBending } from '../src/sim/bending';
import { FaceSim } from '../src/sim/faceSim';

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
