// Decision log 24: lips fitted in front of the teeth, and displacement smoothing of the
// drawn surfaces.
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { buildFaceMesh, DEFAULT_FACE_OPTIONS, DEFAULT_HEAD, MIN_LIP_THICKNESS } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { displacementSmoother, smoothDisplacement, subdivide } from '../src/sim/embed';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const head = { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' as const }, skull };

describe('lip tissue fitted to the teeth', () => {
  const on = buildFaceMesh(obj, head);
  const off = buildFaceMesh(obj, { ...head, fitToTeeth: false });
  const depth = (m: typeof on, v: number) => { const d = (m.nSurf * m.layers + v) * 3; return Math.hypot(m.rest[d] - m.rest[v * 3], m.rest[d + 1] - m.rest[v * 3 + 1], m.rest[d + 2] - m.rest[v * 3 + 2]); };
  it('only thins the tissue, only near the mouth, and never below the minimum', () => {
    let thinned = 0;
    const [, my] = on.mouthCenter;
    for (let v = 0; v < 468; v++) {
      const a = depth(on, v), b = depth(off, v);
      expect(a).toBeLessThanOrEqual(b + 1e-9);
      if (a < b - 5e-4) {
        thinned++;
        expect(Math.abs(on.rest[v * 3 + 1] - my)).toBeLessThan(0.06);
        expect(a).toBeGreaterThanOrEqual(Math.min(b, MIN_LIP_THICKNESS) * 0.75 - 1e-9);
      }
    }
    expect(thinned).toBeGreaterThan(10);
    expect(thinned).toBeLessThan(200);
  });
});

describe('displacement smoothing', () => {
  const g = subdivide([0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0], [0, 1, 2, 1, 3, 2]);
  const s2 = subdivide(g.pos, g.tris), rest = Float32Array.from(s2.pos);
  it('keeps a rigid translation exactly', () => {
    const sm = displacementSmoother(rest, s2.tris, 8);
    const out = rest.map((v, i) => v + [0.01, -0.02, 0.03][i % 3]);
    smoothDisplacement(sm, out);
    for (let i = 0; i < out.length; i++) expect(out[i] - rest[i]).toBeCloseTo([0.01, -0.02, 0.03][i % 3], 6);
  });
  it('flattens a kink in the displacement (piecewise-linear tent)', () => {
    const sm = displacementSmoother(rest, s2.tris, 8);
    const tent = (x: number) => 0.1 * Math.max(0, 0.5 - Math.abs(x - 0.5));
    const out = rest.map((v, i) => (i % 3 === 2 ? tent(rest[i - 2]) : v));
    const kink = (o: Float32Array) => { // second difference of z along x at y = 0.5 around x = 0.5
      const at = (x: number) => { for (let v = 0; v < o.length / 3; v++) if (Math.abs(rest[v * 3] - x) < 1e-6 && Math.abs(rest[v * 3 + 1] - 0.5) < 1e-6) return o[v * 3 + 2]; throw new Error('no vertex'); };
      return Math.abs(at(0.25) - 2 * at(0.5) + at(0.75));
    };
    const before = kink(out);
    smoothDisplacement(sm, out);
    expect(kink(out)).toBeLessThan(0.7 * before);
  });
});
