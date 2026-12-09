import { describe, expect, it } from 'vitest';
import { fitFacecap, facecapLandmarkPoints } from '../src/sim/facecapFit';
import { deformWrap, vertexNormals, wrapPoints } from '../src/sim/embed';

describe('Face Cap registration (decision log 21)', () => {
  it('recovers a similarity exactly and interpolates landmarks with the warp', () => {
    // synthetic head: points on a sphere-ish blob; rest = scaled, rotated, shifted copy + a smooth bump
    const N = 2694, head = new Float64Array(N * 3);
    for (let i = 0; i < N; i++) {
      const u = (i * 0.618034) % 1, v = (i * 0.414214) % 1, th = 2 * Math.PI * u, ph = Math.acos(2 * v - 1);
      head.set([Math.sin(ph) * Math.cos(th), Math.cos(ph), Math.sin(ph) * Math.sin(th)], i * 3);
    }
    const q = facecapLandmarkPoints(head);
    const rest = new Float64Array(468 * 3);
    const c = Math.cos(0.3), s = Math.sin(0.3);
    for (let id = 0; id < 468; id++) {
      const x = q[id * 3], y = q[id * 3 + 1], z = q[id * 3 + 2];
      rest.set([0.1 * (c * x + s * z) + 0.01, 0.1 * y + 0.002 * Math.sin(5 * x), 0.1 * (-s * x + c * z)], id * 3);
    }
    const f = fitFacecap(head, [], rest, { minCos: 0, smooth: 1e-6 });
    expect(f.scale).toBeCloseTo(0.1, 2);
    expect(f.rmsSimilarity).toBeLessThan(0.002);
    expect(f.rmsWarp).toBeLessThan(1e-4);
  });
});

describe('wrap binding', () => {
  it('reproduces the rest positions and follows a rigid motion', () => {
    // a unit square in z = 0 split in two triangles, points above and below it
    const rest = new Float64Array([0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0]);
    const tris = [0, 1, 2, 0, 2, 3];
    const pts = [0.3, 0.2, 0.05, 0.7, 0.9, -0.02, 1.2, 0.5, 0.01];
    const w = wrapPoints(rest, tris, pts);
    const n = new Float32Array(12), out = new Float32Array(9);
    vertexNormals(rest, tris, n);
    deformWrap(w, rest, n, out);
    for (let i = 0; i < 9; i++) expect(out[i]).toBeCloseTo(pts[i], 5);
    // translate by (0, 0, 0.5): the points translate too
    const x = rest.map((v, i) => (i % 3 === 2 ? v + 0.5 : v));
    vertexNormals(x, tris, n);
    deformWrap(w, x, n, out);
    for (let i = 0; i < 9; i++) expect(out[i]).toBeCloseTo(pts[i] + (i % 3 === 2 ? 0.5 : 0), 5);
  });
});
