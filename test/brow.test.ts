import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { BROW_EDGES, DEFAULT_BROW, deformBrows, plantBrows } from '../src/sim/brow';
import { vertexNormals, wrapPoints } from '../src/sim/embed';
import { FaceSim } from '../src/sim/faceSim';
import { deformRender, layerSurfaces, renderMeshes } from '../src/sim/layers';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const VERTS = 15; // 5 points x 3 sides per hair

describe('eyebrows', () => {
  const sim = new FaceSim(obj, { h: Infinity, maxIters: 400, gradTol: 1e-7 });
  const { skin } = renderMeshes(sim.mesh, sim.model, layerSurfaces(sim.mesh, sim.model.fiber));
  const t0 = performance.now();
  const brow = plantBrows(skin.rest, skin.tris, sim.mesh.rest);
  const plantMs = performance.now() - t0;
  const nh = brow.tri.length / 3;
  const pose = (x: Float32Array) => {
    const n = new Float32Array(x.length), pos = new Float32Array(brow.local.length), nrm = new Float32Array(brow.local.length);
    vertexNormals(x, skin.tris, n);
    deformBrows(brow, x, n, pos, nrm);
    return pos;
  };
  /** middle of a hair's cross-section */
  const mid = (p: Float32Array, h: number, j: number) => [0, 1, 2].map((k) => (p[(h * VERTS + j * 3) * 3 + k] + p[(h * VERTS + j * 3 + 1) * 3 + k] + p[(h * VERTS + j * 3 + 2) * 3 + k]) / 3);
  const dist = (a: number[], b: number[]) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  /** signed distance (m) of every hair point to the skin, + outside */
  const gaps = (pos: Float32Array, x: Float32Array) => {
    const pts: number[] = [];
    for (let h = 0; h < nh; h++) for (let j = 0; j < 5; j++) pts.push(...mid(pos, h, j));
    return wrapPoints(x, browTris, pts).h;
  };
  const browTris = (() => {
    const out: number[] = [];
    for (let t = 0; t < skin.tris.length; t += 3) { const v = skin.tris[t] * 3; if (skin.rest[v + 1] > 0.02 && skin.rest[v + 2] > 0) out.push(...skin.tris.slice(t, t + 3)); }
    return out;
  })();
  const rest = pose(skin.rest);

  it('grows one eyebrow on each side, between the brow landmarks and on the skin', () => {
    expect(nh).toBe(2 * DEFAULT_BROW.hairs);
    expect(rest.every(Number.isFinite)).toBe(true);
    for (const [i, e] of Object.values(BROW_EDGES).entries()) {
      const at = [...e.upper, ...e.lower], lim = (k: number) => at.map((id) => sim.mesh.rest[id * 3 + k]);
      for (let h = i * DEFAULT_BROW.hairs; h < (i + 1) * DEFAULT_BROW.hairs; h++) {
        const p = mid(rest, h, 0);
        for (const k of [0, 1]) { expect(p[k]).toBeGreaterThan(Math.min(...lim(k)) - 0.002); expect(p[k]).toBeLessThan(Math.max(...lim(k)) + 0.002); }
      }
    }
    const g = gaps(rest, skin.rest);
    console.log(`planted in ${plantMs.toFixed(0)} ms; rest gap ${(Math.min(...g) * 1e3).toFixed(2)}..${(Math.max(...g) * 1e3).toFixed(2)} mm`);
    expect(Math.min(...g)).toBeGreaterThan(-0.0003);
  });

  it('rises with the brow, hairs keep their length and stay on the skin', () => {
    sim.setPose({ jaw: 0, landmarks: {}, muscles: { 'frontalis R': 0.9, 'frontalis L': 0.9 } });
    sim.step();
    const x = new Float32Array(skin.rest.length);
    deformRender(skin, sim.x, x);
    const t = performance.now();
    const up = pose(x);
    const ms = performance.now() - t;
    let rise = 0, stretch = 0;
    for (let h = 0; h < nh; h++) {
      rise += (mid(up, h, 0)[1] - mid(rest, h, 0)[1]) / nh;
      stretch = Math.max(stretch, Math.abs(dist(mid(up, h, 0), mid(up, h, 4)) - dist(mid(rest, h, 0), mid(rest, h, 4))));
    }
    const skinRise = [105, 334].reduce((a, id) => a + (x[id * 3 + 1] - skin.rest[id * 3 + 1]) / 2, 0);
    const g = Array.from(gaps(up, x)).sort((a, b) => a - b), pct = (q: number) => g[Math.floor(q * (g.length - 1))] * 1e3;
    console.log(`rise ${(rise * 1e3).toFixed(2)} mm, skin at 105/334 ${(skinRise * 1e3).toFixed(2)} mm; gap min/1%/50%/99%/max ${[0, 0.01, 0.5, 0.99, 1].map((q) => pct(q).toFixed(2)).join('/')} mm; pose incl. normals ${ms.toFixed(1)} ms`);
    expect(rise).toBeGreaterThan(0.5 * skinRise);
    expect(skinRise).toBeGreaterThan(0.001);
    expect(stretch).toBeLessThan(1e-5);
    expect(pct(0.01)).toBeGreaterThan(-0.5);
    expect(pct(0.99)).toBeLessThan(2.5);
  });
});
