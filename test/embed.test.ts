import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { FaceSim } from '../src/sim/faceSim';
import { deformEmbedded, embedPoints, subdivide, taubinSmooth } from '../src/sim/embed';
import { layerSurfaces, renderMeshes } from '../src/sim/layers';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');

describe('embedded rendering', () => {
  const sim = new FaceSim(obj, { h: Infinity, maxIters: 400, gradTol: 1e-7 });

  it('reproduces embedded points exactly at rest and follows an affine motion exactly', () => {
    const pts: number[] = [];
    for (let i = 0; i < 200; i++) pts.push(...sim.mesh.rest.slice(i * 27, i * 27 + 3));
    const emb = embedPoints(sim.model, pts);
    const out = new Float32Array(pts.length);
    deformEmbedded(emb, sim.mesh.rest, out);
    for (let i = 0; i < pts.length; i++) expect(Math.abs(out[i] - pts[i])).toBeLessThan(1e-7);
    // linear interpolation is exact for affine maps x -> A x + b
    const A = [1.02, 0.05, 0, -0.03, 0.98, 0.01, 0, 0.02, 1.01], bvec = [0.001, -0.002, 0.003];
    const map = (p: ArrayLike<number>, o: number) => [0, 1, 2].map((r) => A[r * 3] * p[o] + A[r * 3 + 1] * p[o + 1] + A[r * 3 + 2] * p[o + 2] + bvec[r]);
    const x = new Float64Array(sim.mesh.rest.length);
    for (let i = 0; i < sim.mesh.nNodes; i++) x.set(map(sim.mesh.rest, i * 3), i * 3);
    deformEmbedded(emb, x, out);
    for (let i = 0; i < pts.length / 3; i++) {
      const e = map(pts, i * 3);
      for (let c = 0; c < 3; c++) expect(Math.abs(out[i * 3 + c] - e[c])).toBeLessThan(1e-6);
    }
  });

  it('subdivision x4s triangles and Taubin smoothing keeps boundary vertices fixed', () => {
    const s = subdivide([0, 0, 0, 1, 0, 0, 0, 1, 0], [0, 1, 2]);
    expect(s.tris.length / 3).toBe(4);
    const sm = taubinSmooth(s.pos, s.tris, 5);
    for (let i = 0; i < s.pos.length; i++) expect(sm[i]).toBeCloseTo(s.pos[i], 12); // all vertices on the boundary here
  });

  it('render meshes track the simulated skin: smooth skin moves with the simulated skin nodes within 0.5 mm after a pose', () => {
    sim.setPose({ jaw: 0.1, landmarks: {}, muscles: { 'frontalis R': 1, 'frontalis L': 1, 'orbicularis oris': 0.8 } });
    sim.step();
    const R = renderMeshes(sim.mesh, sim.model, layerSurfaces(sim.mesh, sim.model.fiber));
    const out = new Float32Array(R.skin.rest.length);
    deformEmbedded(R.skin.emb, sim.x, out);
    // the first 468 render vertices are the original skin nodes (subdivision appends new ones)
    let worst = 0;
    for (let i = 0; i < 468; i++) {
      // compare displacement of render vertex vs its sim node (smoothing moved the rest point slightly)
      for (let c = 0; c < 3; c++) worst = Math.max(worst, Math.abs(out[i * 3 + c] - R.skin.rest[i * 3 + c] - (sim.x[i * 3 + c] - sim.mesh.rest[i * 3 + c])));
    }
    expect(worst).toBeLessThan(0.0005); // measured 0.16 mm
  });
});
