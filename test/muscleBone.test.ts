import { describe, expect, it } from 'vitest';
import { driveSim } from '../bench/lib/driveSim';
import { rayHit } from '../src/sim/faceMesh';
import { ribbonPositions } from '../src/sim/anatomy';
import { setDrive } from '../src/sim/muscleTargets';

describe('muscles lie on the skull, in the face (decision log 55)', () => {
  const sim = driveSim('muscles').sim, { mesh } = sim, r = mesh.rest, fb = sim.model.fiber!;
  setDrive('springs');
  const centroid = (e: number) => [0, 1, 2].map((c) => [0, 1, 2, 3].reduce((a, q) => a + r[mesh.tets[e * 4 + q] * 3 + c] / 4, 0));
  const tetsOf = (m: number) => Array.from({ length: mesh.tets.length / 4 }, (_, e) => e).filter((e) => fb.muscle[e] === m || fb.muscle2![e] === m);

  it('no muscle on the back of the head, simulated or drawn', () => {
    for (let e = 0; e < fb.muscle.length; e++) if (fb.muscle[e] >= 0) expect(centroid(e)[2]).toBeGreaterThan(-0.03);
    for (const rb of fb.ribbons!) { const p = ribbonPositions(mesh, rb); for (let i = 2; i < p.length; i += 3) expect(p[i]).toBeGreaterThan(-0.03); }
  });
  it('the forehead muscles are outside the frontal bone', () => {
    const tris: number[] = [];
    for (const p of sim.opts.mesh.skull!.parts) if (p.kind === 'bone' && p.bone === 'skull') for (const i of p.indices) tris.push(p.positions[i * 3], p.positions[i * 3 + 1], p.positions[i * 3 + 2]);
    fb.names.forEach((n, m) => {
      if (!/frontalis|corrugator/.test(n)) return;
      // no bone between the muscle and the skin: a ray straight outward from it is free
      for (const e of tetsOf(m)) { const c = centroid(e), d = [c[0], 0, c[2] + 0.02], l = Math.hypot(...d); expect(rayHit(tris, c[0], c[1], c[2], d[0] / l, 0, d[2] / l, 0.02)).toBeUndefined(); }
    });
  });
  it('the mouth ring ends beside the mouth corner', () => {
    fb.names.forEach((n, m) => { if (n.startsWith('orbicularis oris')) for (const e of tetsOf(m)) expect(Math.abs(centroid(e)[0])).toBeLessThan(0.0385); });
  });
  it('the mouth ring is one sheet from the lip edge to its outer border (decision log 61)', () => {
    const y0 = -4.27, oris = (m: number) => m >= 0 && fb.names[m].startsWith('orbicularis oris');
    for (let e = 0; e < fb.muscle.length; e++) {
      const T = mesh.skinTris, f = mesh.tetTri[e] * 3, l = mesh.tetLayer[e];
      if ((l !== 1 && l !== 2) || [0, 1, 2].some((k) => T[f + k] >= mesh.nFace!)) continue;
      const [x, y] = [0, 1].map((c) => [0, 1, 2].reduce((a, k) => a + (r[T[f + k] * 3 + c] * 100) / 3, 0));
      if (Math.hypot(x / 3.3, (y - y0) / 2.6) < 1) expect(oris(fb.muscle[e]) || oris(fb.muscle2![e])).toBe(true);
    }
    // drawn: the outer part begins 1-4 mm inside the edge of the inner part, so no crack shows
    const edge = (n: string, v: number) => { const rb = fb.ribbons![fb.names.indexOf(`orbicularis oris ${n}`)], p = ribbonPositions(mesh, rb), q = Array.from({ length: p.length / 3 }, (_, i) => i).find((i) => rb.uv[i * 2 + 1] === v && rb.uv[i * 2] === 0.5)!; return Math.abs(p[q * 3 + 1] * 100 - y0); };
    for (const h of ['upper', 'lower']) { const d = edge(`${h} marginal`, 1) - edge(`${h} peripheral`, 0); expect(d).toBeGreaterThan(0.1); expect(d).toBeLessThan(0.4); }
  });
});
