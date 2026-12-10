import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { contactEnergy, contactReport } from '../src/sim/contact';
import { FaceSim, lerpPose, minJerk, NEUTRAL, type Pose } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { SolverCache, WOODBURY_DROP, WoodburyFactor } from '../src/sim/solvers';
import { DEFAULT_VISEMES, visemePose } from '../src/sim/visemes';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const headMesh = { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' as const }, skull };
const PUCKER: Pose = { jaw: 0, landmarks: {}, muscles: { 'orbicularis oris': 0.8 } };
const sideOf = (id: number) => (id === 61 ? -1 : id === 291 ? 1 : 0);
const viseme = (n: string) => visemePose(DEFAULT_VISEMES.find((v) => v.name === n)!, sideOf);

/** 40 frames at 60 Hz, minimum-jerk transition over 0.4 s; worst contact numbers seen */
function animate(sim: FaceSim, pose: Pose, probe = sim.contact!) {
  let lipMin = Infinity, boneMin = Infinity, touching = 0, gap = Infinity;
  for (let f = 1; f <= 40; f++) {
    sim.setPose(lerpPose(NEUTRAL, pose, minJerk(f / 60 / 0.4)));
    sim.step();
    const r = contactReport(probe, sim.x);
    lipMin = Math.min(lipMin, r.lipMin); boneMin = Math.min(boneMin, r.boneMin); touching = Math.max(touching, r.touching);
    gap = Math.min(gap, sim.x[13 * 3 + 1] - sim.x[14 * 3 + 1]); // inner-lip midpoints, upper minus lower
  }
  return { lipMin, boneMin, touching, gap };
}

describe('collisions', () => {
  it('carry no force at rest (face mask and full head with teeth)', () => {
    for (const mesh of [undefined, headMesh]) {
      const sim = new FaceSim(obj, mesh ? { mesh } : {});
      expect(sim.contact!.pairings.length).toBe(mesh ? 4 : 2);
      expect(contactEnergy(sim.contact!, sim.mesh.rest)).toBe(0);
    }
  });

  it('gradient matches central finite differences in contact', () => {
    const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6 });
    animate(sim, PUCKER);
    const c = sim.contact!, x = Float64Array.from(sim.x), g = new Float64Array(x.length);
    expect(contactEnergy(c, x, g)).toBeGreaterThan(0);
    let checked = 0;
    for (let i = 0; i < x.length && checked < 12; i++) {
      if (Math.abs(g[i]) < 1e-3 * Math.max(...g.map(Math.abs))) continue;
      const h = 1e-8, xp = x.slice(), xm = x.slice();
      xp[i] += h; xm[i] -= h;
      const fd = (contactEnergy(c, xp) - contactEnergy(c, xm)) / (2 * h);
      expect(Math.abs(fd - g[i])).toBeLessThan(1e-4 * Math.abs(g[i]) + 1e-9);
      checked++;
    }
    expect(checked).toBe(12);
  });

  it('keep the lips from passing through each other in a pucker (they do without)', () => {
    const off = new FaceSim(obj, { h: 1 / 60, maxIters: 6, collision: false });
    expect(animate(off, PUCKER, new FaceSim(obj).contact!).gap).toBeLessThan(-0.002); // crossed by > 2 mm
    const on = animate(new FaceSim(obj, { h: 1 / 60, maxIters: 6 }), PUCKER);
    expect(on.gap).toBeGreaterThan(0);
    expect(on.lipMin).toBeGreaterThan(2e-4); // margin 0.5 mm, overlap into it < 0.3 mm
    expect(on.touching).toBe(0);
  });

  it('keep lip tissue off the teeth and bone in F (lower lip tucked) and AA (jaw open)', () => {
    for (const n of ['F', 'AA']) {
      const r = animate(new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh: headMesh }), viseme(n));
      // never reaches the bone; with landmarks on the muscle (section 19) one deep lip
      // node in AA comes within 0.02 mm of the lower incisors (penalty overlap). With the jaw
      // warm start and closed-rest tables (section 27) the closest deep lip node in AA rests
      // on the lower incisors (0.7 um; 4.8 um without the warm start; was 12 um): penalty
      // contact, so the bar is that it never passes through (distance stays positive)
      expect(r.boneMin).toBeGreaterThan(0);
      expect(r.touching).toBeLessThanOrEqual(2);
    }
  }, 30000);

  it('quasi-static pucker converges (Newton) with the lips apart', () => {
    // skin bending off: this test is about contact convergence. With bending the solve takes
    // ~60 s in one synchronous call, which starves vitest's worker RPC ("Timeout calling
    // onTaskUpdate") on the CI runner (decision log 25). Poisson 0.45 for the same reason: at
    // the default 0.49 (section 26) Newton needs ~47 s here
    const s = new FaceSim(obj, { h: Infinity, solver: 'newton', maxIters: 300, gradTol: 1e-7, skinBending: 0, material: { youngs: 15e3, poisson: 0.45, density: 1050 }, skinMaterial: { youngs: 50e3, poisson: 0.45, density: 1100 } });
    s.setPose(PUCKER);
    expect(s.step().converged).toBe(true);
    expect(s.x[13 * 3 + 1] - s.x[14 * 3 + 1]).toBeGreaterThan(0);
    expect(contactReport(s.contact!, s.x).lipMin).toBeGreaterThan(2e-4);
  }, 60000);

  it('Woodbury contact preconditioner equals a refactorised matrix (no truncation)', () => {
    const sim = new FaceSim(obj);
    const m = sim.model, cache = new SolverCache(m);
    const w = new Float64Array(m.nt).map((_, e) => 2 * m.mu[e] + m.lambda[e]);
    const ext = new Float64Array(m.n).map((_, i) => m.mass[i] * 3600);
    const nodes = Uint32Array.from([13, 14, 82, 87, 312, 317, 500, 900]), k = 2e4;
    const ext2 = ext.slice();
    for (const v of nodes) ext2[v] += k;
    const tol = WOODBURY_DROP.tol;
    WOODBURY_DROP.tol = 0;
    const wb = new WoodburyFactor(cache.laplacian('a', w, ext), nodes, k, m.n);
    WOODBURY_DROP.tol = tol;
    const direct = cache.laplacian('b', w, ext2);
    const b = new Float64Array(m.n * 3).map((_, i) => Math.sin(i * 0.37)), x1 = new Float64Array(b.length), x2 = new Float64Array(b.length);
    wb.solve3(b, x1); direct.solve3(b, x2);
    let err = 0, mx = 0;
    for (let i = 0; i < b.length; i++) { err = Math.max(err, Math.abs(x1[i] - x2[i])); mx = Math.max(mx, Math.abs(x2[i])); }
    expect(err / mx).toBeLessThan(1e-9);
  });
});
