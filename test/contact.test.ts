import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { contactEnergy, contactReport } from '../src/sim/contact';
import { FaceSim, lerpPose, minJerk, NEUTRAL, type Pose } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { SolverCache, WOODBURY_DROP, WoodburyFactor } from '../src/sim/solvers';
import { DEFAULT_VISEMES, makeTimeline, poseAt, textToVisemes, timelineKeys, timelineLength, visemePose } from '../src/sim/visemes';
import { buildTeethWall, teethWallEnergy } from '../src/sim/teethWall';
import { GENERIC_MUSCLES } from '../src/sim/anatomy';
import { LIP_LINES } from '../src/sim/lipLines';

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
    // without collisions and without the lip-rim wire (decision log 35), which on its own
    // already keeps the pucker's lips from crossing by more than ~1 mm
    const off = new FaceSim(obj, { h: 1 / 60, maxIters: 6, collision: false, rimK: 0 });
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

  it('Woodbury with contact-normal columns solves (A + k sum J J^T) y = b (no truncation)', () => {
    const sim = new FaceSim(obj);
    const m = sim.model, cache = new SolverCache(m);
    const w = new Float64Array(m.nt).map((_, e) => 2 * m.mu[e] + m.lambda[e]);
    const ext = new Float64Array(m.n).map((_, i) => m.mass[i] * 3600);
    // three contacts: a node against a rigid surface, a node against a lip triangle (u on the
    // node, -b u on the triangle's vertices), and a second normal on the same node
    const n = Math.SQRT1_2;
    const cols = {
      start: Int32Array.from([0, 1, 5, 6]),
      node: Uint32Array.from([13, 14, 82, 87, 312, 13]),
      w: Float64Array.from([1, 1, -0.2, -0.3, -0.5, 1]),
      dir: Float64Array.from([0, 1, 0, 0, -n, n, n, 0, n]),
    };
    const nodes = Uint32Array.from([13, 14, 82, 87, 312]), k = 2e4;
    const tol = WOODBURY_DROP.tol;
    WOODBURY_DROP.tol = 0;
    const base = cache.laplacian('a', w, ext);
    const wb = new WoodburyFactor(base, nodes, k, m.n, cols);
    WOODBURY_DROP.tol = tol;
    const b = new Float64Array(m.n * 3).map((_, i) => Math.sin(i * 0.37)), y = new Float64Array(b.length), y2 = new Float64Array(b.length);
    wb.solve3(b, y);
    // y = A^-1 (b - k sum_c J_c (J_c . y))
    const r = b.slice();
    for (let c = 0; c < 3; c++) {
      let jy = 0;
      for (let e = cols.start[c]; e < cols.start[c + 1]; e++) for (let q = 0; q < 3; q++) jy += cols.w[e] * cols.dir[c * 3 + q] * y[cols.node[e] * 3 + q];
      for (let e = cols.start[c]; e < cols.start[c + 1]; e++) for (let q = 0; q < 3; q++) r[cols.node[e] * 3 + q] -= k * jy * cols.w[e] * cols.dir[c * 3 + q];
    }
    base.solve3(r, y2);
    let err = 0, mx = 0;
    for (let i = 0; i < b.length; i++) { err = Math.max(err, Math.abs(y[i] - y2[i])); mx = Math.max(mx, Math.abs(y[i])); }
    expect(err / mx).toBeLessThan(1e-9);
  });

  it('teeth wall: no force at rest, gradient matches finite differences behind the teeth', () => {
    const sim = new FaceSim(obj, { mesh: headMesh });
    const tw = buildTeethWall(sim.mesh, skull, 2e4, 5e-4)!;
    expect(tw.nodes.length).toBeGreaterThan(100);
    expect(teethWallEnergy(tw, 0, sim.mesh.rest)).toBe(0);
    const x = Float64Array.from(sim.mesh.rest);
    for (const v of tw.nodes) { x[v * 3 + 2] -= 0.006; x[v * 3 + 1] -= 0.003; }
    const jaw = 0.1, g = new Float64Array(x.length);
    expect(teethWallEnergy(tw, jaw, x, g)).toBeGreaterThan(0);
    let err = 0, mx = 0;
    for (const v of [...tw.nodes].slice(0, 150))
      for (let c = 0; c < 3; c++) {
        const i = v * 3 + c, h = 1e-7, xp = x.slice(), xm = x.slice();
        xp[i] += h; xm[i] -= h;
        const fd = (teethWallEnergy(tw, jaw, xp) - teethWallEnergy(tw, jaw, xm)) / (2 * h);
        err = Math.max(err, Math.abs(fd - g[i])); mx = Math.max(mx, Math.abs(g[i]));
      }
    expect(err / mx).toBeLessThan(1e-4);
  });

  it('setTeeth(false) takes the teeth out of the contact (bone and lips stay); true puts them back', () => {
    const sim = new FaceSim(obj, { mesh: headMesh });
    const teethTris = (c = sim.contact!) => c.pairings.filter((p) => p.surf.rigid).reduce((n, p) => n + p.surf.tris.length, 0);
    const withTeeth = teethTris();
    expect(sim.contact!.wall).toBeDefined();
    sim.setTeeth(false);
    expect(sim.contact!.wall).toBeUndefined();
    expect(sim.contact!.pairings.length).toBe(4); // lips x2, cranium, mandible
    expect(teethTris()).toBeLessThan(withTeeth);
    expect(contactEnergy(sim.contact!, sim.mesh.rest)).toBe(0);
    sim.setTeeth(true);
    expect(sim.contact!.wall).toBeDefined();
    expect(teethTris()).toBe(withTeeth);
  });

  it('V in a word: the lower lip touches the upper incisor edge (decision log 32)', () => {
    const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh: headMesh, muscles: GENERIC_MUSCLES });
    const R = sim.mesh.rest, side = (id: number) => Math.sign(R[id * 3]) || 1;
    let edge = [0, 1, 0];
    for (const p of skull.parts) if (p.kind === 'teeth' && p.bone === 'skull') for (let i = 0; i < p.positions.length; i += 3)
      if (Math.abs(p.positions[i]) < 0.005 && p.positions[i + 1] < edge[1]) edge = [p.positions[i], p.positions[i + 1], p.positions[i + 2]];
    const tips: number[] = [];
    for (const p of skull.parts) if (p.kind === 'teeth' && p.bone === 'skull') for (let i = 0; i < p.positions.length; i += 3)
      if (Math.abs(p.positions[i]) < 0.008 && p.positions[i + 1] < edge[1] + 0.004) tips.push(p.positions[i], p.positions[i + 1], p.positions[i + 2]);
    const S = sim.mesh.nSurf, LOWER_LIP = [...LIP_LINES.innerLow, ...LIP_LINES.lo1];
    const items = makeTimeline(textToVisemes('have a vote', DEFAULT_VISEMES, false), DEFAULT_VISEMES);
    const keys = timelineKeys(items, DEFAULT_VISEMES, side);
    const rest = visemePose(DEFAULT_VISEMES.find((v) => v.name === 'rest')!, side);
    for (let i = 0; i < 60; i++) { sim.setPose(rest); sim.step(); }
    const fKeys = keys.filter((_, i) => items[i].name === 'F');
    expect(fKeys.length).toBe(2);
    let k = 0;
    for (let f = 0; k < fKeys.length; f++) {
      const t = f / 60;
      sim.setPose(poseAt(keys, t, lerpPose)); sim.step();
      if (t + 1e-9 < fKeys[k].t) continue;
      // inner lower-lip midpoint (14) at the upper incisor edge height (log 30 wall: 9-10 mm
      // below it), and the lower lip touching the upper central incisors. Until log 34 the skin
      // rim itself curled under the edge (14 within 1 mm of the tip); with the lip-rim wire
      // (log 35) the rim stays smooth and the lip's inner face touches the incisors (0.8 mm
      // held, the rim 4 mm in front of the tip)
      expect(Math.abs(sim.x[14 * 3 + 1] - edge[1])).toBeLessThan(1.5e-3);
      let near = Infinity;
      for (let L = 0; L <= 3; L++) for (const id of LOWER_LIP) { const v = L * S + id; for (let i = 0; i < tips.length; i += 3) near = Math.min(near, Math.hypot(sim.x[v * 3] - tips[i], sim.x[v * 3 + 1] - tips[i + 1], sim.x[v * 3 + 2] - tips[i + 2])); }
      // limit 1.7 mm (1.5 until log 59): starts that differ by 1e-12 m spread this distance over 1.0-1.55 mm,
      // before and after the faster solver alike, so a limit of 1.5 tested the rounding
      expect(near).toBeLessThan(1.7e-3);
      k++;
    }
  }, 180000);

  it('after a spoken word the lower lip returns to its rest height (no lip hooked behind the teeth)', () => {
    const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh: headMesh, muscles: GENERIC_MUSCLES });
    const R = sim.mesh.rest, side = (id: number) => Math.sign(R[id * 3]) || 1;
    const rest = visemePose(DEFAULT_VISEMES.find((v) => v.name === 'rest')!, side);
    for (let i = 0; i < 60; i++) { sim.setPose(rest); sim.step(); }
    const held = sim.x.slice();
    const items = makeTimeline(textToVisemes('have a vote', DEFAULT_VISEMES, false), DEFAULT_VISEMES);
    const keys = timelineKeys(items, DEFAULT_VISEMES, side), T = timelineLength(items);
    sim.reset();
    for (let i = 0; i < 30; i++) { sim.setPose(rest); sim.step(); }
    for (let f = 0; f / 60 <= T + 0.7; f++) { sim.setPose(poseAt(keys, f / 60, lerpPose)); sim.step(); }
    // inner lower lip at the sides and middle (main before decision log 30: 0.6-3.8 mm low at the
    // sides). Since log 32 the lip may tuck under the upper incisor edge (V) and can stay resting
    // on it after the word: 0.56 / 0.86 mm low at 88 / 178 (log 30 wall: 0.19 / 0.53 mm)
    for (const id of [88, 178, 14, 402, 318]) expect(Math.abs(sim.x[id * 3 + 1] - held[id * 3 + 1])).toBeLessThan(1e-3);
  }, 180000);
});
