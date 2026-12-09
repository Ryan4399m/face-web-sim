// Solver benchmark: same mesh, material, attachments and targets for every method.
// Run: npm run bench   (writes bench/results/latest.json and latest.md)
//
// S1 quasi-static: from rest to a random target pose (seeded), h = Infinity.
//    Metric: compute time until skin RMS error vs a tight Newton reference < 0.1 mm / 0.01 mm.
// S2 dynamic: 0.3 s min-jerk transition at 60 Hz (backward Euler), fixed iteration
//    budget per frame. Metric: mean ms/frame vs RMS/max skin error over the trajectory.

import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { FaceSim, lerpPose, minJerk, NEUTRAL, type Pose } from '../src/sim/faceSim';
import { CONTROL_LANDMARKS } from '../src/sim/landmarks';
import { SolverCache, solveLbfgs, solveNewton, solvePD, solveVBD, type SolveOptions, type SolveResult } from '../src/sim/solvers';
import type { StepState, TetModel } from '../src/sim/model';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');

type Runner = (m: TetModel, st: StepState, x: Float64Array, o: SolveOptions, c: SolverCache) => SolveResult;
const METHODS: Record<string, Runner> = {
  'newton-lap': (m, st, x, o, c) => solveNewton(m, st, x, { ...o, project: false, precond: 'laplacian' }, c),
  'newton-jacobi': (m, st, x, o, c) => solveNewton(m, st, x, { ...o, project: false, precond: 'jacobi' }, c),
  'newton-proj-lap': (m, st, x, o, c) => solveNewton(m, st, x, { ...o, project: true, precond: 'laplacian' }, c),
  'lbfgs-8-mu2lam': (m, st, x, o, c) => solveLbfgs(m, st, x, { ...o, history: 8, h0: 'mu2lam' }, c),
  'lbfgs-8-mu2': (m, st, x, o, c) => solveLbfgs(m, st, x, { ...o, history: 8, h0: 'mu2' }, c),
  vbd: (m, st, x, o) => solveVBD(m, st, x, o),
  'pd (not NH)': (m, st, x, o, c) => solvePD(m, st, x, o, c),
};

function rng(seed: number) {
  let s = seed;
  return () => ((s = (s * 16807) % 2147483647) / 2147483647);
}
function randomPose(seed: number): Pose {
  const r = rng(seed);
  const lm: Pose['landmarks'] = {};
  const chosen = CONTROL_LANDMARKS.filter(() => r() < 0.35);
  if (chosen.length === 0) chosen.push(CONTROL_LANDMARKS[0]);
  for (const c of chosen) lm[c.id] = [(r() * 2 - 1) * 0.008, (r() * 2 - 1) * 0.008, (r() * 2 - 1) * 0.004];
  return { jaw: r() * 0.25, landmarks: lm };
}

function skinErr(sim: FaceSim, x: Float64Array, ref: Float64Array): { rms: number; max: number } {
  let s = 0, mx = 0;
  const n = sim.mesh.nSurf;
  for (let i = 0; i < n; i++) {
    const d = Math.hypot(x[i * 3] - ref[i * 3], x[i * 3 + 1] - ref[i * 3 + 1], x[i * 3 + 2] - ref[i * 3 + 2]);
    s += d * d;
    mx = Math.max(mx, d);
  }
  return { rms: Math.sqrt(s / n) * 1e3, max: mx * 1e3 }; // mm
}

function reference(m: TetModel, st: StepState, x0: Float64Array, c: SolverCache): Float64Array {
  const x = x0.slice();
  const r = solveNewton(m, st, x, { maxIters: 100, gradTol: 1e-9, project: true, precond: 'laplacian', maxCG: 2000 }, c);
  if (!r.converged && r.gradInf > 1e-7) console.warn('reference not fully converged', r.gradInf);
  return x;
}

// ------------------------------------------------------------------ S1
interface S1Row { method: string; seed: number; t01: number | null; t001: number | null; finalRms: number; ms: number }
function runS1(seeds: number[]): S1Row[] {
  const rows: S1Row[] = [];
  for (const seed of seeds) {
    const sim = new FaceSim(obj, { h: Infinity, boneMode: 'penalty' });
    sim.setPose(randomPose(seed));
    const st = sim.stepState();
    const cache = new SolverCache(sim.model);
    const ref = reference(sim.model, st, sim.mesh.rest, cache);
    for (const [name, run] of Object.entries(METHODS)) {
      // warm the factor cache so one-off factorisation cost is reported separately
      const warm = sim.mesh.rest.slice();
      run(sim.model, st, warm, { maxIters: 1, gradTol: 0 }, cache);
      const x = sim.mesh.rest.slice();
      let t01: number | null = null, t001: number | null = null;
      const res = run(sim.model, st, x, {
        maxIters: name.startsWith('newton') ? 60 : 3000,
        gradTol: 1e-8,
        timeBudgetMs: 4000,
        onIter: (xx, _i, ms) => {
          const e = skinErr(sim, xx, ref).rms;
          if (t01 === null && e < 0.1) t01 = ms;
          if (t001 === null && e < 0.01) t001 = ms;
        },
      }, cache);
      rows.push({ method: name, seed, t01, t001, finalRms: skinErr(sim, x, ref).rms, ms: res.computeMs });
    }
    console.log('S1 seed', seed, 'done');
  }
  return rows;
}

// ------------------------------------------------------------------ S2
interface S2Row { method: string; iters: number; msPerFrame: number; rms: number; max: number }
function runS2(): S2Row[] {
  const target: Pose = { jaw: 0.2, landmarks: { 61: [-0.006, 0.007, -0.003], 291: [0.006, 0.007, -0.003], 0: [0, 0.002, 0.002], 17: [0, -0.002, 0.002] } };
  const frames = 24; // 0.4 s at 60 Hz (0.3 s transition + settle)
  const poseAt = (f: number) => lerpPose(NEUTRAL, target, minJerk((f * (1 / 60)) / 0.3));
  // reference trajectory
  const refSim = new FaceSim(obj, { h: 1 / 60, boneMode: 'penalty' });
  const cache = new SolverCache(refSim.model);
  const refTraj: Float64Array[] = [];
  const states: StepState[] = [];
  for (let f = 1; f <= frames; f++) {
    refSim.setPose(poseAt(f));
    const st = refSim.stepState();
    const x = reference(refSim.model, st, refSim.x, cache);
    for (let i = 0; i < x.length; i++) refSim.v[i] = (x[i] - refSim.x[i]) * 60;
    refSim.x.set(x);
    refTraj.push(x.slice());
    states.push(st);
  }
  const budgets: Record<string, number[]> = {
    'newton-lap': [1, 2, 3, 5],
    'newton-jacobi': [1, 2, 3, 5],
    'newton-proj-lap': [1, 2, 3],
    'lbfgs-8-mu2lam': [3, 5, 10, 20],
    'lbfgs-8-mu2': [3, 5, 10, 20],
    vbd: [5, 10, 20, 40],
    'pd (not NH)': [5, 10, 20, 40],
  };
  const rows: S2Row[] = [];
  for (const [name, run] of Object.entries(METHODS)) {
    for (const iters of budgets[name]) {
      const sim = new FaceSim(obj, { h: 1 / 60, boneMode: 'penalty' });
      // warm factors
      sim.setPose(poseAt(1));
      run(sim.model, sim.stepState(), sim.x.slice(), { maxIters: 1, gradTol: 0 }, cache);
      let ms = 0, s2 = 0, mx = 0, cnt = 0;
      for (let f = 1; f <= frames; f++) {
        sim.setPose(poseAt(f));
        const st = sim.stepState();
        const x = sim.x.slice();
        const r = run(sim.model, st, x, { maxIters: iters, gradTol: 1e-7 }, cache);
        ms += r.computeMs;
        for (let i = 0; i < x.length; i++) sim.v[i] = (x[i] - sim.x[i]) * 60;
        sim.x.set(x);
        const e = skinErr(sim, x, refTraj[f - 1]);
        s2 += e.rms * e.rms; cnt++;
        mx = Math.max(mx, e.max);
      }
      rows.push({ method: name, iters, msPerFrame: ms / frames, rms: Math.sqrt(s2 / cnt), max: mx });
      console.log('S2', name, iters, (ms / frames).toFixed(1), 'ms/frame');
    }
  }
  return rows;
}

const seeds = [11, 23, 37, 51, 89];
const t0 = performance.now();
const sim0 = new FaceSim(obj, { h: 1 / 60, boneMode: 'penalty' });
const c0 = new SolverCache(sim0.model);
const tf = performance.now();
c0.laplacian('probe', new Float64Array(sim0.model.nt).fill(1e4), new Float64Array(sim0.model.n).fill(1));
const factorMs = performance.now() - tf;
const s1 = runS1(seeds);
const s2 = runS2();
mkdirSync(new URL('./results/', import.meta.url), { recursive: true });
const meta = {
  date: new Date().toISOString(),
  node: process.version,
  nodes: sim0.mesh.nNodes,
  tets: sim0.model.nt,
  factorMs,
  totalMinutes: (performance.now() - t0) / 60000,
};
writeFileSync(new URL('./results/latest.json', import.meta.url), JSON.stringify({ meta, s1, s2 }, null, 1));

// ---- markdown summary
const med = (a: (number | null)[]) => {
  if (a.some((v) => v === null)) return null;
  const b = (a as number[]).slice().sort((p, q) => p - q);
  return b[Math.floor(b.length / 2)];
};
let md = `# Solver benchmark\n\n${meta.date}, Node ${meta.node}, ${meta.nodes} nodes / ${meta.tets} tets, one-off envelope Cholesky factor ${factorMs.toFixed(0)} ms.\n\n`;
md += `## S1 quasi-static, ${seeds.length} random target poses (median compute ms to reach skin RMS error)\n\n| method | < 0.1 mm | < 0.01 mm | worst final RMS (mm) |\n|---|---|---|---|\n`;
for (const name of Object.keys(METHODS)) {
  const r = s1.filter((x) => x.method === name);
  const f = (v: number | null) => (v === null ? 'not reached' : v.toFixed(0));
  md += `| ${name} | ${f(med(r.map((x) => x.t01)))} | ${f(med(r.map((x) => x.t001)))} | ${Math.max(...r.map((x) => x.finalRms)).toFixed(4)} |\n`;
}
md += `\n## S2 dynamic 60 Hz, 0.3 s min-jerk transition (24 frames)\n\n| method | iters/frame | ms/frame | RMS err (mm) | max err (mm) |\n|---|---|---|---|---|\n`;
for (const r of s2) md += `| ${r.method} | ${r.iters} | ${r.msPerFrame.toFixed(1)} | ${r.rms.toFixed(4)} | ${r.max.toFixed(4)} |\n`;
writeFileSync(new URL('./results/latest.md', import.meta.url), md);
console.log(md);
