// The solver comparison of bench.ts and xpbd.ts again on the current model (decision log 54): muscles-only face (34 muscles,
// 8 / 20 kPa, nu 0.49), lip and bone contact, skin bending, bones held exactly, relaxed shape with closed lips, no teeth, no rim wire.
// Activations and jaw angles are recorded once from the app's own drive and replayed, so every solver gets the same problem.
//   speech      "my papa wants to move the boat" at 60 Hz (P, B and M: the lips touch)
//   smile       0.3 s from rest to lab pose AU 12+25, then settling (24 frames)
//   static      five held poses, quasi-static from the relaxed shape
// Reference per frame: Newton to |grad| < 1e-6 N, along its own trajectory. Errors: skin nodes. 'fine' = 20 implicit steps per frame.
// Run (nothing else on the machine during `run`):  PART=ref npx tsx bench/solver-current.ts; PART=fine ... ; PART=run ... ; PART=static ...
// CACHE = folder for the trajectories (default /tmp/solver-current). Writes bench/results/solver-current-{motion,static}.json.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { driveSim } from './lib/driveSim';
import { lerpPose, minJerk, type Pose } from '../src/sim/faceSim';
import { bendingPairs } from '../src/sim/bending';
import { contactPreconditioner, contactReport } from '../src/sim/contact';
import { defGrad, energy, tetAt, tetCount, type StepState } from '../src/sim/model';
import { LAB_POSES, labPose } from '../src/sim/labPoses';
import { SolverCache, solveLbfgs, solveNewton, solveVBD, type SolveOptions, type SolveResult } from '../src/sim/solvers';
import { stepXPBD } from '../src/sim/xpbd';
import { coarticulate, MEASURED_VISEMES as MV, parseDictionary, speechSegments, speechTimeline, textToSounds } from '../src/sim/speech';
import { DEFAULT_VISEMES, visemePose } from '../src/sim/visemes';
import { pack } from '../tools/pack-cmudict.mjs';

const DIR = process.env.CACHE ?? '/tmp/solver-current', part = process.env.PART ?? 'run', SUB = 20;
mkdirSync(DIR, { recursive: true });
const s = driveSim('muscles'), { sim, sideOf } = s, m = sim.model, n3 = m.n * 3, S = sim.mesh.nSurf;
const cache = new SolverCache(m, bendingPairs(sim.bend!, sim.stressFree)), rest = visemePose(DEFAULT_VISEMES[0], sideOf);
const poseOf = (name: string): Pose => { const v = MV.find((q) => q.name === name); if (v) return visemePose(v, sideOf); return labPose(LAB_POSES.find((q) => q.name === name)!, DEFAULT_VISEMES, sideOf); };
const err = (a: Float64Array, b: Float64Array) => { let q = 0, mx = 0; for (let i = 0; i < S; i++) { const d = Math.hypot(a[i * 3] - b[i * 3], a[i * 3 + 1] - b[i * 3 + 1], a[i * 3 + 2] - b[i * 3 + 2]); q += d * d; mx = Math.max(mx, d); } return { rms: Math.sqrt(q / S) * 1e3, max: mx * 1e3 }; };
const inverted = (x: Float64Array) => { const F = new Float64Array(9); let n = 0; for (let q = 0, k = tetCount(m); q < k; q++) { defGrad(m, x, tetAt(m, q), F); if (F[0] * (F[4] * F[8] - F[5] * F[7]) - F[1] * (F[3] * F[8] - F[5] * F[6]) + F[2] * (F[3] * F[7] - F[4] * F[6]) <= 0) n++; } return n; };
const save = (f: string, a: Float64Array[]) => { const o = new Float64Array(a.length * n3); a.forEach((x, i) => o.set(x, i * n3)); writeFileSync(`${DIR}/${f}.bin`, Buffer.from(o.buffer)); };
const load = (f: string) => { const b = readFileSync(`${DIR}/${f}.bin`), o = new Float64Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); return Array.from({ length: o.length / n3 }, (_, i) => o.slice(i * n3, (i + 1) * n3)); };

/** the drive's poses for a motion, and the state it starts from (settled at the first goal) */
interface Motion { name: string; poses: Pose[]; x0: number[]; v0: number[]; pose0: Pose }
function record(name: string, goal: (t: number) => Pose, frames: number): Motion {
  s.reset();
  let last: Pose = goal(0);
  const one = (p: Pose) => { last = { jaw: p.jaw, landmarks: {}, muscles: s.frame(p) }; return last; };
  for (let i = 0; i < 60; i++) one(goal(0));
  const pose0 = last, x0 = [...sim.x], v0 = [...sim.v];
  return { name, x0, v0, pose0, poses: Array.from({ length: frames }, (_, i) => one(goal((i + 1) / 60))) };
}
function motions(): Motion[] {
  const f = `${DIR}/motions.json`;
  if (existsSync(f)) return JSON.parse(readFileSync(f, 'utf8'));
  const items = speechTimeline(textToSounds('my papa wants to move the boat', MV, false, parseDictionary(pack())).sounds, MV), len = items.reduce((a, b) => a + b.duration, 0);
  const smile = poseOf('AU 12+25'), from = { ...rest, landmarks: Object.fromEntries(Object.keys(smile.landmarks).map((id) => [id, rest.landmarks[+id] ?? [0, 0, 0]])) as Pose['landmarks'] };
  const r = [record('speech', coarticulate(speechSegments(items, MV, sideOf)), Math.ceil(len * 60)), record('smile', (t) => lerpPose(from, smile, minJerk(t / 0.3)), 24)];
  writeFileSync(f, JSON.stringify(r));
  return r;
}
const start = (q: Motion) => { s.reset(); sim.setPose(q.pose0); sim.x.set(q.x0); sim.v.set(q.v0); };
const TIGHT = { gradTol: 1e-6, maxIters: 200, project: false, precond: 'jacobi' as const, maxCG: 1000 };
const advance = (x: Float64Array, h = 1 / 60) => { for (let i = 0; i < n3; i++) sim.v[i] = (x[i] - sim.x[i]) / h; sim.x.set(x); };

type Step = (st: StepState, x: Float64Array) => { ms: number; v?: Float64Array };
const via = (f: (st: StepState, x: Float64Array) => SolveResult): Step => (st, x) => ({ ms: f(st, x).computeMs });
const newton = (k: number, project: boolean, precond: 'laplacian' | 'jacobi') => via((st, x) => solveNewton(m, st, x, { maxIters: k, gradTol: 1e-7, project, precond }, cache));
const lbfgs = (k: number, h0: 'mu2lam' | 'mu2') => via((st, x) => solveLbfgs(m, st, x, { maxIters: k, gradTol: 1e-7, history: 8, h0 }, cache));
const vbd = (k: number) => via((st, x) => solveVBD(m, st, x, { maxIters: k, gradTol: 1e-7 }));
// XPBD keeps the velocity of its last substep, as the method is meant to be run
const xpbd = (substeps: number, iters: number): Step => (st, x) => { const r = stepXPBD(m, st, x.slice(), sim.v, x, { substeps, iters }); return { ms: r.computeMs, v: r.v }; };
const METHODS: [string, string, Step][] = [
  ...[3, 6, 10, 20].map((k): [string, string, Step] => ['L-BFGS 2mu+lambda', `${k}`, lbfgs(k, 'mu2lam')]),
  ...[3, 6, 10, 20].map((k): [string, string, Step] => ['L-BFGS 2mu', `${k}`, lbfgs(k, 'mu2')]),
  ...[1, 2, 3, 5].map((k): [string, string, Step] => ['Newton, Laplacian', `${k}`, newton(k, false, 'laplacian')]),
  ...[1, 2, 3, 5].map((k): [string, string, Step] => ['Newton, block-Jacobi', `${k}`, newton(k, false, 'jacobi')]),
  ...[1, 2, 3].map((k): [string, string, Step] => ['Projected Newton, Laplacian', `${k}`, newton(k, true, 'laplacian')]),
  ...[5, 10, 20, 40].map((k): [string, string, Step] => ['Vertex block descent', `${k}`, vbd(k)]),
  ...([[5, 1], [10, 1], [20, 1], [20, 5]] as const).map(([a, b]): [string, string, Step] => ['XPBD', `${a}x${b}`, xpbd(a, b)]),
];

if (part === 'ref' || part === 'fine') {
  for (const q of motions()) {
    if (process.env.ONLY && q.name !== process.env.ONLY) continue;
    start(q);
    const traj: Float64Array[] = []; let worst = 0;
    q.poses.forEach((p, f) => {
      sim.setPose(p);
      if (part === 'ref') {
        const x = sim.x.slice(), r = solveNewton(m, sim.stepState(), x, TIGHT, cache);
        worst = Math.max(worst, r.gradInf); advance(x);
      } else for (let k = 0; k < SUB; k++) {
        const h = 1 / 60 / SUB, x = sim.x.slice(), xt = x.map((v, i) => v + h * sim.v[i]);
        // small steps are mass-dominated and well conditioned: L-BFGS gets to the same tolerance much sooner than Newton
        const st = { ...sim.stepState(), h, xt };
        let r = solveLbfgs(m, st, x, { maxIters: 300, gradTol: 1e-5, history: 8, h0: 'mu2lam' }, cache);
        if (!r.converged) r = solveNewton(m, st, x, { ...TIGHT, gradTol: 1e-5 }, cache);
        worst = Math.max(worst, r.gradInf); advance(x, h);
      }
      traj.push(sim.x.slice());
      if (f % 2 === 0) console.log(part, q.name, f, 'worst |g|', worst.toExponential(1));
    });
    save(`${part}-${q.name}`, traj);
    console.log(part, q.name, 'done, worst |g|', worst.toExponential(1));
  }
} else if (part === 'run') {
  const out: object[] = [], info: object[] = [];
  for (const q of motions()) {
    const ref = load(`ref-${q.name}`), fine = existsSync(`${DIR}/fine-${q.name}.bin`) ? load(`fine-${q.name}`) : undefined;
    const x0 = Float64Array.from(q.x0);
    let touching = 0; start(q);
    q.poses.forEach((p, f) => { sim.setPose(p); if (contactReport(sim.contact!, ref[f]).active) touching++; });
    info.push({ motion: q.name, frames: q.poses.length, framesInContact: touching, peakSkinMotionMm: Math.max(...ref.map((x) => err(x, x0).max)), invertedMax: Math.max(...ref.map(inverted)), refVsFineRms: fine && Math.sqrt(ref.reduce((a, x, f) => a + err(x, fine[f]).rms ** 2, 0) / ref.length) });
    console.log(info.at(-1));
    for (const [method, iters, run] of METHODS) {
      start(q); sim.setPose(q.poses[0]);
      for (let w = 0; w < 3; w++) run(sim.stepState(), sim.x.slice()); // factor and JIT warm-up
      start(q);
      let ms = 0, e2 = 0, f2 = 0, mx = 0; const all: number[] = [];
      q.poses.forEach((p, f) => {
        sim.setPose(p);
        // building the step (contact search for the initial Hessian) is part of the cost
        const t0 = performance.now(), st = sim.stepState(), prep = performance.now() - t0;
        const x = sim.x.slice(), r = run(st, x);
        ms += r.ms + prep; all.push(r.ms + prep);
        advance(x); if (r.v) sim.v.set(r.v);
        const e = err(x, ref[f]); e2 += e.rms ** 2; mx = Math.max(mx, e.max);
        if (fine) f2 += err(x, fine[f]).rms ** 2;
      });
      const N = q.poses.length; all.sort((a, b) => a - b);
      out.push({ motion: q.name, method, iters, ms: ms / N, msMedian: all[N >> 1], rms: Math.sqrt(e2 / N), max: mx, rmsFine: fine && Math.sqrt(f2 / N), inverted: inverted(sim.x) });
      console.log(JSON.stringify(out.at(-1)));
    }
  }
  writeFileSync(new URL('./results/solver-current-motion.json', import.meta.url), JSON.stringify({ meta: { date: new Date().toISOString(), node: process.version, nodes: m.n, free: m.n - sim.mesh.bone.filter((b) => b !== 0).length, tets: m.nt, activeTets: tetCount(m) }, info, rows: out }, null, 1));
} else {
  // ---- static
  const LIMIT = 20000, out: object[] = [];
  type Run = (st: StepState, x: Float64Array, o: SolveOptions) => SolveResult;
  const c = sim.contact!, cont: Run = (st, x, o) => {
    // the app's static mode: implicit steps of 1/30 s without velocity until nothing moves more than 0.05 mm, then the plain solve
    let t = 0, r!: SolveResult;
    const go = (q: StepState, k: number) => { const t0 = t; r = solveLbfgs(m, q, x, { ...o, maxIters: k, timeBudgetMs: LIMIT - t, onIter: (y, i, ms) => { t = t0 + ms; o.onIter?.(y, i, t); }, history: 8, h0: 'mu2lam' }, cache); };
    for (let k = 0; k < 200 && t < LIMIT; k++) {
      const xk = x.slice();
      go({ ...st, h: 1 / 30, xt: xk, contactPre: contactPreconditioner(c, xk, 1, 0.001, 'normal'), contactPreAt: undefined }, 20);
      let mv = 0; for (let i = 0; i < n3; i++) mv = Math.max(mv, Math.abs(x[i] - xk[i]));
      if (mv < 5e-5) break;
    }
    if (t < LIMIT) go(st, 1e5);
    return { ...r, computeMs: t };
  };
  const RUNS: [string, Run][] = [
    ['Newton, Laplacian', (st, x, o) => solveNewton(m, st, x, { ...o, project: false, precond: 'laplacian' }, cache)],
    ['Newton, block-Jacobi', (st, x, o) => solveNewton(m, st, x, { ...o, project: false, precond: 'jacobi' }, cache)],
    ['Projected Newton, Laplacian', (st, x, o) => solveNewton(m, st, x, { ...o, project: true, precond: 'laplacian' }, cache)],
    ['L-BFGS 2mu+lambda', (st, x, o) => solveLbfgs(m, st, x, { ...o, history: 8, h0: 'mu2lam' }, cache)],
    ['L-BFGS 2mu', (st, x, o) => solveLbfgs(m, st, x, { ...o, history: 8, h0: 'mu2' }, cache)],
    ['L-BFGS, continuation (app)', cont],
    ['Vertex block descent', (st, x, o) => solveVBD(m, st, x, o)],
  ];
  for (const name of (process.env.POSES ?? 'M,AA,UW,AU 12+25,AU 22').split(',')) {
    const p = poseOf(name);
    s.reset(); let act: Record<string, number> = {};
    for (let f = 1; f <= 60; f++) act = s.frame(p);
    const target: Pose = { jaw: p.jaw, landmarks: {}, muscles: act }, app = sim.x.slice();
    sim.reset(); sim.setPose(target);
    sim.opts.h = Infinity; const st = sim.stepState(); sim.opts.h = 1 / 60;
    const x0 = sim.x.slice(), sols: [string, Float64Array, SolveResult][] = [], tr: Record<string, [number, Float64Array][]> = {};
    for (const [method, run] of RUNS) {
      run({ ...st }, x0.slice(), { maxIters: 1, gradTol: 0 });
      const x = x0.slice(), t: [number, Float64Array][] = (tr[method] = []);
      let next = 0;
      const r = run({ ...st }, x, { maxIters: 1e5, gradTol: 1e-7, timeBudgetMs: LIMIT, onIter: (y, _i, ms) => { if (ms >= next) { t.push([ms, Float64Array.from(y.subarray(0, S * 3))]); next = ms * 1.02; } } });
      sols.push([method, x, r]);
    }
    // reference: continue the lowest-energy solution to a tight tolerance
    const E = sols.map(([, x]) => energy(m, { ...st }, x)), b = E.indexOf(Math.min(...E)), ref = sols[b][1].slice();
    const rr = solveNewton(m, { ...st }, ref, { ...TIGHT, gradTol: 1e-8, timeBudgetMs: 120000 }, cache);
    const rep = contactReport(c, ref);
    console.log(name, 'reference from', sols[b][0], '|g|', rr.gradInf.toExponential(1), 'moved from start', err(x0, ref), 'app frame loop vs static', err(app, ref), 'contacts', rep.active, 'inverted', inverted(ref));
    sols.forEach(([method, x, r], i) => {
      const hit = (tol: number) => tr[method].find(([, y]) => err(y, ref).rms < tol)?.[0] ?? null;
      const row = { pose: name, method, t01: hit(0.1), t001: hit(0.01), finalRms: err(x, ref).rms, finalMax: err(x, ref).max, ms: r.computeMs, iters: r.iters, gradInf: r.gradInf, dE: E[i] - energy(m, { ...st }, ref), contacts: rep.active };
      out.push(row); console.log(JSON.stringify(row));
    });
  }
  writeFileSync(new URL('./results/solver-current-static.json', import.meta.url), JSON.stringify({ meta: { date: new Date().toISOString(), node: process.version, limitMs: LIMIT }, rows: out }, null, 1));
}
