// How to model many separate muscles and bones without losing speed.
// Run: npx tsx bench/multibody.ts   (writes bench/results/multibody.md + multibody.json)
//
// Experiments (all on the generic MediaPipe face, L-BFGS, single thread, SI units):
//  A  cost vs number of muscles when muscles are per-tet labels in one shared mesh
//  B  Ziva-style separate tissue meshes glued by node-node springs vs one conforming mesh
//  C  bones as penalty springs (current) vs hard constraints (Dirichlet elimination)
//  D  where the time goes in one frame (profile)
//  E  reduced / data-driven trials for the lab's few controls (5 lab muscles + jaw):
//     E1 linear map controls -> displacement (zero solve), E2 subspace (POD) solve,
//     E3 full solve warm-started from E1
import { readFileSync, writeFileSync } from 'node:fs';
import { FaceSim, lerpPose, minJerk, NEUTRAL, type Pose } from '../src/sim/faceSim';
import { GENERIC_MUSCLES, LAB_MUSCLES } from '../src/sim/anatomy';
import { BONE_FREE } from '../src/sim/faceMesh';
import { buildTetModel, energy, externalDiag, gradient, type Attachments, type Pairs, type StepState, type TetModel } from '../src/sim/model';
import { SolverCache, solveLbfgs } from '../src/sim/solvers';
import { allElementHessians, hessVec } from '../src/sim/hessian';
import { EnvelopeLDL, nodeGraph, weightedLaplacian } from '../src/sim/linalg';

/** MB_SECTIONS=CD npx tsx bench/multibody.ts runs only those sections (results file is then partial). */
const want = (s: string) => !process.env.MB_SECTIONS || process.env.MB_SECTIONS.includes(s);
const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const out: Record<string, unknown> = { date: new Date().toISOString(), node: process.version };
let md = `# Separate muscles and bones: efficiency experiments\n\n${out.date}, Node ${process.version}, single thread. Generic MediaPipe face (1872 nodes, 7668 tets) unless stated.\nAll errors are over the 468 skin nodes, in mm, against a tightly converged reference (|g|inf < 1e-8 N).\n\n`;

const LAB_POSE: Pose = { jaw: 0.1, landmarks: {}, muscles: { 'frontalis R': 0.9, 'frontalis L': 0.9, 'orbicularis oris': 0.8, 'orbicularis oculi R': 0.5, 'orbicularis oculi L': 0.5 } };
const TIGHT = { maxIters: 20000, gradTol: 1e-8, history: 8, h0: 'mu2lam' as const };

type Priv = { att: Attachments; boneNodes: number[]; cache: SolverCache };
const priv = (s: FaceSim) => s as unknown as Priv;

function skinErr(a: Float64Array, b: Float64Array, nSurf: number, mapA?: Uint32Array): { rms: number; max: number } {
  let s = 0, mx = 0;
  for (let i = 0; i < nSurf; i++) {
    const ia = mapA ? mapA[i] : i;
    const d = Math.hypot(a[ia * 3] - b[i * 3], a[ia * 3 + 1] - b[i * 3 + 1], a[ia * 3 + 2] - b[i * 3 + 2]);
    s += d * d;
    mx = Math.max(mx, d);
  }
  return { rms: Math.sqrt(s / nSurf) * 1e3, max: mx * 1e3 };
}
const f2 = (v: number) => v.toFixed(2), f1 = (v: number) => v.toFixed(1), f3 = (v: number) => v.toFixed(3);

/** Quasi-static reference for a pose: from rest, gravity on, tight tolerance. */
function reference(sim: FaceSim, pose: Pose): Float64Array {
  sim.x.set(sim.mesh.rest);
  sim.setPose(pose);
  const st = { ...sim.stepState(), h: Infinity };
  solveLbfgs(sim.model, st, sim.x, TIGHT, priv(sim).cache);
  return sim.x.slice();
}

// ---------------------------------------------------------------------- A
if (want('A')) {
  md += '## A. Cost vs number of muscles (muscles as per-tet labels in one shared tet mesh)\n\nMethod: same 7668-tet mesh; muscles only add a fibre term to the tets they cover. Dynamic run, h = 1/60 s, 6 L-BFGS iterations per frame, 24-frame minimum-jerk transition to a pose that activates every defined muscle at 0.6 and opens the jaw 0.1 rad. Gradient time = mean of 200 evaluations.\n\n| muscle set | instances | muscle tets | ms/frame | gradient eval (ms) |\n|---|---|---|---|---|\n';
  const rows = [];
  for (const [label, defs] of [['none', []], ['lab only (frontalis, orbicularis oculi, orbicularis oris)', LAB_MUSCLES], ['all generic', GENERIC_MUSCLES]] as const) {
    const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, muscles: [...defs], boneMode: 'penalty' });
    const mus: Record<string, number> = {};
    for (const n of sim.muscleNames) mus[n] = 0.6;
    const target: Pose = { jaw: 0.1, landmarks: {}, muscles: mus };
    sim.step();
    let ms = 0;
    for (let f = 1; f <= 24; f++) {
      sim.setPose(lerpPose(NEUTRAL, target, minJerk(f / 60 / 0.3)));
      ms += sim.step().computeMs;
    }
    const st = sim.stepState();
    const g = new Float64Array(sim.x.length);
    const t0 = performance.now();
    for (let k = 0; k < 200; k++) gradient(sim.model, st, sim.x, g);
    const gm = (performance.now() - t0) / 200;
    const mt = sim.model.fiber ? [...sim.model.fiber.muscle].filter((m) => m >= 0).length : 0;
    rows.push({ label, instances: sim.muscleNames.length, muscleTets: mt, msFrame: ms / 24, gradMs: gm });
    md += `| ${label} | ${sim.muscleNames.length} | ${mt} | ${f1(ms / 24)} | ${f2(gm)} |\n`;
  }
  out.A = rows;
}

// ---------------------------------------------------------------------- B
flush();
if (want('B')) {
  md += '\n## B. Separate tissue meshes glued by springs (Ziva-style) vs one conforming mesh\n\nMethod: start from the conforming mesh with all 17 generic muscle instances. Every tet belongs to a region (its muscle, or passive tissue). Each node shared by k regions is split into k copies, one per region, so every muscle becomes its own tet mesh (as separate zTissues are in Ziva). Copies are re-joined by zero-length springs of stiffness k_c per copy (the tissue-to-tissue attachment). Bone and landmark springs are divided equally among copies. Quasi-static solve of the lab pose from rest to |g|inf < 1e-7 N (cap 20000 iterations). "H0 includes glue" means the glue springs are folded into the constant L-BFGS initial Hessian (it is still constant, so it is factored once).\n\n| model | nodes | glue k_c (N/m) | glue in H0 | iterations | time (ms) | skin RMS vs conforming (mm) | max gap between copies (mm) |\n|---|---|---|---|---|---|---|---|\n';
  const sim = new FaceSim(obj, { h: Infinity, muscles: GENERIC_MUSCLES, boneMode: 'penalty' });
  const ref = reference(sim, LAB_POSE);
  const st0 = sim.stepState();
  // conforming timing
  {
    sim.x.set(sim.mesh.rest);
    const r = solveLbfgs(sim.model, { ...st0, h: Infinity }, sim.x, { ...TIGHT, gradTol: 1e-7 }, new SolverCache(sim.model));
    md += `| conforming (shared nodes) | ${sim.model.n} | - | - | ${r.iters} | ${r.computeMs.toFixed(0)} | 0 (reference) | 0 |\n`;
    (out.B = [] as unknown[]) && (out.B as unknown[]).push({ model: 'conforming', n: sim.model.n, iters: r.iters, ms: r.computeMs });
  }
  const m0 = sim.model, mesh = sim.mesh;
  const region = (e: number) => (m0.fiber && m0.fiber.muscle[e] >= 0 ? m0.fiber.muscle[e] : -1);
  const copyOf = new Map<string, number>();
  const orig: number[] = [];
  const firstCopy = new Int32Array(m0.n).fill(-1);
  const copiesOf: number[][] = Array.from({ length: m0.n }, () => []);
  // passive region first so skin nodes keep their copy order stable
  const tets2 = new Uint32Array(m0.tets.length);
  for (let e = 0; e < m0.nt; e++)
    for (let q = 0; q < 4; q++) {
      const v = m0.tets[e * 4 + q], key = `${v}|${region(e)}`;
      let c = copyOf.get(key);
      if (c === undefined) {
        c = orig.length;
        orig.push(v);
        copyOf.set(key, c);
        copiesOf[v].push(c);
        if (firstCopy[v] < 0) firstCopy[v] = c;
      }
      tets2[e * 4 + q] = c;
    }
  const n2 = orig.length;
  const rest2 = new Float64Array(n2 * 3);
  for (let c = 0; c < n2; c++) for (let k = 0; k < 3; k++) rest2[c * 3 + k] = m0.rest[orig[c] * 3 + k];
  const m2: TetModel = buildTetModel(rest2, tets2, sim.opts.material);
  m2.mu.set(m0.mu); m2.lambda.set(m0.lambda);
  m2.mass.fill(0);
  for (let e = 0; e < m0.nt; e++) {
    const rho = mesh.tetLayer[e] === 0 ? sim.opts.skinMaterial!.density : sim.opts.material.density;
    for (let q = 0; q < 4; q++) m2.mass[tets2[e * 4 + q]] += (rho * m2.vol[e]) / 4;
  }
  m2.fiber = { ...m0.fiber!, act: m0.fiber!.act };
  // attachments split among copies
  const a0 = priv(sim).att;
  const an: number[] = [], ak: number[] = [], at: number[] = [];
  for (let a = 0; a < a0.node.length; a++) {
    const cs = copiesOf[a0.node[a]];
    for (const c of cs) { an.push(c); ak.push(a0.k[a] / cs.length); at.push(a0.target[a * 3], a0.target[a * 3 + 1], a0.target[a * 3 + 2]); }
  }
  const att2: Attachments = { node: Uint32Array.from(an), k: Float64Array.from(ak), target: Float64Array.from(at) };
  const skinMap = new Uint32Array(mesh.nSurf);
  for (let i = 0; i < mesh.nSurf; i++) skinMap[i] = firstCopy[i];
  const pa: number[] = [], pb: number[] = [];
  for (let v = 0; v < m0.n; v++) for (let j = 1; j < copiesOf[v].length; j++) { pa.push(copiesOf[v][0]); pb.push(copiesOf[v][j]); }
  md = md.replace('| conforming (shared nodes) |', `| conforming (shared nodes) |`);
  for (const [kc, inH0] of [[1e2, true], [1e3, true], [1e4, true], [1e5, true], [1e4, false]] as const) {
    const pairs: Pairs = { a: Uint32Array.from(pa), b: Uint32Array.from(pb), k: new Float64Array(pa.length).fill(kc) };
    const st: StepState = { h: Infinity, xt: new Float64Array(n2 * 3), gravity: sim.opts.gravity, att: att2, pairs };
    const x = rest2.slice();
    const cache = new SolverCache(m2, inH0 ? pairs : undefined);
    const r = solveLbfgs(m2, st, x, { ...TIGHT, gradTol: 1e-7 }, cache);
    let gap = 0;
    for (let q = 0; q < pa.length; q++) gap = Math.max(gap, Math.hypot(x[pa[q] * 3] - x[pb[q] * 3], x[pa[q] * 3 + 1] - x[pb[q] * 3 + 1], x[pa[q] * 3 + 2] - x[pb[q] * 3 + 2]));
    const e = skinErr(x, ref, mesh.nSurf, skinMap);
    md += `| separate tissues (${pa.length} glue springs) | ${n2} | ${kc.toExponential(0)} | ${inH0 ? 'yes' : 'no'} | ${r.iters}${r.converged ? '' : ' (cap)'} | ${r.computeMs.toFixed(0)} | ${f3(e.rms)} | ${f2(gap * 1e3)} |\n`;
    (out.B as unknown[]).push({ model: 'separate', n: n2, pairs: pa.length, kc, inH0, iters: r.iters, converged: r.converged, ms: r.computeMs, rmsMm: e.rms, gapMm: gap * 1e3 });
  }
}

// ---------------------------------------------------------------------- C
flush();
if (want('C')) {
  md += '\n## C. Bones: penalty springs vs hard constraints\n\nMethod: bone-attached nodes (deepest layer: skull, or jaw rotated about the TMJ pivot). Penalty: zero-length spring k per node to its bone position (current default k = 2000 N/m). Hard: the node is placed on the bone and removed from the unknowns (gradient rows zeroed; eliminated in the L-BFGS initial Hessian). Lab pose, quasi-static from rest, |g|inf < 1e-7 N. Also the dynamic frame cost (6 iterations, h = 1/60 s, 24-frame transition) and the skin error at the end of that transition vs the hard-constraint quasi-static answer.\n\n| bones as | k (N/m) | QS iterations | QS time (ms) | max bone-node slip (mm) | skin RMS vs hard (mm) | dynamic ms/frame | skin RMS after 24 frames (mm) |\n|---|---|---|---|---|---|---|---|\n';
  const rows = [];
  const variants: [string, number][] = [['penalty', 2000], ['penalty', 2e4], ['penalty', 2e5], ['hard', 0]];
  let hardRef: Float64Array | undefined;
  const results: { label: string; k: number; x: Float64Array; iters: number; ms: number; slip: number; dyn: number; xd: Float64Array }[] = [];
  // two passes; only the second is kept (the first warms up the JIT so the first variant is not penalised)
  for (const pass of [0, 1]) for (const [kind, k] of [...variants].reverse()) {
    if (pass === 1 && kind === 'hard' && results.length === variants.length) results.length = 0;
    const sim = new FaceSim(obj, { h: Infinity, boneMode: 'penalty', boneK: kind === 'hard' ? 2000 : k });
    const bones = priv(sim).boneNodes;
    const prep = (s: FaceSim, pose: Pose): StepState => {
      s.setPose(pose);
      const st = s.stepState();
      if (kind !== 'hard') return st;
      const fixed = new Uint8Array(s.model.n);
      const tmp = new Float64Array(3);
      for (const b of bones) { fixed[b] = 1; s.boneTarget(b, pose.jaw, tmp, 0); s.x.set(tmp, b * 3); }
      const a = priv(s).att, nb = bones.length;
      const att: Attachments = { node: a.node.slice(nb), k: a.k.slice(nb), target: a.target.slice(nb * 3) };
      return { ...st, att, fixed };
    };
    const cache = new SolverCache(sim.model);
    sim.x.set(sim.mesh.rest);
    let st = prep(sim, LAB_POSE);
    const r = solveLbfgs(sim.model, { ...st, h: Infinity }, sim.x, { ...TIGHT, gradTol: 1e-7 }, cache);
    let slip = 0;
    const tmp = new Float64Array(3);
    for (const b of bones) { sim.boneTarget(b, LAB_POSE.jaw, tmp, 0); slip = Math.max(slip, Math.hypot(sim.x[b * 3] - tmp[0], sim.x[b * 3 + 1] - tmp[1], sim.x[b * 3 + 2] - tmp[2])); }
    const xq = sim.x.slice();
    // dynamic
    const d = new FaceSim(obj, { h: 1 / 60, boneMode: 'penalty', boneK: kind === 'hard' ? 2000 : k });
    const dc = new SolverCache(d.model);
    st = prep(d, NEUTRAL);
    solveLbfgs(d.model, { ...st, h: Infinity }, d.x, TIGHT, dc);
    d.v.fill(0);
    let ms = 0;
    for (let f = 1; f <= 24; f++) {
      const s2 = prep(d, lerpPose(NEUTRAL, LAB_POSE, minJerk(f / 60 / 0.3)));
      const xp = d.x.slice();
      ms += solveLbfgs(d.model, s2, d.x, { maxIters: 6, gradTol: 1e-5, history: 8, h0: 'mu2lam' }, dc).computeMs;
      for (let i = 0; i < d.x.length; i++) d.v[i] = (d.x[i] - xp[i]) * 60;
    }
    results.push({ label: kind, k, x: xq, iters: r.iters, ms: r.computeMs, slip, dyn: ms / 24, xd: d.x.slice() });
    if (kind === 'hard') hardRef = xq;
  }
  const nSurf = 468;
  for (const r of results.reverse()) {
    const e = skinErr(r.x, hardRef!, nSurf), ed = skinErr(r.xd, hardRef!, nSurf);
    md += `| ${r.label} | ${r.label === 'hard' ? '-' : r.k} | ${r.iters} | ${r.ms.toFixed(0)} | ${f3(r.slip * 1e3)} | ${f3(e.rms)} | ${f1(r.dyn)} | ${f2(ed.rms)} |\n`;
    rows.push({ bones: r.label, k: r.k, iters: r.iters, ms: r.ms, slipMm: r.slip * 1e3, rmsVsHardMm: e.rms, dynMsFrame: r.dyn, dynRmsMm: ed.rms });
  }
  out.C = rows;
}

// ---------------------------------------------------------------------- D
flush();
if (want('D')) {
  md += '\n## D. Where one dynamic frame spends its time\n\nMethod: lab muscles, mid-transition state, mean of 200 calls each. The L-BFGS iteration now evaluates energy and gradient together at the full step and only backtracks if Armijo fails (before: a separate energy-only trial, then the gradient).\n\n| operation | ms per call | calls per L-BFGS iteration (typical) |\n|---|---|---|\n';
  const sim = new FaceSim(obj, { h: 1 / 60, boneMode: 'penalty' });
  sim.setPose(LAB_POSE);
  for (let f = 0; f < 6; f++) sim.step();
  const st = sim.stepState(), m = sim.model;
  const g = new Float64Array(sim.x.length), d = new Float64Array(sim.x.length);
  const time = (fn: () => void) => { const t0 = performance.now(); for (let k = 0; k < 200; k++) fn(); return (performance.now() - t0) / 200; };
  const tg = time(() => gradient(m, st, sim.x, g));
  const te = time(() => energy(m, st, sim.x));
  const gph = nodeGraph(m);
  const w = new Float64Array(m.nt).map((_, e) => m.mu[e] + m.lambda[e]);
  const ldl = new EnvelopeLDL(gph, weightedLaplacian(m, gph, w, new Float64Array(m.n).fill(1)));
  const ts = time(() => ldl.solve3(g, d));
  const tsSep = time(() => ldl.solve3Separate(g, d));
  const t0 = performance.now();
  new EnvelopeLDL(gph, weightedLaplacian(m, gph, w, new Float64Array(m.n).fill(1)));
  const tf = performance.now() - t0;
  // count energy evaluations per iteration in a real frame
  let evals = 0;
  const orig = m.fiber;
  void orig;
  const res = (() => { const s2 = sim.stepState(); const x = sim.x.slice(); const t1 = performance.now(); const r = solveLbfgs(m, s2, x, { maxIters: 6, gradTol: 0, history: 8, h0: 'mu2lam' }, priv(sim).cache); evals = r.iters; return { ms: performance.now() - t1, iters: r.iters }; })();
  md += `| gradient (energy + forces, all tets) | ${f2(tg)} | 1 |\n| energy only (line search trial) | ${f2(te)} | 1 or more |\n| Laplacian solve, 3 right-hand sides, one interleaved sweep (envelope ${ldl.envelopeSize} entries) | ${f2(ts)} | 1 |\n| same solve as 3 separate sweeps (before this change) | ${f2(tsSep)} | - |\n| Laplacian factorisation (once per attachment set) | ${f1(tf)} | 0 |\n| whole frame, ${res.iters} iterations | ${f1(res.ms)} | - |\n`;
  void evals;
  out.D = { solveSeparateMs: tsSep, gradMs: tg, energyMs: te, solveMs: ts, factorMs: tf, frameMs: res.ms, iters: res.iters, envelope: ldl.envelopeSize };
}

// ---------------------------------------------------------------------- E
flush();
if (want('E')) {
  md += '\n## E. Reduced and data-driven trials for the lab controls\n\nThe lab rig actuates only frontalis, orbicularis oculi and orbicularis oris (5 instances here) plus the jaw, so the control space is 6-dimensional. Method: 48 training poses and 12 test poses with controls drawn uniformly (activations in [0, 1], jaw in [0, 0.2] rad, seeded), each solved quasi-statically to |g|inf < 1e-8 N (the "truth"). Displacement u = x - x_neutral.\n\n';
  const names = ['frontalis R', 'frontalis L', 'orbicularis oculi R', 'orbicularis oculi L', 'orbicularis oris'];
  let seed = 12345;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
  const poseOf = (c: number[]): Pose => ({ jaw: c[5], landmarks: {}, muscles: Object.fromEntries(names.map((n, i) => [n, c[i]])) });
  const sample = () => [rnd(), rnd(), rnd(), rnd(), rnd(), 0.2 * rnd()];
  const sim = new FaceSim(obj, { h: Infinity, boneMode: 'penalty' });
  const x0 = reference(sim, NEUTRAL);
  const N = 48, T = 12;
  const tr: number[][] = [], te: number[][] = [];
  for (let i = 0; i < N; i++) tr.push(sample());
  for (let i = 0; i < T; i++) te.push(sample());
  const tSolve0 = performance.now();
  const U = tr.map((c) => { const x = reference(sim, poseOf(c)); return x.map((v, i) => v - x0[i]); });
  const trainMs = performance.now() - tSolve0;
  const truth = te.map((c) => reference(sim, poseOf(c)));
  const n3 = x0.length;
  // E1: linear + quadratic regression of u on features
  const feats = (c: number[], quad: boolean) => { const f = [1, ...c]; if (quad) for (let i = 0; i < 6; i++) for (let j = i; j < 6; j++) f.push(c[i] * c[j]); return f; };
  const fitPredict = (quad: boolean) => {
    const F = tr.map((c) => feats(c, quad)), p = F[0].length;
    // normal equations (F^T F + eps I) W = F^T U
    const A = Array.from({ length: p }, (_, i) => Array.from({ length: p }, (_, j) => F.reduce((s, f) => s + f[i] * f[j], 0) + (i === j ? 1e-9 : 0)));
    const L = cholesky(A);
    const W = Array.from({ length: p }, () => new Float64Array(n3));
    const rhs = new Float64Array(p), sol = new Float64Array(p);
    for (let k = 0; k < n3; k++) {
      for (let i = 0; i < p; i++) { let s = 0; for (let t = 0; t < N; t++) s += F[t][i] * U[t][k]; rhs[i] = s; }
      cholSolve(L, rhs, sol);
      for (let i = 0; i < p; i++) W[i][k] = sol[i];
    }
    return (c: number[]) => { const f = feats(c, quad); const x = x0.slice(); for (let i = 0; i < p; i++) { const wi = W[i], fi = f[i]; for (let k = 0; k < n3; k++) x[k] += fi * wi[k]; } return x; };
  };
  const lin = fitPredict(false), quad = fitPredict(true);
  const evalPred = (pred: (c: number[]) => Float64Array) => {
    let rms = 0, mx = 0; const t0 = performance.now();
    const xs = te.map((c) => pred(c));
    const ms = (performance.now() - t0) / T;
    xs.forEach((x, i) => { const e = skinErr(x, truth[i], 468); rms += e.rms / T; mx = Math.max(mx, e.max); });
    return { rms, mx, ms };
  };
  const eLin = evalPred(lin), eQuad = evalPred(quad);
  // E2: POD subspace solve
  const pod = (r: number) => {
    // Gram eigen-decomposition (Jacobi) of U U^T (N x N)
    const G = Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => { let s = 0; for (let k = 0; k < n3; k++) s += U[i][k] * U[j][k]; return s; }));
    const { vals, vecs } = jacobiEig(G);
    const ord = vals.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]).slice(0, r);
    return ord.map(([v, i]) => { const b = new Float64Array(n3); for (let t = 0; t < N; t++) { const c = vecs[t][i] / Math.sqrt(v); for (let k = 0; k < n3; k++) b[k] += c * U[t][k]; } return b; });
  };
  const subspaceSolve = (B: Float64Array[], pose: Pose, init: Float64Array) => {
    // minimise E(x0 + B q) with reduced L-BFGS; H0 = B^T L B (dense r x r)
    sim.setPose(pose);
    const st = { ...sim.stepState(), h: Infinity };
    const r = B.length;
    const q = new Float64Array(r);
    for (let i = 0; i < r; i++) { let s = 0; for (let k = 0; k < n3; k++) s += B[i][k] * (init[k] - x0[k]); q[i] = s / B[i].reduce((a, b) => a + b * b, 0); }
    const x = new Float64Array(n3), g = new Float64Array(n3);
    const build = (qq: Float64Array) => { x.set(x0); for (let i = 0; i < r; i++) { const bi = B[i], qi = qq[i]; for (let k = 0; k < n3; k++) x[k] += qi * bi[k]; } };
    const t0 = performance.now();
    // reduced Newton: exact reduced Hessian B^T H B from element Hessians, Levenberg shift if needed, Armijo on E
    const rg = (qq: Float64Array) => { build(qq); const E = gradient(sim.model, st, x, g); const o = new Float64Array(r); for (let i = 0; i < r; i++) { let s = 0; for (let k = 0; k < n3; k++) s += B[i][k] * g[k]; o[i] = s; } return { E, gr: o }; };
    const K = new Float64Array(sim.model.nt * 144), ext = externalDiag(sim.model, st), Hv = new Float64Array(n3);
    let it = 0, evals = 0;
    let cur = rg(q); evals++;
    for (; it < 30; it++) {
      if (Math.max(...cur.gr.map(Math.abs)) < 1e-9) break;
      build(q);
      allElementHessians(sim.model, x, K, false);
      const H = Array.from({ length: r }, () => new Array(r).fill(0));
      for (let j = 0; j < r; j++) { hessVec(sim.model, K, ext, B[j], Hv); for (let i = 0; i <= j; i++) { let s = 0; for (let k = 0; k < n3; k++) s += B[i][k] * Hv[k]; H[i][j] = H[j][i] = s; } }
      let L: number[][] | undefined, shift = 0;
      const scale = Math.max(...H.map((row, i) => Math.abs(row[i])));
      while (!L) { try { L = cholesky(H.map((row, i) => row.map((v, j) => v + (i === j ? shift : 0)))); } catch { shift = shift ? shift * 10 : 1e-8 * scale; } }
      const dq = new Float64Array(r); cholSolve(L, cur.gr.map((v) => -v), dq);
      let alpha = 1, slope = 0;
      for (let i = 0; i < r; i++) slope += dq[i] * cur.gr[i];
      let next = cur;
      for (let ls = 0; ls < 30; ls++) { const qn = q.map((v, i) => v + alpha * dq[i]); next = rg(qn); evals++; if (next.E <= cur.E + 1e-4 * alpha * slope) { q.set(qn); break; } alpha *= 0.5; }
      if (next === cur) break;
      cur = next;
      if (alpha * Math.max(...dq.map(Math.abs)) < 1e-12) { it++; break; }
    }
    build(q);
    return { x: x.slice(), ms: performance.now() - t0, iters: it, gradEvals: evals };
  };
  md += `Training cost (offline): ${N} quasi-static solves, ${(trainMs / 1000).toFixed(1)} s total.\n\n| method | online cost per pose (ms) | skin RMS error (mm) | worst skin node (mm) | note |\n|---|---|---|---|---|\n`;
  md += `| E1a linear map (6 controls) | ${f3(eLin.ms)} | ${f3(eLin.rms)} | ${f2(eLin.mx)} | no physics online |\n`;
  md += `| E1b quadratic map (27 features) | ${f3(eQuad.ms)} | ${f3(eQuad.rms)} | ${f2(eQuad.mx)} | no physics online |\n`;
  const rowsE: unknown[] = [{ method: 'linear', ...eLin }, { method: 'quadratic', ...eQuad }];
  for (const r of [6, 12, 24]) {
    const B = pod(r);
    let rms = 0, mx = 0, ms = 0, ge = 0;
    te.forEach((c, i) => { const s = subspaceSolve(B, poseOf(c), x0); const e = skinErr(s.x, truth[i], 468); rms += e.rms / T; mx = Math.max(mx, e.max); ms += s.ms / T; ge += s.gradEvals / T; });
    md += `| E2 POD subspace, r = ${r}, reduced Newton | ${f1(ms)} | ${f3(rms)} | ${f2(mx)} | ${ge.toFixed(0)} full-mesh gradient evals + Hessian per iteration; cubature would cut each to a small fraction of tets |\n`;
    rowsE.push({ method: 'pod', r, ms, rms, mx, gradEvals: ge });
  }
  // E3: full L-BFGS, fixed budget, cold (from neutral) vs warm (from quadratic map)
  for (const budget of [6, 20]) {
    for (const warm of [false, true]) {
      let rms = 0, mx = 0, ms = 0;
      te.forEach((c, i) => {
        sim.setPose(poseOf(c));
        const st = { ...sim.stepState(), h: Infinity };
        const x = warm ? quad(c) : x0.slice();
        const res = solveLbfgs(sim.model, st, x, { maxIters: budget, gradTol: 0, history: 8, h0: 'mu2lam' }, priv(sim).cache);
        const e = skinErr(x, truth[i], 468); rms += e.rms / T; mx = Math.max(mx, e.max); ms += res.computeMs / T;
      });
      md += `| E3 full L-BFGS ${budget} iterations, start from ${warm ? 'quadratic map (warm)' : 'neutral (cold)'} | ${f1(ms)} | ${f3(rms)} | ${f2(mx)} | full physics |\n`;
      rowsE.push({ method: 'lbfgs', budget, warm, ms, rms, mx });
    }
  }
  out.E = rowsE;
}

writeFileSync(new URL('./results/multibody.md', import.meta.url), md);
writeFileSync(new URL('./results/multibody.json', import.meta.url), JSON.stringify(out, null, 1));
console.log(md);

function flush(): void {
  writeFileSync(new URL('./results/multibody.md', import.meta.url), md);
  writeFileSync(new URL('./results/multibody.json', import.meta.url), JSON.stringify(out, null, 1));
}
// ---------------------------------------------------------------------- small dense helpers
function cholesky(A: number[][]): number[][] {
  const n = A.length, L = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++)
    for (let j = 0; j <= i; j++) {
      let s = A[i][j];
      for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
      if (i === j) { if (!(s > 0)) throw new Error('dense matrix not SPD'); L[i][i] = Math.sqrt(s); } else L[i][j] = s / L[j][j];
    }
  return L;
}
function cholSolve(L: number[][], b: ArrayLike<number>, x: Float64Array): void {
  const n = L.length, y = new Float64Array(n);
  for (let i = 0; i < n; i++) { let s = b[i]; for (let k = 0; k < i; k++) s -= L[i][k] * y[k]; y[i] = s / L[i][i]; }
  for (let i = n - 1; i >= 0; i--) { let s = y[i]; for (let k = i + 1; k < n; k++) s -= L[k][i] * x[k]; x[i] = s / L[i][i]; }
}
function jacobiEig(S: number[][]): { vals: number[]; vecs: number[][] } {
  const n = S.length, A = S.map((r) => r.slice()), V = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j): number => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += A[p][q] * A[p][q];
    if (off < 1e-30) break;
    for (let p = 0; p < n; p++)
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(A[p][q]) < 1e-300) continue;
        const th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
        const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) { const akp = A[k][p], akq = A[k][q]; A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq; }
        for (let k = 0; k < n; k++) { const apk = A[p][k], aqk = A[q][k]; A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk; }
        for (let k = 0; k < n; k++) { const vkp = V[k][p], vkq = V[k][q]; V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq; }
      }
  }
  return { vals: A.map((r, i) => r[i]), vecs: V };
}
void BONE_FREE;
