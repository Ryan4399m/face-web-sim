// Fit muscle-landmark targets and muscle activations so the simulated SKIN reaches
// each tabled skin pose (decision log section 20). Writes
// src/sim/muscleTargets.data.ts and bench/results/muscle-targets-fit.{json,md}.
//
// Run: npx tsx tools/fit-muscle-targets.ts   (ONLY=<substring> fits a subset, no write)
// Long fits can be split and resumed: SHARD=i/n fits every n-th pose from i (no write);
// CHECKPOINT=<file.json> stores each finished pose there and skips poses already in any
// of the comma-separated files, so a run with CHECKPOINT=a.json,b.json,c.json (no SHARD)
// merges shards and writes the tables.
//
// Unknowns per pose: the landmark target offsets m (one 3-vector per landmark id,
// on the muscle node) and the activations a in [0, 1] of the Hill muscles of the
// region the pose moves (lower face for lip poses, brow/eye muscles for upper-face
// poses). Residual r = P - s(m, a): skin pose offset minus simulated skin
// displacement at each landmark id, after a 0.33 s minimum-jerk ramp from neutral
// and a 0.67 s hold.
// Each outer iteration:
//   1. finite-difference Jacobian of s with respect to each activation (one run each;
//      R and L share one activation unless the pose is one-sided, e.g. AU 12L);
//   2. activation step: min |J da - r|^2 + MU mean(diag J'J) |da|^2 subject to 0 <= a + da <= 1
//      (projected gradient, small problem);
//   3. landmark step on what is left: m += r - J da (the identity is the Jacobian of
//      a perfectly stiff landmark), capped at |m| <= CAP |D| + 1 mm, D = the skin's
//      total displacement from rest (jaw carry + P), so a target the skin cannot
//      reach (contact, tissue) does not run away.
// The best iterate (lowest mean skin error) is kept. Simulator = the app's: full
// head, rigid scalp, BodyParts3D skull, no teeth (TEETH=1: teeth 6 mm back), collisions on, every generic muscle,
// default stiffness, h = 1/60 s, 6 iterations per frame.
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { FaceSim, lerpPose, minJerk, NEUTRAL, type Pose } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { GENERIC_MUSCLES } from '../src/sim/anatomy';
import { LAB_POSES, labSkinPose } from '../src/sim/labPoses';
import { DEFAULT_VISEMES, LIP_LANDMARKS, visemeSkinPose } from '../src/sim/visemes';
import { MEASURED_VISEMES } from '../src/sim/speech';
import { poseSignature } from '../src/sim/muscleTargets';
import { LAB_LANDMARKS } from '../src/sim/labPoses';
import { ARKIT_SHAPES_FULL } from '../src/sim/arkitShapesFull.data';
import { fittedPose } from '../src/sim/blendshapeFit';

const RAMP = 20, HOLD = 40, OUTER = +(process.env.ITERS ?? 4), CAP = +(process.env.CAP ?? 2), MU = +(process.env.MU ?? 1), DA = 0.3;
const only = process.env.ONLY;
const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const mesh = { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' as const }, skull };
const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh, muscles: GENERIC_MUSCLES, teethSetback: 0.006 });
// the app's default since decision log 37: no teeth (from decision log 38 the fit uses it too)
sim.setTeeth(process.env.TEETH === '1');
const rest = sim.x.slice();
const sideOf = (id: number) => Math.sign(rest[id * 3]) || 1; // same rule as the app (main.ts side())
const UPPER = /corrugator|frontalis|oculi|procerus/;
const lipIds = new Set(LIP_LANDMARKS);

const tmp = new Float64Array(3);
function skinDisp(id: number, jaw: number): [number, number, number] {
  sim.carrier(id, jaw, tmp, 0);
  return [sim.x[id * 3] - tmp[0], sim.x[id * 3 + 1] - tmp[1], sim.x[id * 3 + 2] - tmp[2]];
}
let runs = 0;
/** simulate pose (landmark offsets m, activations a) from neutral; skin displacement at ids */
function run(p: Pose, m: Pose['landmarks'], a: Record<string, number>, ids: number[]): number[] {
  runs++;
  sim.reset();
  sim.setPose(NEUTRAL);
  sim.step();
  const target: Pose = { jaw: p.jaw, landmarks: m, muscles: a };
  for (let f = 1; f <= RAMP + HOLD; f++) {
    sim.setPose(lerpPose(NEUTRAL, target, minJerk(Math.min(1, f / RAMP))));
    sim.step();
  }
  return ids.flatMap((id) => skinDisp(id, p.jaw));
}
function errStats(P: number[], s: number[]) {
  let sum = 0, mx = 0, fol = 0, nf = 0;
  for (let i = 0; i < P.length; i += 3) {
    const e = Math.hypot(s[i] - P[i], s[i + 1] - P[i + 1], s[i + 2] - P[i + 2]);
    sum += e; mx = Math.max(mx, e);
    const o2 = P[i] ** 2 + P[i + 1] ** 2 + P[i + 2] ** 2;
    if (o2 > 2.5e-7) { fol += (s[i] * P[i] + s[i + 1] * P[i + 1] + s[i + 2] * P[i + 2]) / o2; nf++; }
  }
  return { meanErrMm: (sum / (P.length / 3)) * 1e3, maxErrMm: mx * 1e3, follow: nf ? fol / nf : NaN };
}
/** min |J x - r|^2 + MU mean(diag J'J) |x|^2, lo <= x <= hi, by projected gradient (J given as columns) */
function boxLsq(J: number[][], r: number[], lo: number[], hi: number[]): number[] {
  const n = J.length;
  const JtJ = J.map((ci) => J.map((cj) => ci.reduce((s, v, k) => s + v * cj[k], 0)));
  // ridge relative to the mean curvature, so activations are used only where they clearly help
  const ridge = (MU * JtJ.reduce((s, row, i) => s + row[i], 0)) / Math.max(1, n);
  for (let i = 0; i < n; i++) JtJ[i][i] += ridge;
  const Jtr = J.map((ci) => ci.reduce((s, v, k) => s + v * r[k], 0));
  let L = 0;
  for (const row of JtJ) L = Math.max(L, row.reduce((s, v) => s + Math.abs(v), 0)); // >= largest eigenvalue
  const x = new Array(n).fill(0);
  for (let it = 0; it < 3000; it++)
    for (let i = 0; i < n; i++) {
      const g = JtJ[i].reduce((s, v, k) => s + v * x[k], 0) - Jtr[i];
      x[i] = Math.min(hi[i], Math.max(lo[i], x[i] - g / L));
    }
  return x;
}

const poses = new Map<string, { name: string; p: Pose }>();
// SHAPES=1: fit every ARKit shape at weight SHAPE_W instead (webcam muscle basis, decision log 31);
// SHARD=i/n fits every n-th shape starting at i; writes /tmp/arkit-basis-<i>.json
const SHAPES = process.env.SHAPES === '1', SHAPE_W = 0.6;
const [shardI] = (process.env.SHARD ?? '0/1').split('/').map(Number); // the shard filter itself is applied in the main loop
if (SHAPES) {
  Object.keys(ARKIT_SHAPES_FULL).forEach((n) => {
    const p = fittedPose({ [n]: SHAPE_W }, LAB_LANDMARKS);
    poses.set('shape ' + n, { name: `shape ${n}`, p });
  });
}
if (!SHAPES) for (const v of DEFAULT_VISEMES) { const p = visemeSkinPose(v, sideOf); poses.set(poseSignature(p), { name: `viseme ${v.name}`, p }); }
if (!SHAPES) for (const v of MEASURED_VISEMES) { const p = visemeSkinPose(v, sideOf); if (!poses.has(poseSignature(p))) poses.set(poseSignature(p), { name: `speech ${v.name}`, p }); }
if (!SHAPES) for (const lp of LAB_POSES) { const p = labSkinPose(lp, DEFAULT_VISEMES, sideOf); if (!poses.has(poseSignature(p))) poses.set(poseSignature(p), { name: `lab ${lp.name}`, p }); }

type Stats = ReturnType<typeof errStats>;
interface Row { pose: string; before: Stats; after: Stats; iters: number; maxTargetOffsetMm: number; maxSkinOffsetMm: number; activations: Record<string, number> }
const fitted: Record<string, { lm: Record<number, [number, number, number]>; act: Record<string, number> }> = {};
const report: Row[] = [];
const pairs: { id: number; P: number[]; m: number[] }[] = [];
const t0 = performance.now();
const shard = process.env.SHARD?.split('/').map(Number);
const ckFiles = (process.env.CHECKPOINT ?? '').split(',').filter(Boolean);
type Done = { fitted: typeof fitted[string]; row: Row; pairs: typeof pairs };
const done: Record<string, Done> = {};
for (const f of ckFiles) if (existsSync(f)) Object.assign(done, JSON.parse(readFileSync(f, 'utf8')));
let poseIndex = -1;
for (const [sig, { name, p }] of poses) {
  poseIndex++;
  if (only && !only.split('|').some((o) => (o.endsWith('$') ? name === o.slice(0, -1) : name.includes(o)))) continue;
  if (shard && poseIndex % shard[1] !== shard[0]) continue;
  if (done[sig]) { fitted[sig] = done[sig].fitted; report.push(done[sig].row); pairs.push(...done[sig].pairs); console.log(`${name}: from checkpoint`); continue; }
  // lips that only meet: fitted without contact, else the fit winds up and presses them together by 3-5 mm (decision log 44)
  sim.collisionsEnabled = !/^speech [PBM]$/.test(name);
  const ids = Object.keys(p.landmarks).map(Number);
  const moving = ids.filter((id) => p.landmarks[id].some((c) => c !== 0));
  if (!moving.length) continue; // neutral lips/brows: nothing to fit
  const lower = moving.some((id) => lipIds.has(id)), upper = moving.some((id) => !lipIds.has(id));
  // activation unknowns: one per muscle, R and L tied for symmetric poses
  const asym = /\d[LR]\b/.test(name) || /_[LR]$|mouth(Left|Right)$/.test(name);
  const groups = new Map<string, string[]>();
  for (const n of sim.muscleNames.filter((q) => (UPPER.test(q) ? upper : lower))) {
    const g = asym ? n : n.replace(/ [RL]$/, '');
    (groups.get(g) ?? groups.set(g, []).get(g)!).push(n);
  }
  const cand = [...groups.keys()];
  const acts = (x: Record<string, number>) => Object.fromEntries(cand.flatMap((g) => groups.get(g)!.map((n) => [n, x[g]])));
  const P = ids.flatMap((id) => p.landmarks[id]);
  // total skin displacement from rest wanted at each id (jaw carry + offset), for the cap
  const total = ids.map((id) => {
    sim.carrier(id, p.jaw, tmp, 0);
    const d = p.landmarks[id];
    return Math.hypot(tmp[0] + d[0] - rest[id * 3], tmp[1] + d[1] - rest[id * 3 + 1], tmp[2] + d[2] - rest[id * 3 + 2]);
  });
  const m: Pose['landmarks'] = Object.fromEntries(ids.map((id) => [id, [...p.landmarks[id]]]));
  const a: Record<string, number> = Object.fromEntries(cand.map((n) => [n, 0]));
  const hist: Stats[] = [];
  let best = { err: Infinity, m: structuredClone(m), a: { ...a } };
  for (let it = 0; ; it++) {
    const s = run(p, m, acts(a), ids);
    const st = errStats(P, s);
    hist.push(st);
    if (st.meanErrMm < best.err) best = { err: st.meanErrMm, m: structuredClone(m), a: { ...a } };
    if (it === OUTER || st.maxErrMm < 0.1) break;
    const r = P.map((v, i) => v - s[i]);
    // 1. activation Jacobian (one-sided, away from the upper bound)
    const J = cand.map((n) => {
      const d = a[n] + DA <= 1 ? DA : -DA;
      const s2 = run(p, m, acts({ ...a, [n]: a[n] + d }), ids);
      return s2.map((v, i) => (v - s[i]) / d);
    });
    // 2. activations
    const da = boxLsq(J, r, cand.map((n) => -a[n]), cand.map((n) => 1 - a[n]));
    cand.forEach((n, j) => (a[n] = Math.min(1, Math.max(0, Math.round((a[n] + da[j]) * 1000) / 1000))));
    // 3. landmark targets take the predicted remainder
    const rem = r.map((v, i) => v - J.reduce((acc, col, j) => acc + col[i] * da[j], 0));
    ids.forEach((id, k) => {
      const t = m[id];
      for (let c = 0; c < 3; c++) t[c] += rem[k * 3 + c];
      const cap = CAP * total[k] + 1e-3, nrm = Math.hypot(...t);
      if (nrm > cap) for (let c = 0; c < 3; c++) t[c] *= cap / nrm;
    });
  }
  const act = Object.fromEntries(Object.entries(acts(best.a)).filter(([, v]) => v > 0.005));
  fitted[sig] = { lm: Object.fromEntries(ids.map((id) => [id, best.m[id].map((c) => Math.round(c * 1e6)) as [number, number, number]])), act };
  for (const id of ids) pairs.push({ id, P: p.landmarks[id], m: best.m[id] });
  let maxM = 0;
  for (const id of ids) maxM = Math.max(maxM, Math.hypot(...best.m[id]));
  const after = hist.reduce((x, y) => (y.meanErrMm < x.meanErrMm ? y : x));
  const r: Row = { pose: name, before: hist[0], after, iters: hist.length - 1, maxTargetOffsetMm: maxM * 1e3, maxSkinOffsetMm: Math.max(...ids.map((id) => Math.hypot(...p.landmarks[id]))) * 1e3, activations: act };
  report.push(r);
  if (ckFiles[0]) {
    const mine: Record<string, Done> = existsSync(ckFiles[0]) ? JSON.parse(readFileSync(ckFiles[0], 'utf8')) : {};
    mine[sig] = { fitted: fitted[sig], row: r, pairs: ids.map((id) => ({ id, P: p.landmarks[id], m: best.m[id] })) };
    writeFileSync(ckFiles[0], JSON.stringify(mine));
  }
  console.log(`${name}: skin err ${r.before.meanErrMm.toFixed(2)} -> ${after.meanErrMm.toFixed(2)} mm (max ${r.before.maxErrMm.toFixed(2)} -> ${after.maxErrMm.toFixed(2)}), follow ${r.before.follow.toFixed(2)} -> ${after.follow.toFixed(2)}, target ${r.maxTargetOffsetMm.toFixed(1)} mm for skin ${r.maxSkinOffsetMm.toFixed(1)} mm, act ${JSON.stringify(act)}  [${runs} runs, ${((performance.now() - t0) / 60000).toFixed(1)} min]`);
}

// per-landmark per-axis gains for poses not in the table: least squares m_c = g_c P_c over
// the fitted poses, clamped to [1, CAP]; 1 where the axis barely moves
const gains: Record<number, [number, number, number]> = {};
const byId = new Map<number, { P: number[]; m: number[] }[]>();
for (const q of pairs) (byId.get(q.id) ?? byId.set(q.id, []).get(q.id)!).push(q);
for (const [id, qs] of byId) {
  const g: [number, number, number] = [1, 1, 1];
  for (let c = 0; c < 3; c++) {
    let num = 0, den = 0;
    for (const q of qs) { num += q.m[c] * q.P[c]; den += q.P[c] * q.P[c]; }
    if (den > 4e-6) g[c] = Math.round(Math.min(CAP, Math.max(1, num / den)) * 100) / 100;
  }
  gains[id] = g;
}

const mean = (k: 'before' | 'after', f: keyof Stats) => report.reduce((s, r) => s + (r[k][f] || 0), 0) / report.length;
const summary = `${report.length} poses: mean skin error ${mean('before', 'meanErrMm').toFixed(2)} -> ${mean('after', 'meanErrMm').toFixed(2)} mm, mean max error ${mean('before', 'maxErrMm').toFixed(2)} -> ${mean('after', 'maxErrMm').toFixed(2)} mm, skin follow ${mean('before', 'follow').toFixed(2)} -> ${mean('after', 'follow').toFixed(2)}; ${runs} simulation runs, ${((performance.now() - t0) / 60000).toFixed(1)} min`;
console.log(summary);
if (SHAPES) {
  const out: Record<string, { lm: Record<number, [number, number, number]>; act: Record<string, number> }> = {};
  for (const [sig, f] of Object.entries(fitted)) {
    const n = sig.replace('shape ', '');
    out[n] = { lm: Object.fromEntries(Object.entries(f.lm).map(([k, v]) => [k, v.map((c) => Math.round(c / SHAPE_W))])) as Record<number, [number, number, number]>, act: Object.fromEntries(Object.entries(f.act).map(([k, v]) => [k, Math.round((v / SHAPE_W) * 1000) / 1000])) };
  }
  writeFileSync(`/tmp/arkit-basis-${shardI}.json`, JSON.stringify({ out, report }));
} else if (!only && !shard) {
  let ts = `// GENERATED by tools/fit-muscle-targets.ts. Do not edit by hand.\n`;
  ts += `/** skin-pose signature -> fitted landmark offsets (um) and muscle activations */\n`;
  ts += `export const FITTED: Record<string, { lm: Record<number, [number, number, number]>; act: Record<string, number> }> = ${JSON.stringify(fitted).replace(/"(\d+)":/g, '$1:')};\n`;
  ts += `/** landmark id -> per-axis gain (muscle offset / skin offset) for poses not in FITTED */\n`;
  ts += `export const GAINS: Record<number, [number, number, number]> = ${JSON.stringify(gains).replace(/"(\d+)":/g, '$1:')};\n`;
  writeFileSync(new URL('../src/sim/muscleTargets.data.ts', import.meta.url), ts);
  writeFileSync(new URL('../bench/results/muscle-targets-fit.json', import.meta.url), JSON.stringify({ date: new Date().toISOString(), node: process.version, RAMP, HOLD, OUTER, CAP, DA, MU, report, gains }, null, 1));
  let md = `# Muscle targets and activations fitted to the skin poses\n\n${new Date().toISOString()}, Node ${process.version}. tools/fit-muscle-targets.ts: ${OUTER} outer iterations, FD step ${DA}, cap ${CAP}|D| + 1 mm, ridge ${MU}, ramp ${RAMP} + hold ${HOLD} frames at 60 Hz. Errors: |skin displacement - skin pose offset| at the landmark ids; "before" = landmark targets equal to the skin offsets and no activations.\n\n`;
  md += `| pose | mean err before (mm) | mean err after | max err before | max err after | follow before | follow after | largest target / skin offset (mm) | activations |\n|---|---|---|---|---|---|---|---|---|\n`;
  for (const r of report) md += `| ${r.pose} | ${r.before.meanErrMm.toFixed(2)} | ${r.after.meanErrMm.toFixed(2)} | ${r.before.maxErrMm.toFixed(2)} | ${r.after.maxErrMm.toFixed(2)} | ${r.before.follow.toFixed(2)} | ${r.after.follow.toFixed(2)} | ${r.maxTargetOffsetMm.toFixed(1)} / ${r.maxSkinOffsetMm.toFixed(1)} | ${Object.entries(r.activations).map(([k, v]) => `${k} ${v.toFixed(2)}`).join(', ')} |\n`;
  md += `\n**${summary}**\n`;
  writeFileSync(new URL('../bench/results/muscle-targets-fit.md', import.meta.url), md);
}
