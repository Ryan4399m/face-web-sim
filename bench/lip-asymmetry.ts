// Upper vs lower lip: drawn-skin creases and frame-to-frame flicker, one cause off at a time (decision log 33).
// Run: V=<default|nocoll|nowall|noteeth|nolips|nobend|iso|it30|jawonly|nolm|nomus> npx tsx bench/lip-asymmetry.ts
// POSES="Phoneme AA|..." WORDS="have a vote|..." select the runs. Prints JSON lines; raw outputs in bench/results/lip-asymmetry/<V>.txt
import { WALL_CFG } from '../src/sim/teethWall';
import { readFileSync } from 'node:fs';
import { FaceSim, lerpPose, minJerk, NEUTRAL, type Pose } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { DEFAULT_CONTACT } from '../src/sim/contact';
import { decodeSkull } from '../src/sim/skull';
import { GENERIC_MUSCLES } from '../src/sim/anatomy';
import { LAB_POSES, labPose } from '../src/sim/labPoses';
import { DEFAULT_VISEMES, makeTimeline, textToVisemes, timelineKeys, timelineLength, poseAt } from '../src/sim/visemes';
import { layerSurfaces, renderMeshes, deformRender } from '../src/sim/layers';
import { lipTets } from '../src/sim/lipRegion';
if (process.env.WALLCFG) Object.assign(WALL_CFG, JSON.parse(process.env.WALLCFG));
const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const V = process.env.V ?? 'default';
const extra: Record<string, unknown> = {};
if (V === 'nocoll') extra.collision = false;
if (V === 'nowall') extra.collision = { ...DEFAULT_CONTACT, teethWall: false };
if (V === 'noteeth') extra.collision = { ...DEFAULT_CONTACT, teeth: false };
if (V === 'nolips') extra.collision = { ...DEFAULT_CONTACT, lips: false };
if (V === 'nobend') extra.skinBending = 0;
if (V === 'iso') extra.contactH0Dir = 'iso';
if (V === 'it30') extra.maxIters = 30;
// lmk:<factor>:<id,id,...>: scale the landmark spring of those ids
if (V.startsWith('lmk:')) { const [, f, ids] = V.split(':'); extra.landmarkKScale = Object.fromEntries(ids.split(',').map((i) => [+i, +f])); }
if (V.startsWith('spread:')) extra.landmarkSpread = +V.split(':')[1] / 1e3;
const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull }, muscles: GENERIC_MUSCLES, ...extra });
const m = sim.mesh, S = m.nSurf, R = m.rest;
const sideOf = (id: number) => Math.sign(R[id * 3]) || 1;
const layers = layerSurfaces(m, sim.model.fiber);
const render = renderMeshes(m, sim.model, layers);
if (V === 'default') {
  let bone = 0; for (let i = 0; i < m.nNodes; i++) if (m.bone[i]) bone++;
  let mt = 0; const fb = sim.model.fiber!; for (let e = 0; e < sim.model.nt; e++) if (fb.muscle[e] >= 0) mt++;
  const c = (sim as any).contact; const lt = lipTets(m as any);
  console.log(JSON.stringify({ nodes: m.nNodes, free: m.nNodes - bone, bone, tets: sim.model.nt, nSurf: S, layers: m.layers, skinTris: m.skinTris.length / 3, muscleTets: mt, muscles: fb.names.length, hinges: (sim as any).bend?.n ?? (sim as any).bend?.edges?.length, renderSkinVerts: render.skin.rest.length / 3, renderSkinTris: render.skin.tris.length / 3, renderMuscleVerts: render.muscles.reduce((s, r) => s + r.rest.length / 3, 0), wallNodes: c?.wall?.nodes?.length, lipTetsUpper: lt.upper.length, lipTetsLower: lt.lower.length, lmNodes: (sim as any).attIds?.length }));
}
const LINES: Record<string, number[]> = { innerLow: [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308], outerLow: [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291], innerUp: [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308], outerUp: [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291] };
const rough = (x: ArrayLike<number>, ring: number[]) => { let mx = 0; for (let i = 1; i < ring.length - 1; i++) { let d = 0; for (let c = 0; c < 3; c++) { const q = (a: number, A: ArrayLike<number>) => A[ring[a] * 3 + c]; const dd = q(i - 1, x) - 2 * q(i, x) + q(i + 1, x) - (q(i - 1, R) - 2 * q(i, R) + q(i + 1, R)); d += dd * dd; } mx = Math.max(mx, Math.sqrt(d) * 1e3); } return mx; };
// drawn skin: vertices near the lips, split upper/lower by rest y vs mouth line
const RS = render.skin, RX = RS.rest, my = m.mouthCenter[1], mc = m.mouthCenter;
const up: number[] = [], lo: number[] = [];
for (let v = 0; v < RX.length / 3; v++) { const dx = RX[v * 3] - mc[0], dy = RX[v * 3 + 1] - my; if (Math.abs(dx) < 0.03 && Math.abs(dy) < 0.02 && RX[v * 3 + 2] > mc[2] - 0.015) (dy >= 0 ? up : lo).push(v); }
// drawn skin crease: per-triangle normal change between neighbours (vertex umbrella) -> use dihedral over edges
const T = RS.tris; const edgeTris = new Map<number, number[]>();
for (let t = 0; t < T.length / 3; t++) for (let a = 0; a < 3; a++) { const u = T[t * 3 + a], w = T[t * 3 + (a + 1) % 3]; const k = Math.min(u, w) * 1e6 + Math.max(u, w); (edgeTris.get(k) ?? edgeTris.set(k, []).get(k)!).push(t); }
const upS = new Set(up), loS = new Set(lo);
const eUp: number[][] = [], eLo: number[][] = [];
for (const [k, ts] of edgeTris) if (ts.length === 2) { const a = Math.floor(k / 1e6), b = k % 1e6; if (upS.has(a) && upS.has(b)) eUp.push(ts); else if (loS.has(a) && loS.has(b)) eLo.push(ts); }
const triN = (x: ArrayLike<number>, t: number) => { const a = T[t * 3] * 3, b = T[t * 3 + 1] * 3, c = T[t * 3 + 2] * 3; const ux = x[b] - x[a], uy = x[b + 1] - x[a + 1], uz = x[b + 2] - x[a + 2], vx = x[c] - x[a], vy = x[c + 1] - x[a + 1], vz = x[c + 2] - x[a + 2]; const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx, l = Math.hypot(nx, ny, nz) || 1; return [nx / l, ny / l, nz / l]; };
const dih = (x: ArrayLike<number>, E: number[][]) => E.map(([a, b]) => { const p = triN(x, a), q = triN(x, b); return Math.acos(Math.max(-1, Math.min(1, p[0] * q[0] + p[1] * q[1] + p[2] * q[2]))) * 180 / Math.PI; });
const d0u = dih(RX, eUp), d0l = dih(RX, eLo);
const crease = (x: ArrayLike<number>) => { const u = dih(x, eUp).map((d, i) => Math.abs(d - d0u[i])), l = dih(x, eLo).map((d, i) => Math.abs(d - d0l[i])); return { up10: u.filter((d) => d > 10).length, lo10: l.filter((d) => d > 10).length, upMax: Math.max(...u), loMax: Math.max(...l) }; };
// inverted tets, upper vs lower lip
const lt = lipTets(m as any);
const J = (x: ArrayLike<number>, e: number) => { const t = sim.model.tets; const p = [0, 1, 2, 3].map((q) => t[e * 4 + q]); const d = (X: ArrayLike<number>) => { const a = [1, 2, 3].map((q) => [0, 1, 2].map((c) => X[p[q] * 3 + c] - X[p[0] * 3 + c])); return a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]); }; return d(x) / d(R); };
const inv = (x: ArrayLike<number>) => ({ invUp: lt.upper.filter((e) => J(x, e) < 0).length, invLo: lt.lower.filter((e) => J(x, e) < 0).length });
// temporal jitter of drawn lip vertices: |x_{t+1}-2x_t+x_{t-1}| (mm), p99 over verts, max over frames
const out = new Float32Array(RX.length);
type Acc = { up: number; lo: number };
function run(poseAt: (f: number) => Pose, frames: number) {
  sim.reset(); sim.setPose(NEUTRAL); sim.step();
  const hist: Float32Array[] = []; const jit: Acc[] = []; let solveMs = 0, renderMs = 0; const it: number[] = [];
  for (let f = 1; f <= frames; f++) {
    sim.setPose(poseAt(f)); const t0 = performance.now(); const r = sim.step(); solveMs += performance.now() - t0; it.push(r.iters);
    const t1 = performance.now(); deformRender(RS, sim.x, out); renderMs += performance.now() - t1;
    hist.push(out.slice()); if (hist.length > 3) hist.shift();
    if (hist.length === 3) { const acc = (vs: number[]) => { const a = vs.map((v) => Math.sqrt([0, 1, 2].reduce((s, c) => s + (hist[2][v * 3 + c] - 2 * hist[1][v * 3 + c] + hist[0][v * 3 + c]) ** 2, 0)) * 1e3).sort((p, q) => p - q); return a[Math.floor(0.99 * (a.length - 1))]; }; jit.push({ up: acc(up), lo: acc(lo) }); }
  }
  return { solveMs: solveMs / frames, renderMs: renderMs / frames, jitUp: Math.max(...jit.map((j) => j.up)), jitLo: Math.max(...jit.map((j) => j.lo)), jitUpMean: jit.reduce((s, j) => s + j.up, 0) / jit.length, jitLoMean: jit.reduce((s, j) => s + j.lo, 0) / jit.length };
}
const rows: any[] = [];
const tf = (p: Pose): Pose => V === 'jawonly' ? { jaw: p.jaw, landmarks: {}, muscles: {} } : V === 'nolm' ? { ...p, landmarks: {} } : V === 'nomus' ? { ...p, muscles: {} } : p;
const names = (process.env.POSES ?? 'Phoneme AA|Phoneme EH|AU 12+25|AU 6+12+25ii|Phoneme V|Phoneme UW').split('|');
for (const lp of LAB_POSES.filter((p) => names.includes(p.name))) {
  const pose = tf(labPose(lp, DEFAULT_VISEMES, sideOf));
  const r = run((f) => lerpPose(NEUTRAL, pose, minJerk(Math.min(1, f / 20))), 60);
  const x = sim.x;
  rows.push({ pose: lp.name, ...Object.fromEntries(Object.entries(LINES).map(([k, ring]) => [k, +rough(x, ring).toFixed(2)])), ...crease((deformRender(RS, x, out), out)), ...inv(x), ...Object.fromEntries(Object.entries(r).map(([k, v]) => [k, +(v as number).toFixed(2)])) });
}
for (const word of (process.env.WORDS ?? 'have a vote').split('|')) {
  const items = makeTimeline(textToVisemes(word, DEFAULT_VISEMES, false), DEFAULT_VISEMES), keys = timelineKeys(items, DEFAULT_VISEMES, sideOf), Tl = timelineLength(items);
  let worst: any = { innerLow: 0, outerLow: 0, innerUp: 0, outerUp: 0, up10: 0, lo10: 0 };
  const frames = Math.ceil((Tl + 0.3) * 60);
  sim.reset();
  const r = run((f) => { const p = tf(poseAt(keys, f / 60, lerpPose)); return p; }, frames);
  // re-run for per-frame spatial maxima
  sim.reset(); sim.setPose(NEUTRAL); sim.step();
  for (let f = 1; f <= frames; f++) { sim.setPose(tf(poseAt(keys, f / 60, lerpPose))); sim.step(); for (const [k, ring] of Object.entries(LINES)) worst[k] = Math.max(worst[k], rough(sim.x, ring)); deformRender(RS, sim.x, out); const c = crease(out); worst.up10 = Math.max(worst.up10, c.up10); worst.lo10 = Math.max(worst.lo10, c.lo10); }
  rows.push({ pose: 'word: ' + word, ...Object.fromEntries(Object.entries(worst).map(([k, v]) => [k, +(v as number).toFixed(2)])), ...Object.fromEntries(Object.entries(r).map(([k, v]) => [k, +(v as number).toFixed(2)])) });
}
console.log(JSON.stringify({ V, upVerts: up.length, loVerts: lo.length, upEdges: eUp.length, loEdges: eLo.length }));
for (const r of rows) console.log(JSON.stringify(r));
