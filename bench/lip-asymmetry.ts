// Upper vs lower lip: drawn-skin creases and frame-to-frame flicker, one cause off at a time (decision log 33).
// Run: V=<default|nocoll|nowall|noteeth|nolips|nobend|iso|it30|jawonly|nolm|nomus> npx tsx bench/lip-asymmetry.ts
// POSES="Phoneme AA|..." WORDS="have a vote|..." select the runs. Prints JSON lines; raw outputs in bench/results/lip-asymmetry/<V>.txt
import { WALL_CFG } from '../src/sim/teethWall';
import { readFileSync, writeFileSync } from 'node:fs';
import { FaceSim, lerpPose, minJerk, NEUTRAL, type Pose } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { DEFAULT_CONTACT } from '../src/sim/contact';
import { decodeSkull } from '../src/sim/skull';
import { GENERIC_MUSCLES, type MuscleDef } from '../src/sim/anatomy';
import { LAB_POSES, labPose, labSkinPose } from '../src/sim/labPoses';
import { DEFAULT_VISEMES, makeTimeline, textToVisemes, timelineKeys, timelineLength, poseAt } from '../src/sim/visemes';
import { layerSurfaces, renderMeshes, deformRender } from '../src/sim/layers';
import { lipTets } from '../src/sim/lipRegion';
if (process.env.WALLCFG) Object.assign(WALL_CFG, JSON.parse(process.env.WALLCFG));
const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const V = process.env.V ?? 'default';
const extra: Record<string, unknown> = {};
// variants combine with '+', e.g. V=rim:5000:0,1,2,3:all+noteeth
const meshExtra: Record<string, unknown> = {};
let muscles: MuscleDef[] = GENERIC_MUSCLES;
for (const v of V.split('+')) {
  if (v === 'nocoll') extra.collision = false;
  if (v === 'nowall') extra.collision = { ...DEFAULT_CONTACT, teethWall: false };
  if (v === 'noteeth') extra.collision = { ...DEFAULT_CONTACT, teeth: false };
  if (v === 'nocrown') extra.collision = { ...DEFAULT_CONTACT, crownsForWallNodes: false };
  if (v === 'nolips') extra.collision = { ...DEFAULT_CONTACT, lips: false };
  if (v === 'nobend') extra.skinBending = 0;
  if (v === 'norim') extra.rimK = 0;
  if (v.startsWith('rimrest:')) extra.rimRest = v.split(':')[1];
  if (v === 'iso') extra.contactH0Dir = 'iso';
  if (v === 'it30') extra.maxIters = 30;
  // lmk:<factor>:<id,id,...>: scale the landmark spring of those ids
  if (v.startsWith('lmk:')) { const [, f, ids] = v.split(':'); extra.landmarkKScale = Object.fromEntries(ids.split(',').map((i) => [+i, +f])); }
  // rim:<k N/m> (rim4: = order 4)[:<layers e.g. 0,1>][:inner|innerLow|all]  lip-rim wire (decision log 35)
  if (v.startsWith('rim:') || v.startsWith('rim4:')) { const [o, k, ly, w] = v.split(':'); extra.rimK = +k; extra.rimOrder = o === 'rim4' ? 4 : 2; if (ly) extra.rimLayers = ly.split(',').map(Number); if (w) extra.rimLines = w; }
  // lipbend:<factor>  bending stiffness factor on lip hinges
  if (v.startsWith('lipbend:')) extra.lipBendScale = +v.split(':')[1];
  if (v.startsWith('spread:')) extra.landmarkSpread = +v.split(':')[1] / 1e3;
  // oor:<outer>:<inner>:<layers e.g. 0,1,2>[:<sigma factor>]  thicker orbicularis oris (decision log 36)
  if (v.startsWith('oor:')) { const [, out, inn, ly, sf] = v.split(':'); muscles = muscles.map((d) => d.name !== 'orbicularis oris' || d.shape.kind !== 'ring' ? d : { ...d, shape: { ...d.shape, outer: +out, inner: +inn }, layers: ly.split(',').map(Number), sigma: d.sigma * (sf ? +sf : 1) }); }
  // setback:<mm>  teeth moved back for contact (decision log 37)
  if (v.startsWith('setback:')) extra.teethSetback = +v.split(':')[1] / 1e3;
  if (v.startsWith('sub:')) meshExtra.subdivide = +v.split(':')[1];
  if (v.startsWith('layers:')) meshExtra.layers = +v.split(':')[1];
}
const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh: { ...DEFAULT_FACE_OPTIONS, ...meshExtra, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull }, muscles, ...extra });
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
// drawn mouth rim (decision log 35): the drawn skin's boundary edges around the mouth hole,
// split lower/upper by rest y, ordered by rest x. Waviness = deviation of each rim vertex
// from a smooth fit of the rim (below), minus the same at rest; max and RMS (mm).
const bEdges = new Map<number, number>();
for (const [k, ts] of edgeTris) if (ts.length === 1) bEdges.set(k, 1);
const rimV = new Set<number>();
for (const k of bEdges.keys()) { const a = Math.floor(k / 1e6), b = k % 1e6; for (const v of [a, b]) if (Math.abs(RX[v * 3] - mc[0]) < 0.035 && Math.abs(RX[v * 3 + 1] - my) < 0.015 && RX[v * 3 + 2] > mc[2] - 0.02) rimV.add(v); }
const cornerX = [...rimV].map((v) => RX[v * 3]); const xL = Math.min(...cornerX), xR = Math.max(...cornerX);
const rimLo = [...rimV].filter((v) => RX[v * 3 + 1] < my && RX[v * 3] > xL + 0.004 && RX[v * 3] < xR - 0.004).sort((a, b) => RX[a * 3] - RX[b * 3]);
const rimUp = [...rimV].filter((v) => RX[v * 3 + 1] >= my && RX[v * 3] > xL + 0.004 && RX[v * 3] < xR - 0.004).sort((a, b) => RX[a * 3] - RX[b * 3]);
const rimArc = (vs: number[]) => { const s = [0]; for (let i = 1; i < vs.length; i++) s.push(s[i - 1] + Math.hypot(...[0, 1, 2].map((c) => RX[vs[i] * 3 + c] - RX[vs[i - 1] * 3 + c]) as [number, number, number])); return s; };
// residual from a least-squares quartic in rest arc length (per coordinate): keeps the smooth
// U shape of an open mouth, leaves bumps shorter than ~1/3 of the rim (the node scale is ~4 mm)
const rimDev = (x: ArrayLike<number>, vs: number[], arc: number[]) => {
  const L = arc[arc.length - 1], t = arc.map((a) => (2 * a) / L - 1), D = 5;
  const A = Array.from({ length: D }, (_, i) => Array.from({ length: D }, (_, j) => t.reduce((s, ti) => s + ti ** (i + j), 0)));
  const fit = (c: number) => { const b = Array.from({ length: D }, (_, i) => vs.reduce((s, v, k) => s + t[k] ** i * x[v * 3 + c], 0)); const M = A.map((r, i) => [...r, b[i]]);
    for (let i = 0; i < D; i++) { let p = i; for (let r = i + 1; r < D; r++) if (Math.abs(M[r][i]) > Math.abs(M[p][i])) p = r; [M[i], M[p]] = [M[p], M[i]]; for (let r = 0; r < D; r++) if (r !== i) { const f = M[r][i] / M[i][i]; for (let q = i; q <= D; q++) M[r][q] -= f * M[i][q]; } }
    return M.map((r, i) => r[D] / r[i]); };
  const co = [0, 1, 2].map(fit);
  return vs.map((v, k) => [0, 1, 2].map((c) => x[v * 3 + c] - co[c].reduce((s, a, i) => s + a * t[k] ** i, 0)));
};
const arcLo = rimArc(rimLo), arcUp = rimArc(rimUp), dev0Lo = rimDev(RX, rimLo, arcLo), dev0Up = rimDev(RX, rimUp, arcUp);
const wav = (x: ArrayLike<number>, vs: number[], arc: number[], d0: number[][]) => { const d = rimDev(x, vs, arc).map((p, i) => Math.hypot(p[0] - d0[i][0], p[1] - d0[i][1], p[2] - d0[i][2]) * 1e3); return { max: Math.max(...d), rms: Math.sqrt(d.reduce((a, b) => a + b * b, 0) / d.length) }; };
const rimWave = (x: ArrayLike<number>) => { const l = wav(x, rimLo, arcLo, dev0Lo), u = wav(x, rimUp, arcUp, dev0Up); return { rimLoMax: l.max, rimLoRms: l.rms, rimUpMax: u.max, rimUpRms: u.rms }; };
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
const tf = (p: Pose): Pose => V.split('+').includes('jawonly') ? { jaw: p.jaw, landmarks: {}, muscles: {} } : V === 'nolm' ? { ...p, landmarks: {} } : V === 'nomus' ? { ...p, muscles: {} } : p;
const names = (process.env.POSES ?? 'Phoneme AA|Phoneme EH|AU 12+25|AU 6+12+25ii|Phoneme V|Phoneme UW').split('|');
for (const lp of LAB_POSES.filter((p) => names.includes(p.name))) {
  const pose = tf(labPose(lp, DEFAULT_VISEMES, sideOf));
  const r = run((f) => lerpPose(NEUTRAL, pose, minJerk(Math.min(1, f / 20))), 60);
  const x = sim.x;
  if (process.env.DUMP) { deformRender(RS, x, out); writeFileSync(`${process.env.DUMP}/${V.replace(/[:,]/g, '_')}--${lp.name.replace(/\W+/g, '_')}.bin`, Buffer.from(out.buffer.slice(0))); writeFileSync(`${process.env.DUMP}/tris.bin`, Buffer.from(new Uint32Array(RS.tris).buffer)); }
  // skin-goal error (the green markers): skin node of each goal landmark vs rest + offset (mm)
  // skin goal = the jaw carrier of the rest position + the skin pose's offset (as the app's green markers)
  const sp = labSkinPose(lp, DEFAULT_VISEMES, sideOf); const cp = new Float64Array(3);
  const gerr = (id: number) => { sim.carrier(id, sp.jaw, cp, 0); const o = sp.landmarks[id]; return Math.hypot(...[0, 1, 2].map((c) => x[id * 3 + c] - cp[c] - o[c]) as [number, number, number]) * 1e3; };
  const ge = Object.keys(sp.landmarks).map((id) => gerr(+id));
  const gapOf = (X: ArrayLike<number>) => (X[13 * 3 + 1] - X[14 * 3 + 1]) * 1e3;
  const goal = { gapMm: gapOf(x), gapGoalMm: gapOf(R) + (sp.landmarks[13]?.[1] ?? 0) * 1e3 - (sp.landmarks[14]?.[1] ?? 0) * 1e3, chinDropMm: (R[17 * 3 + 1] - x[17 * 3 + 1]) * 1e3, goalMean: ge.reduce((a, b) => a + b, 0) / (ge.length || 1), goalMax: Math.max(0, ...ge), d91: (() => { sim.carrier(91, sp.jaw, cp, 0); return [0, 1, 2].map((c) => +((x[91 * 3 + c] - cp[c] - sp.landmarks[91][c]) * 1e3).toFixed(1)).join(','); })(), goal91_321: Math.max(...[91, 321].map((id) => (sp.landmarks[id] ? gerr(id) : 0))) };
  rows.push({ pose: lp.name, ...Object.fromEntries(Object.entries(goal).map(([k, v]) => [k, typeof v === "number" ? +v.toFixed(2) : v])), ...Object.fromEntries(Object.entries(LINES).map(([k, ring]) => [k, +rough(x, ring).toFixed(2)])), ...crease((deformRender(RS, x, out), out)), ...Object.fromEntries(Object.entries(rimWave(out)).map(([k, v]) => [k, +v.toFixed(2)])), ...inv(x), ...Object.fromEntries(Object.entries(r).map(([k, v]) => [k, +(v as number).toFixed(2)])) });
}
for (const word of (process.env.WORDS ?? 'have a vote').split('|')) {
  const items = makeTimeline(textToVisemes(word, DEFAULT_VISEMES, false), DEFAULT_VISEMES), keys = timelineKeys(items, DEFAULT_VISEMES, sideOf), Tl = timelineLength(items);
  let worst: any = { innerLow: 0, outerLow: 0, innerUp: 0, outerUp: 0, up10: 0, lo10: 0, rimLoMax: 0, rimLoRms: 0, rimUpMax: 0, rimUpRms: 0 };
  const frames = Math.ceil((Tl + 0.3) * 60);
  sim.reset();
  const r = run((f) => { const p = tf(poseAt(keys, f / 60, lerpPose)); return p; }, frames);
  // re-run for per-frame spatial maxima
  sim.reset(); sim.setPose(NEUTRAL); sim.step();
  for (let f = 1; f <= frames; f++) { sim.setPose(tf(poseAt(keys, f / 60, lerpPose))); sim.step(); for (const [k, ring] of Object.entries(LINES)) worst[k] = Math.max(worst[k], rough(sim.x, ring)); deformRender(RS, sim.x, out); const c = crease(out); worst.up10 = Math.max(worst.up10, c.up10); worst.lo10 = Math.max(worst.lo10, c.lo10); const rw = rimWave(out) as any; for (const k of ['rimLoMax', 'rimLoRms', 'rimUpMax', 'rimUpRms']) worst[k] = Math.max(worst[k], rw[k]); }
  rows.push({ pose: 'word: ' + word, ...Object.fromEntries(Object.entries(worst).map(([k, v]) => [k, +(v as number).toFixed(2)])), ...Object.fromEntries(Object.entries(r).map(([k, v]) => [k, +(v as number).toFixed(2)])) });
}
console.log(JSON.stringify({ V, rimLoVerts: rimLo.length, rimUpVerts: rimUp.length, upVerts: up.length, loVerts: lo.length, upEdges: eUp.length, loEdges: eLo.length }));
for (const r of rows) console.log(JSON.stringify(r));
