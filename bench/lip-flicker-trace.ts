// Per-frame trace of the lower lip: frame-to-frame jump of lip nodes (p99, worst node), teeth-wall and contact energy,
// tag changes, solver residual (decision log 34). Run: [WORD="have a vote" | POSE="Phoneme AA"] [LAYER=0] [NOWALL=1|NOTEETH=1|NOWARM=1] [IT=30] [WALLCFG=json] npx tsx bench/lip-flicker-trace.ts
import { readFileSync } from 'node:fs';
import { FaceSim, lerpPose, minJerk, NEUTRAL } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { DEFAULT_CONTACT, contactReport, contactEnergy } from '../src/sim/contact';
import { teethWallEnergy, WALL_CFG } from '../src/sim/teethWall';
import { decodeSkull } from '../src/sim/skull';
import { GENERIC_MUSCLES } from '../src/sim/anatomy';
import { LAB_POSES, labPose } from '../src/sim/labPoses';
import { DEFAULT_VISEMES, makeTimeline, textToVisemes, timelineKeys, timelineLength, poseAt } from '../src/sim/visemes';
const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const coll = process.env.NOTEETH ? { ...DEFAULT_CONTACT, teeth: false } : process.env.NOWALL ? { ...DEFAULT_CONTACT, teethWall: false } : DEFAULT_CONTACT;
const sim = new FaceSim(obj, { h: 1 / 60, maxIters: +(process.env.IT ?? 6), mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull }, muscles: GENERIC_MUSCLES, collision: coll, jawWarmStart: !process.env.NOWARM, ...(process.env.SIMOPTS ? JSON.parse(process.env.SIMOPTS) : {}) });
const m = sim.mesh, R = m.rest, S = m.nSurf, my = m.mouthCenter[1];
const sideOf = (id: number) => Math.sign(R[id * 3]) || 1;
if (process.env.WALLCFG) Object.assign(WALL_CFG, JSON.parse(process.env.WALLCFG));
const pose = labPose(LAB_POSES.find((p) => p.name === (process.env.POSE ?? 'Phoneme AA'))!, DEFAULT_VISEMES, sideOf);
const lo: number[] = []; for (let v = 0; v < m.nNodes; v++) if (!m.bone[v] && Math.abs(R[v*3]) < 0.03 && R[v*3+1] < my && R[v*3+1] > my - 0.02 && (process.env.LAYER === undefined || Math.floor(v / S) === +process.env.LAYER)) lo.push(v);
sim.reset(); sim.setPose(NEUTRAL); sim.step();
const H: Float64Array[] = [];
const WORD = process.env.WORD; const items = WORD ? makeTimeline(textToVisemes(WORD, DEFAULT_VISEMES, false), DEFAULT_VISEMES) : []; const keys = WORD ? timelineKeys(items, DEFAULT_VISEMES, sideOf) : []; const NF = WORD ? Math.ceil((timelineLength(items) + 0.3) * 60) : 60;
for (let f = 1; f <= NF; f++) {
  sim.setPose(WORD ? poseAt(keys, f / 60, lerpPose) : lerpPose(NEUTRAL, pose, minJerk(Math.min(1, f / 20)))); const r = sim.step(); H.push(sim.x.slice()); if (H.length > 3) H.shift();
  if (H.length < 3) continue;
  let best = 0, bv = -1; const acc: number[] = [];
  for (const v of lo) { const a = Math.hypot(...[0,1,2].map((c) => H[2][v*3+c] - 2*H[1][v*3+c] + H[0][v*3+c])) * 1e3; acc.push(a); if (a > best) { best = a; bv = v; } }
  acc.sort((a, b) => a - b); (globalThis as any).P ??= []; (globalThis as any).P.push(acc[Math.floor(0.99*(acc.length-1))]);
  const rep = sim.contact ? contactReport(sim.contact, sim.x) : { active: 0, boneMin: 0 };
  const c = sim.contact!; const Ew = c.wall ? teethWallEnergy(c.wall, c.jaw, sim.x) : 0; const Ec = contactEnergy(c, sim.x) - Ew; const tags = c.wall ? Array.from(c.wall.tag).join('') : '';
  (globalThis as any).pt ??= tags; let dt = 0; for (let i = 0; i < tags.length; i++) if (tags[i] !== (globalThis as any).pt[i]) dt++; (globalThis as any).pt = tags;
  console.log(f, 'Ewall', (Ew*1e6).toFixed(1), 'Ecnt', (Ec*1e6).toFixed(1), 'tagchg', dt, 'jaw', (sim.contact!.jaw*180/Math.PI).toFixed(1), 'p99', acc[Math.floor(0.99*(acc.length-1))].toFixed(2), 'max', best.toFixed(2), 'node', bv, 'layer', Math.floor(bv / S), 'id', bv % S, 'x,y,z mm', [0,1,2].map((c) => ((R[bv*3+c] - m.mouthCenter[c])*1e3).toFixed(1)).join(','), 'active', rep.active, 'iters', r.iters, 'conv', r.converged, 'g', r.gradInf.toExponential(1));
}

const P = (globalThis as any).P as number[]; console.log('SUMMARY maxP99', Math.max(...P).toFixed(2), 'meanP99', (P.reduce((a,b)=>a+b)/P.length).toFixed(2), 'framesOver2', P.filter((p)=>p>2).length);
