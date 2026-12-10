// Lip gap during a spoken word (decision log 27). Run: npx tsx bench/viseme-sequence.ts  (TXT=<word>, IT=<L-BFGS iterations per frame>, OPTS=<FaceSim options JSON>)
// Prints held F/V/M/rest gaps (inner lip midline 13-14 and lower lip vs upper incisor edge) and the gap at every viseme key of the timeline.
import { readFileSync } from 'node:fs';
import { FaceSim, lerpPose, NEUTRAL } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { GENERIC_MUSCLES } from '../src/sim/anatomy';
import { DEFAULT_VISEMES, makeTimeline, textToVisemes, timelineKeys, timelineLength, poseAt, visemePose } from '../src/sim/visemes';
const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const sim = new FaceSim(obj, { h: 1 / 60, maxIters: +(process.env.IT ?? 6), ...JSON.parse(process.env.OPTS ?? '{}'), mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull }, muscles: GENERIC_MUSCLES });
const R = sim.mesh.rest, sideOf = (id: number) => Math.sign(R[id * 3]) || 1;
// upper incisor edge: lowest point of upper teeth within |x|<5mm
let edge = [0, 1, 0];
for (const p of skull.parts) if (p.kind === 'teeth' && p.bone === 'skull') for (let i = 0; i < p.positions.length; i += 3) if (Math.abs(p.positions[i]) < 0.005 && p.positions[i + 1] < edge[1]) edge = [p.positions[i], p.positions[i + 1], p.positions[i + 2]];
let ledge = [0, -1, 0];
for (const p of skull.parts) if (p.kind === 'teeth' && p.bone === 'jaw') for (let i = 0; i < p.positions.length; i += 3) if (Math.abs(p.positions[i]) < 0.005 && p.positions[i + 1] > ledge[1]) ledge = [p.positions[i], p.positions[i + 1], p.positions[i + 2]];
const mm = (v: number) => (v * 1e3).toFixed(1);
console.log('upper incisor edge', edge.map(mm), 'lower incisor edge', ledge.map(mm));
for (const id of [0, 13, 14, 17]) console.log('rest', id, [0, 1, 2].map((c) => mm(R[id * 3 + c])));
const x = () => sim.x;
const report = (tag: string) => { const X = x(); console.log(tag, 'gap13-14', mm(X[13 * 3 + 1] - X[14 * 3 + 1]), '14 y-edge', mm(X[14 * 3 + 1] - edge[1]), '14 z-edge', mm(X[14 * 3 + 2] - edge[2])); };
sim.reset(); sim.setPose(NEUTRAL); for (let i = 0; i < 60; i++) sim.step(); report('neutral');
for (const n of ['F', 'V', 'M', 'rest']) { const v = DEFAULT_VISEMES.find((r) => r.name === n)!; sim.reset(); const p = visemePose(v, sideOf); for (let i = 0; i < 90; i++) { sim.setPose(lerpPose(NEUTRAL, p, Math.min(1, i / 20))); sim.step(); } report('hold ' + n); }
const names = textToVisemes(process.env.TXT ?? 'havavot', DEFAULT_VISEMES, false);
const items = makeTimeline(names, DEFAULT_VISEMES), keys = timelineKeys(items, DEFAULT_VISEMES, sideOf), T = timelineLength(items);
console.log('sequence', names.join(' '), 'keys', keys.map((k) => k.t.toFixed(2)).join(','));
sim.reset(); const h = 1 / 60;
for (let t = 0; t <= T + 0.2; t += h) { sim.setPose(poseAt(keys, t, lerpPose)); sim.step(); const X = x(); const k = keys.findIndex((q) => Math.abs(q.t - t) < h / 2 + 1e-9); if (k >= 0 || Math.abs(t - 1.5) < h / 2) console.log(t.toFixed(3), k >= 0 ? items[k].name.padEnd(4) : '    ', 'gap', mm(X[13 * 3 + 1] - X[14 * 3 + 1]), 'lowerlip-upperedge y', mm(X[14 * 3 + 1] - edge[1])); }
