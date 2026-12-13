// Does the mouth come back to its rest shape after a spoken word? (decision log 30)
// Run: npx tsx bench/speech-rest.ts  (WORDS="a|b|..." OPTS=<FaceSim options JSON> TAG=<label>)
// For each word: settle the rest pose, play the word's timeline at 60 Hz (6 L-BFGS iterations
// per frame, as in the app), hold rest for 1 s, then compare the lip nodes with the held rest:
// max deviation (mm; all layers, and the skin layer alone), lateral lower lip height change (mean of inner lower lip 88/178/402/318 minus
// held, mm), the number of lip nodes more than 2 mm off, the width of the narrowest O
// (corners 61-291, mm; O keys only) and the mean frame time.
import { WALL_CFG } from '../src/sim/teethWall';
import { readFileSync } from 'node:fs';
import { FaceSim, lerpPose } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { GENERIC_MUSCLES } from '../src/sim/anatomy';
import { DEFAULT_VISEMES, makeTimeline, textToVisemes, timelineKeys, timelineLength, poseAt, visemePose } from '../src/sim/visemes';
if (process.env.WALLCFG) Object.assign(WALL_CFG, JSON.parse(process.env.WALLCFG));
const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const opts = JSON.parse(process.env.OPTS ?? '{}');
const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, ...opts, mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull }, muscles: GENERIC_MUSCLES });
const R = sim.mesh.rest, S = sim.mesh.nSurf, sideOf = (id: number) => Math.sign(R[id * 3]) || 1;
const my = sim.mesh.mouthCenter[1];
// lip nodes: all layers within 25 mm (x) / 12 mm (y) of the mouth centre
const lip: number[] = [];
for (let v = 0; v < sim.mesh.nNodes; v++) if (!sim.mesh.bone[v] && Math.abs(R[v * 3]) < 0.025 && Math.abs(R[v * 3 + 1] - my) < 0.012) lip.push(v);
const LOWER = [88, 178, 402, 318];
const restPose = visemePose(DEFAULT_VISEMES.find((r) => r.name === 'rest')!, sideOf);
const settle = (n: number) => { for (let i = 0; i < n; i++) { sim.setPose(restPose); sim.step(); } };
sim.reset(); settle(90);
const held = sim.x.slice();
const words = (process.env.WORDS ?? 'have a vote|havavot|papa|mama|father|boot|wow|yeah|the cat sat|open').split('|');
const rows: Record<string, number | string>[] = [];
let frames = 0, ms = 0;
for (const word of words) {
  const names = textToVisemes(word, DEFAULT_VISEMES, false);
  const items = makeTimeline(names, DEFAULT_VISEMES), keys = timelineKeys(items, DEFAULT_VISEMES, sideOf), T = timelineLength(items);
  sim.reset(); settle(60);
  let oMin = Infinity;
  const oKeys = keys.filter((_, i) => items[i].name === 'O' || items[i].name === 'UW' || items[i].name === 'W').map((k) => k.t);
  for (let f = 0; f / 60 <= T + 1; f++) {
    const t = f / 60;
    sim.setPose(poseAt(keys, t, lerpPose));
    const t0 = performance.now(); sim.step(); ms += performance.now() - t0; frames++;
    if (oKeys.some((k) => Math.abs(t - k) < 0.1)) oMin = Math.min(oMin, (sim.x[291 * 3] - sim.x[61 * 3]) * 1e3);
  }
  const X = sim.x;
  let dmax = 0, dskin = 0, off = 0, worst = -1;
  for (const v of lip) { const d = Math.hypot(X[v * 3] - held[v * 3], X[v * 3 + 1] - held[v * 3 + 1], X[v * 3 + 2] - held[v * 3 + 2]) * 1e3; if (d > dmax) { dmax = d; worst = v; } if (v < S) dskin = Math.max(dskin, d); if (d > 2) off++; }
  if (process.env.VERBOSE) console.log(word, 'worst node', worst, 'layer', Math.floor(worst / S), 'id', worst % S, 'rest', [0, 1, 2].map((c) => (R[worst * 3 + c] * 1e3).toFixed(1)).join(','), 'held', [0, 1, 2].map((c) => (held[worst * 3 + c] * 1e3).toFixed(1)).join(','), 'end', [0, 1, 2].map((c) => (X[worst * 3 + c] * 1e3).toFixed(1)).join(','));
  const dy = LOWER.reduce((a, v) => a + (X[v * 3 + 1] - held[v * 3 + 1]) * 1e3, 0) / LOWER.length;
  rows.push({ word, phonemes: names.join(' '), maxDev: +dmax.toFixed(1), maxDevSkin: +dskin.toFixed(1), lowerLipDy: +dy.toFixed(1), nodesOff2mm: off, narrowestO: Number.isFinite(oMin) ? +oMin.toFixed(1) : '-' });
}
console.log(process.env.TAG ?? JSON.stringify(opts), `lip nodes ${lip.length}, mean ${(ms / frames).toFixed(1)} ms/frame`);
console.table(rows);
const wm = rows.map((r) => r.maxDev as number), ws = rows.map((r) => r.maxDevSkin as number);
console.log('summary', JSON.stringify({ tag: process.env.TAG, meanMaxDev: +(wm.reduce((a, b) => a + b) / wm.length).toFixed(2), worst: Math.max(...wm), meanMaxDevSkin: +(ws.reduce((a, b) => a + b) / ws.length).toFixed(2), worstSkin: Math.max(...ws), wordsOff: rows.filter((r) => (r.nodesOff2mm as number) > 0).length, msPerFrame: +(ms / frames).toFixed(1) }));
