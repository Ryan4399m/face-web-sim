// Smoothness of the motion between phonemes (decision log 41).
// 1. Jaw target alone: peak speed and acceleration, how far the keys are missed, overshoot, per method.
// 2. On the simulated face (app settings: no teeth, 6 iterations, 60 Hz): jaw and inner-lip gap (13-14) at each
//    phoneme, peak opening/closing speed of the gap, and the smallest gap near M/B/P keys.
// Run: npx tsx bench/speech-smoothness.ts   (PART=target|sim, WORDS="a|b")
import { readFileSync } from 'node:fs';
import { FaceSim, lerpPose, type Pose } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { GENERIC_MUSCLES } from '../src/sim/anatomy';
import { DEFAULT_VISEMES, makeTimeline, poseAt, smoothTimeline, textToVisemes, timelineKeys, timelineLength, type TimelineKey } from '../src/sim/visemes';
const words = (process.env.WORDS ?? 'frog|health|have a vote|papa|the cat sat').split('|');
const deg = (p: Pose) => (p.jaw * 180) / Math.PI;
const methods: [string, (k: TimelineKey[]) => (t: number) => Pose][] = [
  ['stop at each (before)', (k) => (t) => poseAt(k, t, lerpPose)],
  ...[0, 15, 25, 35, 50].map((ms) => [`flow, ${ms} ms`, (k: TimelineKey[]) => smoothTimeline(k, ms / 1e3)] as [string, (k: TimelineKey[]) => (t: number) => Pose]),
  ['flow, 25 ms, all sounds may undershoot', (k) => smoothTimeline(k.map((q) => ({ ...q, reach: false })), 0.025)],
];
const timeline = (w: string, sideOf: (id: number) => number) => {
  const items = makeTimeline(textToVisemes(w, DEFAULT_VISEMES, false), DEFAULT_VISEMES);
  return { items, keys: timelineKeys(items, DEFAULT_VISEMES, sideOf), T: timelineLength(items) };
};
if (process.env.PART !== 'sim') {
  console.log('jaw target, worst over', words.join(', '));
  for (const [name, make] of methods) {
    let v = 0, a = 0, missC = 0, missV = 0, over = 0;
    for (const w of words) {
      const { keys, T } = timeline(w, (id) => (id === 61 ? -1 : id === 291 ? 1 : 0)), f = make(keys), h = 0.002, top = Math.max(...keys.map((k) => deg(k.pose)));
      const y = Array.from({ length: Math.ceil(T / h) }, (_, i) => deg(f(i * h)));
      for (let i = 1; i < y.length - 1; i++) { v = Math.max(v, Math.abs(y[i + 1] - y[i - 1]) / (2 * h)); a = Math.max(a, Math.abs(y[i + 1] - 2 * y[i] + y[i - 1]) / h / h); over = Math.max(over, y[i] - top, -y[i]); }
      for (const k of keys) { const e = Math.abs(deg(f(k.t)) - deg(k.pose)); if (k.reach) missC = Math.max(missC, e); else missV = Math.max(missV, e); }
    }
    console.log(`  ${name.padEnd(40)} ${v.toFixed(0)} deg/s  ${a.toFixed(0)} deg/s^2  missed: consonants ${missC.toFixed(2)}, vowels ${missV.toFixed(2)} deg  overshoot ${over.toFixed(2)} deg`);
  }
}
if (process.env.PART !== 'target') {
  const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
  const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
  const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull }, muscles: GENERIC_MUSCLES });
  sim.setTeeth(false);
  const R = sim.mesh.rest, sideOf = (id: number) => Math.sign(R[id * 3]) || 1;
  for (const w of words) {
    console.log(`\n${w} (simulated face)`);
    const { items, keys, T } = timeline(w, sideOf);
    for (const [name, make] of [methods[0], methods[3], methods[6]]) {
      const f = make(keys);
      sim.reset();
      for (let i = 0; i < 60; i++) { sim.setPose(keys[0].pose); sim.step(); }
      const gaps: number[] = []; let ms = 0;
      for (let i = 0; i / 60 <= T; i++) { const t0 = performance.now(); sim.setPose(f(i / 60)); sim.step(); ms += performance.now() - t0; gaps.push((sim.x[13 * 3 + 1] - sim.x[14 * 3 + 1]) * 1e3); }
      const speed = Math.max(...gaps.slice(1).map((g, i) => Math.abs(g - gaps[i]) * 60));
      const at = keys.map((k, i) => `${items[i].name} ${deg(f(k.t)).toFixed(1)}deg/${(items[i].name === 'M' ? Math.min(...gaps.filter((_, j) => Math.abs(j / 60 - k.t) < 0.03)) : gaps[Math.round(k.t * 60)]).toFixed(1)}mm`).slice(1, -1);
      console.log(`  ${name.padEnd(40)} ${at.join('  ')}  | peak lip speed ${speed.toFixed(0)} mm/s, ${(ms / gaps.length).toFixed(1)} ms/frame`);
    }
  }
}
