// One jaw opening per syllable (decision log 40): jaw angle and inner-lip gap (13-14) at every phoneme key,
// with and without the rule, on the simulated face with the app's settings (no teeth, 6 iterations, 60 Hz).
// Then: skin error at the lip landmarks of held poses whose jaw the rule changed, for the two ways of
// building them (gains only, or the fitted pose plus the gains on the change).
// Run: npx tsx bench/jaw-rule.ts  (PART=words|held, WORDS="a|b", PHON="E A L TH|..." for phoneme names)
import { readFileSync } from 'node:fs';
import { FaceSim, lerpPose, NEUTRAL, type Pose } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { GENERIC_MUSCLES } from '../src/sim/anatomy';
import { carrierOf } from '../src/sim/photoPose';
import { applyGains } from '../src/sim/muscleTargets';
import { DEFAULT_VISEMES, LIP_LANDMARKS, makeTimeline, poseAt, syllableJaw, textToVisemes, timelineKeys, timelineLength, visemePose, visemeSkinPose } from '../src/sim/visemes';
const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull }, muscles: GENERIC_MUSCLES });
sim.setTeeth(false);
const R = sim.mesh.rest, sideOf = (id: number) => Math.sign(R[id * 3]) || 1;
const V = (n: string) => DEFAULT_VISEMES.find((v) => v.name === n)!;
const restPose = visemePose(V('rest'), sideOf);
let ms = [0, 0], frames = [0, 0];
const run = (names: string[], rule: boolean) => {
  const items = makeTimeline(names, DEFAULT_VISEMES), keys = timelineKeys(items, DEFAULT_VISEMES, sideOf, rule), T = timelineLength(items);
  sim.reset();
  for (let i = 0; i < 60; i++) { sim.setPose(restPose); sim.step(); }
  const gap = keys.map(() => 0);
  for (let f = 0; f / 60 <= T; f++) {
    const t = f / 60, t0 = performance.now();
    sim.setPose(poseAt(keys, t, lerpPose)); sim.step();
    ms[+rule] += performance.now() - t0; frames[+rule]++;
    keys.forEach((k, i) => { if (Math.abs(k.t - t) <= 1 / 120 + 1e-9) gap[i] = (sim.x[13 * 3 + 1] - sim.x[14 * 3 + 1]) * 1e3; });
  }
  return keys.map((k, i) => ({ name: items[i].name, jaw: (k.pose.jaw * 180) / Math.PI, gap: gap[i] })).slice(1, -1);
};
const seqs = [
  ...(process.env.WORDS ?? 'health|frog|kick|piano|open|have a vote').split('|').map((w) => [w, textToVisemes(w, DEFAULT_VISEMES, false)] as const),
  ...(process.env.PHON ?? 'E A L TH|F R O K').split('|').map((w) => [`phonemes ${w}`, textToVisemes(w, DEFAULT_VISEMES, true)] as const),
];
const part = process.env.PART; // words | held; default both
if (part !== 'held') for (const [label, names] of seqs) {
  console.log(`\n${label}`);
  for (const rule of [false, true]) console.log(rule ? '  rule ' : '  table', run(names, rule).map((r) => `${r.name} ${r.jaw.toFixed(1)}deg/${r.gap.toFixed(1)}mm`).join('  '));
}
if (part !== 'held') console.log(`\nms/frame: table ${(ms[0] / frames[0]).toFixed(1)}, rule ${(ms[1] / frames[1]).toFixed(1)}`);

const held = (p: Pose, goal: Pose) => {
  sim.reset();
  for (let i = 0; i < 90; i++) { sim.setPose(lerpPose(NEUTRAL, p, Math.min(1, i / 30))); sim.step(); }
  // landmark offsets are relative to the point carried along by the jaw
  return LIP_LANDMARKS.reduce((a, id) => { const at = carrierOf(R, id, goal.jaw, sim.mesh.jawPivot, sim.mesh.mouthCenter[1]); return a + Math.hypot(...[0, 1, 2].map((c) => sim.x[id * 3 + c] - at[c] - goal.landmarks[id][c])); }, 0) / LIP_LANDMARKS.length * 1e3;
};
if (part !== 'words') console.log('\nheld pose, mean skin error at the lip landmarks (mm): gains only | fitted + gains on the change');
const seen = new Set<string>();
if (part !== 'words') for (const [, names] of seqs) syllableJaw(names, DEFAULT_VISEMES).forEach((jaw, i) => {
  const v = V(names[i]), key = `${v.name}@${jaw}`;
  if (jaw === v.jaw || seen.has(key)) return;
  seen.add(key);
  const goal = visemeSkinPose({ ...v, jaw }, sideOf);
  console.log(`  ${key.padEnd(8)} (table ${v.jaw}, error there ${held(visemePose(v, sideOf), visemeSkinPose(v, sideOf)).toFixed(2)}): ${held(applyGains(goal), goal).toFixed(2)} | ${held(visemePose(v, sideOf, jaw), goal).toFixed(2)}`);
});
// incisor drop per degree of jaw rotation, to compare the table with published millimetres
const drop = (deg: number) => { const c = sim.mesh.jawPivot, i = [0, R[14 * 3 + 1] - c[1], R[14 * 3 + 2] - 0.012 - c[2]], a = (deg * Math.PI) / 180; return Math.hypot(i[1] * (Math.cos(a) - 1) - i[2] * Math.sin(a), i[1] * Math.sin(a) + i[2] * (Math.cos(a) - 1)) * 1e3; };
if (part !== 'words') console.log('\nlower-incisor travel (mm):', [4, 6, 12].map((d) => `${d}deg ${drop(d).toFixed(1)}`).join(', '));
