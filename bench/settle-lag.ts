// Frames until the lip landmarks settle after a pose change, wire off/on (decision log 36). Run: npx tsx bench/settle-lag.ts '[{"rimK":0},{}]'
import { readFileSync } from 'node:fs';
import { FaceSim, lerpPose, NEUTRAL } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { GENERIC_MUSCLES } from '../src/sim/anatomy';
import { LAB_POSES, labPose } from '../src/sim/labPoses';
import { DEFAULT_VISEMES, LIP_LANDMARKS } from '../src/sim/visemes';
const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
for (const o of JSON.parse(process.argv[2])) for (const pn of ['AU 12+25', 'Phoneme EH', 'Phoneme UW']) {
  const sim = new FaceSim(obj, { mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull }, muscles: GENERIC_MUSCLES, ...o });
  const side = (id: number) => Math.sign(sim.mesh.rest[id * 3]) || 1;
  const P = labPose(LAB_POSES.find((p) => p.name === pn)!, DEFAULT_VISEMES, side);
  sim.setPose(NEUTRAL); for (let i = 0; i < 30; i++) sim.step();
  const tr: Float64Array[] = [];
  for (let f = 1; f <= 180; f++) { sim.setPose(lerpPose(NEUTRAL, P, Math.min(1, f / 6))); sim.step(); tr.push(sim.x.slice()); }
  const fin = tr[tr.length - 1]; const err = (x: Float64Array) => Math.max(...LIP_LANDMARKS.map((id) => Math.hypot(x[id*3]-fin[id*3], x[id*3+1]-fin[id*3+1], x[id*3+2]-fin[id*3+2]))) * 1e3;
  const within = (mm: number) => tr.findIndex((x, i) => tr.slice(i).every((y) => err(y) < mm)) + 1;
  console.log(JSON.stringify(o), pn, 'frames to within 1 mm', within(1), '0.5 mm', within(0.5), 'err at f12', err(tr[11]).toFixed(2));
}
