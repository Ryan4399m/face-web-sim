// Lip and jaw measures of every phoneme pose on the simulated face, reached in 0.33 s from rest and held (app settings: no teeth, 60 Hz),
// in the same channels as the real-speaker data (decision log 43): inner-lip gap, mouth width, lip protrusion,
// chin drop; mm from the closed rest pose. Run: npx tsx bench/speech-shapes.ts [names]
import { lerpPose, minJerk } from '../src/sim/faceSim';
import { channels, makeSim } from './lib/speechSim';
import { DEFAULT_VISEMES, visemePose } from '../src/sim/visemes';
const { sim, sideOf } = makeSim();
const only = process.argv.slice(2);
const pose = (name: string) => visemePose(DEFAULT_VISEMES.find((v) => v.name === name)!, sideOf);
const hold = (name: string) => {
  sim.reset();
  for (let i = 1; i <= 60; i++) { sim.setPose(lerpPose(pose('rest'), pose(name), minJerk(Math.min(1, i / 20)))); sim.step(); }
  return channels(sim);
};
const rest = hold('rest');
console.log('rest gap', (rest[0]).toFixed(2), 'width', rest[1].toFixed(1));
for (const v of DEFAULT_VISEMES.filter((q) => q.name !== 'rest' && (!only.length || only.includes(q.name))))
  console.log(v.name.padEnd(5), hold(v.name).map((x, i) => (x - rest[i]).toFixed(1).padStart(6)).join(' '));
