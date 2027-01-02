// How close the skin gets to every tabled pose when only muscles and the jaw move it, against the landmark springs
// (decision log 51). Ramp 0.33 s from rest, hold 0.67 s; error = mean distance of the skin landmarks from where the pose wants them.
// MODE=springs|muscles|jaw, SHARD=i/n; prints one JSON line per pose. LEARN=0: table only, no correction. EFFORT=cost of activation.
// Run: MODE=muscles npx tsx bench/muscle-drive.ts
import { lerpPose, minJerk } from '../src/sim/faceSim';
import { driveSim, type Mode } from './lib/driveSim';
import { DRIVE } from '../src/sim/muscleDrive';
import { LAB_POSES, labPose, labSkinPose } from '../src/sim/labPoses';
import { DEFAULT_VISEMES, LIP_LANDMARKS, visemePose, visemeSkinPose } from '../src/sim/visemes';
import { MEASURED_VISEMES } from '../src/sim/speech';

const s = driveSim((process.env.MODE ?? 'muscles') as Mode, JSON.parse(process.env.OPTS ?? '{}')), { sim, sideOf } = s, [i0, n] = (process.env.SHARD ?? '0/1').split('/').map(Number);
if (process.env.DRIVE) Object.assign(DRIVE, JSON.parse(process.env.DRIVE));
if (process.env.EFFORT) DRIVE.effort = +process.env.EFFORT;
if (process.env.LEARN && s.drive) s.drive.learn = +process.env.LEARN;
const poses = [
  ...DEFAULT_VISEMES.map((v) => ({ set: 'hand-set', name: v.name, p: visemePose(v, sideOf), g: visemeSkinPose(v, sideOf) })),
  ...MEASURED_VISEMES.slice(1).map((v) => ({ set: 'speech', name: v.name, p: visemePose(v, sideOf), g: visemeSkinPose(v, sideOf) })),
  ...LAB_POSES.map((v) => ({ set: 'lab', name: v.name, p: labPose(v, DEFAULT_VISEMES, sideOf), g: labSkinPose(v, DEFAULT_VISEMES, sideOf) })),
].filter((q) => !process.env.ONLY || process.env.ONLY.split(',').includes(q.name));
const rest = visemePose(DEFAULT_VISEMES[0], sideOf), t = new Float64Array(3), r2 = (x: number) => Math.round(x * 100) / 100;
poses.forEach(({ set, name, p, g }, k) => {
  if (k % n !== i0) return;
  s.reset();
  const from = { ...rest, landmarks: Object.fromEntries(Object.keys(p.landmarks).map((id) => [id, rest.landmarks[+id] ?? [0, 0, 0]])) as typeof rest.landmarks };
  let act: Record<string, number> = {};
  const skin = (id: number) => { sim.carrier(id, p.jaw, t, 0); return [0, 1, 2].map((c) => (sim.x[id * 3 + c] - t[c]) * 1e3); };
  let prev: number[] = [], jitter = 0;
  for (let f = 1; f <= 60; f++) { act = s.frame(lerpPose(from, p, minJerk(Math.min(1, f / 20)))); const q = LIP_LANDMARKS.flatMap(skin); if (f > 50) jitter = Math.max(jitter, ...q.map((v, i) => Math.abs(v - prev[i]))); prev = q; }
  const ids = Object.keys(g.landmarks).map(Number), err = (l: number[]) => { const q = l.filter((id) => ids.includes(id)); return r2(q.reduce((a, id) => a + Math.hypot(...skin(id).map((v, c) => v - g.landmarks[id][c] * 1e3)), 0) / q.length); };
  const goal = (id: number, c: number) => g.landmarks[id][c] * 1e3;
  console.log(JSON.stringify({ set, name, err: err(ids), lips: err([...LIP_LANDMARKS]), gap: [r2(goal(13, 1) - goal(14, 1)), r2(skin(13)[1] - skin(14)[1])], corner: [r2(goal(61, 0)), r2(skin(61)[0])], forward: [r2(goal(13, 2)), r2(skin(13)[2])], jitter: r2(jitter), act: Object.fromEntries(Object.entries(act).filter(([, a]) => a > 0.05).map(([m, a]) => [m, r2(a)])) }));
});
