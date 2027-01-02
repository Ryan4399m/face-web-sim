// Running speech with muscles and jaw only against landmark springs (decision log 51). The wanted skin motion of typed
// sentences (coarticulated measured sounds) is compared with the simulated skin at 60 Hz: per channel the mean error (mm),
// correlation and slope simulated / wanted, the opening left between the lips at every P, B and M (lips that touch leave about 0.5), and the solve time.
// MODE=springs|muscles, DRIVE / OPTS = JSON with other settings; one JSON line. Run: MODE=muscles npx tsx bench/muscle-speech.ts
import { driveSim, type Mode } from './lib/driveSim';
import { DRIVE } from '../src/sim/muscleDrive';
import { setDrive } from '../src/sim/muscleTargets';
import { coarticulate, MEASURED_VISEMES, parseDictionary, speechSegments, speechTimeline, textToSounds } from '../src/sim/speech';
import { pack } from '../tools/pack-cmudict.mjs';

Object.assign(DRIVE, JSON.parse(process.env.DRIVE ?? '{}'));
const TEXT = ['I ate an apple and jumped', 'the mushroom is under the blue trampoline', 'my papa wants to move the boat', 'he will allow a rare lie'];
const mode = (process.env.MODE ?? 'muscles') as Mode, s = driveSim(mode, JSON.parse(process.env.OPTS ?? '{}')), { sim, sideOf } = s, dict = parseDictionary(pack());
const NAMES = ['opening', 'width', 'upper lip forward', 'lower lip forward'], t = new Float64Array(3);
const W: number[][] = NAMES.map(() => []), S: number[][] = NAMES.map(() => []), closures: number[] = [], goals: number[] = [], ms: number[] = [];
for (const text of TEXT) {
  const items = speechTimeline(textToSounds(text, MEASURED_VISEMES, false, dict).sounds, MEASURED_VISEMES), end = items.reduce((a, b) => a + b.duration, 0);
  setDrive('muscles'); // goals: where the skin should go
  const goalSegs = speechSegments(items, MEASURED_VISEMES, sideOf), goal = coarticulate(goalSegs);
  const wanted = Array.from({ length: Math.ceil(end * 60) }, (_, i) => goal(i / 60));
  setDrive(mode === 'springs' ? 'springs' : 'muscles');
  const pose = coarticulate(speechSegments(items, MEASURED_VISEMES, sideOf));
  s.reset();
  for (let i = 0; i < 40; i++) s.frame(pose(0));
  const gap: number[] = [], wantGap: number[] = [];
  wanted.forEach((g, i) => {
    const t0 = performance.now(); s.frame(pose(i / 60)); ms.push(performance.now() - t0);
    const want = (id: number) => { sim.carrier(id, g.jaw, t, 0); return [0, 1, 2].map((c) => (t[c] + g.landmarks[id][c]) * 1e3); }, got = (id: number) => [0, 1, 2].map((c) => sim.x[id * 3 + c] * 1e3);
    const ch = (p: (id: number) => number[]) => [Math.max(0.4, p(13)[1] - p(14)[1]), p(291)[0] - p(61)[0], p(0)[2], p(17)[2]];
    ch(want).forEach((v, c) => W[c].push(v)); ch(got).forEach((v, c) => S[c].push(v));
    wantGap.push(want(13)[1] - want(14)[1]);
    gap.push(got(13)[1] - got(14)[1]);
  });
  for (const q of goalSegs.map((x, k) => ({ x, n: items[k].name })).filter((x) => /^[PBM]$/.test(x.n))) {
    const least = (a: number[]) => Math.min(...a.slice(Math.floor(q.x.start * 60), Math.ceil(q.x.end * 60) + 3));
    closures.push(least(gap)); goals.push(least(wantGap));
  }
}
const mean = (a: number[]) => a.reduce((x, y) => x + y, 0) / a.length, r = (x: number) => Math.round(x * 100) / 100;
const out: Record<string, object> = {};
NAMES.forEach((n, c) => {
  const a = W[c], b = S[c], ma = mean(a), mb = mean(b);
  const cov = mean(a.map((v, i) => (v - ma) * (b[i] - mb))), va = mean(a.map((v) => (v - ma) ** 2)), vb = mean(b.map((v) => (v - mb) ** 2));
  out[n] = { errMm: r(mean(a.map((v, i) => Math.abs(v - b[i])))), corr: r(cov / Math.sqrt(va * vb)), slope: r(cov / va) };
});
ms.sort((a, b) => a - b);
console.log(JSON.stringify({ mode, frames: ms.length, ...out, openingAtPBM: closures.map(r), wantedAtPBM: goals.map(r), msMedian: r(ms[ms.length >> 1]), ms95: r(ms[Math.floor(ms.length * 0.95)]) }));
