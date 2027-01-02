// How far the lips part for the vowel of short words, and whether P, B and M still meet (decision log 52).
// Peak opening (mm above rest, landmarks 13-14) inside the vowel's slot and smallest inside each lip closure:
// wanted = coarticulated skin goal, got = simulated skin. MODE=springs|muscles, WORDS="pup tut ...".
//   MODE=muscles npx tsx bench/vowel-opening.ts
import { driveSim, type Mode } from './lib/driveSim';
import { coarticulate, MEASURED_VISEMES, parseDictionary, speechSegments, speechTimeline, textToSounds } from '../src/sim/speech';
import { pack } from '../tools/pack-cmudict.mjs';

const iters = +(process.env.ITERS ?? 6), mode = (process.env.MODE ?? 'muscles') as Mode, s = driveSim(mode, { maxIters: iters, ...JSON.parse(process.env.OPTS ?? '{}') }), { sim, sideOf } = s, dict = parseDictionary(pack()), t = new Float64Array(3);
const words = (process.env.WORDS ?? 'pup bub mum tut fuf lul cup pop pip papa peep').split(' ');
const vowels = new Set(MEASURED_VISEMES.filter((v) => v.kind === 'v').map((v) => v.name));
for (const w of words) {
  const items = speechTimeline(textToSounds(w, MEASURED_VISEMES, false, dict).sounds, MEASURED_VISEMES), segs = speechSegments(items, MEASURED_VISEMES, sideOf), f = coarticulate(segs);
  s.reset();
  for (let i = 0; i < 40; i++) s.frame(f(0));
  const rest = (sim.x[13 * 3 + 1] - sim.x[14 * 3 + 1]) * 1e3, want: number[] = [], got: number[] = [], jaw: number[] = [];
  const goal = (i: number) => { const p = f(i / 60), y = [13, 14].map((id) => { sim.carrier(id, p.jaw, t, 0); return t[1] + p.landmarks[id][1]; }); jaw.push((p.jaw * 180) / Math.PI); return (y[0] - y[1]) * 1e3; };
  for (let i = 0; i / 60 < segs.at(-1)!.end; i++) { want.push(goal(i)); s.frame(f(i / 60)); got.push((sim.x[13 * 3 + 1] - sim.x[14 * 3 + 1]) * 1e3 - rest); }
  const out = items.map((it, k) => {
    const cut = (a: number[]) => a.slice(Math.floor(segs[k].start * 60), Math.ceil(segs[k].end * 60) + 1), lip = /^[PBM]$/.test(it.name), pick = lip ? Math.min : Math.max;
    return it.name === 'rest' ? '' : `${it.name} ${(it.duration * 1e3).toFixed(0)}ms want ${pick(...cut(want)).toFixed(1)} got ${pick(...cut(got)).toFixed(1)}${vowels.has(it.name) ? ` jaw ${Math.max(...cut(jaw)).toFixed(1)}` : ''}`;
  }).filter(Boolean);
  console.log(`${mode} ${w}: ${out.join(' | ')}`);
  if (process.env.TRACE) console.log(got.map((g, i) => `${i}:${want[i].toFixed(1)}/${g.toFixed(1)}`).join(' '));
}
