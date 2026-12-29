// Do the lips part when their targets part? The app stops the solver after 6 iterations a
// frame. This compares each setting with a converged run of the same words (decision log 44).
//   npx tsx bench/lip-release.ts "words" ITERS LIPBAND_MM [H0]     ->  one line
// error: lip nodes (all layers) against the converged run, same frame; late: worst delay of the
// middle gap crossing 2 mm on opening.
import { makeSim } from './lib/speechSim';
import { DEFAULT_VISEMES, visemePose } from '../src/sim/visemes';
import { coarticulate, MEASURED_VISEMES as M, speechSegments, speechTimeline } from '../src/sim/speech';
const [words, iters, lips, h0 = '1'] = process.argv.slice(2);
const run = (it: number, l: number, h: number) => {
  const { sim, sideOf } = makeSim(), rest = visemePose(DEFAULT_VISEMES[0], sideOf);
  Object.assign(sim.opts, { maxIters: it, contactH0LipBand: l / 1000, contactH0: h });
  const items = speechTimeline(words.split(' ').map((name) => ({ name, stress: true })), M), sg = speechSegments(items, M, sideOf), f = coarticulate(sg);
  for (let i = 0; i < 20; i++) { sim.setPose(rest); sim.step(); }
  const ids = [...new Set(sim.contact!.pairings.filter((p) => !p.surf.rigid).flatMap((p) => [...p.nodes]))], X: number[][] = [], gap: number[] = [];
  const t0 = performance.now();
  for (let i = 0; i / 60 < sg.at(-1)!.end + 0.1; i++) {
    sim.setPose(f(i / 60)); sim.step();
    X.push(ids.flatMap((v) => [0, 1, 2].map((q) => sim.x[v * 3 + q] * 1e3)));
    gap.push((sim.x[40] - sim.x[43]) * 1e3);
  }
  return { X, gap, ms: (performance.now() - t0) / X.length };
};
const ref = run(80, 0, 1), a = run(+iters, +lips, +h0);
let s = 0, n = 0, worst = 0, late = 0;
ref.X.forEach((X, i) => { for (let j = 0; j < X.length; j += 3) { const d = Math.hypot(X[j] - a.X[i][j], X[j + 1] - a.X[i][j + 1], X[j + 2] - a.X[i][j + 2]); s += d * d; n++; worst = Math.max(worst, d); } });
for (let i = 1; i < ref.gap.length; i++) if (ref.gap[i - 1] < 2 && ref.gap[i] >= 2) { let k = i; while (k < a.gap.length && a.gap[k] < 2) k++; late = Math.max(late, k - i); }
console.log(`${words} | iters ${iters} lip band ${lips} mm H0 ${h0} | rms ${Math.sqrt(s / n).toFixed(2)} mm worst ${worst.toFixed(1)} mm late ${late} frames gap err max ${Math.max(...ref.gap.map((g, i) => Math.abs(g - a.gap[i]))).toFixed(1)} mm ${a.ms.toFixed(0)} ms/frame`);
