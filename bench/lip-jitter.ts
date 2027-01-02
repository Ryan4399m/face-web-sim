// Frame-to-frame jitter of the lips while the app's default face speaks (decision log 56).
// At 60 Hz, for every skin node within 14 mm of a lip landmark: the zigzag h = |x(t) - (x(t-1) + x(t+1)) / 2| in
// frames where the motion turns back twice in a row (velocity changes sign at t and at t+1 along the same direction);
// smooth motion gives 0. Prints one line per word: mean and 99.9th percentile of h (mm), zigzag of the activations
// (mean per frame, summed over muscles), widest opening per sound, corner-to-corner width and lip forwardness (mm).
// WORDS="blue pup" MODE=muscles|springs ITERS=6 LEARN=0.2 TEETH=1 COLL=0 K=2e4 SB=0 OPTS='{}' TRACE=1   npx tsx bench/lip-jitter.ts
import { driveSim, type Mode } from './lib/driveSim';
import { DEFAULT_CONTACT } from '../src/sim/contact';
import { LIP_LANDMARKS } from '../src/sim/visemes';
import { coarticulate, MEASURED_VISEMES as M, parseDictionary, speechSegments, speechTimeline, textToSounds } from '../src/sim/speech';
import { pack } from '../tools/pack-cmudict.mjs';
if (process.env.DRIVE) Object.assign((await import('../src/sim/muscleDrive') as { DRIVE?: object }).DRIVE ?? {}, JSON.parse(process.env.DRIVE));
const E = process.env, mode = (E.MODE ?? 'muscles') as Mode;
const s = driveSim(mode, { maxIters: +(E.ITERS ?? 6), ...(E.K ? { collision: { ...DEFAULT_CONTACT, k: +E.K } } : {}), ...(E.SB ? { teethSetback: +E.SB / 1000 } : {}), ...JSON.parse(E.OPTS ?? '{}') }), { sim, sideOf } = s, dict = parseDictionary(pack());
if (E.LEARN && s.drive) s.drive.learn = +E.LEARN;
if (E.TEETH) sim.setTeeth(true);
if (E.COLL === '0') sim.collisionsEnabled = false;
const R = sim.mesh.rest, near: number[] = [];
for (let i = 0; i < sim.mesh.nSurf; i++) if (LIP_LANDMARKS.some((l) => Math.hypot(R[i * 3] - R[l * 3], R[i * 3 + 1] - R[l * 3 + 1], R[i * 3 + 2] - R[l * 3 + 2]) < 0.014)) near.push(i);
for (const w of (E.WORDS ?? 'blue pup tut lul').split(' ')) {
  const items = speechTimeline(textToSounds(w, M, false, dict).sounds, M), segs = speechSegments(items, M, sideOf), f = coarticulate(segs);
  s.reset();
  for (let i = 0; i < 40; i++) s.frame(f(0));
  const X: Float64Array[] = [], A: Record<string, number>[] = [], x0 = Float64Array.from(sim.x), at = (x: Float64Array, id: number, c: number) => (x[id * 3 + c] - x0[id * 3 + c]) * 1e3;
  const t0 = performance.now();
  for (let i = 0; i / 60 < segs.at(-1)!.end; i++) { A.push({ ...s.frame(f(i / 60)) }); X.push(Float64Array.from(sim.x)); }
  const ms = (performance.now() - t0) / X.length, zig = (a: number, b: number, c: number, d: number) => ((b - a) * (c - b) < 0 && (c - b) * (d - c) < 0 ? Math.abs(b - (a + c) / 2) : 0);
  const H: number[] = [], perFrame: number[] = [];
  for (let i = 1; i < X.length - 2; i++) { let m = 0; for (const v of near) { const h = Math.hypot(...[0, 1, 2].map((c) => zig(X[i - 1][v * 3 + c], X[i][v * 3 + c], X[i + 1][v * 3 + c], X[i + 2][v * 3 + c]) * 1e3)); H.push(h); m = Math.max(m, h); } perFrame.push(m); }
  const names = Object.keys(A[0]); let act = 0;
  for (let i = 1; i < A.length - 2; i++) for (const n of names) act += zig(A[i - 1][n] ?? 0, A[i][n] ?? 0, A[i + 1][n] ?? 0, A[i + 2][n] ?? 0);
  const S = [...H].sort((a, b) => a - b), r = (x: number) => x.toFixed(2);
  const cut = (k: number) => X.slice(Math.floor(segs[k].start * 60), Math.ceil(segs[k].end * 60) + 1);
  const shape = items.map((it, k) => it.name === 'rest' ? '' : `${it.name} gap ${r(Math[/^[PBM]$/.test(it.name) ? 'min' : 'max'](...cut(k).map((x) => at(x, 13, 1) - at(x, 14, 1))))} width ${r(Math.min(...cut(k).map((x) => at(x, 291, 0) - at(x, 61, 0))))} fwd ${r(Math.max(...cut(k).map((x) => at(x, 0, 2))))}/${r(Math.max(...cut(k).map((x) => at(x, 17, 2))))}`).filter(Boolean).join(' | ');
  console.log(`${w} [${mode}${E.TAG ? ' ' + E.TAG : ''}] jitter mean ${(H.reduce((a, b) => a + b, 0) / H.length * 1e3).toFixed(1)} um p99.9 ${r(S[Math.floor(S.length * 0.999)])} max ${r(S.at(-1)!)} mm, frames > 0.2 mm: ${perFrame.filter((x) => x > 0.2).length}/${perFrame.length}, activation ${r(act / A.length * 100)}%/frame, ${ms.toFixed(0)} ms | ${shape}`);
  if (E.NODES) { const top = near.map((v) => { let m = 0, f = 0; for (let i = 1; i < X.length - 2; i++) { const h = Math.hypot(...[0, 1, 2].map((c) => zig(X[i - 1][v * 3 + c], X[i][v * 3 + c], X[i + 1][v * 3 + c], X[i + 2][v * 3 + c]) * 1e3)); if (h > m) { m = h; f = i; } } return { v, m, f }; }).sort((a, b) => b.m - a.m).slice(0, 12); console.log(top.map((q) => `${q.v}@${q.f} ${r(q.m)} (${[0, 1, 2].map((c) => (R[q.v * 3 + c] * 1e3).toFixed(0))})`).join(' | ')); }
  if (E.TRACE) console.log(X.map((x, i) => `${i}:${r(at(x, 13, 1) - at(x, 14, 1))}${i && i < X.length - 2 ? '/' + r(perFrame[i - 1]) : ''}`).join(' '));
}
