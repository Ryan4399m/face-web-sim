// The lips during a vowel between two of P, B and M ("pop", "my boy"), against the recorded speakers with the recording's
// own sound times (decision log 52). IN=<json from tools/multiface/speech/between.py>, SHARD=i/n, MODE as in lib/driveSim.
// Prints one JSON line per vowel; peak = widest opening above rest (mm), shut = narrowest in the closures, speed mm/s.
//   IN=/tmp/mf/between.json npx tsx bench/between-closures.ts
import { readFileSync } from 'node:fs';
import { driveSim, type Mode } from './lib/driveSim';
import { coarticulate, MEASURED_VISEMES as M, speechSegments } from '../src/sim/speech';
import type { TimelineItem } from '../src/sim/visemes';
interface Row { vowel: number; phones: [string, number, number][]; scale: number; peak: number; shutBefore: number; shutAfter: number; speed: number }
const all: Row[] = JSON.parse(readFileSync(process.env.IN!, 'utf8')), [i0, n] = (process.env.SHARD ?? '0/1').split('/').map(Number);
const s = driveSim((process.env.MODE ?? 'muscles') as Mode, { maxIters: +(process.env.ITERS ?? 6) }), { sim, sideOf } = s, r = (x: number) => Math.round(x * 100) / 100;
all.forEach((row, k) => {
  if (k % n !== i0) return;
  const items: TimelineItem[] = [{ name: 'rest', duration: 0.2 }], t0 = row.phones[0][1] - 0.2;
  for (const [name, a, b] of row.phones) {
    const d = b - a;
    if (/^(AY|AW|OY|EY|OW)$/.test(name)) items.push({ name: `${name}a`, duration: d / 2 }, { name: `${name}b`, duration: d / 2 });
    else items.push({ name: name === 'SIL' ? 'rest' : name, duration: d });
  }
  items.push({ name: 'rest', duration: 0.2 });
  const f = coarticulate(speechSegments(items, M, sideOf)), gap: number[] = [];
  s.reset();
  for (let i = 0; i < 25; i++) s.frame(f(0));
  const g = () => (sim.x[13 * 3 + 1] - sim.x[14 * 3 + 1]) * 1e3, g0 = g(), v = row.phones[row.vowel], p = row.phones[row.vowel - 1], q = row.phones[row.vowel + 1];
  for (let i = 0; i / 60 < q[2] - t0 + 0.05; i++) { s.frame(f(i / 60)); gap.push(g() - g0); }
  const cut = (x: [string, number, number]) => gap.slice(Math.max(0, Math.floor((x[1] - 0.02 - t0) * 60)), Math.ceil((x[2] + 0.02 - t0) * 60) + 1);
  const span = gap.slice(Math.floor((p[1] - t0) * 60), Math.ceil((q[2] - t0) * 60));
  // speed over 1/30 s, the recordings' frame time
  const speed = Math.max(...span.slice(2).map((x, i) => Math.abs(x - span[i]) * 30));
  console.log(JSON.stringify({ sound: v[0], ms: Math.round((v[2] - v[1]) * 1e3), real: [row.peak, row.shutBefore, row.shutAfter, row.speed].map((x) => r(x * row.scale)), sim: [Math.max(...cut(v)), Math.min(...cut(p)), Math.min(...cut(q)), speed].map(r) }));
});
