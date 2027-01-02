// How far P, B and M hold the lips into the sounds around them: the blended goal against the recorded lip opening, with
// the recordings' own sound times (decision log 56). No physics. Tuned on half of the sentences, scored on the other half.
//   IN=/tmp/mf/near.json npx tsx bench/closure-reach.ts      (IN from tools/multiface/speech/near_closures.py)
import { readFileSync } from 'node:fs';
import { setDrive } from '../src/sim/muscleTargets';
import { CLOSURE_REACH, coarticulate, JAW_CARRY, MEASURED_VISEMES as M, speechSegments } from '../src/sim/speech';
import type { TimelineItem } from '../src/sim/visemes';
interface Row { speaker: string; name: string; i: number; word: string; phones: [string, number, number][]; scale: number; t: number[]; gap: number[] }
setDrive('muscles');
const rows: Row[] = JSON.parse(readFileSync(process.env.IN!, 'utf8')), sideOf = (id: number) => ([61, 40, 81, 91, 178].includes(id) ? -1 : 1);
const names = [...new Set(rows.map((r) => r.name))].sort(), half = (r: Row) => names.indexOf(r.name) % 2;
const built = rows.map((r) => {
  const items: TimelineItem[] = [{ name: 'rest', duration: 0.3 }], idx: number[] = [];
  for (const [n, a, b] of r.phones) { idx.push(items.length); const d = b - a; if (/^(AY|AW|OY|EY|OW)$/.test(n)) items.push({ name: `${n}a`, duration: d / 2 }, { name: `${n}b`, duration: d / 2 }); else items.push({ name: n === 'SIL' ? 'rest' : n, duration: d }); }
  items.push({ name: 'rest', duration: 0.3 });
  return { r, t0: r.phones[0][1] - 0.3, segs: speechSegments(items, M, sideOf) };
});
const restGap = -5.5, kind = (r: Row) => { const V = (k: number) => /^[AEIOU]/.test(r.phones[k]?.[0] ?? ''), a = r.phones[r.i - 1]?.[0], b = r.phones[r.i + 1]?.[0]; return b === 'L' || b === 'R' ? 'before L, R' : V(r.i - 1) && V(r.i + 1) ? 'between vowels' : a && b && V(r.i + 1) ? 'before a vowel' : 'other'; };
function score(which: number, by = false) {
  const acc: Record<string, { se: number; n: number; po: number[]; pr: number[]; co: number[] }> = {};
  for (const { r, t0, segs } of built) {
    if (half(r) !== which) continue;
    const f = coarticulate(segs), p = r.phones[r.i], nx = r.phones[r.i + 1];
    for (const k of by ? ['all', kind(r)] : ['all']) acc[k] ??= { se: 0, n: 0, po: [], pr: [], co: [] };
    let po = -9, pr = -9, co = 99;
    r.t.forEach((t, j) => {
      const q = f(t - t0), goal = (q.landmarks[13][1] - q.landmarks[14][1] - JAW_CARRY[14][0] * q.jaw) * 1e3 - restGap, sim = Math.max(0, goal), real = Math.max(0, r.gap[j] * r.scale);
      for (const k of by ? ['all', kind(r)] : ['all']) { acc[k].se += (sim - real) ** 2; acc[k].n++; }
      if (t >= nx[1] && t <= nx[2]) { po = Math.max(po, sim); pr = Math.max(pr, real); }
      if (t >= p[1] - 0.02 && t <= p[2] + 0.02) co = Math.min(co, goal);
    });
    for (const k of by ? ['all', kind(r)] : ['all']) { if (po > -9) { acc[k].po.push(po); acc[k].pr.push(pr); } if (co < 99) acc[k].co.push(co); }
  }
  const med = (a: number[]) => [...a].sort((x, y) => x - y)[a.length >> 1];
  return Object.entries(acc).map(([k, a]) => ({ k, n: a.po.length, rms: Math.sqrt(a.se / a.n), next: med(a.po), nextReal: med(a.pr), closed: a.co.filter((x) => x < 0.5).length / a.co.length }));
}
const show = (l: string, w: number) => { for (const s of score(w, true)) console.log(l, s.k.padEnd(16), `n ${s.n} rms ${s.rms.toFixed(2)} mm, widest in the next sound ${s.next.toFixed(1)} (recorded ${s.nextReal.toFixed(1)}), goal closed ${(s.closed * 100).toFixed(0)}%`); };
Object.assign(CLOSURE_REACH, { before: 1, after: 1 }); show('same reach for all', 1);
const grid: [number, string][] = [];
for (const before of [0.4, 0.5, 0.6, 0.7, 0.8, 1]) for (const after of [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]) {
  Object.assign(CLOSURE_REACH, { before, after });
  const s = score(0)[0]; grid.push([s.rms + (s.closed < 0.97 ? 1 : 0), JSON.stringify(CLOSURE_REACH) + ` rms ${s.rms.toFixed(3)} closed ${s.closed.toFixed(2)} next ${s.next.toFixed(1)}/${s.nextReal.toFixed(1)}`]);
}
grid.sort((a, b) => a[0] - b[0]); console.log(grid.slice(0, 8).map((g) => g[1]).join('\n'));
Object.assign(CLOSURE_REACH, JSON.parse(grid[0][1].replace(/ rms.*/, ''))); show('best', 1);
