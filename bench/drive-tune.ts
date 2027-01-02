// How well the muscles-only lips follow their goals in short words (decision log 56). Errors in mm over all frames:
// opening (goal cut off where the lips touch), width; late = delay (ms) that fits the opening best; jitter as in lip-jitter.ts.
//   DRIVE='{"gap":5,"corner":1}' OPTS='{"viscosity":0}' TEETH=1 WORDS="blue pup" npx tsx bench/drive-tune.ts
import { driveSim } from './lib/driveSim';
import { DEFAULT_CONTACT } from '../src/sim/contact';
import { DRIVE } from '../src/sim/muscleDrive';
import { coarticulate, MEASURED_VISEMES as M, parseDictionary, speechSegments, speechTimeline, textToSounds } from '../src/sim/speech';
import { pack } from '../tools/pack-cmudict.mjs';
const E = process.env; Object.assign(DRIVE, JSON.parse(E.DRIVE ?? '{}'));
const s = driveSim('muscles', { ...(E.K ? { collision: { ...DEFAULT_CONTACT, k: +E.K } } : {}), ...(E.SB ? { teethSetback: +E.SB / 1000 } : {}), ...JSON.parse(E.OPTS ?? '{}') }), { sim, sideOf } = s, dict = parseDictionary(pack()), t = new Float64Array(3);
if (E.TEETH) sim.setTeeth(true);
let eg = 0, ew = 0, n = 0, zig = 0, ms = 0; const G: number[] = [], W: number[] = [], parts: string[] = [];
for (const w of (E.WORDS ?? 'blue pup boom play tut mama').split(' ')) {
  const items = speechTimeline(textToSounds(w, M, false, dict).sounds, M), segs = speechSegments(items, M, sideOf), f = coarticulate(segs), g: number[] = [], wg: number[] = [], dw: number[] = [];
  s.reset(); for (let i = 0; i < 40; i++) s.frame(f(0));
  const want = (p: ReturnType<typeof f>, id: number, c: number) => { sim.carrier(id, p.jaw, t, 0); return (t[c] + p.landmarks[id][c]) * 1e3; }, x = (id: number, c: number) => sim.x[id * 3 + c] * 1e3, g0 = x(13, 1) - x(14, 1), t0 = performance.now();
  for (let i = 0; i / 60 < segs.at(-1)!.end; i++) { const p = f(i / 60); s.frame({ ...f(i / 60 + DRIVE.lead) }); g.push(x(13, 1) - x(14, 1) - g0); wg.push(Math.max(0, want(p, 13, 1) - want(p, 14, 1) - 0.5)); dw.push(x(291, 0) - x(61, 0) - want(p, 291, 0) + want(p, 61, 0)); }
  ms += performance.now() - t0;
  g.forEach((v, i) => { eg += (v - wg[i]) ** 2; ew += dw[i] ** 2; n++; if (i > 1 && i < g.length - 1 && (g[i] - g[i - 1]) * (g[i + 1] - g[i]) < 0 && (g[i - 1] - g[i - 2]) * (g[i] - g[i - 1]) < 0) zig += Math.abs(g[i] - g[i - 1]); });
  G.push(...g, ...Array(10).fill(0)); W.push(...wg, ...Array(10).fill(0));
  parts.push(`${w} ${items.map((it, k) => it.name === 'rest' ? '' : (/^[PBM]$/.test(it.name) ? Math.min : Math.max)(...g.slice(Math.floor(segs[k].start * 60), Math.ceil(segs[k].end * 60) + 1)).toFixed(1)).filter(Boolean).join('/')}`);
}
let late = 0, bl = Infinity; for (let d = -4; d < 9; d++) { let q = 0; for (let i = 4; i < G.length - 9; i++) q += (G[i + d] - W[i]) ** 2; if (q < bl) { bl = q; late = d; } }
console.log(`${E.DRIVE ?? 'as built'} opening ${Math.sqrt(eg / n).toFixed(2)} width ${Math.sqrt(ew / n).toFixed(2)} late ${(late * 1000 / 60).toFixed(0)} ms zigzag ${(zig / n * 1e3).toFixed(1)} um ${(ms / n).toFixed(0)} ms/frame | ${parts.join(' | ')}`);
