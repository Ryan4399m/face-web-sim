// The mouth ring (orbicularis oris) at the midline and as a whole: which tets between the lip edge and the ring's outer
// border are muscle, and where the drawn parts start and end (decision log 61). Run: npx tsx bench/lip-ring.ts
import { driveSim } from './lib/driveSim';
import { ribbonPositions } from '../src/sim/anatomy';
const { sim } = driveSim('muscles'), m = sim.mesh, r = m.rest, fb = sim.model.fiber!, oris = (i: number) => i >= 0 && fb.names[i].startsWith('orbicularis oris');
const cm = (v: number) => (v * 100).toFixed(2);
console.log('lip landmarks y (cm): red lip top 0, edge 13 / edge 14, red lip bottom 17:', [0, 13, 14, 17].map((i) => cm(r[i * 3 + 1])).join(' '), '| corner x', cm(r[61 * 3]));
const rows: { x: number; y: number; n: string; l: number }[] = [];
for (let t = 0; t < m.tets.length / 4; t++) {
  if (m.tetLayer[t] !== 1 && m.tetLayer[t] !== 2) continue;
  const f = m.tetTri[t], v = [0, 1, 2].map((k) => m.skinTris[f * 3 + k]); if (v.some((i) => i >= (m.nFace ?? Infinity))) continue;
  const x = v.reduce((a, i) => a + r[i * 3] / 3, 0) * 100, y = v.reduce((a, i) => a + r[i * 3 + 1] / 3, 0) * 100 + 4.27;
  if (Math.hypot(x / 3.4, y / 2.7) < 1) rows.push({ x, y, l: m.tetLayer[t], n: oris(fb.muscle[t]) ? fb.names[fb.muscle[t]].slice(17) : fb.muscle[t] >= 0 ? 'other' : 'none' });
}
const count: Record<string, number> = {}; for (const q of rows) count[q.n] = (count[q.n] ?? 0) + 1; console.log('tets inside the ring outline:', JSON.stringify(count));
console.log('near the midline (height over mouth centre, cm):', [...new Set(rows.filter((q) => Math.abs(q.x) < 0.6 && q.l === 1).sort((a, b) => b.y - a.y).map((q) => `${q.y.toFixed(2)} ${q.n}`))].join(' | '));
fb.names.forEach((n, i) => { if (!oris(i)) return; const p = ribbonPositions(m, fb.ribbons![i]), y: number[] = []; for (let q = 0; q < p.length; q += 3) if (Math.abs(p[q]) < 0.002) y.push(p[q + 1] * 100 + 4.27); console.log('drawn', n, 'midline', Math.min(...y).toFixed(2), 'to', Math.max(...y).toFixed(2)); });
