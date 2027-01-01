// Creases of the drawn skin around the mouth while the muscles-only face speaks, with and without teeth (decision log 56).
// Crease = change of the angle between neighbouring triangles against rest. Per word, upper / lower lip: the worst frame's
// 99th percentile (deg) and number of edges over 20 deg. Also the largest left-right difference in the height of the lip lines (mm).
//   WORDS=blue,pup TEETH=0|1 npx tsx bench/lip-crease.ts
import { driveSim } from './lib/driveSim';
import { deformRender, layerSurfaces, renderMeshes } from '../src/sim/layers';
import { coarticulate, MEASURED_VISEMES as M, parseDictionary, speechSegments, speechTimeline, textToSounds } from '../src/sim/speech';
import { pack } from '../tools/pack-cmudict.mjs';
if (process.env.DRIVE) Object.assign((await import('../src/sim/muscleDrive') as { DRIVE?: object }).DRIVE ?? {}, JSON.parse(process.env.DRIVE));
const s = driveSim('muscles', JSON.parse(process.env.OPTS ?? '{}')), { sim, sideOf } = s, dict = parseDictionary(pack());
if (process.env.TEETH) sim.setTeeth(process.env.TEETH === '1');
const m = sim.mesh, skin = renderMeshes(m, sim.model, layerSurfaces(m, sim.model.fiber)).skin, X = skin.rest, T = skin.tris, [cx, cy, cz] = m.mouthCenter;
const near = (v: number) => Math.abs(X[v * 3] - cx) < 0.03 && Math.abs(X[v * 3 + 1] - cy) < 0.02 && X[v * 3 + 2] > cz - 0.015;
const edges = new Map<string, number[]>();
for (let t = 0; t < T.length / 3; t++) for (let a = 0; a < 3; a++) { const u = T[t * 3 + a], w = T[t * 3 + (a + 1) % 3]; if (near(u) && near(w)) { const k = `${Math.min(u, w)},${Math.max(u, w)}`; (edges.get(k) ?? edges.set(k, []).get(k)!).push(t); } }
const E = [...edges].filter(([, t]) => t.length === 2).map(([k, t]) => ({ t, up: X[+k.split(',')[0] * 3 + 1] >= cy }));
const normal = (x: ArrayLike<number>, t: number) => { const [a, b, c] = [0, 1, 2].map((q) => T[t * 3 + q] * 3), u = [0, 1, 2].map((q) => x[b + q] - x[a + q]), v = [0, 1, 2].map((q) => x[c + q] - x[a + q]), n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]], l = Math.hypot(...n) || 1; return n.map((q) => q / l); };
const angles = (x: ArrayLike<number>) => E.map(({ t: [a, b] }) => { const p = normal(x, a), q = normal(x, b); return (Math.acos(Math.max(-1, Math.min(1, p[0] * q[0] + p[1] * q[1] + p[2] * q[2]))) * 180) / Math.PI; });
const PAIRS = [[37, 267], [39, 269], [40, 270], [81, 311], [82, 312], [178, 402], [87, 317], [181, 405], [84, 314], [91, 321]], out = new Float32Array(X.length);
for (const w of (process.env.WORDS ?? 'blue,pup,father').split(',')) {
  const segs = speechSegments(speechTimeline(textToSounds(w, M, false, dict).sounds, M), M, sideOf), f = coarticulate(segs);
  s.reset(); for (let i = 0; i < 40; i++) s.frame(f(0));
  deformRender(skin, sim.x, out); const a0 = angles(out), y0 = PAIRS.map(([a, b]) => sim.x[a * 3 + 1] - sim.x[b * 3 + 1]), p99 = [0, 0], n20 = [0, 0]; let tilt = 0;
  for (let i = 0; i / 60 < segs.at(-1)!.end; i++) {
    s.frame(f(i / 60)); deformRender(skin, sim.x, out); const a = angles(out);
    [true, false].forEach((up, k) => { const d = a.map((v, e) => Math.abs(v - a0[e])).filter((_, e) => E[e].up === up).sort((p, q) => p - q); p99[k] = Math.max(p99[k], d[Math.floor(0.99 * (d.length - 1))]); n20[k] = Math.max(n20[k], d.filter((v) => v > 20).length); });
    PAIRS.forEach(([p, q], k) => { tilt = Math.max(tilt, Math.abs(sim.x[p * 3 + 1] - sim.x[q * 3 + 1] - y0[k]) * 1e3); });
  }
  console.log(`${w}: p99 ${p99.map((v) => v.toFixed(0)).join(' / ')} deg, over 20 deg ${n20.join(' / ')} of ${E.filter((e) => e.up).length} / ${E.filter((e) => !e.up).length}, left-right ${tilt.toFixed(2)} mm`);
}
