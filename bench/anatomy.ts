// Anatomy measurements for the decision log. Run: npx tsx bench/anatomy.ts
// 1) per-muscle displacement of reference landmarks at full activation (quasi-static)
// 2) lip-corner fold angle for landmark-driven vs muscle-driven smiles
import { readFileSync, writeFileSync } from 'node:fs';
import { FaceSim } from '../src/sim/faceSim';
import { GENERIC_MUSCLES } from '../src/sim/anatomy';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
let md = '# Anatomy measurements\n\n' + new Date().toISOString() + `, Node ${process.version}\n\n`;

const sim = new FaceSim(obj, { h: Infinity, maxIters: 600, gradTol: 1e-7, muscles: GENERIC_MUSCLES, boneMode: 'penalty' });
sim.step();
const base = sim.x.slice();
const disp = (id: number) => [0, 1, 2].map((c) => (sim.x[id * 3 + c] - base[id * 3 + c]) * 1e3);
md += '## Full activation (a = 1, both sides), quasi-static, displacement (x, y, z) in mm from the gravity-loaded neutral\n\n| muscle | tets (per side) | landmark | dx | dy | dz | |d| |\n|---|---|---|---|---|---|---|\n';
const tets = new Map<string, number>();
sim.model.fiber!.muscle.forEach((m) => { if (m >= 0) { const n = sim.model.fiber!.names[m]; tets.set(n, (tets.get(n) ?? 0) + 1); } });
const cases: [string, number[]][] = [
  ['zygomaticus major', [61]], ['levator labii', [40]], ['risorius', [61]], ['depressor anguli oris', [61]],
  ['depressor labii inf.', [17]], ['corrugator', [107]], ['orbicularis oris', [0, 17, 61]], ['orbicularis oculi', [159, 145]], ['frontalis', [105]],
];
for (const [name, ids] of cases) {
  sim.x.set(base);
  const mus: Record<string, number> = {};
  for (const n of sim.muscleNames) if (n === name || n.startsWith(name + ' ')) mus[n] = 1;
  sim.setPose({ jaw: 0, landmarks: {}, muscles: mus });
  const r = sim.step();
  if (!r.converged) md += `(not converged: |g| ${r.gradInf})\n`;
  const nt = tets.get(name) ?? tets.get(name + ' R') ?? 0;
  for (const id of ids) {
    const d = disp(id);
    md += `| ${name} | ${nt} | ${id} | ${d.map((v) => v.toFixed(2)).join(' | ')} | ${Math.hypot(...d).toFixed(2)} |\n`;
  }
}

function foldAngle(s: FaceSim): number {
  const t = s.mesh.skinTris, r = s.mesh.rest, x = s.x;
  const nrm = (p: Float64Array, f: number) => {
    const [a, b, c] = [t[f * 3], t[f * 3 + 1], t[f * 3 + 2]];
    const u = [0, 1, 2].map((k) => p[b * 3 + k] - p[a * 3 + k]), v = [0, 1, 2].map((k) => p[c * 3 + k] - p[a * 3 + k]);
    const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    const l = Math.hypot(...n);
    return n.map((q) => q / l);
  };
  const edge = new Map<string, number[]>();
  for (let f = 0; f < t.length / 3; f++) for (let e = 0; e < 3; e++) {
    const a = t[f * 3 + e], b = t[f * 3 + ((e + 1) % 3)];
    const k = a < b ? `${a},${b}` : `${b},${a}`;
    (edge.get(k) ?? edge.set(k, []).get(k)!).push(f);
  }
  let worst = 0;
  for (const [k, fs] of edge) {
    if (fs.length !== 2) continue;
    const a = Number(k.split(',')[0]);
    if (![61, 291].some((id) => Math.hypot(r[a * 3] - r[id * 3], r[a * 3 + 1] - r[id * 3 + 1], r[a * 3 + 2] - r[id * 3 + 2]) < 0.015)) continue;
    const ang = (p: Float64Array) => { const n1 = nrm(p, fs[0]), n2 = nrm(p, fs[1]); return (Math.acos(Math.min(1, n1[0] * n2[0] + n1[1] * n2[1] + n1[2] * n2[2])) * 180) / Math.PI; };
    worst = Math.max(worst, ang(x) - ang(r));
  }
  return worst;
}
md += '\n## Lip-corner crinkling: largest increase of the dihedral angle between adjacent skin triangles within 15 mm of the mouth corners (61, 291)\n\n| case | max extra fold (deg) | corner displacement (mm) |\n|---|---|---|\n';
const smileLm = { 61: [-0.008, 0.007, -0.004], 291: [0.008, 0.007, -0.004], 205: [-0.002, 0.003, 0.001], 425: [0.002, 0.003, 0.001] } as Record<number, [number, number, number]>;
for (const [label, spread, pose] of [
  ['landmark smile, single-node springs (v1 behaviour)', 0, { jaw: 0.035, landmarks: smileLm }],
  ['landmark smile, geodesic spread sigma = 4 mm', 0.004, { jaw: 0.035, landmarks: smileLm }],
  ['muscle smile, zygomaticus a = 1', 0.004, { jaw: 0.035, landmarks: {}, muscles: { 'zygomaticus major R': 1, 'zygomaticus major L': 1 } }],
] as const) {
  const s = new FaceSim(obj, { h: Infinity, maxIters: 600, gradTol: 1e-7, landmarkSpread: spread, muscles: GENERIC_MUSCLES, boneMode: 'penalty' });
  s.setPose(pose as never);
  s.step();
  const d = Math.hypot(...[0, 1, 2].map((c) => s.x[61 * 3 + c] - s.mesh.rest[61 * 3 + c])) * 1e3;
  md += `| ${label} | ${foldAngle(s).toFixed(1)} | ${d.toFixed(1)} |\n`;
}
writeFileSync(new URL('./results/anatomy.md', import.meta.url), md);
console.log(md);
