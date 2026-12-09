// Skull, jaw and teeth from BodyParts3D: cost and effect. Run: npx tsx bench/skull.ts
// (writes bench/results/skull.md + skull.json)
import { readFileSync, statSync, writeFileSync } from 'node:fs';
import { FaceSim, lerpPose, minJerk, NEUTRAL, type Pose } from '../src/sim/faceSim';
import { BONE_JAW, DEFAULT_FACE_OPTIONS, DEFAULT_HEAD, type FaceMeshOptions } from '../src/sim/faceMesh';
import { decodeSkull, PointGrid } from '../src/sim/skull';
import { DEFAULT_VISEMES, visemePose } from '../src/sim/visemes';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const binPath = new URL('../public/anatomy/skull.bin', import.meta.url);
const bin = readFileSync(binPath);
let t = performance.now();
for (let k = 0; k < 9; k++) decodeSkull(bin);
let skull = decodeSkull(bin);
const decodeMs = (performance.now() - t) / 10;
const reg = skull.meta.registration as Record<string, unknown>;

const target: Pose = { jaw: 0.2, landmarks: {}, muscles: { 'frontalis R': 0.8, 'frontalis L': 0.8, 'orbicularis oris': 0.6, 'orbicularis oculi R': 0.4, 'orbicularis oculi L': 0.4 } };
const rigidHead = { ...DEFAULT_HEAD, scalp: 'rigid' as const };
const configs: [string, FaceMeshOptions][] = [
  ['face mask, assumed hinge (before)', DEFAULT_FACE_OPTIONS],
  ['full head, ellipsoid, back fixed (before, app default)', { ...DEFAULT_FACE_OPTIONS, head: rigidHead }],
  ['face mask + skull', { ...DEFAULT_FACE_OPTIONS, skull }],
  ['full head + skull, back fixed (new app default)', { ...DEFAULT_FACE_OPTIONS, head: rigidHead, skull }],
  ['full head + skull, scalp simulated', { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'simulate' }, skull }],
];
const sideOf = (id: number) => (id === 61 ? -1 : id === 291 ? 1 : 0);
const V = (n: string) => DEFAULT_VISEMES.find((v) => v.name === n)!;
const rows: Record<string, unknown>[] = [];
let md = `# Skull, jaw and teeth (BodyParts3D)\n\n${new Date().toISOString()}, Node ${process.version}, single thread, L-BFGS, hard bone constraints.\nDynamic: h = 1/60 s, 6 iterations per frame, 24-frame minimum-jerk transition to jaw 0.2 rad (11.5 deg) + lab muscles; each config run twice, second run kept. Quasi-static (QS): same target, gradient tolerance 1e-7.\n\n`;
md += `Asset: public/anatomy/skull.bin ${statSync(binPath).size} bytes, decode ${decodeMs.toFixed(1)} ms; parts: ${skull.parts.map((p) => `${p.name} ${p.nt} triangles`).join(', ')} (total ${skull.parts.reduce((a, p) => a + p.nt, 0)}).\n`;
md += `Registration: similarity scale ${reg.scale}, weighted RMS ${reg.weightedRmsMm} mm; vault ${JSON.stringify(reg.vault)}; local warp ${JSON.stringify(reg.localWarp)}.\nPer region (after the similarity, before the local warp): ${JSON.stringify(reg.regions)}\n\n`;
md += `| model | nodes | tets | tets evaluated | jaw nodes | hinge (y, z) mm | build (ms) | ms/frame | QS iters / ms | chin drop at 11.5 deg (mm) | head length x breadth (mm) |\n|---|---|---|---|---|---|---|---|---|---|---|\n`;
const gaps: string[] = [];
for (const pass of [0, 1])
  for (const [label, mesh] of configs) {
    const t0 = performance.now();
    const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh });
    sim.step();
    const build = performance.now() - t0;
    let ms = 0;
    for (let f = 1; f <= 24; f++) {
      sim.setPose(lerpPose(NEUTRAL, target, minJerk(f / 60 / 0.3)));
      ms += sim.step().computeMs;
    }
    const qs = new FaceSim(obj, { h: Infinity, maxIters: 5000, gradTol: 1e-7, mesh });
    qs.step();
    const chin0 = qs.x[152 * 3 + 1];
    qs.setPose(target);
    const r = qs.step();
    if (pass === 0) continue;
    const chinDrop = (chin0 - qs.x[152 * 3 + 1]) * 1e3;
    const m = sim.mesh;
    let zmin = Infinity, zmax = -Infinity, xmax = 0;
    for (let v = 0; v < m.nSurf; v++) { zmin = Math.min(zmin, m.rest[v * 3 + 2]); zmax = Math.max(zmax, m.rest[v * 3 + 2]); xmax = Math.max(xmax, Math.abs(m.rest[v * 3])); }
    const jawNodes = m.bone.reduce((a, b) => a + (b === BONE_JAW ? 1 : 0), 0);
    const nAct = sim.model.active?.length ?? sim.model.nt;
    const row = { label, nodes: m.nNodes, tets: sim.model.nt, active: nAct, jawNodes, hinge: m.jawPivot, buildMs: build, msFrame: ms / 24, qsIters: r.iters, qsMs: r.computeMs, converged: r.converged, chinDropMm: chinDrop, headLengthMm: (zmax - zmin) * 1e3, headBreadthMm: 2 * xmax * 1e3 };
    rows.push(row);
    md += `| ${label} | ${m.nNodes} | ${sim.model.nt} | ${nAct} | ${jawNodes} | ${(m.jawPivot[1] * 1e3).toFixed(1)}, ${(m.jawPivot[2] * 1e3).toFixed(1)} | ${build.toFixed(0)} | ${(ms / 24).toFixed(1)} | ${r.iters} / ${r.computeMs.toFixed(0)}${r.converged ? '' : ' (not converged)'} | ${chinDrop.toFixed(1)} | ${mesh.head ? `${row.headLengthMm.toFixed(0)} x ${row.headBreadthMm.toFixed(0)}` : '-'} |\n`;
    if (label.startsWith('face mask, assumed') || label.startsWith('full head + skull, back fixed')) {
      // lip gap (13-14) and mouth width (61-291) for the rounded visemes, quasi-static
      const g = new FaceSim(obj, { h: Infinity, maxIters: 3000, gradTol: 1e-7, mesh });
      const res: string[] = [];
      g.step();
      const meas = () => `${((g.x[13 * 3 + 1] - g.x[14 * 3 + 1]) * 1e3).toFixed(1)} / ${(Math.hypot(g.x[61 * 3] - g.x[291 * 3], g.x[61 * 3 + 1] - g.x[291 * 3 + 1]) * 1e3).toFixed(1)}`;
      res.push(`rest ${meas()}`);
      for (const n of ['O', 'W', 'U', 'A', 'AA']) { g.setPose(visemePose(V(n), sideOf)); g.step(); res.push(`${n} ${meas()}`); }
      gaps.push(`- ${label}: ${res.join(', ')}`);
    }
  }

// teeth vs skin at rest: teeth vertices outside the skin surface (nearest skin node, outward side)
{
  const sim = new FaceSim(obj, { h: Infinity, mesh: { ...DEFAULT_FACE_OPTIONS, head: rigidHead, skull } });
  const m = sim.mesh;
  const skinPts = m.rest.slice(0, m.nSurf * 3);
  const grid = new PointGrid(skinPts, 0.006);
  let out = 0, n = 0, minBehind = Infinity;
  for (const p of skull.parts.filter((q) => q.kind === 'teeth'))
    for (let i = 0; i < p.positions.length; i += 3) {
      const [x, y, z] = [p.positions[i], p.positions[i + 1], p.positions[i + 2]];
      const { i: s } = grid.nearest(x, y, z);
      const deep = (m.layers * m.nSurf + s) * 3;
      // outward normal ~ skin - deep
      const nx = m.rest[s * 3] - m.rest[deep], ny = m.rest[s * 3 + 1] - m.rest[deep + 1], nz = m.rest[s * 3 + 2] - m.rest[deep + 2];
      const d = ((x - m.rest[s * 3]) * nx + (y - m.rest[s * 3 + 1]) * ny + (z - m.rest[s * 3 + 2]) * nz) / Math.hypot(nx, ny, nz);
      if (d > 0) out++;
      minBehind = Math.min(minBehind, -d);
      n++;
    }
  md += `\nTeeth at rest (closed lips): ${out} of ${n} teeth vertices outside the skin; closest tooth vertex ${(minBehind * 1e3).toFixed(1)} mm behind the skin surface.\n`;
  rows.push({ teethOutside: out, teethVertices: n, closestBehindMm: minBehind * 1e3 });
}
md += '\nInner-lip gap 13-14 / mouth width 61-291 (mm), quasi-static, viseme poses:\n\n' + gaps.join('\n') + '\n';
writeFileSync(new URL('./results/skull.md', import.meta.url), md);
writeFileSync(new URL('./results/skull.json', import.meta.url), JSON.stringify({ decodeMs, bytes: statSync(binPath).size, registration: reg, rows }, null, 1));
console.log(md);
void skull;
skull = undefined as never;
