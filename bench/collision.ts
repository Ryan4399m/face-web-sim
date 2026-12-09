// Lip-lip and lip-teeth/bone collisions: cost and effect. Run: npx tsx bench/collision.ts
// (writes bench/results/collision.md + collision.json)
import { readFileSync, writeFileSync } from 'node:fs';
import { contactReport, nearestStats } from '../src/sim/contact';
import { FaceSim, lerpPose, minJerk, NEUTRAL, type FaceSimOptions, type Pose } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { lineSearchStats } from '../src/sim/solvers';
import { DEFAULT_VISEMES, visemePose } from '../src/sim/visemes';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const sideOf = (id: number) => (id === 61 ? -1 : id === 291 ? 1 : 0);
const V = (n: string) => visemePose(DEFAULT_VISEMES.find((v) => v.name === n)!, sideOf);
const poses: [string, Pose][] = [
  ['pucker (orbicularis oris 0.8)', { jaw: 0, landmarks: {}, muscles: { 'orbicularis oris': 0.8 } }],
  ['M', V('M')], ['W', V('W')], ['F (= V)', V('F')], ['O', V('O')], ['AA (jaw 12 deg)', V('AA')],
];
const meshes: [string, Partial<FaceSimOptions>][] = [
  ['full head + skull/teeth (app default)', { mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull } }],
  ['face mask, no skull (lips only)', {}],
];
const FRAMES = 40;
const rows: Record<string, unknown>[] = [];
let md = `# Collisions (lips vs lips, lip tissue vs teeth and bone)\n\n${new Date().toISOString()}, Node ${process.version}, single thread, L-BFGS, hard bone constraints.\n`;
md += `Dynamic: h = 1/60 s, 6 iterations per frame, ${FRAMES} frames, minimum-jerk transition over 0.4 s from neutral to the pose. Each run twice, second kept (JIT warm).\n`;
md += `Contact: k = 2e4 N/m per node-triangle pair, margin t = 0.5 mm (or 0.8 x rest distance if smaller). lipMin / boneMin: smallest node-to-surface distance seen over the run (mm); touching: most nodes closer than 0.05 mm in any frame; gap: smallest inner-lip midpoint gap 13-14 (mm, negative = lips crossed). With collisions off the same quantities are measured with a probe contact set.\n\n`;

for (const [mname, mo] of meshes) {
  md += `## ${mname}\n\n| pose | collisions | ms/frame mean | max | lipMin | boneMin | touching | gap | nearest queries/frame | line-search evals/frame |\n|---|---|---|---|---|---|---|---|---|---|\n`;
  const probe = new FaceSim(obj, mo).contact!;
  for (const [pname, pose] of poses)
    for (const on of [false, true]) {
      let res: Record<string, number> = {};
      for (const pass of [0, 1]) {
        const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, ...mo, ...(on ? {} : { collision: false }) });
        sim.step();
        const c = sim.contact ?? probe;
        const n0 = nearestStats.calls, l0 = lineSearchStats.evals;
        let ms = 0, mx = 0, lipMin = Infinity, boneMin = Infinity, touching = 0, gap = Infinity, nq = 0;
        for (let f = 1; f <= FRAMES; f++) {
          const pf = lerpPose(NEUTRAL, pose, minJerk(f / 60 / 0.4));
          sim.setPose(pf);
          const r = sim.step();
          ms += r.computeMs; mx = Math.max(mx, r.computeMs);
          nq = nearestStats.calls - n0;
          c.jaw = pf.jaw;
          const rep = contactReport(c, sim.x);
          lipMin = Math.min(lipMin, rep.lipMin); boneMin = Math.min(boneMin, rep.boneMin); touching = Math.max(touching, rep.touching);
          gap = Math.min(gap, sim.x[13 * 3 + 1] - sim.x[14 * 3 + 1]);
          // queries made by the report itself are not counted
          nearestStats.calls = n0 + nq;
        }
        if (pass === 0) continue;
        res = { msMean: ms / FRAMES, msMax: mx, lipMinMm: lipMin * 1e3, boneMinMm: boneMin * 1e3, touching, gapMm: gap * 1e3, queriesPerFrame: nq / FRAMES, lsEvalsPerFrame: (lineSearchStats.evals - l0) / FRAMES };
      }
      rows.push({ mesh: mname, pose: pname, collisions: on, ...res });
      const f = (v: number, d = 2) => (Number.isFinite(v) ? v.toFixed(d) : '-');
      md += `| ${pname} | ${on ? 'on' : 'off'} | ${f(res.msMean, 1)} | ${f(res.msMax, 0)} | ${f(res.lipMinMm)} | ${f(res.boneMinMm)} | ${res.touching} | ${f(res.gapMm)} | ${on ? f(res.queriesPerFrame, 0) : '-'} | ${f(res.lsEvalsPerFrame, 1)} |\n`;
      console.log(mname, pname, on, JSON.stringify(res));
    }
  md += '\n';
}

// initial-Hessian variants (dynamic pucker, full head)
md += `## Contact term in the L-BFGS initial Hessian (dynamic pucker, full head)\n\n| contactH0 | ms/frame mean | line-search evals/frame | final-frame max gradient (N) |\n|---|---|---|---|\n`;
for (const h0 of [0, 1]) {
  let out = '';
  for (const pass of [0, 1]) {
    const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, contactH0: h0, ...meshes[0][1] });
    sim.step();
    const l0 = lineSearchStats.evals;
    let ms = 0, g = 0;
    for (let f = 1; f <= FRAMES; f++) { sim.setPose(lerpPose(NEUTRAL, poses[0][1], minJerk(f / 60 / 0.4))); const r = sim.step(); ms += r.computeMs; g = r.gradInf; }
    if (pass) { out = `| ${h0} | ${(ms / FRAMES).toFixed(1)} | ${((lineSearchStats.evals - l0) / FRAMES).toFixed(1)} | ${g.toExponential(1)} |\n`; rows.push({ variant: `contactH0 ${h0}`, msMean: ms / FRAMES, lsEvalsPerFrame: (lineSearchStats.evals - l0) / FRAMES, gradInf: g }); }
  }
  md += out;
  console.log('contactH0', h0, out.trim());
}

// quasi-static
md += `\n## Quasi-static (face mask, from rest, gradient tolerance 1e-7 N)\n\n| case | solver | converged | iterations | ms | gap 13-14 (mm) |\n|---|---|---|---|---|---|\n`;
const qs: [string, Pose, Partial<FaceSimOptions>][] = [
  ['gravity only, collisions off', NEUTRAL, { collision: false }],
  ['gravity only, collisions on', NEUTRAL, {}],
  ['pucker, collisions off', poses[0][1], { collision: false }],
  ['pucker, collisions on', poses[0][1], {}],
  ['pucker, collisions on', poses[0][1], { solver: 'newton' }],
];
for (const [name, pose, o] of qs) {
  const s = new FaceSim(obj, { h: Infinity, maxIters: o.solver === 'newton' ? 300 : 3000, gradTol: 1e-7, ...o });
  s.setPose(pose);
  const r = s.step();
  const gap = (s.x[13 * 3 + 1] - s.x[14 * 3 + 1]) * 1e3;
  rows.push({ qs: name, solver: o.solver ?? 'lbfgs', converged: r.converged, iters: r.iters, ms: r.computeMs, gapMm: gap });
  md += `| ${name} | ${o.solver ?? 'lbfgs'} | ${r.converged} | ${r.iters} | ${r.computeMs.toFixed(0)} | ${gap.toFixed(2)} |\n`;
  console.log(name, o.solver ?? 'lbfgs', r.converged, r.iters, r.computeMs.toFixed(0), gap.toFixed(2));
}
writeFileSync(new URL('./results/collision.md', import.meta.url), md);
writeFileSync(new URL('./results/collision.json', import.meta.url), JSON.stringify(rows, null, 1));
