// Cost of simulating at higher mesh resolution. Run: npx tsx bench/resolution.ts
import { readFileSync, writeFileSync } from 'node:fs';
import { FaceSim, lerpPose, minJerk, NEUTRAL, type Pose } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS } from '../src/sim/faceMesh';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const target: Pose = { jaw: 0.1, landmarks: {}, muscles: { 'frontalis R': 0.9, 'frontalis L': 0.9, 'orbicularis oris': 0.8, 'orbicularis oculi R': 0.5, 'orbicularis oculi L': 0.5 } };
let md = `# Simulation cost vs mesh resolution\n\n${new Date().toISOString()}, Node ${process.version}, single thread, L-BFGS (history 8)\n\n| surface subdivisions | skin vertices | nodes | tets | build + factor (ms) | dynamic: ms/frame at 6 iters | quasi-static: iters / ms to converge |\n|---|---|---|---|---|---|---|\n`;
for (const sub of [0, 1, 2]) {
  const t0 = performance.now();
  const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh: { ...DEFAULT_FACE_OPTIONS, subdivide: sub } });
  sim.step(); // includes the one-off factorisation
  const build = performance.now() - t0;
  let ms = 0;
  const frames = 24;
  for (let f = 1; f <= frames; f++) {
    sim.setPose(lerpPose(NEUTRAL, target, minJerk(f / 60 / 0.3)));
    ms += sim.step().computeMs;
  }
  const qs = new FaceSim(obj, { h: Infinity, maxIters: 3000, gradTol: 1e-6 / 4 ** sub, mesh: { ...DEFAULT_FACE_OPTIONS, subdivide: sub } });
  qs.step();
  qs.setPose(target);
  const r = qs.step();
  md += `| ${sub} | ${qs.mesh.nSurf} | ${qs.mesh.nNodes} | ${qs.model.nt} | ${build.toFixed(0)} | ${(ms / frames).toFixed(1)} | ${r.iters} / ${r.computeMs.toFixed(0)}${r.converged ? '' : ' (not converged)'} |\n`;
  console.log(md.split('\n').pop() || md.split('\n').slice(-2)[0]);
}
writeFileSync(new URL('./results/resolution.md', import.meta.url), md);
console.log(md);
