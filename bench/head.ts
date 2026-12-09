// Full head vs face mask: cost. Run: npx tsx bench/head.ts  (writes bench/results/head.md + head.json)
import { readFileSync, writeFileSync } from 'node:fs';
import { FaceSim, lerpPose, minJerk, NEUTRAL, type Pose } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD, type FaceMeshOptions } from '../src/sim/faceMesh';
import { externalDiag, gradient } from '../src/sim/model';
import { SolverCache } from '../src/sim/solvers';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const target: Pose = { jaw: 0.2, landmarks: {}, muscles: { 'frontalis R': 0.8, 'frontalis L': 0.8, 'orbicularis oris': 0.6, 'orbicularis oculi R': 0.4, 'orbicularis oculi L': 0.4 } };
const configs: [string, FaceMeshOptions][] = [
  ['face mask only (before)', DEFAULT_FACE_OPTIONS],
  ['full head, back of head rigid on the skull', { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' } }],
  ['full head, scalp simulated', { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'simulate' } }],
];
const rows: Record<string, unknown>[] = [];
let md = `# Full head vs face mask\n\n${new Date().toISOString()}, Node ${process.version}, single thread, L-BFGS, hard bone constraints, jaw hinge only moving bone.\nDynamic: h = 1/60 s, 6 iterations per frame, 24-frame minimum-jerk transition to jaw 0.2 rad (11.5 deg) + lab muscles. Each config run twice, second run kept (JIT warm-up).\n\n| model | skin vertices | nodes | tets | tets evaluated | factor envelope | build (ms) | ms/frame | gradient (ms) | linear solve (ms) | QS iters / ms |\n|---|---|---|---|---|---|---|---|---|---|---|\n`;
let faceRef: Float64Array | undefined;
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
    const st = sim.stepState(), g = new Float64Array(sim.x.length), d = new Float64Array(sim.x.length);
    const T = (fn: () => void) => { const a = performance.now(); for (let k = 0; k < 100; k++) fn(); return (performance.now() - a) / 100; };
    const tg = T(() => gradient(sim.model, st, sim.x, g));
    const w = new Float64Array(sim.model.nt).map((_, e) => sim.model.mu[e] + sim.model.lambda[e]);
    const ldl = new SolverCache(sim.model).laplacian('bench', w, externalDiag(sim.model, st), st.fixed); // as the solver uses it (fixed nodes eliminated)
    const ts = T(() => ldl.solve3(g, d));
    const qs = new FaceSim(obj, { h: Infinity, maxIters: 5000, gradTol: 1e-7, mesh });
    qs.setPose(target);
    const r = qs.step();
    if (pass === 0) continue;
    if (!mesh.head) faceRef = qs.x.slice();
    let diff = 0;
    if (faceRef) for (let i = 0; i < 468; i++) diff = Math.max(diff, Math.hypot(qs.x[i * 3] - faceRef[i * 3], qs.x[i * 3 + 1] - faceRef[i * 3 + 1], qs.x[i * 3 + 2] - faceRef[i * 3 + 2]));
    const nAct = sim.model.active?.length ?? sim.model.nt;
    rows.push({ label, skin: sim.mesh.nSurf, nodes: sim.mesh.nNodes, tets: sim.model.nt, active: nAct, buildMs: build, msFrame: ms / 24, gradMs: tg, solveMs: ts, envelope: ldl.envelopeSize, qsIters: r.iters, qsMs: r.computeMs, converged: r.converged, maxFaceDiffMm: diff * 1e3 });
    md += `| ${label} | ${sim.mesh.nSurf} | ${sim.mesh.nNodes} | ${sim.model.nt} | ${nAct} | ${ldl.envelopeSize} | ${build.toFixed(0)} | ${(ms / 24).toFixed(1)} | ${tg.toFixed(2)} | ${ts.toFixed(2)} | ${r.iters} / ${r.computeMs.toFixed(0)}${r.converged ? '' : ' (not converged)'} |\n`;
  }
md += '\nLargest difference of the 468 face skin nodes from the face-mask model (quasi-static, same pose):\n\n' + rows.map((r) => `- ${r.label}: ${(r.maxFaceDiffMm as number).toFixed(3)} mm`).join('\n') + '\n';
writeFileSync(new URL('./results/head.md', import.meta.url), md);
writeFileSync(new URL('./results/head.json', import.meta.url), JSON.stringify(rows, null, 1));
console.log(md);
