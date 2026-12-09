// Landmarks on the skin vs on the muscles (Beneath the Skin): effect and cost.
// Run: npx tsx bench/muscle-landmarks.ts  (writes bench/results/muscle-landmarks.md + .json)
import { readFileSync, writeFileSync } from 'node:fs';
import { FaceSim, lerpPose, minJerk, NEUTRAL } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { LAB_POSES, labPose, labSkinPose } from '../src/sim/labPoses';
import { GENERIC_MUSCLES } from '../src/sim/anatomy';
import { DEFAULT_VISEMES } from '../src/sim/visemes';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const mesh = { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' as const }, skull };
const probe = new FaceSim(obj, { mesh });
const sideOf = (id: number) => Math.sign(probe.mesh.rest[id * 3]) || 1; // the app's rule (main.ts side())
// configurations: landmarks on the skin with the skin pose (before PR 13); on the muscle with
// the same offsets (PR 13 as first pushed); on the muscle with the fitted targets and
// activations (decision log 20)
const CONFIGS = [
  { name: 'skin', layer: 0, fitted: false },
  { name: 'muscle, skin offsets', layer: 2, fitted: false },
  { name: 'muscle, fitted', layer: 2, fitted: true },
];
const FR = 30;
const rows: Record<string, unknown>[] = [];
let md = `# Landmarks on the skin (layer 0) vs on the muscle (layer 2)\n\n${new Date().toISOString()}, Node ${process.version}. Full head + skull/teeth, all generic muscles, collisions on, dynamic h = 1/60 s, 6 iterations per frame, ${FR} frames (0.4 s minimum-jerk from neutral) then 30 frames hold; values at the last frame. "skin": the skin pose drives the skin vertices. "muscle, skin offsets": the same offsets drive the muscle node under each vertex. "muscle, fitted": fitted muscle targets + activations (tools/fit-muscle-targets.ts) drive the muscle nodes. Driven error is against the targets actually applied; skin follow is always against the skin pose.\n\n`;
md += `- driven error: mean |x - target| over the driven landmark nodes (mm)\n- skin follow: mean |skin displacement at the landmark ids| / |target offset| (1 = skin moves as far as the target)\n- ms/frame: mean over the 60 frames\n\n| pose | landmarks | driven error (mm) | skin follow | ms/frame |\n|---|---|---|---|---|\n`;
const sum = CONFIGS.map(() => ({ err: 0, fol: 0, ms: 0, n: 0 }));
for (const lp of LAB_POSES) {
  const skinPose = labSkinPose(lp, DEFAULT_VISEMES, sideOf);
  const ids = Object.keys(skinPose.landmarks).map(Number);
  if (!ids.length) continue;
  for (const [ci, cfg] of CONFIGS.entries()) {
    const layer = cfg.layer;
    const pose = cfg.fitted ? labPose(lp, DEFAULT_VISEMES, sideOf) : skinPose;
    const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh, landmarkLayer: layer, muscles: GENERIC_MUSCLES });
    sim.step();
    const rest = sim.x.slice();
    let ms = 0;
    for (let f = 1; f <= 2 * FR; f++) {
      sim.setPose(lerpPose(NEUTRAL, pose, minJerk(Math.min(1, f / FR))));
      ms += sim.step().computeMs;
    }
    let err = 0, fol = 0, nf = 0;
    const tmp = new Float64Array(3);
    for (const id of ids) {
      const v = sim.landmarkNode(id), d = pose.landmarks[id];
      sim.carrier(v, pose.jaw, tmp, 0);
      err += Math.hypot(sim.x[v * 3] - tmp[0] - d[0], sim.x[v * 3 + 1] - tmp[1] - d[1], sim.x[v * 3 + 2] - tmp[2] - d[2]);
      const ds = skinPose.landmarks[id], off = Math.hypot(...ds);
      if (off > 5e-4) {
        sim.carrier(id, pose.jaw, tmp, 0);
        const s = [sim.x[id * 3] - tmp[0], sim.x[id * 3 + 1] - tmp[1], sim.x[id * 3 + 2] - tmp[2]];
        fol += (s[0] * ds[0] + s[1] * ds[1] + s[2] * ds[2]) / (off * off); // projection onto the skin pose offset
        nf++;
      }
    }
    void rest;
    const r = { pose: lp.name, config: cfg.name, layer, drivenErrMm: (err / ids.length) * 1e3, skinFollow: nf ? fol / nf : NaN, msFrame: ms / (2 * FR) };
    rows.push(r);
    sum[ci].err += r.drivenErrMm; sum[ci].fol += nf ? r.skinFollow : 0; sum[ci].ms += r.msFrame; sum[ci].n++;
    md += `| ${lp.name} | ${cfg.name} | ${r.drivenErrMm.toFixed(2)} | ${Number.isFinite(r.skinFollow) ? r.skinFollow.toFixed(2) : '-'} | ${r.msFrame.toFixed(1)} |\n`;
    console.log(lp.name, cfg.name, JSON.stringify(r));
  }
}
md += `\n**Mean over poses**: ` + CONFIGS.map((c, i) => `${c.name}: driven error ${(sum[i].err / sum[i].n).toFixed(2)} mm, skin follow ${(sum[i].fol / sum[i].n).toFixed(2)}, ${(sum[i].ms / sum[i].n).toFixed(1)} ms/frame`).join('; ') + '.\n';
writeFileSync(new URL('./results/muscle-landmarks.md', import.meta.url), md);
writeFileSync(new URL('./results/muscle-landmarks.json', import.meta.url), JSON.stringify(rows, null, 1));
console.log(md.split('\n').slice(-2).join('\n'));
