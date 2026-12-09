// Landmarks on the skin vs on the muscles (Beneath the Skin): effect and cost.
// Run: npx tsx bench/muscle-landmarks.ts  (writes bench/results/muscle-landmarks.md + .json)
import { readFileSync, writeFileSync } from 'node:fs';
import { FaceSim, lerpPose, minJerk, NEUTRAL } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { LAB_POSES, labPose } from '../src/sim/labPoses';
import { DEFAULT_VISEMES } from '../src/sim/visemes';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const mesh = { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' as const }, skull };
const sideOf = (id: number) => (id === 61 ? -1 : id === 291 ? 1 : 0);
const FR = 30;
const rows: Record<string, unknown>[] = [];
let md = `# Landmarks on the skin (layer 0) vs on the muscle (layer 2)\n\n${new Date().toISOString()}, Node ${process.version}. Full head + skull/teeth, collisions on, dynamic h = 1/60 s, 6 iterations per frame, ${FR} frames (0.4 s minimum-jerk from neutral) then 30 frames hold; values at the last frame. Each lab pose's landmark offsets are applied to the driven node (skin vertex, or the muscle node under it).\n\n`;
md += `- driven error: mean |x - target| over the driven landmark nodes (mm)\n- skin follow: mean |skin displacement at the landmark ids| / |target offset| (1 = skin moves as far as the target)\n- ms/frame: mean over the 60 frames\n\n| pose | layer | driven error (mm) | skin follow | ms/frame |\n|---|---|---|---|---|\n`;
const sum: Record<number, { err: number; fol: number; ms: number; n: number }> = { 0: { err: 0, fol: 0, ms: 0, n: 0 }, 2: { err: 0, fol: 0, ms: 0, n: 0 } };
for (const lp of LAB_POSES) {
  const pose = labPose(lp, DEFAULT_VISEMES, sideOf);
  const ids = Object.keys(pose.landmarks).map(Number);
  if (!ids.length) continue;
  for (const layer of [0, 2]) {
    const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh, landmarkLayer: layer });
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
      const off = Math.hypot(...d);
      if (off > 5e-4) {
        sim.carrier(id, pose.jaw, tmp, 0);
        const s = [sim.x[id * 3] - tmp[0], sim.x[id * 3 + 1] - tmp[1], sim.x[id * 3 + 2] - tmp[2]];
        fol += (s[0] * d[0] + s[1] * d[1] + s[2] * d[2]) / (off * off); // projection onto the target offset
        nf++;
      }
    }
    void rest;
    const r = { pose: lp.name, layer, drivenErrMm: (err / ids.length) * 1e3, skinFollow: nf ? fol / nf : NaN, msFrame: ms / (2 * FR) };
    rows.push(r);
    sum[layer].err += r.drivenErrMm; sum[layer].fol += nf ? r.skinFollow : 0; sum[layer].ms += r.msFrame; sum[layer].n++;
    md += `| ${lp.name} | ${layer === 0 ? 'skin' : 'muscle'} | ${r.drivenErrMm.toFixed(2)} | ${Number.isFinite(r.skinFollow) ? r.skinFollow.toFixed(2) : '-'} | ${r.msFrame.toFixed(1)} |\n`;
    console.log(lp.name, layer, JSON.stringify(r));
  }
}
md += `\n**Mean over poses**: skin landmarks: driven error ${(sum[0].err / sum[0].n).toFixed(2)} mm, skin follow ${(sum[0].fol / sum[0].n).toFixed(2)}, ${(sum[0].ms / sum[0].n).toFixed(1)} ms/frame; muscle landmarks: driven error ${(sum[2].err / sum[2].n).toFixed(2)} mm, skin follow ${(sum[2].fol / sum[2].n).toFixed(2)}, ${(sum[2].ms / sum[2].n).toFixed(1)} ms/frame.\n`;
writeFileSync(new URL('./results/muscle-landmarks.md', import.meta.url), md);
writeFileSync(new URL('./results/muscle-landmarks.json', import.meta.url), JSON.stringify(rows, null, 1));
console.log(md.split('\n').slice(-2).join('\n'));
