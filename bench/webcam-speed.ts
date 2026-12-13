// Frame time of a webcam-like pose stream (a new target every frame), lip-rim wire on/off (decision log 36).
// Run: npx tsx bench/webcam-speed.ts   (SIMOPTS='{"rimK":0}' etc. to add variants)
import { readFileSync } from 'node:fs';
import { FaceSim, lerpPose, NEUTRAL } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { GENERIC_MUSCLES } from '../src/sim/anatomy';
import { LAB_POSES, labPose } from '../src/sim/labPoses';
import { DEFAULT_VISEMES } from '../src/sim/visemes';
const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const variants: Record<string, object> = process.env.SIMOPTS ? { custom: JSON.parse(process.env.SIMOPTS) } : { wireOff: { rimK: 0 }, wireOn: {} };
for (const [name, o] of Object.entries(variants)) {
  const t0 = performance.now();
  const sim = new FaceSim(obj, { mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull }, muscles: GENERIC_MUSCLES, ...o });
  const buildMs = performance.now() - t0;
  const side = (id: number) => Math.sign(sim.mesh.rest[id * 3]) || 1;
  const a = labPose(LAB_POSES.find((p) => p.name === 'AU 12+25')!, DEFAULT_VISEMES, side), b = labPose(LAB_POSES.find((p) => p.name === 'Phoneme EH')!, DEFAULT_VISEMES, side);
  // same landmark set in every frame, like the photo/webcam target (targets change every frame)
  const ids = [...new Set([...Object.keys(a.landmarks), ...Object.keys(b.landmarks)])].map(Number);
  const fill = (p: typeof a) => ({ ...p, landmarks: Object.fromEntries(ids.map((id) => [id, p.landmarks[id] ?? [0, 0, 0]])) });
  const A = fill(a), B = fill(b);
  sim.setPose(fill(NEUTRAL)); sim.step();
  const ms: number[] = []; const f0 = (sim as any).cache.factorizations;
  for (let f = 0; f < 240; f++) {
    const s = 0.5 - 0.5 * Math.cos((f / 60) * 2 * Math.PI) + 0.02 * Math.sin(f * 1.7); // 1 Hz plus detector noise
    const t = performance.now(); sim.setPose(lerpPose(A, B, s)); sim.step(); ms.push(performance.now() - t);
  }
  ms.sort((p, q) => p - q);
  console.log(JSON.stringify({ name, buildMs: +buildMs.toFixed(0), meanMs: +(ms.reduce((p, q) => p + q, 0) / ms.length).toFixed(1), p50: +ms[120].toFixed(1), p95: +ms[228].toFixed(1), factorizations: (sim as any).cache.factorizations - f0 }));
}
