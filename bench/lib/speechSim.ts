// The simulated face as the app runs it for speech (no teeth, 6 iterations, 60 Hz) and the measures compared with real speakers.
import { readFileSync } from 'node:fs';
import { FaceSim } from '../../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../../src/sim/faceMesh';
import { decodeSkull } from '../../src/sim/skull';
import { GENERIC_MUSCLES } from '../../src/sim/anatomy';
export function makeSim() {
  const obj = readFileSync(new URL('../../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
  const skull = decodeSkull(readFileSync(new URL('../../public/anatomy/skull.bin', import.meta.url)));
  const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull }, muscles: GENERIC_MUSCLES });
  sim.setTeeth(false);
  const R = sim.mesh.rest;
  return { sim, sideOf: (id: number) => Math.sign(R[id * 3]) || 1 };
}
export const CHANNELS = ['gap', 'width', 'protrude', 'chin', 'upper up', 'lower down', 'lower z'];
/** mm; same definitions as tools/multiface/speech_features.py */
export function channels(sim: FaceSim): number[] {
  const c = (id: number, k: number) => sim.x[id * 3 + k] * 1e3;
  return [c(13, 1) - c(14, 1), c(291, 0) - c(61, 0), (c(0, 2) + c(17, 2)) / 2, -c(199, 1), c(13, 1), -c(14, 1), c(14, 2)];
}
