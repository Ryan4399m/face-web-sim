// ARKit shape weights -> muscle-landmark targets + muscle activations (decision log 31).
//
// Each shape was fitted once offline (tools/fit-muscle-targets.ts, SHAPES=1) like the
// tabled presets: landmark targets on the muscle layer plus Hill activations so the
// simulated skin reaches the shape. A webcam frame's weights combine these linearly
// (superposition, an approximation of a nonlinear simulator; measured in
// bench/real-faces.ts), activations clamped to [0, 1].

import type { Pose } from './faceSim';
import type { Weights } from './arkit';
import { fittedPose } from './blendshapeFit';
import { getDrive } from './muscleTargets';
import { ARKIT_MUSCLE_BASIS } from './arkitMuscleBasis.data';

export function arkitMusclePose(w: Weights, jaw: number, ids: readonly number[]): Pose {
  // muscles-only face: where the skin should go; muscleDrive.ts finds the activations (decision log 51)
  if (getDrive() === 'muscles') return { ...fittedPose(w, ids), jaw };
  const lm: Pose['landmarks'] = {};
  for (const id of ids) lm[id] = [0, 0, 0];
  const act: Record<string, number> = {};
  for (const [n, k] of Object.entries(w)) {
    const b = ARKIT_MUSCLE_BASIS[n];
    if (!k || !b) continue;
    for (const id of ids) {
      const d = b.lm[id];
      if (!d) continue;
      lm[id][0] += k * d[0] * 1e-6; lm[id][1] += k * d[1] * 1e-6; lm[id][2] += k * d[2] * 1e-6;
    }
    for (const [m, a] of Object.entries(b.act)) act[m] = (act[m] ?? 0) + k * (a as number);
  }
  for (const m of Object.keys(act)) act[m] = Math.min(1, Math.max(0, act[m]));
  return { jaw, landmarks: lm, muscles: act };
}
