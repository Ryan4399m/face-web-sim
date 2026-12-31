// Expected actions of the facial muscles (decision log 39): for each muscle, a skin point it
// should move and the direction it should move it in the frontal plane, for the subject's
// right side (x < 0; mirrored for L). Directions follow the muscle descriptions in Gray's
// Anatomy (Standring, "Face and scalp") and the Facial Action Coding System (Ekman, Friesen,
// Hager 2002) action units named below. Used by bench/muscle-actions.ts and test/muscleActions.test.ts.

type P2 = [number, number];
export interface MuscleAction {
  muscle: string;
  /** FACS action unit(s) the muscle produces */
  au: string;
  /** what the muscle does, in words */
  action: string;
  /** skin point to measure (frontal cm, subject's right) */
  at: P2;
  /** expected direction of that point's frontal-plane motion (not normalised) */
  dir: P2;
}

export const MUSCLE_ACTIONS: MuscleAction[] = [
  { muscle: 'frontalis', au: 'AU1+2', action: 'raises the brow', at: [-3.6, 5.1], dir: [0, 1] },
  { muscle: 'corrugator', au: 'AU4', action: 'pulls the inner brow down and toward the midline', at: [-1.6, 5.0], dir: [1, -0.6] },
  { muscle: 'procerus', au: 'AU4 (with corrugator)', action: 'pulls the skin between the brows down', at: [-0.5, 4.7], dir: [0, -1] },
  { muscle: 'orbicularis oculi', au: 'AU6/AU7', action: 'squeezes the eye: lifts the lower lid and cheek toward the inner corner', at: [-3.1, 1.3], dir: [0.5, 1] },
  { muscle: 'orbicularis oris', au: 'AU18/AU22-24', action: 'narrows the mouth: draws the corners toward the midline', at: [-2.46, -4.34], dir: [1, 0] },
  { muscle: 'zygomaticus major', au: 'AU12', action: 'pulls the mouth corner up and out toward the cheekbone', at: [-2.46, -4.34], dir: [-0.65, 0.76] },
  { muscle: 'zygomaticus minor', au: 'AU11', action: 'lifts the outer upper lip, deepening the nasolabial fold', at: [-1.9, -3.8], dir: [-0.4, 1] },
  { muscle: 'levator labii', au: 'AU10', action: 'raises the upper lip', at: [-1.6, -3.6], dir: [0, 1] },
  { muscle: 'levator labii alaeque nasi', au: 'AU9/AU10', action: 'raises the upper lip and the side of the nose', at: [-1.2, -3.5], dir: [0, 1] },
  { muscle: 'levator anguli oris', au: 'AU13', action: 'lifts the mouth corner', at: [-2.46, -4.34], dir: [0, 1] },
  { muscle: 'risorius', au: 'AU20', action: 'pulls the mouth corner sideways', at: [-2.46, -4.34], dir: [-1, 0] },
  { muscle: 'buccinator', au: 'AU14', action: 'pulls the mouth corner back and sideways (presses the cheek to the teeth)', at: [-2.46, -4.34], dir: [-1, 0] },
  { muscle: 'depressor anguli oris', au: 'AU15', action: 'pulls the mouth corner down', at: [-2.46, -4.34], dir: [-0.3, -1] },
  { muscle: 'depressor labii inf.', au: 'AU16', action: 'pulls the lower lip down (and a little sideways)', at: [-1.5, -5.1], dir: [-0.2, -1] },
  { muscle: 'mentalis', au: 'AU17', action: 'raises the chin skin, pushing the lower lip up', at: [-0.5, -7.4], dir: [0, 1] },
  { muscle: 'platysma', au: 'AU20 (with risorius)', action: 'pulls the mouth corner and lower lip down and out', at: [-2.46, -4.34], dir: [-0.5, -1] },
];

import { lerpPose, minJerk, NEUTRAL, type FaceSim } from './faceSim';

/**
 * Activate one muscle instance alone (0.6, 20-frame minimum-jerk ramp + 40-frame hold from
 * neutral) and measure the frontal-plane motion of the skin node nearest the action's point.
 * Correct = cosine with the expected direction >= 0.5 and >= 0.3 mm of motion.
 */
export function measureAction(sim: FaceSim, a: MuscleAction, name: string, side: 1 | -1) {
  const R = sim.mesh.rest;
  const p: P2 = [a.at[0] * side, a.at[1]];
  let b = Infinity, id = 0;
  for (let i = 0; i < Math.min(468, sim.mesh.nSurf); i++) {
    const d = (R[i * 3] * 100 - p[0]) ** 2 + (R[i * 3 + 1] * 100 - p[1]) ** 2 - 1e-3 * R[i * 3 + 2]; // front-most on ties
    if (d < b) { b = d; id = i; }
  }
  sim.reset(); sim.setPose(NEUTRAL); sim.step();
  const x0 = [0, 1, 2].map((c) => sim.stressFree[id * 3 + c]);
  const tgt = { jaw: 0, landmarks: {}, muscles: { [name]: 0.6 } };
  for (let f = 1; f <= 60; f++) { sim.setPose(lerpPose(NEUTRAL, tgt, minJerk(Math.min(1, f / 20)))); sim.step(); }
  const d = [0, 1, 2].map((c) => (sim.x[id * 3 + c] - x0[c]) * 1e3);
  const ex = a.dir[0] * side, ey = a.dir[1];
  const frontalMm = Math.hypot(d[0], d[1]);
  const cos = (d[0] * ex + d[1] * ey) / (frontalMm * Math.hypot(ex, ey) + 1e-12);
  return { node: id, moveMm: d, frontalMm, cos, pass: cos >= 0.5 && frontalMm >= 0.3 };
}
