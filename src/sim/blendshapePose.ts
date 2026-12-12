// Photo / webcam -> pose from MediaPipe's 52 expression scores (decision log 31).
//
// The Face Landmarker's blendshape head outputs ARKit-style expression scores in
// [0, 1] (browInnerUp, jawOpen, mouthSmileLeft, ...), trained on real faces. Unlike
// raw landmark offsets they do not depend on the person's face shape or on the
// detector's depth estimate. Each score weights the matching Face Cap ARKit shape
// (arkitShapes.data.ts: per-shape skin offsets of the lab landmarks in the
// simulation frame), exactly like a blendshape rig, giving a skin pose.
//
// Side convention: MediaPipe "...Left" is the subject's left (verified on Multiface
// E064 "raise right eyebrow", bench/real-faces.ts), the same as ARKit "_L".

import type { Pose } from './faceSim';
import { arkitPose, type Weights } from './arkit';
import { ARKIT_SHAPES } from './arkitShapes.data';

/** MediaPipe category name -> ARKit shape name in ARKIT_SHAPES (undefined if the shape is not tabled). */
export function arkitName(mp: string, swapSides = false): string | undefined {
  let n = mp;
  const L = swapSides ? '_R' : '_L', R = swapSides ? '_L' : '_R';
  if (n.endsWith('Left')) n = n.slice(0, -4) + L;
  else if (n.endsWith('Right')) n = n.slice(0, -5) + R;
  return ARKIT_SHAPES[n] ? n : undefined;
}

/**
 * Scores -> shape weights. With `neutral` (the same person's scores at rest), each
 * weight is measured from that rest value and rescaled so a full expression still
 * reaches 1: w = clamp((s - s0) / (1 - s0), 0, 1). This removes resting offsets such
 * as eyeBlink from downcast eyes or mouthClose from a relaxed mouth.
 */
export function scoresToWeights(scores: Record<string, number>, neutral?: Record<string, number>, gain = 1, swapSides = false): Weights {
  const w: Weights = {};
  for (const [k, s] of Object.entries(scores)) {
    const n = arkitName(k, swapSides);
    if (!n) continue;
    const s0 = neutral?.[k] ?? 0;
    const v = s0 < 1 ? (s - s0) / (1 - s0) : 0;
    w[n] = Math.min(1, Math.max(0, gain * v));
  }
  return w;
}

/** Skin pose of the weighted ARKit shapes at the given landmark ids. */
export function blendshapePose(w: Weights, ids: readonly number[]): Pose {
  return arkitPose(w, ids);
}
