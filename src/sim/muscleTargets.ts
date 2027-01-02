// Skin pose -> muscle targets + muscle activations (decision log section 20).
//
// Landmarks drive the muscle layer, not the skin (section 19), but the pose tables
// (visemes, lab poses, photo targets) describe where the SKIN should go. A muscle
// target equal to the skin offset moves the skin only ~20-45% of the way, so each
// tabled pose was re-fitted offline (tools/fit-muscle-targets.ts): Hill muscle
// activations (e.g. zygomaticus major for a smile) and the landmark targets were
// fitted so the simulated skin at every landmark id matches the skin pose, as the
// paper fits landmarks together with muscle work. Poses not in the table (edited
// visemes, photo targets) use per-landmark per-axis gains on the offsets only.

import type { Pose } from './faceSim';
import { FITTED, GAINS } from './muscleTargets.data';

type V3 = [number, number, number];

/** Key of a skin pose: offsets rounded to 1 um, jaw to 0.001 deg, ids sorted. */
export function poseSignature(p: Pose): string {
  const ids = Object.keys(p.landmarks).map(Number).sort((a, b) => a - b);
  const r = (v: number) => Math.round(v * 1e6);
  return `${Math.round((p.jaw * 180e3) / Math.PI)}|` + ids.map((id) => `${id}:${p.landmarks[id].map(r).join(',')}`).join(';');
}

/**
 * What the face is moved by (decision log 51). 'springs': landmarks pull the muscle layer, so skin poses are turned into
 * the overshooting targets and activations below. 'muscles': nothing pulls; poses stay what the SKIN should do and
 * muscleDrive.ts finds the activations. Set once per thread (page, worker) before poses are made.
 */
export type Drive = 'springs' | 'muscles';
let drive: Drive = 'springs';
export function setDrive(d: Drive): void { drive = d; }
export function getDrive(): Drive { return drive; }
let pucker = false;
/** lips that pout (decision log 57): in "oo" the lower lip's edge comes forward with the rest of it. Per thread, like setDrive. */
export function setPucker(on: boolean): void { pucker = on; }
export function getPucker(): boolean { return pucker && drive === 'muscles'; }

/** Gain fallback only (no table lookup). */
export function applyGains(p: Pose): Pose {
  if (drive === 'muscles') return p;
  const lm: Pose['landmarks'] = {};
  for (const [k, d] of Object.entries(p.landmarks)) {
    const g = GAINS[Number(k)] ?? [1, 1, 1];
    lm[Number(k)] = [d[0] * g[0], d[1] * g[1], d[2] * g[2]];
  }
  return { ...p, landmarks: lm };
}

/**
 * Muscle targets for a skin pose: the fitted offsets if this exact pose was fitted,
 * plus the fitted muscle activations (activations already in p win); otherwise the
 * skin offsets scaled by the fitted per-landmark gains. The jaw is unchanged.
 */
export function muscleTargets(p: Pose): Pose {
  if (drive === 'muscles') return p;
  const f = FITTED[poseSignature(p)];
  if (!f) return applyGains(p);
  const lm: Pose['landmarks'] = {};
  for (const k of Object.keys(p.landmarks)) {
    const d = f.lm[Number(k)];
    lm[Number(k)] = d ? ([d[0] * 1e-6, d[1] * 1e-6, d[2] * 1e-6] as V3) : [...p.landmarks[Number(k)]];
  }
  return { ...p, landmarks: lm, muscles: { ...f.act, ...p.muscles } };
}

export const FITTED_COUNT = Object.keys(FITTED).length;
