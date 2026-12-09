// Generic facial anatomy on the MediaPipe-topology tet mesh: muscle regions with
// fibre directions, and a separate skin layer material.
//
// ASSUMPTION: muscle paths are hand-placed approximations of textbook anatomy
// (origin -> insertion), drawn in the frontal (x, y) projection of the canonical
// face in centimetres for the subject's right side (x < 0) and mirrored. They are
// placeholders until the lab's Ziva muscle meshes are imported.

import type { FaceMesh } from './faceMesh';
import type { Fibers } from './model';

type P2 = [number, number];
export type MuscleShape =
  | { kind: 'line'; from: P2; to: P2; radius: number } // fibres along from -> to
  | { kind: 'ring'; center: P2; radii: P2; inner: number; outer: number } // circumferential (sphincter)
  | { kind: 'sheet'; xRange: P2; yRange: P2; dir: P2 }; // parallel fibres

export interface MuscleDef {
  name: string;
  side: 'pair' | 'mid';
  shape: MuscleShape;
  /** max active stress (Pa); ASSUMPTION, tuned so full activation gives mm-scale motion */
  sigma: number;
  /** tet layers the muscle occupies (0 = skin) */
  layers: number[];
  /** true for the muscles the lab drives with landmarks to set a target pose (forehead, around the eyes, around the lips) */
  lab?: boolean;
}

const DEEP = [1, 2];
/** Max active stress. ASSUMPTION: half the ~0.3 MPa peak isometric stress usually quoted for skeletal muscle (Zajac 1989), same for all facial muscles; to be calibrated. */
export const SIGMA_MAX = 1.5e5;
export const GENERIC_MUSCLES: MuscleDef[] = [
  // specific line muscles first: earlier definitions win where regions overlap
  { name: 'zygomaticus major', side: 'pair', shape: { kind: 'line', from: [-6.2, -0.6], to: [-2.9, -4.0], radius: 0.55 }, sigma: SIGMA_MAX, layers: DEEP },
  { name: 'levator labii', side: 'pair', shape: { kind: 'line', from: [-3.0, 0.2], to: [-1.5, -3.2], radius: 0.5 }, sigma: SIGMA_MAX, layers: DEEP },
  { name: 'risorius', side: 'pair', shape: { kind: 'line', from: [-5.8, -3.9], to: [-3.0, -4.35], radius: 0.45 }, sigma: SIGMA_MAX, layers: DEEP },
  { name: 'depressor anguli oris', side: 'pair', shape: { kind: 'line', from: [-4.0, -7.4], to: [-2.9, -4.7], radius: 0.55 }, sigma: SIGMA_MAX, layers: DEEP },
  { name: 'depressor labii inf.', side: 'pair', shape: { kind: 'line', from: [-1.9, -7.6], to: [-1.0, -5.6], radius: 0.45 }, sigma: SIGMA_MAX, layers: DEEP },
  { name: 'corrugator', side: 'pair', shape: { kind: 'line', from: [-0.7, 4.8], to: [-3.0, 5.4], radius: 0.5 }, sigma: SIGMA_MAX, layers: DEEP },
  { name: 'orbicularis oris', side: 'mid', shape: { kind: 'ring', center: [0, -4.27], radii: [2.5, 1.0], inner: 0.3, outer: 1.6 }, sigma: SIGMA_MAX, layers: DEEP, lab: true },
  { name: 'orbicularis oculi', side: 'pair', shape: { kind: 'ring', center: [-3.15, 2.62], radii: [1.3, 0.9], inner: 0.35, outer: 2.1 }, sigma: SIGMA_MAX, layers: DEEP, lab: true },
  { name: 'frontalis', side: 'pair', shape: { kind: 'sheet', xRange: [-5.5, -0.4], yRange: [5.5, 7.9], dir: [0, 1] }, sigma: SIGMA_MAX, layers: DEEP, lab: true },
];

/**
 * Muscles the lab moves with landmarks to make a target pose: forehead, around the
 * eyes and around the lips, the most physically realistic regions (john, Dec 9).
 * The lab rig itself contains the full muscle set and separate bones; the app
 * simulates every generic muscle and shows controls for these by default.
 * FaceSim's default fibre set is this list (benches and tests rely on it).
 */
export const LAB_MUSCLES: MuscleDef[] = GENERIC_MUSCLES.filter((m) => m.lab);

/** Expanded muscle instance names, e.g. "zygomaticus major R". */
export function muscleNames(defs: MuscleDef[] = GENERIC_MUSCLES): string[] {
  return defs.flatMap((d) => (d.side === 'pair' ? [`${d.name} R`, `${d.name} L`] : [d.name]));
}

function mirror(s: MuscleShape): MuscleShape {
  const mx = (p: P2): P2 => [-p[0], p[1]];
  if (s.kind === 'line') return { ...s, from: mx(s.from), to: mx(s.to) };
  if (s.kind === 'ring') return { ...s, center: mx(s.center) };
  return { ...s, xRange: [-s.xRange[1], -s.xRange[0]], dir: mx(s.dir) };
}

/** Membership test and in-plane fibre direction at point p (cm). */
function evalShape(s: MuscleShape, p: P2): P2 | null {
  if (s.kind === 'line') {
    const ax = s.to[0] - s.from[0], ay = s.to[1] - s.from[1];
    const L2 = ax * ax + ay * ay;
    const t = Math.max(0, Math.min(1, ((p[0] - s.from[0]) * ax + (p[1] - s.from[1]) * ay) / L2));
    const dx = p[0] - (s.from[0] + t * ax), dy = p[1] - (s.from[1] + t * ay);
    return dx * dx + dy * dy <= s.radius * s.radius ? [ax, ay] : null;
  }
  if (s.kind === 'ring') {
    const u = (p[0] - s.center[0]) / s.radii[0], v = (p[1] - s.center[1]) / s.radii[1];
    const r = Math.hypot(u, v);
    if (r < s.inner || r > s.outer) return null;
    // tangent of the ellipse through p: perpendicular to the gradient of (u^2 + v^2)
    return [-v / s.radii[1], u / s.radii[0]];
  }
  const [x, y] = p;
  return x >= s.xRange[0] && x <= s.xRange[1] && y >= s.yRange[0] && y <= s.yRange[1] ? s.dir : null;
}

/** Assign each tet to at most one muscle and compute rest fibre directions (unit, tangent to the skin). */
export function buildFibers(mesh: FaceMesh, defs: MuscleDef[] = GENERIC_MUSCLES): Fibers {
  const nt = mesh.tets.length / 4;
  const names: string[] = [];
  const sigmas: number[] = [];
  const instances: { shape: MuscleShape; layers: Set<number> }[] = [];
  for (const d of defs) {
    const variants = d.side === 'pair' ? [[`${d.name} R`, d.shape], [`${d.name} L`, mirror(d.shape)]] : [[d.name, d.shape]];
    for (const [n, s] of variants as [string, MuscleShape][]) {
      names.push(n);
      sigmas.push(d.sigma);
      instances.push({ shape: s, layers: new Set(d.layers) });
    }
  }
  const dir = new Float64Array(nt * 3);
  const muscle = new Int16Array(nt).fill(-1);
  const r = mesh.rest;
  for (let t = 0; t < nt; t++) {
    const f = mesh.tetTri[t];
    const a = mesh.skinTris[f * 3], b = mesh.skinTris[f * 3 + 1], c = mesh.skinTris[f * 3 + 2];
    // skin-triangle centroid in canonical cm and its unit normal
    const cx = ((r[a * 3] + r[b * 3] + r[c * 3]) / 3) * 100;
    const cy = ((r[a * 3 + 1] + r[b * 3 + 1] + r[c * 3 + 1]) / 3) * 100;
    const e1 = [r[b * 3] - r[a * 3], r[b * 3 + 1] - r[a * 3 + 1], r[b * 3 + 2] - r[a * 3 + 2]];
    const e2 = [r[c * 3] - r[a * 3], r[c * 3 + 1] - r[a * 3 + 1], r[c * 3 + 2] - r[a * 3 + 2]];
    const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    const nl = Math.hypot(n[0], n[1], n[2]) || 1;
    for (let k = 0; k < 3; k++) n[k] /= nl;
    for (let mi = 0; mi < instances.length; mi++) {
      const inst = instances[mi];
      if (!inst.layers.has(mesh.tetLayer[t])) continue;
      const d2 = evalShape(inst.shape, [cx, cy]);
      if (!d2) continue;
      // lift the frontal-plane direction onto the skin tangent plane
      const v = [d2[0], d2[1], 0];
      const vn = v[0] * n[0] + v[1] * n[1];
      for (let k = 0; k < 3; k++) v[k] -= vn * n[k];
      const vl = Math.hypot(v[0], v[1], v[2]);
      if (vl < 1e-9) continue;
      muscle[t] = mi;
      for (let k = 0; k < 3; k++) dir[t * 3 + k] = v[k] / vl;
      break;
    }
  }
  return { dir, muscle, act: new Float64Array(names.length), sigma: Float64Array.from(sigmas), names };
}
