// Photo / webcam -> target pose.
//
// Input: the 478 landmarks of the MediaPipe Face Landmarker (468 face-mesh points
// + 10 iris points) in its normalised image coordinates. Because the simulation
// skin node id == MediaPipe landmark id, no correspondence search is needed.
//
// Pipeline (each step is a plain function so it can be unit-tested):
//  1. lift to 3-D:  p = (x W, -y H, -z W)  (MediaPipe z has "roughly the same
//     scale as x"; y and z are flipped so +y is up and +z points out of the face,
//     like the canonical mesh). This is a weak-perspective model (flagged).
//  2. remove head pose and size with a similarity Procrustes fit (Umeyama 1991)
//     on landmarks over bone that barely move with expression (nose, upper
//     forehead, inner/outer eye corners, zygoma, face contour). Result: the
//     face in sim-mesh coordinates (m).
//  3. optional neutral reference of the same person: subtract the aligned
//     neutral instead of the generic rest mesh, which removes identity
//     (face-shape) differences and leaves only expression.
//  4. jaw angle: least-squares rotation about the sim's TMJ axis (x axis through
//     jawPivot) of the lower-jaw landmarks (2-D Procrustes in the y-z plane).
//  5. landmark targets only for the regions the lab rig drives with landmarks
//     (forehead/brows, eyelids, lips), expressed as offsets from the jaw-carried
//     carrier exactly like dragged targets, and clamped to 25 mm.

import { rotationSVD } from './math3';
import type { Pose } from './faceSim';

/** One detected landmark in MediaPipe's normalised image coordinates. */
export interface NormLandmark {
  x: number;
  y: number;
  z: number;
}

/** Landmarks on bone with little expression motion, used to remove head pose (mirror pairs listed together). */
export const RIGID_IDS = [
  1, 4, 5, 6, 168, 197, 195, // nose bridge and tip
  10, 151, 9, // upper forehead midline
  133, 362, 33, 263, // inner / outer eye corners
  116, 345, 117, 346, // over the zygoma
  127, 356, 234, 454, // face contour at the temples
];

/** Lower-jaw landmarks used to estimate jaw opening (chin and mandible line). */
export const JAW_IDS = [152, 148, 377, 176, 400, 149, 378, 175, 199, 200];

/** Regions driven by landmarks in the lab rig (John, Dec 9): forehead, eyes, lips. */
export const PHOTO_REGIONS: Record<'brows' | 'eyelids' | 'lips', number[]> = {
  brows: [105, 334, 107, 336, 70, 300],
  eyelids: [159, 145, 386, 374],
  lips: [61, 291, 0, 13, 14, 17, 40, 270, 91, 321],
};
export const PHOTO_TARGET_IDS = [...PHOTO_REGIONS.brows, ...PHOTO_REGIONS.eyelids, ...PHOTO_REGIONS.lips];

/** Mean horizontal visible iris (white-to-white) diameter 11.71 +/- 0.42 mm (Rüfer, Schröder & Erb 2005). */
export const IRIS_DIAMETER_M = 0.0117;

export interface Similarity {
  s: number;
  R: Float64Array; // row-major 3x3
  t: [number, number, number];
  /** RMS residual of the fitted points after alignment (m) */
  rms: number;
}

/** Lift normalised landmarks to a 3-D point array (pixels, y up, z out of face). */
export function liftLandmarks(lm: ArrayLike<NormLandmark>, width: number, height: number): Float64Array {
  const out = new Float64Array(lm.length * 3);
  for (let i = 0; i < lm.length; i++) {
    out[i * 3] = lm[i].x * width;
    out[i * 3 + 1] = -lm[i].y * height;
    out[i * 3 + 2] = -lm[i].z * width;
  }
  return out;
}

/**
 * Weighted similarity fit q ~ s R p + t over `ids` (Umeyama 1991), proper rotation only.
 * `p` and `q` are flat xyz arrays indexed by landmark id.
 */
export function fitSimilarity(p: ArrayLike<number>, q: ArrayLike<number>, ids: number[]): Similarity {
  const n = ids.length;
  const pm = [0, 0, 0], qm = [0, 0, 0];
  for (const i of ids) for (let c = 0; c < 3; c++) { pm[c] += p[i * 3 + c] / n; qm[c] += q[i * 3 + c] / n; }
  const F = new Float64Array(9);
  let varP = 0;
  for (const i of ids) {
    const a = [p[i * 3] - pm[0], p[i * 3 + 1] - pm[1], p[i * 3 + 2] - pm[2]];
    const b = [q[i * 3] - qm[0], q[i * 3 + 1] - qm[1], q[i * 3 + 2] - qm[2]];
    varP += a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) F[r * 3 + c] += b[r] * a[c];
  }
  const R = new Float64Array(9), sig = new Float64Array(3);
  rotationSVD(F, R, sig);
  const s = (sig[0] + sig[1] + sig[2]) / varP;
  const t: [number, number, number] = [0, 0, 0];
  for (let r = 0; r < 3; r++) t[r] = qm[r] - s * (R[r * 3] * pm[0] + R[r * 3 + 1] * pm[1] + R[r * 3 + 2] * pm[2]);
  const sim: Similarity = { s, R, t, rms: 0 };
  const tmp = applySimilarity(sim, p);
  let e = 0;
  for (const i of ids) e += (tmp[i * 3] - q[i * 3]) ** 2 + (tmp[i * 3 + 1] - q[i * 3 + 1]) ** 2 + (tmp[i * 3 + 2] - q[i * 3 + 2]) ** 2;
  sim.rms = Math.sqrt(e / n);
  return sim;
}

export function applySimilarity(sim: Similarity, p: ArrayLike<number>): Float64Array {
  const out = new Float64Array(p.length);
  const { s, R, t } = sim;
  for (let i = 0; i < p.length; i += 3)
    for (let r = 0; r < 3; r++) out[i + r] = s * (R[r * 3] * p[i] + R[r * 3 + 1] * p[i + 1] + R[r * 3 + 2] * p[i + 2]) + t[r];
  return out;
}

/** Head yaw / pitch / roll (rad) of the detected face, from the alignment rotation (R maps image -> mesh). */
export function headAngles(sim: Similarity): { yaw: number; pitch: number; roll: number } {
  // R^T maps mesh -> image; decompose R^T = Rz(roll) Ry(yaw) Rx(pitch)
  const R = sim.R;
  const m = (r: number, c: number) => R[c * 3 + r]; // transpose
  return {
    yaw: Math.asin(Math.max(-1, Math.min(1, -m(2, 0)))),
    pitch: Math.atan2(m(2, 1), m(2, 2)),
    roll: Math.atan2(m(1, 0), m(0, 0)),
  };
}

/** Jaw opening (rad, + opens) that best rotates `from` onto `to` about the x axis through `pivot` (2-D Procrustes). */
export function fitJaw(from: ArrayLike<number>, to: ArrayLike<number>, pivot: ArrayLike<number>, ids = JAW_IDS): number {
  // rotation (y, z) -> (c y - s z, s y + c z); maximise sum of dot products
  let sc = 0, ss = 0;
  for (const i of ids) {
    const y0 = from[i * 3 + 1] - pivot[1], z0 = from[i * 3 + 2] - pivot[2];
    const y1 = to[i * 3 + 1] - pivot[1], z1 = to[i * 3 + 2] - pivot[2];
    sc += y0 * y1 + z0 * z1;
    ss += y0 * z1 - z0 * y1;
  }
  return Math.atan2(ss, sc);
}

/** Jaw-carried rest position of a skin node (same rule as FaceSim.carrier). */
export function carrierOf(rest: ArrayLike<number>, id: number, jaw: number, pivot: ArrayLike<number>, mouthY: number): [number, number, number] {
  const x = rest[id * 3], y = rest[id * 3 + 1], z = rest[id * 3 + 2];
  if (y >= mouthY - 0.001 || jaw === 0) return [x, y, z];
  const yy = y - pivot[1], zz = z - pivot[2];
  const c = Math.cos(jaw), s = Math.sin(jaw);
  return [x, pivot[1] + c * yy - s * zz, pivot[2] + s * yy + c * zz];
}

export interface PhotoFit {
  /** detected face aligned into sim-mesh coordinates (m), 3 x (number of landmarks) */
  aligned: Float64Array;
  sim: Similarity;
  head: { yaw: number; pitch: number; roll: number };
  /** physical scale check: iris diameter in mesh units if iris points are present (m) */
  irisDiameter?: number;
}

/** Steps 1-2: align a detection to the sim rest mesh. */
export function alignDetection(lm: ArrayLike<NormLandmark>, width: number, height: number, rest: ArrayLike<number>): PhotoFit {
  if (lm.length < 468) throw new Error(`expected 468 or 478 landmarks, got ${lm.length}`);
  const p = liftLandmarks(lm, width, height);
  const sim = fitSimilarity(p, rest, RIGID_IDS);
  const aligned = applySimilarity(sim, p);
  const fit: PhotoFit = { aligned, sim, head: headAngles(sim) };
  if (lm.length >= 478) {
    // iris rings: 468 centre + 469-472 (one eye), 473 centre + 474-477 (other eye); diameter = mean of the two horizontal widths
    const d = (a: number, b: number) => Math.hypot(aligned[a * 3] - aligned[b * 3], aligned[a * 3 + 1] - aligned[b * 3 + 1]);
    fit.irisDiameter = (d(469, 471) + d(474, 476)) / 2;
  }
  return fit;
}

export interface PhotoPoseOptions {
  /** aligned neutral of the same person (from alignDetection); default: the generic rest mesh */
  neutral?: Float64Array;
  ids?: number[];
  /** clamp of each landmark offset (m) */
  maxOffset?: number;
  /** multiply the measured expression (1 = as measured) */
  gain?: number;
  /** estimate jaw opening (else 0) */
  jaw?: boolean;
  /** upper limit of the jaw angle (rad), default 20 deg like the slider */
  maxJaw?: number;
}

/**
 * Steps 3-5: turn an aligned detection into a simulator Pose.
 * Expression displacement u_i = aligned_i - neutral_i is applied to the rest mesh,
 * so target_i = rest_i + gain * u_i, then expressed relative to the jaw carrier.
 */
export function photoToPose(fit: PhotoFit, rest: ArrayLike<number>, jawPivot: ArrayLike<number>, mouthY: number, o: PhotoPoseOptions = {}): Pose {
  const ids = o.ids ?? PHOTO_TARGET_IDS;
  const gain = o.gain ?? 1;
  const maxOff = o.maxOffset ?? 0.025;
  const neutral = o.neutral ?? rest;
  // expression applied to the sim's own face: q = rest + gain (aligned - neutral)
  // (only the 468 face-mesh points: iris points have no sim node)
  const q = new Float64Array(468 * 3);
  for (let i = 0; i < q.length; i++) q[i] = rest[i] + gain * (fit.aligned[i] - neutral[i]);
  const jaw = o.jaw === false ? 0 : Math.min(o.maxJaw ?? (20 * Math.PI) / 180, Math.max(0, fitJaw(rest, q, jawPivot)));
  const landmarks: Pose['landmarks'] = {};
  for (const id of ids) {
    const c = carrierOf(rest, id, jaw, jawPivot, mouthY);
    const d: [number, number, number] = [q[id * 3] - c[0], q[id * 3 + 1] - c[1], q[id * 3 + 2] - c[2]];
    const n = Math.hypot(...d);
    if (n > maxOff) for (let k = 0; k < 3; k++) d[k] *= maxOff / n;
    landmarks[id] = d;
  }
  return { jaw, landmarks, muscles: {} };
}
