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
  | { kind: 'ring'; center: P2; radii: P2; inner: number; outer: number; /** no muscle closer than this to the midline (cm): where the ring is tied to bone (decision log 39) */ medial?: number; /** only the part above / below the ring's centre line */ half?: 'up' | 'low'; /** half-width (cm) of the outer edge: the ring narrows sideways towards it instead of keeping its proportions (decision log 55) */ outerX?: number; /** semi-axes (cm) of the inner edge where it is not the outer one scaled down: a part that begins where the part inside it ends (decision log 61) */ innerAxes?: P2; /** drawing only: how far (cm) the inner edge is tucked into the part inside it, so that no crack shows between them */ tuck?: number } // circumferential (sphincter)
  | { kind: 'sheet'; xRange: P2; yRange: P2; dir: P2 } // parallel fibres
  /**
   * Anatomical muscle (decision log 38): a curved path from origin to insertion (frontal cm,
   * subject's right side), half-width at origin and insertion (cm). Fibres follow the path
   * tangent; membership falls off smoothly at the edges (soft, see buildFibers).
   */
  | { kind: 'path'; pts: P2[]; width: P2 };

export interface MuscleDef {
  name: string;
  side: 'pair' | 'mid';
  shape: MuscleShape;
  /** max active stress (Pa); ASSUMPTION, tuned so full activation gives mm-scale motion */
  sigma: number;
  /** tet layers the muscle occupies (0 = skin) */
  layers: number[];
  /**
   * path muscles: angle (deg) of the fibres out of the skin's tangent plane, rising from the
   * deep origin to the superficial insertion (decision log 39; e.g. mentalis runs from the
   * incisive fossa down and forward into the chin skin). 0 / undefined = along the surface.
   */
  dive?: number;
  /** path muscles: the origin is on bone, so the muscle reaches the bone over its first ORIGIN_FRAC (decision log 38) */
  originBone?: boolean;
  /** true for the muscles the lab drives with landmarks to set a target pose (forehead, around the eyes, around the lips) */
  lab?: boolean;
}

const DEEP = [1, 2];
/** Max active stress of the v1 set: half the ~0.3 MPa peak isometric stress usually quoted for skeletal muscle (Zajac 1989). */
export const SIGMA_MAX_V1 = 1.5e5;
/**
 * Max active stress of the anatomical set (decision log 38): the full ~0.3 MPa peak isometric
 * stress of skeletal muscle (Zajac 1989), same for all facial muscles. ASSUMPTION, to be
 * calibrated; with it a full zygomaticus major contraction moves the mouth corner ~6 mm and
 * frontalis lifts the brow ~8 mm (bench/muscle-realism.ts), v1 values gave ~4 / ~5 mm here.
 */
export const SIGMA_MAX = 3e5;
/** The first generic muscle set (PR 2, decision log 9): flat 2D regions with straight fibres, one muscle per tet, 17 instances. Kept for benchmarks. */
export const GENERIC_MUSCLES_V1: MuscleDef[] = [
  // specific line muscles first: earlier definitions win where regions overlap
  { name: 'zygomaticus major', side: 'pair', shape: { kind: 'line', from: [-6.2, -0.6], to: [-2.9, -4.0], radius: 0.55 }, sigma: SIGMA_MAX_V1, layers: DEEP },
  { name: 'levator labii', side: 'pair', shape: { kind: 'line', from: [-3.0, 0.2], to: [-1.5, -3.2], radius: 0.5 }, sigma: SIGMA_MAX_V1, layers: DEEP },
  { name: 'risorius', side: 'pair', shape: { kind: 'line', from: [-5.8, -3.9], to: [-3.0, -4.35], radius: 0.45 }, sigma: SIGMA_MAX_V1, layers: DEEP },
  { name: 'depressor anguli oris', side: 'pair', shape: { kind: 'line', from: [-4.0, -7.4], to: [-2.9, -4.7], radius: 0.55 }, sigma: SIGMA_MAX_V1, layers: DEEP },
  { name: 'depressor labii inf.', side: 'pair', shape: { kind: 'line', from: [-1.9, -7.6], to: [-1.0, -5.6], radius: 0.45 }, sigma: SIGMA_MAX_V1, layers: DEEP },
  { name: 'corrugator', side: 'pair', shape: { kind: 'line', from: [-0.7, 4.8], to: [-3.0, 5.4], radius: 0.5 }, sigma: SIGMA_MAX_V1, layers: DEEP },
  { name: 'orbicularis oris', side: 'mid', shape: { kind: 'ring', center: [0, -4.27], radii: [2.5, 1.0], inner: 0.3, outer: 1.6 }, sigma: SIGMA_MAX_V1, layers: DEEP, lab: true },
  { name: 'orbicularis oculi', side: 'pair', shape: { kind: 'ring', center: [-3.15, 2.62], radii: [1.3, 0.9], inner: 0.35, outer: 2.1 }, sigma: SIGMA_MAX_V1, layers: DEEP, lab: true },
  { name: 'frontalis', side: 'pair', shape: { kind: 'sheet', xRange: [-5.5, -0.4], yRange: [5.5, 7.9], dir: [0, 1] }, sigma: SIGMA_MAX_V1, layers: DEEP, lab: true },
];

/**
 * Muscles the lab moves with landmarks to make a target pose: forehead, around the
 * eyes and around the lips, the most physically realistic regions (john, Dec 9).
 * The lab rig itself contains the full muscle set and separate bones; the app
 * simulates every generic muscle and shows controls for these by default.
 * FaceSim's default fibre set is this list (benches and tests rely on it).
 */
export const LAB_MUSCLES: MuscleDef[] = GENERIC_MUSCLES_V1.filter((m) => m.lab);

const SUP = [1], DEEP2 = [2];
/** modiolus (subject's right): where zygomaticus major, risorius, levator/depressor anguli oris and buccinator meet, ~1 cm lateral to the mouth corner (landmark 61 at x -2.46 cm) */
const MOD: P2 = [-3.05, -4.35];
/** v2 versions of the three landmark-driven lab muscles (decision logs 38, 39) */
function labV2(m: MuscleDef): MuscleDef {
  const sh = m.shape;
  // frontalis: down to the brow (it inserts into the brow skin, interlacing with orbicularis oculi), superficial layer only
  if (m.name === 'frontalis' && sh.kind === 'sheet') return { ...m, sigma: SIGMA_MAX, layers: SUP, shape: { ...sh, yRange: [5.1, 7.9] } };
  // orbicularis oris ends at the modiolus (~1 cm lateral to the mouth corner, x 3.4 cm), not 4 cm out in the cheek
  if (m.name === 'orbicularis oris' && sh.kind === 'ring') return { ...m, sigma: SIGMA_MAX, shape: { ...sh, radii: [2.15, 1.0] } };
  // orbicularis oculi is tied to the medial orbital margin / medial palpebral ligament (x ~1.35 cm), it does not cross the nose
  if (m.name === 'orbicularis oculi' && sh.kind === 'ring') return { ...m, sigma: SIGMA_MAX, shape: { ...sh, medial: 1.35 } };
  return { ...m, sigma: SIGMA_MAX };
}
/**
 * Anatomical generic muscle set (decision logs 38, 39), 31 instances. Origins, insertions,
 * layers and actions follow Gray's Anatomy (Standring, "Face and scalp"), checked muscle by
 * muscle in decision log 39 and against FACS action units by bench/muscle-actions.ts. Not
 * modelled: nasalis and depressor septi (the ala is ~1 cm, one tet here; a nasalis tried in
 * log 39 moved it < 0.5 mm, the wrong way), the palpebral part of orbicularis oculi (the lids
 * are holes) and the jaw muscles (the jaw is driven by angle). Placed
 * on the canonical MediaPipe face by its landmarks: ASSUMPTION, hand-placed, not fitted to
 * scans. Tet layer 1 = superficial mimetic muscles (SMAS level), 2 = deep (buccinator);
 * bone-origin muscles also reach layer 2 over the first 25 % of their length.
 */
export const GENERIC_MUSCLES: MuscleDef[] = [
  ...LAB_MUSCLES.map(labV2),
  // zygomatic bone in front of the zygomaticotemporal suture -> modiolus
  { name: 'zygomaticus major', side: 'pair', shape: { kind: 'path', pts: [[-6.3, 0.4], [-4.75, -1.85], MOD], width: [0.55, 0.4] }, sigma: SIGMA_MAX, layers: SUP, originBone: true },
  // zygomatic bone behind the zygomaticomaxillary suture -> outer upper lip
  { name: 'zygomaticus minor', side: 'pair', shape: { kind: 'path', pts: [[-4.5, 0.6], [-3.35, -1.5], [-2.3, -3.45]], width: [0.35, 0.35] }, sigma: SIGMA_MAX, layers: SUP, originBone: true },
  // infraorbital margin above the infraorbital foramen -> upper lip
  { name: 'levator labii', side: 'pair', shape: { kind: 'path', pts: [[-2.7, 1.25], [-2.25, -1.1], [-1.6, -3.4]], width: [0.6, 0.45] }, sigma: SIGMA_MAX, layers: SUP, originBone: true },
  // frontal process of the maxilla beside the nose -> alar groove and upper lip
  { name: 'levator labii alaeque nasi', side: 'pair', shape: { kind: 'path', pts: [[-1.0, 2.4], [-1.4, 0.4], [-1.6, -1.4], [-1.25, -3.4]], width: [0.25, 0.35] }, sigma: SIGMA_MAX, layers: SUP, originBone: true },
  // canine fossa below the infraorbital foramen -> modiolus; deep (layers 1-2), not only in the bone-tied deepest layer
  { name: 'levator anguli oris', side: 'pair', shape: { kind: 'path', pts: [[-2.3, -0.4], [-2.75, -2.5], [-3.05, -4.1]], width: [0.45, 0.35] }, sigma: SIGMA_MAX, layers: [1, 2], originBone: true },
  // parotid / masseteric fascia (no bone) -> modiolus
  { name: 'risorius', side: 'pair', shape: { kind: 'path', pts: [[-6.0, -4.8], [-4.5, -4.55], MOD], width: [0.5, 0.3] }, sigma: SIGMA_MAX, layers: SUP },
  // alveolar processes opposite the molars + pterygomandibular raphe -> modiolus, deep
  { name: 'buccinator', side: 'pair', shape: { kind: 'path', pts: [[-5.4, -4.3], [-4.2, -4.35], [-3.0, -4.35]], width: [0.85, 0.6] }, sigma: SIGMA_MAX, layers: DEEP2, originBone: true },
  // oblique line of the mandible -> modiolus, triangular
  { name: 'depressor anguli oris', side: 'pair', shape: { kind: 'path', pts: [[-4.3, -8.3], [-3.6, -6.4], [-3.05, -4.6]], width: [0.9, 0.3] }, sigma: SIGMA_MAX, layers: SUP, originBone: true },
  // mandible between symphysis and mental foramen -> lower lip, up and medially
  { name: 'depressor labii inf.', side: 'pair', shape: { kind: 'path', pts: [[-2.2, -8.0], [-1.6, -6.6], [-1.0, -5.5]], width: [0.55, 0.5] }, sigma: SIGMA_MAX, layers: SUP, originBone: true },
  // incisive fossa of the mandible (deep, high) -> chin skin (superficial, low): fibres run down and forward
  { name: 'mentalis', side: 'pair', shape: { kind: 'path', pts: [[-0.55, -6.2], [-0.6, -7.3], [-0.75, -8.4]], width: [0.35, 0.5] }, sigma: SIGMA_MAX, layers: [1, 2], originBone: true, dive: 45 },
  // pars modiolaris / labialis: from the neck over the lower border of the mandible -> modiolus and lower lip (anchored at the mandible border here: the mesh has no neck)
  { name: 'platysma', side: 'pair', shape: { kind: 'path', pts: [[-5.6, -9.2], [-4.4, -7.2], [-3.2, -4.9]], width: [1.0, 0.35] }, sigma: SIGMA_MAX, layers: SUP, originBone: true },
  // medial end of the superciliary arch -> skin of the mid-brow, deep to frontalis and orbicularis oculi
  { name: 'corrugator', side: 'pair', shape: { kind: 'path', pts: [[-0.7, 4.6], [-1.9, 5.0], [-3.0, 5.35]], width: [0.35, 0.35] }, sigma: SIGMA_MAX, layers: [1, 2], originBone: true },
  // lower nasal bone / upper lateral cartilage -> skin between the brows
  { name: 'procerus', side: 'pair', shape: { kind: 'path', pts: [[-0.35, 1.9], [-0.4, 3.5], [-0.4, 5.0]], width: [0.35, 0.4] }, sigma: SIGMA_MAX, layers: SUP, originBone: true },
];

/**
 * Muscle set for the face that is moved by its muscles alone (decision log 51): orbicularis oris in its four
 * functional parts, upper / lower lip and marginal (in the red lip) / peripheral (around it, out to the nose base and
 * the mentolabial fold), which contract separately (Stavness et al. 2013; Standring, "Face and scalp"). One ring for
 * all of them can only squeeze. Extents tuned on lip poses within the anatomical area.
 */
/** the ring ends at the modiolus, ~1 cm beside the mouth corner (decision logs 39, 55) */
const ORIS_X = 3.4;
/** semi-axes (cm) of the line where the inner parts end and the outer parts begin: the muscle is one sheet, without a gap (decision log 61) */
const ORIS_BORDER: P2 = [1.9, 1.5];
const orisPart = (name: string, half: 'up' | 'low', inner: number, outer: number, radii: P2, outerX?: number, more: { innerAxes?: P2; tuck?: number } = {}): MuscleDef =>
  ({ name: `orbicularis oris ${name}`, side: 'mid', sigma: SIGMA_MAX, layers: DEEP, lab: true, shape: { kind: 'ring', center: [0, -4.27], radii, inner, outer, half, outerX, ...more } });
export const ORIS_PARTS = ['orbicularis oris upper marginal', 'orbicularis oris lower marginal', 'orbicularis oris upper peripheral', 'orbicularis oris lower peripheral'];
export const MUSCLE_ONLY_MUSCLES: MuscleDef[] = [
  orisPart('upper marginal', 'up', 0.2, 1, ORIS_BORDER, undefined, { innerAxes: [1.8, 0.2] }), orisPart('lower marginal', 'low', 0.2, 1, ORIS_BORDER, undefined, { innerAxes: [1.8, 0.2] }),
  // rounder than the mouth opening: this is what pushes the lips forward (decision log 56)
  orisPart('upper peripheral', 'up', 1, 1.8, ORIS_BORDER, ORIS_X, { tuck: 0.25 }), orisPart('lower peripheral', 'low', 1, 1.8, ORIS_BORDER, ORIS_X, { tuck: 0.25 }),
  ...GENERIC_MUSCLES.filter((m) => m.name !== 'orbicularis oris'),
];

/** Expanded muscle instance names, e.g. "zygomaticus major R". */
export function muscleNames(defs: MuscleDef[] = GENERIC_MUSCLES): string[] {
  return defs.flatMap((d) => (d.side === 'pair' ? [`${d.name} R`, `${d.name} L`] : [d.name]));
}

function mirror(s: MuscleShape): MuscleShape {
  const mx = (p: P2): P2 => [-p[0], p[1]];
  if (s.kind === 'line') return { ...s, from: mx(s.from), to: mx(s.to) };
  if (s.kind === 'ring') return { ...s, center: mx(s.center) };
  if (s.kind === 'path') return { ...s, pts: s.pts.map(mx) };
  return { ...s, xRange: [-s.xRange[1], -s.xRange[0]], dir: mx(s.dir) };
}

/** fraction of a bone-origin path muscle that reaches down to the bone (tet layer 2) */
export const ORIGIN_FRAC = 0.25;

/** Catmull-Rom samples of a path (cm) with arc-length parameter t in [0, 1]. */
export function samplePath(pts: P2[], n = 48): { p: P2[]; t: number[] } {
  const out: P2[] = [];
  const P = [pts[0], ...pts, pts[pts.length - 1]];
  const segs = pts.length - 1;
  for (let i = 0; i <= n; i++) {
    const u = (i / n) * segs, k = Math.min(segs - 1, Math.floor(u)), f = u - k;
    const p0 = P[k], p1 = P[k + 1], p2 = P[k + 2], p3 = P[k + 3];
    const c = (j: 0 | 1) => 0.5 * (2 * p1[j] + (-p0[j] + p2[j]) * f + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * f * f + (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * f * f * f);
    out.push([c(0), c(1)]);
  }
  const len = [0];
  for (let i = 1; i < out.length; i++) len.push(len[i - 1] + Math.hypot(out[i][0] - out[i - 1][0], out[i][1] - out[i - 1][1]));
  return { p: out, t: len.map((l) => l / len[len.length - 1]) };
}

/** Smooth membership: 1 inside 0.7 of the half-width, cosine falloff to 0 at 1.3. */
const SOFT_IN = 0.7, SOFT_OUT = 1.3;
function softWeight(s: number): number {
  if (s <= SOFT_IN) return 1;
  if (s >= SOFT_OUT) return 0;
  const u = (s - SOFT_IN) / (SOFT_OUT - SOFT_IN);
  return 0.5 + 0.5 * Math.cos(Math.PI * u);
}

/** Semi-axes (cm) of a ring's ellipse at s: 0 = inner edge, 1 = outer edge. */
function ringAxes(r: Extract<MuscleShape, { kind: 'ring' }>, s: number): P2 {
  const [x0, y0] = r.innerAxes ?? [r.inner * r.radii[0], r.inner * r.radii[1]], x1 = r.outerX ?? r.outer * r.radii[0];
  return [x0 + s * (x1 - x0), y0 + s * (r.outer * r.radii[1] - y0)];
}

interface Hit { w: number; dir: P2; t: number }
type Sampled = MuscleShape & { samples?: { p: P2[]; t: number[] } };

/** Membership weight (hard shapes: 1), in-plane fibre direction and path parameter at point p (cm). */
function evalShape(s: Sampled, p: P2, footprint = false): Hit | null {
  if (s.kind === 'line') {
    const ax = s.to[0] - s.from[0], ay = s.to[1] - s.from[1];
    const L2 = ax * ax + ay * ay;
    const t = Math.max(0, Math.min(1, ((p[0] - s.from[0]) * ax + (p[1] - s.from[1]) * ay) / L2));
    const dx = p[0] - (s.from[0] + t * ax), dy = p[1] - (s.from[1] + t * ay);
    return dx * dx + dy * dy <= s.radius * s.radius ? { w: 1, dir: [ax, ay], t } : null;
  }
  if (s.kind === 'ring') {
    const x = p[0] - s.center[0], y = p[1] - s.center[1];
    const out = (q: number) => { const [a, b] = ringAxes(s, q); return Math.hypot(x / a, y / b) > 1; };
    if (!out(0) || out(1)) return null;
    let lo = 0, hi = 1; // the ellipse through p
    for (let i = 0; i < 20; i++) { const m = (lo + hi) / 2; if (out(m)) lo = m; else hi = m; }
    const [a, b] = ringAxes(s, lo), u = x / a, v = y / b;
    if (s.medial && Math.abs(p[0]) < s.medial) return null;
    if (s.half && (p[1] >= s.center[1]) !== (s.half === 'up')) return null;
    // tangent of the ellipse through p: perpendicular to the gradient of (u^2 + v^2)
    return { w: 1, dir: [-v / b, u / a], t: 0.5 };
  }
  if (s.kind === 'path') {
    const sm = s.samples ?? (s.samples = samplePath(s.pts));
    let best = Infinity, bt = 0, bd: P2 = [1, 0];
    for (let i = 0; i + 1 < sm.p.length; i++) {
      const a = sm.p[i], b = sm.p[i + 1];
      const ax = b[0] - a[0], ay = b[1] - a[1], L2 = ax * ax + ay * ay || 1e-12;
      const f = Math.max(0, Math.min(1, ((p[0] - a[0]) * ax + (p[1] - a[1]) * ay) / L2));
      const d = Math.hypot(p[0] - a[0] - f * ax, p[1] - a[1] - f * ay);
      if (d < best) { best = d; bt = sm.t[i] + f * (sm.t[i + 1] - sm.t[i]); bd = [ax, ay]; }
    }
    const hw = s.width[0] + bt * (s.width[1] - s.width[0]);
    const w = softWeight(best / hw);
    if (w <= (footprint ? 0 : 0.02)) return null;
    return { w, dir: bd, t: bt };
  }
  const [x, y] = p;
  return x >= s.xRange[0] && x <= s.xRange[1] && y >= s.yRange[0] && y <= s.yRange[1] ? { w: 1, dir: s.dir, t: 0.5 } : null;
}

interface Instance { name: string; shape: Sampled; layers: Set<number>; lab: boolean; originBone: boolean; soft: boolean; dive: number }
function instancesOf(defs: MuscleDef[]): Instance[] {
  const out: Instance[] = [];
  for (const d of defs) {
    const variants = d.side === 'pair' ? [[`${d.name} R`, d.shape], [`${d.name} L`, mirror(d.shape)]] : [[d.name, d.shape]];
    for (const [n, s] of variants as [string, MuscleShape][]) out.push({ name: n, shape: { ...s } as Sampled, layers: new Set(d.layers), lab: !!d.lab, originBone: !!d.originBone, soft: s.kind === 'path', dive: ((d.dive ?? 0) * Math.PI) / 180 });
  }
  return out;
}

/**
 * Muscle shapes are given in the frontal plane, where the back of the head lies behind the face:
 * only triangles of the face itself carry muscle (decision log 55).
 */
function onFace(mesh: FaceMesh, f: number): boolean {
  const n = mesh.nFace ?? Infinity, T = mesh.skinTris;
  return T[f * 3] < n && T[f * 3 + 1] < n && T[f * 3 + 2] < n;
}

/** Frontal (cm) centroid of the skin triangle a tet lies under, and that triangle's unit normal. */
function tetFrame(mesh: FaceMesh, t: number): { c: P2; n: number[] } {
  const r = mesh.rest;
  const f = mesh.tetTri[t];
  const a = mesh.skinTris[f * 3], b = mesh.skinTris[f * 3 + 1], c = mesh.skinTris[f * 3 + 2];
  const cx = ((r[a * 3] + r[b * 3] + r[c * 3]) / 3) * 100;
  const cy = ((r[a * 3 + 1] + r[b * 3 + 1] + r[c * 3 + 1]) / 3) * 100;
  const e1 = [r[b * 3] - r[a * 3], r[b * 3 + 1] - r[a * 3 + 1], r[b * 3 + 2] - r[a * 3 + 2]];
  const e2 = [r[c * 3] - r[a * 3], r[c * 3 + 1] - r[a * 3 + 1], r[c * 3 + 2] - r[a * 3 + 2]];
  const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
  const nl = Math.hypot(n[0], n[1], n[2]) || 1;
  return { c: [cx, cy], n: n.map((v) => v / nl) };
}

/** lift a frontal-plane direction onto the skin tangent plane (unit), or null */
function lift(d2: P2, n: number[]): number[] | null {
  const v = [d2[0], d2[1], 0];
  const vn = v[0] * n[0] + v[1] * n[1];
  for (let k = 0; k < 3; k++) v[k] -= vn * n[k];
  const vl = Math.hypot(v[0], v[1], v[2]);
  return vl < 1e-9 ? null : v.map((x) => x / vl);
}

/**
 * Assign tets to muscles and compute rest fibre directions (unit, tangent to the skin).
 * Region muscles (line/ring/sheet, v1): one muscle per tet, earlier definitions win.
 * Path muscles (decision log 38): soft membership; a tet keeps up to two muscles (primary
 * and `muscle2`) with volume fractions w, w2 (sum <= 1). Landmark-driven lab muscles take
 * the primary slot where present, because the landmark spread runs through primary
 * membership; otherwise the larger fraction is primary.
 */
export function buildFibers(mesh: FaceMesh, defs: MuscleDef[] = GENERIC_MUSCLES): Fibers {
  const nt = mesh.tets.length / 4;
  const inst = instancesOf(defs);
  const names = inst.map((i) => i.name);
  const sigmas = defs.flatMap((d) => (d.side === 'pair' ? [d.sigma, d.sigma] : [d.sigma]));
  const anySoft = inst.some((i) => i.soft);
  const dir = new Float64Array(nt * 3);
  const muscle = new Int16Array(nt).fill(-1);
  const dir2 = anySoft ? new Float64Array(nt * 3) : undefined;
  const muscle2 = anySoft ? new Int16Array(nt).fill(-1) : undefined;
  const w = anySoft ? new Float64Array(nt) : undefined;
  const w2 = anySoft ? new Float64Array(nt) : undefined;
  for (let t = 0; t < nt; t++) {
    if (!onFace(mesh, mesh.tetTri[t])) continue;
    const { c, n } = tetFrame(mesh, t);
    const layer = mesh.tetLayer[t];
    const cands: { mi: number; w: number; v: number[] }[] = [];
    for (let mi = 0; mi < inst.length; mi++) {
      const I = inst[mi];
      const h0 = evalShape(I.shape, c);
      if (!h0) continue;
      const inLayer = I.layers.has(layer) || (I.originBone && layer === mesh.layers - 1 && h0.t < ORIGIN_FRAC);
      if (!inLayer) continue;
      const v = lift(h0.dir, n);
      if (!v) continue;
      if (I.dive) {
        // tilt toward the outward normal: origin deep, insertion superficial
        const c = Math.cos(I.dive), sn = Math.sin(I.dive);
        for (let k = 0; k < 3; k++) v[k] = c * v[k] + sn * n[k];
      }
      cands.push({ mi, w: h0.w, v });
      if (!anySoft) break; // v1: first definition wins
    }
    if (!cands.length) continue;
    if (anySoft) cands.sort((p, q) => (inst[q.mi].lab ? 1 : 0) - (inst[p.mi].lab ? 1 : 0) || q.w - p.w);
    const a = cands[0];
    muscle[t] = a.mi;
    for (let k = 0; k < 3; k++) dir[t * 3 + k] = a.v[k];
    if (!anySoft) continue;
    const b = cands[1];
    const tot = Math.max(1, a.w + (b?.w ?? 0));
    w![t] = a.w / tot;
    if (b) {
      muscle2![t] = b.mi;
      w2![t] = b.w / tot;
      for (let k = 0; k < 3; k++) dir2![t * 3 + k] = b.v[k];
    }
  }
  const fb: Fibers = { dir, muscle, act: new Float64Array(names.length), sigma: Float64Array.from(sigmas), names };
  if (anySoft) Object.assign(fb, { w, muscle2, dir2, w2, ribbons: muscleRibbons(mesh, inst) });
  return fb;
}

/**
 * Sliding layer (decision log 38): deep tets (tet layer 2) that lie under a muscle's footprint
 * but are not muscle themselves, outside the retaining ligaments and the nose. Facial muscles
 * glide over loose areolar tissue (prezygomatic, premasseteric, subgaleal spaces; Mendelson &
 * Jacobson 2008, Furnas 1989) instead of being glued to the bone along their length; they are tied to bone at
 * their origins and at the ligaments only.
 */
export const RETAINING_LIGAMENTS: { c: P2; r: number }[] = [
  { c: [-4.9, -0.2], r: 0.7 }, // zygomatic (McGregor's patch)
  { c: [-3.9, -8.4], r: 0.6 }, // mandibular
  { c: [-3.3, 1.5], r: 0.5 }, // orbital retaining ligament, inferior (tear trough)
  { c: [-4.0, 4.6], r: 0.5 }, // orbital retaining ligament, superior lateral
];
/**
 * Forehead part of it (decision log 55): the deep layer above the brow ridge. Frontalis and its aponeurosis slide on the
 * skull over the loose subgaleal tissue; tied to it along its whole length, the brow could hardly rise.
 */
export function foreheadTets(mesh: FaceMesh): Uint8Array {
  const out = new Uint8Array(mesh.tets.length / 4);
  for (let t = 0; t < out.length; t++) out[t] = mesh.tetLayer[t] === mesh.layers - 1 && onFace(mesh, mesh.tetTri[t]) && tetFrame(mesh, t).c[1] > FOREHEAD_Y ? 1 : 0;
  return out;
}
/** height (cm, canonical face) of the brow ridge, where the forehead's gliding layer begins: ASSUMPTION */
const FOREHEAD_Y = 4.6;
/** its stiffness (Pa): ASSUMPTION, far softer than the other tissue; below ~300 Pa the brow moves no further */
export const FOREHEAD_GLIDE = 300;
export function slidingTets(mesh: FaceMesh, fb: Fibers, defs: MuscleDef[]): Uint8Array {
  const nt = mesh.tets.length / 4;
  const out = new Uint8Array(nt);
  const inst = instancesOf(defs);
  const ligs = RETAINING_LIGAMENTS.flatMap((l) => [l, { c: [-l.c[0], l.c[1]] as P2, r: l.r }]);
  for (let t = 0; t < nt; t++) {
    if (mesh.tetLayer[t] !== mesh.layers - 1 || fb.muscle[t] >= 0 || !onFace(mesh, mesh.tetTri[t])) continue;
    const { c } = tetFrame(mesh, t);
    if (Math.abs(c[0]) < 1.6 && c[1] > -1.6 && c[1] < 3.4) continue; // nose
    if (ligs.some((l) => Math.hypot(c[0] - l.c[0], c[1] - l.c[1]) < l.r)) continue;
    if (inst.some((I) => { const h = evalShape(I.shape, c, true); return !!h && (I.soft ? h.w > 0.3 : true); })) out[t] = 1;
  }
  return out;
}

/** A drawn muscle: points given as barycentric positions in the extruded mesh (skin tri nodes, depth in node layers). */
export interface Ribbon { a: Uint32Array; bary: Float32Array; depth: Float32Array; tris: Uint32Array; /** (along the fibres, across) in [0, 1] per point */ uv: Float32Array; /** path muscles have tendinous ends */ tendon: boolean }

/**
 * Locate frontal point p (cm) on the face: front-most triangle containing it, with barycentrics. A point in the
 * mouth or eye opening, or beside the face, goes to the nearest point of the skin (decision log 55); around an
 * opening (`side`: its height, and whether the muscle is above it) to the lip or eyelid on its own side, so nothing is drawn across the opening.
 */
function locate(mesh: FaceMesh, p: P2, side?: { y: number; up: boolean }): { tri: number[]; b: number[] } {
  const r = mesh.rest, T = mesh.skinTris;
  let best: { tri: number[]; b: number[] } | null = null, bz = -Infinity;
  let edge = { tri: [0, 0, 0], b: [1, 0, 0] }, ed = Infinity;
  for (let f = 0; f < T.length / 3; f++) {
    if (!onFace(mesh, f)) continue;
    const a = T[f * 3], b = T[f * 3 + 1], c = T[f * 3 + 2];
    const ax = r[a * 3] * 100, ay = r[a * 3 + 1] * 100, bx = r[b * 3] * 100, by = r[b * 3 + 1] * 100, cx = r[c * 3] * 100, cy = r[c * 3 + 1] * 100;
    const det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
    if (Math.abs(det) < 1e-12) continue;
    const l0 = ((by - cy) * (p[0] - cx) + (cx - bx) * (p[1] - cy)) / det;
    const l1 = ((cy - ay) * (p[0] - cx) + (ax - cx) * (p[1] - cy)) / det;
    const l2 = 1 - l0 - l1;
    if (l0 < -1e-6 || l1 < -1e-6 || l2 < -1e-6) {
      if (best || (side && ((ay + by + cy) / 3 >= side.y) !== side.up)) continue;
      const X = [[ax, ay], [bx, by], [cx, cy]];
      for (let e = 0; e < 3; e++) {
        const q = X[e], s = X[(e + 1) % 3], ux = s[0] - q[0], uy = s[1] - q[1];
        const g = Math.max(0, Math.min(1, ((p[0] - q[0]) * ux + (p[1] - q[1]) * uy) / (ux * ux + uy * uy || 1e-12)));
        const d = Math.hypot(p[0] - q[0] - g * ux, p[1] - q[1] - g * uy);
        if (d < ed) { ed = d; const w = [0, 0, 0]; w[e] = 1 - g; w[(e + 1) % 3] = g; edge = { tri: [a, b, c], b: w }; }
      }
      continue;
    }
    const z = l0 * r[a * 3 + 2] + l1 * r[b * 3 + 2] + l2 * r[c * 3 + 2];
    if (z > bz) { bz = z; best = { tri: [a, b, c], b: [l0, l1, l2] }; }
  }
  return best ?? edge;
}

/**
 * Drawn shape of each muscle instance (decision log 38): a closed, lens-shaped slab around
 * its centre surface, thickest along the middle and tapered to the edges and ends, placed
 * at the depth of its tet layers; bone-origin muscles dive to the bone over their origin.
 * Region muscles (ring/sheet/line) get the same treatment on their region.
 */
function muscleRibbons(mesh: FaceMesh, inst: Instance[]): Ribbon[] {
  const L = mesh.layers;
  return inst.map((I) => {
    const nu = 24, nv = 8; // along, across
    const pts: { p: P2; depth: number; th: number; u: number; v: number }[] = [];
    const lay = [...I.layers];
    const mid = (Math.min(...lay) + Math.max(...lay) + 1) / 2; // node-layer depth of the layer band centre
    const half = (Math.max(...lay) - Math.min(...lay) + 1) * 0.32;
    const s = I.shape;
    for (let i = 0; i <= nu; i++)
      for (let j = 0; j <= nv; j++) {
        const u = i / nu, v = (j / nv) * 2 - 1; // v in [-1, 1]
        let p: P2, taper = Math.sqrt(Math.max(0, 1 - v * v));
        let depth = mid;
        if (s.kind === 'path') {
          const sm = s.samples ?? (s.samples = samplePath(s.pts));
          const k = Math.min(sm.p.length - 2, Math.floor(u * (sm.p.length - 1)));
          const q = sm.p[k], q1 = sm.p[k + 1];
          const tx = q1[0] - q[0], ty = q1[1] - q[1], tl = Math.hypot(tx, ty) || 1;
          const hw = (s.width[0] + u * (s.width[1] - s.width[0])) * 0.95;
          p = [q[0] - (ty / tl) * v * hw, q[1] + (tx / tl) * v * hw];
          taper *= Math.pow(Math.sin(Math.PI * Math.min(1, 0.08 + u * 0.92)), 0.35);
          if (I.originBone && u < ORIGIN_FRAC) depth += (L - 0.15 - depth) * (1 - u / ORIGIN_FRAC) ** 2;
        } else if (s.kind === 'ring') {
          const ang = s.half ? (u + (s.half === 'low' ? 1 : 0)) * Math.PI : u * 2 * Math.PI, [a0, b0] = ringAxes(s, (v + 1) / 2), tuck = ((s.tuck ?? 0) * (1 - v)) / 2, ra = a0 - tuck, rb = b0 - tuck;
          p = [s.center[0] + Math.cos(ang) * ra, s.center[1] + Math.sin(ang) * rb];
          if (s.half) taper *= Math.pow(Math.sin(Math.PI * Math.min(1, 0.04 + u * 0.92)), 0.35);
          if (s.medial && Math.abs(p[0]) < s.medial) p = [Math.sign(p[0] || -1) * s.medial, p[1]]; // pinned to its bony attachment
        } else if (s.kind === 'sheet') {
          p = [s.xRange[0] + ((v + 1) / 2) * (s.xRange[1] - s.xRange[0]), s.yRange[0] + u * (s.yRange[1] - s.yRange[0])];
          taper *= Math.pow(Math.sin(Math.PI * Math.min(1, 0.06 + u * 0.94)), 0.35) * 0.6;
          depth = 1.0; // thin sheet just under the skin: forehead soft tissue is only ~5 mm thick over the frontal bone
        } else {
          const ax = s.to[0] - s.from[0], ay = s.to[1] - s.from[1], al = Math.hypot(ax, ay);
          p = [s.from[0] + u * ax - (ay / al) * v * s.radius, s.from[1] + u * ay + (ax / al) * v * s.radius];
        }
        pts.push({ p, depth, th: half * taper, u, v });
      }
    const a: number[] = [], bary: number[] = [], depth: number[] = [], uv: number[] = [];
    const idx: number[] = [];
    // two sheets (front = toward the skin, back = toward the bone), sharing nothing; seams at the edges are closed by thickness 0
    for (const side of [-1, 1])
      for (const q of pts) {
        const loc = locate(mesh, q.p, s.kind === 'ring' ? { y: s.center[1], up: s.half ? s.half === 'up' : q.u < 0.5 } : undefined);
        idx.push(loc ? a.length / 3 : -1);
        if (!loc) continue;
        a.push(...loc.tri); bary.push(...loc.b); uv.push(q.u, (q.v + 1) / 2);
        depth.push(Math.min(L - 0.05, Math.max(0.05, q.depth + side * q.th)));
      }
    const tris: number[] = [];
    const nPts = pts.length, row = nv + 1;
    for (let sIdx = 0; sIdx < 2; sIdx++)
      for (let i = 0; i < nu; i++)
        for (let j = 0; j < nv; j++) {
          const o = sIdx * nPts;
          const q00 = idx[o + i * row + j], q01 = idx[o + i * row + j + 1], q10 = idx[o + (i + 1) * row + j], q11 = idx[o + (i + 1) * row + j + 1];
          if (q00 < 0 || q01 < 0 || q10 < 0 || q11 < 0) continue;
          if (sIdx === 0) tris.push(q00, q10, q11, q00, q11, q01);
          else tris.push(q00, q11, q10, q00, q01, q11);
        }
    return { a: Uint32Array.from(a), bary: Float32Array.from(bary), depth: Float32Array.from(depth), tris: Uint32Array.from(tris), uv: Float32Array.from(uv), tendon: s.kind === 'path' };
  });
}

/** Rest positions (m) of a ribbon on a (possibly warped) extruded mesh with node positions x. */
export function ribbonPositions(mesh: FaceMesh, rb: Ribbon, x: ArrayLike<number> = mesh.rest): number[] {
  const S = mesh.nSurf, out: number[] = [];
  for (let q = 0; q < rb.depth.length; q++) {
    const d = rb.depth[q], L0 = Math.min(mesh.layers - 1, Math.floor(d)), f = d - L0;
    for (let c = 0; c < 3; c++) {
      let v = 0;
      for (let k = 0; k < 3; k++) {
        const id = rb.a[q * 3 + k];
        v += rb.bary[q * 3 + k] * ((1 - f) * x[(L0 * S + id) * 3 + c] + f * x[((L0 + 1) * S + id) * 3 + c]);
      }
      out.push(v);
    }
  }
  return out;
}
