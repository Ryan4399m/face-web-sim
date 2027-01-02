// Muscles-only face (decision log 51): wanted skin positions -> muscle activations.
//
// Nothing pulls on the tissue except the muscles and the jaw. A pose says where the skin should go; every frame the
// activations that bring the simulated skin closest to it are found with a table of what each muscle does
// (tools/muscle-map.ts, from this simulator): skin = passive(jaw) + J(jaw) a, 0 <= a <= 1, a bounded least-squares
// problem as in Sifakis et al. 2005 and in computed muscle control (Thelen et al. 2003). The tissue is not linear, so the
// difference between the simulated skin and the table's prediction is tracked and added to the next frame's prediction.
// Only that mismatch is tracked, not the distance to the goal, so a goal the muscles cannot reach does not wind up.

import type { FaceSim, FaceSimOptions, Pose } from './faceSim';
import { DEFAULT_CONTACT } from './contact';
import { FOREHEAD_GLIDE, MUSCLE_ONLY_MUSCLES } from './anatomy';
import { LIP_LANDMARKS, LIP_LOWER, LIP_UPPER } from './visemes';
import { MUSCLE_MAP, RELAXED } from './muscleMap.data';

export interface MuscleMap {
  /** skin landmark ids of the rows */
  ids: number[];
  /** jaw angles of the entries (deg, ascending) */
  jaw: number[];
  muscles: string[];
  /** [jaw][id * 3 + axis]: skin displacement from the landmark carrier without any activation (um) */
  passive: number[][];
  /** [jaw][muscle][id * 3 + axis]: displacement per unit activation (um) */
  gain: number[][][];
  /** the same table measured around rounded lips (both ROUNDING_MUSCLES at `level`), where the other muscles act differently */
  round?: { level: number; passive: number[][]; gain: number[][][] };
}

export const ROUNDING_MUSCLES = ['orbicularis oris upper peripheral', 'orbicularis oris lower peripheral'];

/** Free half-width, and height above / below the mouth line (m), of the pocket between lips and gums. Gum edge of our teeth + 11.9-13.1 mm
 * above and 8.6-10.4 mm below (means of adults 31-50 and over 50, PMC10281317) gives 17-19 and 22-24 mm: the deeper end. Width: ASSUMPTION, tuned. */
export const VESTIBULE = { side: 0.045, up: 0.019, down: 0.024 };

/** Simulator settings of the muscles-only face. ASSUMPTION: tissue softer than the spring-driven face's (8 / 20 kPa instead of 15 / 50), within the published range for facial soft tissue; no lip-rim wire, which held the lips open. */
export const MUSCLE_ONLY: Partial<FaceSimOptions> = {
  muscles: MUSCLE_ONLY_MUSCLES,
  material: { youngs: 8e3, poisson: 0.49, density: 1050 },
  skinMaterial: { youngs: 20e3, poisson: 0.49, density: 1100 },
  rimK: 0,
  foreheadGlide: FOREHEAD_GLIDE,
  // floor of the vestibule, the pocket between lips and gums. Tied to the bone closer to the mouth, the lips cannot come forward (decision log 57)
  vestibule: VESTIBULE,
  relaxed: RELAXED,
  // softer contact than the spring-driven face has (its springs press with newtons, the muscles do not), so that the few iterations
  // of a frame can settle it; still softer (2e3), pouted lips slide past each other. Viscosity takes out the rest of the lip jitter (decision log 56, 57)
  collision: { ...DEFAULT_CONTACT, k: 1e4 },
  viscosity: 0.06,
};

/** cost of activation, mm^2 at full activation: keeps muscles that hardly help quiet */
const EFFORT = 60;
/** weight of the opening between the lips against one landmark coordinate: whether they meet matters most */
const GAP_WEIGHT = 12;
/** weight of landmarks a pose says nothing about (they should not be dragged along, e.g. the eyelids in a smile) */
const STAY_WEIGHT = 0.4;
/** weight of how far forward the lips go in a pose that leaves them back */
const FORWARD = 0.5;
const GAP: [number, number] = [13, 14], CORNERS = [61, 291];
/** the tables leave these landmarks' forward motion at 0, which held the lips back: take it from their neighbours (decision log 57) */
const BETWEEN: Record<number, number[]> = { 81: [13, 40], 311: [13, 270], 178: [14, 91], 402: [14, 321] };
/** change of that opening at which the lips touch (mm; the mesh has them 5.5 mm apart). Tabled closed poses ask for up to 1.2 mm more, a margin the springs needed; for muscles it is only strain. */
const CLOSED = -5.5;
/** the part of the mouth ring in the lip edge presses the lips together; the tables, measured without it, do not show how much */
const PRESSING = /oris .* marginal/;
/** muscles that pull the lip corners out, against a rounding mouth */
const SPREADING = /risorius|buccinator|platysma|zygomaticus|anguli/;
/** muscles above the cheek stay out of poses that say nothing about brows or eyes */
const UPPER_FACE = /corrugator|frontalis|oculi|procerus/;
/** share of the newly seen mismatch taken over per frame, and how fast the tissue answers an activation per frame */
const LEARN = 0.5, RESPONSE = 0.35;
/** activation of a ROUNDING_MUSCLE from which the lips count as rounded */
const ROUNDED = 0.03;
/** solver iterations per frame otherwise (the springs need 6) */
const STEPS = 8;

/** tuned settings (decision log 56); mutable for benchmarks. weights of how far forward the lips go and of the width between the lip corners; lead: s the goals are read ahead while speaking;
 * steady: cost of changing an activation from one frame to the next (mm^2 at full change), against flutter where pressed lips hide the error;
 * pout: wanted forward motion (mm) at which the forward weight is reached in full; press: extra cost of PRESSING muscles in a pose with open lips (mm^2 at full activation); against: the same for SPREADING muscles in a fully rounded pose;
 * most, wide: highest activation of the ROUNDING_MUSCLES, for lips up to 3.5 mm apart and from 5.5 mm; steps: solver iterations per frame while the lips are rounded;
 * limit, limitGap: most the tracked mismatch may reach (mm), the second for the two inner lip midpoints up and down (decision log 57) */
export const DRIVE = { gap: GAP_WEIGHT, forward: 1.8, learn: LEARN, lead: 1 / 60, steady: 120, corner: 2, effort: EFFORT, limit: 1, limitGap: 3, pout: 3, steps: 12, press: 5000, against: 1000, most: 0.6, wide: 0.4 };

export class MuscleDrive {
  /** simulated minus predicted skin displacement (mm), tracked */
  private bias: Float64Array;
  private lagged: Float64Array;
  private applied: Float64Array;
  private jaw = 0;
  private x: Float64Array;
  private tmp = new Float64Array(3);
  private row: Map<number, number>;
  private rounding: number[];

  /** 0 switches the correction off (table only) */
  learn = DRIVE.learn;

  constructor(private sim: FaceSim, readonly map: MuscleMap = MUSCLE_MAP) {
    const n = map.muscles.length;
    this.bias = new Float64Array(map.ids.length * 3);
    this.lagged = new Float64Array(n); this.applied = new Float64Array(n); this.x = new Float64Array(n);
    this.rounding = ROUNDING_MUSCLES.map((m) => map.muscles.indexOf(m));
    this.row = new Map(map.ids.map((id, i) => [id, i]));
  }

  reset(): void { for (const a of [this.bias, this.lagged, this.applied, this.x]) a.fill(0); this.jaw = 0; this.sim.leastIters = 0; }

  /** the table for a jaw angle and the given activations (mm): between its jaw entries, and between spread and rounded lips */
  private table(jaw: number, a: ArrayLike<number>) {
    const { map } = this, [i, j, u] = this.at(jaw), R = map.round;
    const r = R ? Math.min(1, this.rounding.reduce((s, m) => s + a[m], 0) / this.rounding.length / R.level) : 0;
    const mix = (f: (T: { passive: number[][]; gain: number[][][] }, j: number) => number) => {
      const one = (T: { passive: number[][]; gain: number[][][] }) => (1 - u) * f(T, i) + u * f(T, j);
      return 1e-3 * (r && R ? (1 - r) * one(map) + r * one(R) : one(map));
    };
    return { passive: (k: number) => mix((T, j) => T.passive[j][k]), gain: (m: number, k: number) => mix((T, j) => T.gain[j][m][k]) };
  }

  private at(jaw: number): [number, number, number] {
    const T = this.map.jaw, d = Math.min(T[T.length - 1], Math.max(T[0], (jaw * 180) / Math.PI));
    let i = 0;
    while (i < T.length - 2 && d > T[i + 1]) i++;
    return [i, i + 1, (d - T[i]) / (T[i + 1] - T[i])];
  }

  /** how far the jaw alone opens the lips (mm): landmark offsets are measured from the jaw's carry */
  private carried(jaw: number): number {
    const t = this.tmp, R = this.sim.mesh.rest, y = GAP.map((id) => { this.sim.carrier(id, jaw, t, 0); return t[1] - R[id * 3 + 1]; });
    return (y[0] - y[1]) * 1e3;
  }

  /** Activations for a pose. Landmarks = where the skin should go (offsets from the carrier, m). Muscles named in the pose keep their given activation. */
  solve(p: Pose): Record<string, number> {
    const { map } = this, n = map.muscles.length, ids = Object.keys(p.landmarks).map(Number).filter((id) => this.row.has(id));
    const given = p.muscles ?? {};
    if (!ids.length) return { ...given };
    const T = this.table(p.jaw, this.x);
    const lips = GAP.every((id) => ids.includes(id)), opening = lips ? (p.landmarks[GAP[0]][1] - p.landmarks[GAP[1]][1]) * 1e3 + this.carried(p.jaw) : 0;
    const J: number[][] = map.muscles.map(() => []), r: number[] = [];
    // lips that would be pressed into each other: aim at lips that touch
    const over = lips ? Math.max(0, CLOSED - opening) / 2 : 0;
    const forward = (id: number) => { const n = BETWEEN[id]?.filter((q) => p.landmarks[q]); return n?.length ? n.reduce((a, q) => a + p.landmarks[q][2], 0) / n.length : p.landmarks[id][2]; };
    const want = (id: number, c: number) => (c === 2 ? forward(id) : p.landmarks[id][c]) * 1e3 + (c === 1 ? (LIP_UPPER.includes(id) ? over : LIP_LOWER.includes(id) ? -over : 0) : 0);
    // the further forward a pose asks the lips, the more it counts: on every sound the same pull would keep the mouth shut
    const round = lips && p.landmarks[0] ? Math.min(1, Math.max(0, p.landmarks[0][2] * 1e3 / DRIVE.pout)) : 0, ahead = FORWARD + (DRIVE.forward - FORWARD) * round;
    const add = (id: number, c: number, w: number, minus?: number) => {
      const k = this.row.get(id)! * 3 + c, q = minus === undefined ? -1 : this.row.get(minus)! * 3 + c;
      const v = (f: (k: number) => number) => f(k) - (q < 0 ? 0 : f(q));
      const goal = want(id, c) - (minus === undefined ? 0 : want(minus, c));
      r.push(w * (goal - v((k) => T.passive(k) + this.bias[k])));
      for (let m = 0; m < n; m++) J[m].push(w * v((k) => T.gain(m, k)));
    };
    for (const id of ids) for (let c = 0; c < 3; c++) add(id, c, !LIP_LANDMARKS.includes(id) ? 1 : c === 2 ? ahead : c === 0 && CORNERS.includes(id) ? DRIVE.corner : 1);
    if (lips) add(GAP[0], 1, DRIVE.gap, GAP[1]);
    for (const [id, i0] of this.row) if (!(id in p.landmarks)) for (let c = 0; c < 3; c++) {
      const k = i0 * 3 + c;
      r.push(0);
      for (let m = 0; m < n; m++) J[m].push(STAY_WEIGHT * T.gain(m, k));
    }
    const dot = (a: number[], b: number[]) => { let s = 0; for (let k = 0; k < a.length; k++) s += a[k] * b[k]; return s; };
    const pressing = lips ? DRIVE.press * Math.min(1, Math.max(0, (opening - CLOSED) / 2)) : 0;
    // the ring beyond what the table was measured at only closes the mouth, the sooner the wider it should be
    const ring = lips ? DRIVE.most + (DRIVE.wide - DRIVE.most) * Math.min(1, Math.max(0, (opening - CLOSED - 3.5) / 2)) : 1;
    const H = J.map((a, x) => J.map((b, y) => dot(a, b) + (x === y ? DRIVE.effort + DRIVE.steady + (PRESSING.test(map.muscles[x]) ? pressing : SPREADING.test(map.muscles[x]) ? DRIVE.against * round : 0) : 0))), g = J.map((a, x) => dot(a, r) + DRIVE.steady * this.x[x]);
    const x = this.x, upper = ids.some((id) => !LIP_LANDMARKS.includes(id)), lower = ids.some((id) => LIP_LANDMARKS.includes(id));
    const fixed = map.muscles.map((m) => m in given || !(UPPER_FACE.test(m) ? upper : lower));
    for (let m = 0; m < n; m++) if (fixed[m]) x[m] = given[map.muscles[m]] ?? 0;
    // coordinate descent from the last frame's answer
    for (let it = 0; it < 200; it++) {
      let move = 0;
      for (let m = 0; m < n; m++) {
        if (fixed[m]) continue;
        let s = g[m];
        for (let q = 0; q < n; q++) if (q !== m) s -= H[m][q] * x[q];
        const v = Math.min(this.rounding.includes(m) ? ring : 1, Math.max(0, s / H[m][m]));
        move = Math.max(move, Math.abs(v - x[m]));
        x[m] = v;
      }
      if (move < 1e-4) break;
    }
    return { ...given, ...Object.fromEntries(map.muscles.map((m, q) => [m, x[q]])) };
  }

  /** What to give FaceSim.setPose for a pose of skin goals: jaw and activations, no landmarks. */
  pose(p: Pose): Pose { return this.use({ jaw: p.jaw, landmarks: {}, muscles: this.solve(p) }); }

  /** Between two poses: each one's activations, blended. Unlike blending the goals it also works when a pose has no landmarks (muscles only). */
  between(a: Pose, b: Pose, s: number): Pose {
    if (s >= 1) return this.pose(b);
    const p = this.solve(a), q = this.solve(b), muscles: Record<string, number> = {};
    for (const m of new Set([...Object.keys(p), ...Object.keys(q)])) muscles[m] = (1 - s) * (p[m] ?? 0) + s * (q[m] ?? 0);
    return this.use({ jaw: a.jaw + s * (b.jaw - a.jaw), landmarks: {}, muscles });
  }

  /** Remember a jaw + activation pose that is about to be applied (pose() does it itself). */
  use(p: Pose): Pose {
    this.jaw = p.jaw;
    this.map.muscles.forEach((m, q) => { this.applied[q] = p.muscles?.[m] ?? 0; });
    // pouted lips need more iterations to settle: with too few they can slide over each other and catch
    const rounded = this.rounding.some((m) => Math.max(this.applied[m], this.lagged[m]) > ROUNDED);
    this.sim.leastIters = rounded ? DRIVE.steps : STEPS;
    return p;
  }

  /** After FaceSim.step: compare the skin with the prediction. */
  observe(): void {
    if (!this.learn) return;
    const { map, sim, tmp } = this;
    for (let m = 0; m < this.lagged.length; m++) this.lagged[m] += RESPONSE * (this.applied[m] - this.lagged[m]);
    const T = this.table(this.jaw, this.lagged);
    map.ids.forEach((id, k) => {
      sim.carrier(id, this.jaw, tmp, 0);
      for (let c = 0; c < 3; c++) {
        const q = k * 3 + c;
        let s = T.passive(q);
        for (let m = 0; m < this.lagged.length; m++) if (this.lagged[m]) s += this.lagged[m] * T.gain(m, q);
        // without the limit it feeds itself: strongly tensed tissue answers less than the table says, which asks for more tension
        const most = c === 1 && GAP.includes(id) ? DRIVE.limitGap : DRIVE.limit;
        const seen = (sim.x[id * 3 + c] - tmp[c]) * 1e3 - s;
        this.bias[q] += this.learn * (Math.max(-most, Math.min(most, seen)) - this.bias[q]);
      }
    });
  }
}
