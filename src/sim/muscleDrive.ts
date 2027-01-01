// Muscles-only face (decision log 51): wanted skin positions -> muscle activations.
//
// Nothing pulls on the tissue except the muscles and the jaw. A pose says where the skin should go; every frame the
// activations that bring the simulated skin closest to it are found with a table of what each muscle does
// (tools/muscle-map.ts, from this simulator): skin = passive(jaw) + J(jaw) a, 0 <= a <= 1, a bounded least-squares
// problem as in Sifakis et al. 2005 and in computed muscle control (Thelen et al. 2003). The tissue is not linear, so the
// difference between the simulated skin and the table's prediction is tracked and added to the next frame's prediction.
// Only that mismatch is tracked, not the distance to the goal, so a goal the muscles cannot reach does not wind up.

import type { FaceSim, FaceSimOptions, Pose } from './faceSim';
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
}

/** Simulator settings of the muscles-only face. ASSUMPTION: tissue softer than the spring-driven face's (8 / 20 kPa instead of 15 / 50), within the published range for facial soft tissue; no lip-rim wire, which held the lips open. */
export const MUSCLE_ONLY: Partial<FaceSimOptions> = {
  muscles: MUSCLE_ONLY_MUSCLES,
  material: { youngs: 8e3, poisson: 0.49, density: 1050 },
  skinMaterial: { youngs: 20e3, poisson: 0.49, density: 1100 },
  rimK: 0,
  foreheadGlide: FOREHEAD_GLIDE,
  relaxed: RELAXED,
};

/** cost of activation, mm^2 at full activation: keeps muscles that hardly help quiet */
const EFFORT = 10;
/** weight of the opening between the lips against one landmark coordinate: whether they meet matters most */
const GAP_WEIGHT = 2.5;
/** weight of landmarks a pose says nothing about (they should not be dragged along, e.g. the eyelids in a smile) */
const STAY_WEIGHT = 0.4;
const GAP: [number, number] = [13, 14];
/** change of that opening at which the lips touch (mm; the mesh has them 5.5 mm apart). Tabled closed poses ask for up to 1.2 mm more, a margin the springs needed; for muscles it is only strain. */
const CLOSED = -5.5;
/** muscles above the cheek stay out of poses that say nothing about brows or eyes */
const UPPER_FACE = /corrugator|frontalis|oculi|procerus/;
/** share of the newly seen mismatch taken over per frame, and how fast the tissue answers an activation per frame */
const LEARN = 0.2, RESPONSE = 0.35;

export class MuscleDrive {
  /** simulated minus predicted skin displacement (mm), tracked */
  private bias: Float64Array;
  private lagged: Float64Array;
  private applied: Float64Array;
  private jaw = 0;
  private x: Float64Array;
  private tmp = new Float64Array(3);
  private row: Map<number, number>;
  effort = EFFORT;
  /** 0 switches the correction off (table only) */
  learn = LEARN;

  constructor(private sim: FaceSim, readonly map: MuscleMap = MUSCLE_MAP) {
    const n = map.muscles.length;
    this.bias = new Float64Array(map.ids.length * 3);
    this.lagged = new Float64Array(n); this.applied = new Float64Array(n); this.x = new Float64Array(n);
    this.row = new Map(map.ids.map((id, i) => [id, i]));
  }

  reset(): void { for (const a of [this.bias, this.lagged, this.applied, this.x]) a.fill(0); this.jaw = 0; }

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
    const [i, j, u] = this.at(p.jaw), mix = (a: number, b: number) => (a + u * (b - a)) * 1e-3;
    const lips = GAP.every((id) => ids.includes(id)), opening = lips ? (p.landmarks[GAP[0]][1] - p.landmarks[GAP[1]][1]) * 1e3 + this.carried(p.jaw) : 0;
    const J: number[][] = map.muscles.map(() => []), r: number[] = [];
    // lips that would be pressed into each other: aim at lips that touch
    const over = lips ? Math.max(0, CLOSED - opening) / 2 : 0;
    const want = (id: number, c: number) => p.landmarks[id][c] * 1e3 + (c === 1 ? (LIP_UPPER.includes(id) ? over : LIP_LOWER.includes(id) ? -over : 0) : 0);
    const add = (id: number, c: number, w: number, minus?: number) => {
      const k = this.row.get(id)! * 3 + c, q = minus === undefined ? -1 : this.row.get(minus)! * 3 + c;
      const v = (f: (k: number) => number) => f(k) - (q < 0 ? 0 : f(q));
      const goal = want(id, c) - (minus === undefined ? 0 : want(minus, c));
      r.push(w * (goal - v((k) => mix(map.passive[i][k], map.passive[j][k]) + this.bias[k])));
      for (let m = 0; m < n; m++) J[m].push(w * v((k) => mix(map.gain[i][m][k], map.gain[j][m][k])));
    };
    for (const id of ids) for (let c = 0; c < 3; c++) add(id, c, 1);
    if (lips) add(GAP[0], 1, GAP_WEIGHT, GAP[1]);
    for (const [id, i0] of this.row) if (!(id in p.landmarks)) for (let c = 0; c < 3; c++) {
      const k = i0 * 3 + c;
      r.push(0);
      for (let m = 0; m < n; m++) J[m].push(STAY_WEIGHT * mix(map.gain[i][m][k], map.gain[j][m][k]));
    }
    const dot = (a: number[], b: number[]) => { let s = 0; for (let k = 0; k < a.length; k++) s += a[k] * b[k]; return s; };
    const H = J.map((a, x) => J.map((b, y) => dot(a, b) + (x === y ? this.effort : 0))), g = J.map((a) => dot(a, r));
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
        const v = Math.min(1, Math.max(0, s / H[m][m]));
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
    return p;
  }

  /** After FaceSim.step: compare the skin with the prediction. */
  observe(): void {
    if (!this.learn) return;
    const { map, sim, tmp } = this, [i, j, u] = this.at(this.jaw), mix = (a: number, b: number) => (a + u * (b - a)) * 1e-3;
    for (let m = 0; m < this.lagged.length; m++) this.lagged[m] += RESPONSE * (this.applied[m] - this.lagged[m]);
    map.ids.forEach((id, k) => {
      sim.carrier(id, this.jaw, tmp, 0);
      for (let c = 0; c < 3; c++) {
        const q = k * 3 + c;
        let s = mix(map.passive[i][q], map.passive[j][q]);
        for (let m = 0; m < this.lagged.length; m++) if (this.lagged[m]) s += this.lagged[m] * mix(map.gain[i][m][q], map.gain[j][m][q]);
        this.bias[q] += this.learn * ((sim.x[id * 3 + c] - tmp[c]) * 1e3 - s - this.bias[q]);
      }
    });
  }
}
