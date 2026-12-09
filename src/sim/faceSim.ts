// High-level face simulator: tet mesh + bone/landmark attachments + time stepping.
// Coordinates: metres, +y up, +z out of the face (MediaPipe canonical frame).

import { BONE_FREE, BONE_JAW, buildFaceMesh, DEFAULT_FACE_OPTIONS, type FaceMesh, type FaceMeshOptions } from './faceMesh';
import { buildTetModel, DEFAULT_MATERIAL, type Attachments, type Material, type StepState, type TetModel } from './model';
import { SolverCache, solveNewton, solveLbfgs, type SolveResult } from './solvers';

export interface FaceSimOptions {
  material: Material;
  mesh: FaceMeshOptions;
  /** bone attachment stiffness per node (N/m) */
  boneK: number;
  /** landmark target stiffness per landmark (N/m) */
  landmarkK: number;
  /** gravity (m/s^2), default -9.81 y (upright head) */
  gravity: [number, number, number];
  /** time step (s); Infinity => quasi-static per frame */
  h: number;
  solver: 'newton' | 'lbfgs';
  maxIters: number;
  gradTol: number; // N
}

export const DEFAULT_SIM_OPTIONS: FaceSimOptions = {
  material: DEFAULT_MATERIAL,
  mesh: DEFAULT_FACE_OPTIONS,
  boneK: 2000,
  landmarkK: 800,
  gravity: [0, -9.81, 0],
  h: 1 / 60,
  // L-BFGS with a (2 mu + lambda) Laplacian initial Hessian won the benchmark
  // (bench/results, docs/decision-log.md).
  solver: 'lbfgs',
  maxIters: 6,
  gradTol: 1e-5,
};

export interface Pose {
  /** jaw rotation about the TMJ axis (rad, + opens) */
  jaw: number;
  /** landmark id -> displacement from its rest position (m) */
  landmarks: Record<number, [number, number, number]>;
}

export const NEUTRAL: Pose = { jaw: 0, landmarks: {} };

/** Minimum-jerk progress s(u) = 10u^3 - 15u^4 + 6u^5 (Flash & Hogan 1985). */
export function minJerk(u: number): number {
  const t = Math.min(1, Math.max(0, u));
  return t * t * t * (10 + t * (-15 + 6 * t));
}

export function lerpPose(a: Pose, b: Pose, s: number): Pose {
  const ids = new Set([...Object.keys(a.landmarks), ...Object.keys(b.landmarks)].map(Number));
  const lm: Pose['landmarks'] = {};
  for (const id of ids) {
    const pa = a.landmarks[id] ?? [0, 0, 0], pb = b.landmarks[id] ?? [0, 0, 0];
    lm[id] = [pa[0] + s * (pb[0] - pa[0]), pa[1] + s * (pb[1] - pa[1]), pa[2] + s * (pb[2] - pa[2])];
  }
  return { jaw: a.jaw + s * (b.jaw - a.jaw), landmarks: lm };
}

export class FaceSim {
  readonly mesh: FaceMesh;
  model: TetModel;
  readonly opts: FaceSimOptions;
  x: Float64Array;
  v: Float64Array;
  private cache: SolverCache;
  private boneNodes: number[];
  private att!: Attachments;
  private attIds: number[] = [];
  time = 0;
  last?: SolveResult;

  constructor(objText: string, opts: Partial<FaceSimOptions> = {}) {
    this.opts = { ...DEFAULT_SIM_OPTIONS, ...opts };
    this.mesh = buildFaceMesh(objText, this.opts.mesh);
    this.model = buildTetModel(this.mesh.rest, this.mesh.tets, this.opts.material);
    this.cache = new SolverCache(this.model);
    this.x = new Float64Array(this.mesh.rest);
    this.v = new Float64Array(this.x.length);
    this.boneNodes = [];
    for (let i = 0; i < this.mesh.nNodes; i++) if (this.mesh.bone[i] !== BONE_FREE) this.boneNodes.push(i);
    this.setPose(NEUTRAL);
  }

  setMaterial(mat: Material): void {
    this.opts.material = mat;
    this.model = buildTetModel(this.mesh.rest, this.mesh.tets, mat);
    this.cache = new SolverCache(this.model);
  }

  /** Rest position of node i after rigid jaw rotation (if jaw-attached). */
  boneTarget(i: number, jaw: number, out: Float64Array, o: number): void {
    const r = this.mesh.rest;
    if (this.mesh.bone[i] !== BONE_JAW || jaw === 0) {
      out[o] = r[i * 3]; out[o + 1] = r[i * 3 + 1]; out[o + 2] = r[i * 3 + 2];
      return;
    }
    const [, py, pz] = this.mesh.jawPivot;
    const y = r[i * 3 + 1] - py, z = r[i * 3 + 2] - pz;
    const c = Math.cos(jaw), s = Math.sin(jaw);
    out[o] = r[i * 3];
    out[o + 1] = py + c * y - s * z;
    out[o + 2] = pz + s * y + c * z;
  }

  /** Install attachment targets for a pose (bone + landmark springs). */
  setPose(p: Pose): void {
    const ids = Object.keys(p.landmarks).map(Number).sort((a, b) => a - b);
    const sameSet = (this.att as Attachments | undefined) !== undefined && ids.length === this.attIds.length && ids.every((v, i) => v === this.attIds[i]);
    if (!sameSet) {
      const nb = this.boneNodes.length, nl = ids.length;
      this.att = {
        node: Uint32Array.from([...this.boneNodes, ...ids]),
        k: Float64Array.from([...this.boneNodes.map(() => this.opts.boneK), ...ids.map(() => this.opts.landmarkK)]),
        target: new Float64Array((nb + nl) * 3),
      };
      this.attIds = ids;
    }
    const nb = this.boneNodes.length;
    for (let a = 0; a < nb; a++) this.boneTarget(this.boneNodes[a], p.jaw, this.att.target, a * 3);
    ids.forEach((id, j) => {
      // Landmark targets are offsets from a kinematic carrier: lower-face landmarks
      // (below the mouth line) ride on the jaw, the rest on the skull.
      const d = p.landmarks[id];
      const o = (nb + j) * 3;
      this.carrier(id, p.jaw, this.att.target, o);
      for (let c = 0; c < 3; c++) this.att.target[o + c] += d[c];
    });
  }

  /** Rest position of skin node `id` carried rigidly by the jaw if it lies below the mouth line. */
  carrier(id: number, jaw: number, out: Float64Array, o: number): void {
    const r = this.mesh.rest;
    if (r[id * 3 + 1] >= this.mesh.mouthCenter[1] - 0.001 || jaw === 0) {
      out[o] = r[id * 3]; out[o + 1] = r[id * 3 + 1]; out[o + 2] = r[id * 3 + 2];
      return;
    }
    const [, py, pz] = this.mesh.jawPivot;
    const y = r[id * 3 + 1] - py, z = r[id * 3 + 2] - pz;
    const c = Math.cos(jaw), s = Math.sin(jaw);
    out[o] = r[id * 3];
    out[o + 1] = py + c * y - s * z;
    out[o + 2] = pz + s * y + c * z;
  }

  /** Force attachment arrays to be rebuilt (e.g. after a stiffness change). */
  invalidateAttachments(): void {
    this.attIds = [-1];
  }

  stepState(): StepState {
    const h = this.opts.h;
    const xt = new Float64Array(this.x.length);
    if (Number.isFinite(h)) for (let i = 0; i < xt.length; i++) xt[i] = this.x[i] + h * this.v[i];
    return { h, xt, gravity: this.opts.gravity, att: this.att };
  }

  /** Advance one frame (backward Euler) or solve the quasi-static equilibrium. */
  step(): SolveResult {
    const st = this.stepState();
    const xPrev = this.x.slice();
    const o = { maxIters: this.opts.maxIters, gradTol: this.opts.gradTol };
    const res =
      this.opts.solver === 'newton'
        ? solveNewton(this.model, st, this.x, { ...o, project: false, precond: 'laplacian' }, this.cache)
        : solveLbfgs(this.model, st, this.x, { ...o, history: 8, h0: 'mu2lam' }, this.cache);
    if (Number.isFinite(this.opts.h)) for (let i = 0; i < this.x.length; i++) this.v[i] = (this.x[i] - xPrev[i]) / this.opts.h;
    else this.v.fill(0);
    this.time += Number.isFinite(this.opts.h) ? this.opts.h : 0;
    this.last = res;
    return res;
  }

  reset(): void {
    this.x.set(this.mesh.rest);
    this.v.fill(0);
    this.time = 0;
  }
}
