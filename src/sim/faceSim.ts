// High-level face simulator: tet mesh + bone/landmark attachments + time stepping.
// Coordinates: metres, +y up, +z out of the face (MediaPipe canonical frame).

import { BONE_FREE, BONE_JAW, buildFaceMesh, DEFAULT_FACE_OPTIONS, type FaceMesh, type FaceMeshOptions } from './faceMesh';
import { buildTetModel, DEFAULT_MATERIAL, snhParams, type Attachments, type Material, type StepState, type TetModel } from './model';
import { buildFibers, LAB_MUSCLES, type MuscleDef } from './anatomy';
import type { LoadedRig } from './rig';
import type { Fibers } from './model';
import { SolverCache, solveNewton, solveLbfgs, type SolveResult } from './solvers';

export interface FaceSimOptions {
  /** subcutaneous tissue / muscle passive material */
  material: Material;
  /** outermost layer (skin); null => same as material */
  skinMaterial: Material | null;
  /** muscle definitions; [] disables muscles */
  muscles: MuscleDef[];
  /** geodesic Gaussian width (m) over which each landmark pull is spread; 0 => single node */
  landmarkSpread: number;
  mesh: FaceMeshOptions;
  /**
   * 'hard': bone-attached nodes are placed exactly on the bone and removed from the
   * unknowns (default; bench/multibody.ts section C: exact, no slower).
   * 'penalty': zero-length spring of stiffness boneK per node (v1 behaviour).
   */
  boneMode: 'hard' | 'penalty';
  /** bone attachment stiffness per node (N/m), penalty mode only */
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
  // ASSUMPTION: skin stiffer than subcutaneous tissue; layer is 4 mm (thicker than real skin)
  skinMaterial: { youngs: 50e3, poisson: 0.45, density: 1100 },
  muscles: LAB_MUSCLES,
  landmarkSpread: 0.004,
  mesh: DEFAULT_FACE_OPTIONS,
  boneMode: 'hard',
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
  /** muscle instance name -> activation in [0, 1] */
  muscles?: Record<string, number>;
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
  const names = new Set([...Object.keys(a.muscles ?? {}), ...Object.keys(b.muscles ?? {})]);
  const mus: Record<string, number> = {};
  for (const n of names) {
    const va = a.muscles?.[n] ?? 0, vb = b.muscles?.[n] ?? 0;
    mus[n] = va + s * (vb - va);
  }
  return { jaw: a.jaw + s * (b.jaw - a.jaw), landmarks: lm, muscles: mus };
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
  private attSlots: { start: number; nodes: number[]; w: number[] }[] = [];
  time = 0;
  last?: SolveResult;

  private rigFibers?: Fibers;
  private fixed?: Uint8Array;

  /** source: MediaPipe-topology OBJ text (generic anatomy) or a loaded rig file. */
  constructor(source: string | LoadedRig, opts: Partial<FaceSimOptions> = {}) {
    this.opts = { ...DEFAULT_SIM_OPTIONS, ...opts };
    if (typeof source === 'string') this.mesh = buildFaceMesh(source, this.opts.mesh);
    else {
      this.mesh = source.mesh;
      this.rigFibers = source.fibers;
    }
    this.model = this.makeModel();
    this.cache = new SolverCache(this.model);
    this.skinAdj = skinAdjacency(this.mesh);
    this.x = new Float64Array(this.mesh.rest);
    this.v = new Float64Array(this.x.length);
    this.boneNodes = [];
    for (let i = 0; i < this.mesh.nNodes; i++) if (this.mesh.bone[i] !== BONE_FREE) this.boneNodes.push(i);
    this.markActiveTets();
    this.setPose(NEUTRAL);
  }

  private skinAdj: { ptr: Uint32Array; idx: Uint32Array; len: Float64Array };
  private spreadCache = new Map<number, { node: number[]; w: number[] }>();

  private makeModel(): TetModel {
    const m = buildTetModel(this.mesh.rest, this.mesh.tets, this.opts.material);
    if (this.opts.skinMaterial) {
      const sp = snhParams(this.opts.skinMaterial);
      // re-lump mass with the skin density, set skin Lame parameters on layer-0 tets
      m.mass.fill(0);
      for (let e = 0; e < m.nt; e++) {
        const skin = this.mesh.tetLayer[e] === 0;
        if (skin) { m.mu[e] = sp.mu; m.lambda[e] = sp.lambda; }
        const rho = skin ? this.opts.skinMaterial.density : this.opts.material.density;
        for (let q = 0; q < 4; q++) m.mass[m.tets[e * 4 + q]] += (rho * m.vol[e]) / 4;
      }
    }
    const fib = this.rigFibers
      ? { ...this.rigFibers, act: new Float64Array(this.rigFibers.act.length) }
      : this.opts.muscles.length
        ? buildFibers(this.mesh, this.opts.muscles)
        : undefined;
    if (fib) {
      const act = this.model?.fiber?.act;
      m.fiber = fib;
      if (act && act.length === m.fiber.act.length) m.fiber.act.set(act);
    }
    return m;
  }

  clearSpreadCache(): void {
    this.spreadCache.clear();
  }

  get muscleNames(): string[] {
    return this.model.fiber?.names ?? [];
  }

  setMaterial(mat: Material, skin: Material | null = this.opts.skinMaterial): void {
    this.opts.material = mat;
    this.opts.skinMaterial = skin;
    this.model = this.makeModel();
    this.markActiveTets();
    this.cache = new SolverCache(this.model);
  }

  /** With hard bones, skip tets whose four nodes are all on the bone (exact; see TetModel.active). */
  private markActiveTets(): void {
    if (this.opts.boneMode !== 'hard' || !this.boneNodes) return;
    const b = this.mesh.bone, t = this.model.tets, act: number[] = [];
    for (let e = 0; e < this.model.nt; e++)
      if (b[t[e * 4]] === BONE_FREE || b[t[e * 4 + 1]] === BONE_FREE || b[t[e * 4 + 2]] === BONE_FREE || b[t[e * 4 + 3]] === BONE_FREE) act.push(e);
    this.model.active = act.length < this.model.nt ? Uint32Array.from(act) : undefined;
  }

  /**
   * Skin nodes within ~2.5 sigma geodesic distance of landmark `id` (Dijkstra on
   * skin edges, so the pull never crosses the mouth slit or eye openings), with
   * Gaussian weights normalised to 1 at the landmark. This plays the role of the
   * lab rig's per-landmark influence weights.
   */
  spread(id: number): { node: number[]; w: number[] } {
    const sig = this.opts.landmarkSpread;
    if (!(sig > 0)) return { node: [id], w: [1] };
    let c = this.spreadCache.get(id);
    if (c) return c;
    const R = 2.5 * sig;
    const dist = new Map<number, number>([[id, 0]]);
    const done = new Set<number>();
    const heap: [number, number][] = [[0, id]];
    while (heap.length) {
      heap.sort((a, b) => b[0] - a[0]);
      const [d, u] = heap.pop()!;
      if (done.has(u)) continue;
      done.add(u);
      const { ptr, idx, len } = this.skinAdj;
      for (let q = ptr[u]; q < ptr[u + 1]; q++) {
        const v = idx[q], nd = d + len[q];
        if (nd <= R && nd < (dist.get(v) ?? Infinity)) {
          dist.set(v, nd);
          heap.push([nd, v]);
        }
      }
    }
    c = { node: [], w: [] };
    for (const [v, d] of dist) {
      c.node.push(v);
      c.w.push(Math.exp((-d * d) / (2 * sig * sig)));
    }
    this.spreadCache.set(id, c);
    return c;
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
    const hard = this.opts.boneMode === 'hard';
    const nb = hard ? 0 : this.boneNodes.length;
    if (!sameSet) {
      const node = hard ? [] : [...this.boneNodes], k = hard ? [] : this.boneNodes.map(() => this.opts.boneK);
      this.attSlots = [];
      for (const id of ids) {
        const sp = this.spread(id);
        const wsum = sp.w.reduce((a, b) => a + b, 0);
        const slot = { start: node.length, nodes: sp.node, w: sp.w };
        sp.node.forEach((v, j) => {
          node.push(v);
          // total stiffness per landmark equals landmarkK
          k.push((this.opts.landmarkK * sp.w[j]) / wsum);
        });
        this.attSlots.push(slot);
      }
      this.att = { node: Uint32Array.from(node), k: Float64Array.from(k), target: new Float64Array(node.length * 3) };
      this.attIds = ids;
    }
    for (let a = 0; a < nb; a++) this.boneTarget(this.boneNodes[a], p.jaw, this.att.target, a * 3);
    if (hard) {
      // move bone nodes onto the bone; they are held there (StepState.fixed)
      for (const b of this.boneNodes) this.boneTarget(b, p.jaw, this.x, b * 3);
      if (!this.fixed) {
        this.fixed = new Uint8Array(this.mesh.nNodes);
        for (const b of this.boneNodes) this.fixed[b] = 1;
      }
    }
    ids.forEach((id, j) => {
      // Landmark targets are offsets from a kinematic carrier: lower-face nodes
      // (below the mouth line) ride on the jaw, the rest on the skull. Neighbours
      // get the offset scaled by their influence weight (LBS-like falloff).
      const d = p.landmarks[id];
      const slot = this.attSlots[j];
      slot.nodes.forEach((v, q) => {
        const o = (slot.start + q) * 3;
        this.carrier(v, p.jaw, this.att.target, o);
        for (let c = 0; c < 3; c++) this.att.target[o + c] += slot.w[q] * d[c];
      });
    });
    const fb = this.model.fiber;
    if (fb) {
      fb.act.fill(0);
      for (const [name, a] of Object.entries(p.muscles ?? {})) {
        const i = fb.names.indexOf(name);
        if (i >= 0) fb.act[i] = Math.min(1, Math.max(0, a));
      }
    }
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
    return { h, xt, gravity: this.opts.gravity, att: this.att, fixed: this.opts.boneMode === 'hard' ? this.fixed : undefined };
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

/** Skin edge graph (CSR) with edge lengths, from the skin triangles. */
function skinAdjacency(mesh: FaceMesh): { ptr: Uint32Array; idx: Uint32Array; len: Float64Array } {
  const n = mesh.nSurf;
  const sets: Set<number>[] = Array.from({ length: n }, () => new Set());
  const t = mesh.skinTris;
  for (let f = 0; f < t.length; f += 3)
    for (let e = 0; e < 3; e++) {
      const a = t[f + e], b = t[f + ((e + 1) % 3)];
      sets[a].add(b);
      sets[b].add(a);
    }
  const ptr = new Uint32Array(n + 1);
  for (let i = 0; i < n; i++) ptr[i + 1] = ptr[i] + sets[i].size;
  const idx = new Uint32Array(ptr[n]);
  const len = new Float64Array(ptr[n]);
  const r = mesh.rest;
  for (let i = 0; i < n; i++) {
    let q = ptr[i];
    for (const j of sets[i]) {
      idx[q] = j;
      len[q] = Math.hypot(r[i * 3] - r[j * 3], r[i * 3 + 1] - r[j * 3 + 1], r[i * 3 + 2] - r[j * 3 + 2]);
      q++;
    }
  }
  return { ptr, idx, len };
}
