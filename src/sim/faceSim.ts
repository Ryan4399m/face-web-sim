// High-level face simulator: tet mesh + bone/landmark attachments + time stepping.
// Coordinates: metres, +y up, +z out of the face (MediaPipe canonical frame).

import { setBackTeeth } from './skull';
import { bendingPairs, buildBending, buildRim, type Bending } from './bending';
import { lipChains, lipLineIds, RIM_K } from './lipLines';
import { teethWallUpdateTags } from './teethWall';
import { buildContact, contactPreconditioner, DEFAULT_CONTACT, type Contact, type ContactOptions } from './contact';
import { warpMesh, warpSkull, type ShapeWarp } from './headShape';
import { BONE_FREE, BONE_JAW, buildFaceMesh, DEFAULT_FACE_OPTIONS, type FaceMesh, type FaceMeshOptions } from './faceMesh';
import { allDefGrads, buildTetModel, DEFAULT_MATERIAL, snhParams, type Attachments, type Material, type StepState, type TetModel } from './model';
import { buildFibers, foreheadTets, LAB_MUSCLES, slidingTets, type MuscleDef } from './anatomy';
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
  /** fit the generic head to a person before building (headShape.ts); generic anatomy only */
  shape?: ShapeWarp;
  /** geodesic Gaussian width (m) over which each landmark pull is spread; 0 => single node */
  landmarkSpread: number;
  /**
   * Node layer a landmark acts on (0 = skin). As in the lab pipeline ("Beneath the
   * Skin", Sec. 3.1 and 4.4) landmarks sit on the MUSCLES and the skin follows
   * through the tissue: default 2 = middle of the muscle layers (tet layers 1-2).
   * The pull spreads only over nodes of the muscle(s) the landmark lies in.
   * 0 restores the earlier skin-landmark behaviour (decision log section 19).
   */
  landmarkLayer: number;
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
  /**
   * Lip collisions (contact.ts): lips against lips and against the teeth and
   * alveolar bone (needs mesh.skull). false disables. Generic anatomy only.
   */
  collision: ContactOptions | false;
  /**
   * active contacts folded into the L-BFGS initial Hessian, as a multiple of
   * collision.k (0 = none), by a low-rank (Woodbury) update of the cached factor
   */
  contactH0: number;
  /**
   * direction of that stiffness (decision log 30): 'normal' = only along each contact's
   * normal (k n n^T), so touching lips still slide along each other at the tissue's own
   * stiffness; 'iso' = k in every direction (sections 18-28), which held touching lip
   * nodes nearly still within the few iterations of a frame
   */
  contactH0Dir: 'normal' | 'iso';
  /** dynamic frames: lips count as touching up to this far beyond the contact distance (m) for that stiffness; before decision log 44: 0.001 */
  contactH0LipBand: number;
  /**
   * Landmark targets (decision log 25): 'blend' = one smooth displacement field over each
   * control region, the landmark offsets blended with weights that sum to 1 (linear-blend-
   * skinning style, as in the lab rig); 'gaussian' = each landmark's own Gaussian patch
   * (offset x weight), which leaves a bump at every landmark.
   */
  landmarkBlend: 'blend' | 'gaussian';
  /** per-landmark factor on landmarkK (landmark id -> factor; default 1), decision log 34 */
  landmarkKScale?: Record<number, number>;
  /** skin bending stiffness kb (J) of the hinge energy in bending.ts; 0 = none */
  skinBending: number;
  /**
   * Lip-rim wire (decision log 35): stiffness (N/m) of a second-difference spring along the
   * lip lines (bending.ts rim), node layers rimLayers (0 = skin). 0 = none.
   */
  rimK?: number;
  rimLayers?: number[];
  /** which lip lines carry the wire: inner rims only, or inner + outer + the rings between */
  rimLines?: 'inner' | 'innerLow' | 'all';
  /** 2 = resist any change of the lip line's curvature; 4 = resist only wiggles */
  rimOrder?: 2 | 4;
  /**
   * the wire's rest shape: 'rest' = the rest mesh; 'jaw' = the rest mesh carried by the jaw
   * (smooth weight); 'target' = the pose's own goal field (jaw carrier + the blended landmark
   * offsets), so the wire resists only wiggles relative to the pose's smooth target shape;
   * 'carrier' = the landmark carrier alone (lower lip rotated rigidly with the jaw)
   */
  rimRest?: 'rest' | 'jaw' | 'carrier' | 'target';
  /** factor on the bending stiffness of hinges whose 4 nodes are all lip nodes (decision log 35) */
  lipBendScale?: number;
  /**
   * Warm start (decision log 27): when the jaw angle changes, rotate the free tissue below
   * the mouth line with the jaw before the solve, so the few iterations per frame start
   * near the new pose instead of dragging the lower face along behind the bone.
   */
  jawWarmStart: boolean;
  /**
   * Sliding layer under the muscles (decision log 38): Young's modulus (Pa) of the deep tets
   * (tet layer 2) under a muscle's footprint that are not muscle, outside the retaining
   * ligaments and the nose (anatomy.ts slidingTets). 0 or undefined = off (same tissue as the rest).
   */
  slidingLayer?: number;
  /**
   * Gliding layer of the forehead (decision log 55): Young's modulus (Pa) of the deep tets above the brow ridge that are
   * not muscle (anatomy.ts foreheadTets). 0 or undefined = off.
   */
  foreheadGlide?: number;
  /**
   * Vestibule (decision log 57): how far the lips and cheeks are free of the bone, sideways, above and below the mouth line (m).
   * Overrides FaceMeshOptions.lipFreeRadii.
   */
  vestibule?: { side: number; up: number; down: number };
  /**
   * Stress-free shape of the tissue where it differs from the mesh as built (node, then x, y, z offset in um, repeated):
   * the mesh has its lips 5.5 mm apart, a relaxed face has them together (decision log 51). Contact, bones, landmark
   * carriers and drawing still refer to the mesh as built. Ignored if it does not fit the mesh.
   */
  relaxed?: { nNodes: number; d: ArrayLike<number> };
  /** viscous relaxation time of the tissue (s), dynamic frames only; 0 or undefined = elastic (decision log 56) */
  viscosity?: number;
  /** move the teeth back by this much (m) for contact only; the mesh is built with the registered teeth (decision log 37; the app uses TEETH_SETBACK) */
  teethSetback?: number;
}

/** default skin bending stiffness kb (J), tuned on the lab poses (decision log 25) */
export const SKIN_BENDING = 1e-3;

/** pseudo time step of the quasi-static proximal continuation with contact (s) */
const PROX_H = 1 / 30;

export const DEFAULT_SIM_OPTIONS: FaceSimOptions = {
  material: DEFAULT_MATERIAL,
  // ASSUMPTION: skin stiffer than subcutaneous tissue; layer is 4 mm (thicker than real skin)
  skinMaterial: { youngs: 50e3, poisson: 0.49, density: 1100 },
  muscles: LAB_MUSCLES,
  landmarkSpread: 0.008,
  landmarkLayer: 2,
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
  collision: DEFAULT_CONTACT,
  contactH0: 1,
  contactH0Dir: 'normal',
  contactH0LipBand: 0,
  landmarkBlend: 'blend',
  skinBending: SKIN_BENDING,
  // lip-rim wire on every lip line and node layer (decision log 35)
  rimK: RIM_K,
  rimLayers: [0, 1, 2, 3],
  rimLines: 'all',
  rimOrder: 2,
  jawWarmStart: true,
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
  /** node positions without stress: mesh.rest unless opts.relaxed */
  readonly stressFree: Float64Array;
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
  /** sliding-layer tets (computed on the generic face, like the fibres) */
  private slideMask?: Uint8Array;
  private glideMask?: Uint8Array;
  /** when fitted to a person: nodes whose warp was relaxed to keep tets valid, and the warp strength used */
  shapeFit?: { relaxed: number; strength: number };
  private fixed?: Uint8Array;

  /** source: MediaPipe-topology OBJ text (generic anatomy) or a loaded rig file. */
  constructor(source: string | LoadedRig, opts: Partial<FaceSimOptions> = {}) {
    this.opts = { ...DEFAULT_SIM_OPTIONS, ...opts };
    if (typeof source === 'string') {
      const v = this.opts.vestibule;
      if (v) this.opts.mesh = { ...this.opts.mesh, lipFreeRadii: [v.side, v.up], lipFreeLower: v.down };
      this.mesh = buildFaceMesh(source, this.opts.mesh);
      if (this.opts.shape) {
        // fit to a person (headShape.ts): muscle regions are assigned on the generic face, then carried by the warp
        if (this.opts.muscles.length) {
          this.rigFibers = buildFibers(this.mesh, this.opts.muscles);
          this.slideMask = slidingTets(this.mesh, this.rigFibers, this.opts.muscles);
          this.glideMask = foreheadTets(this.mesh);
        }
        this.shapeFit = warpMesh(this.opts.shape, this.mesh);
        if (this.opts.mesh.skull) this.opts.mesh = { ...this.opts.mesh, skull: warpSkull(this.opts.shape, this.opts.mesh.skull, this.shapeFit.strength) };
      }
    } else {
      this.mesh = source.mesh;
      this.rigFibers = source.fibers;
    }
    const rl = this.opts.relaxed;
    this.stressFree = this.mesh.rest;
    if (rl && rl.nNodes === this.mesh.nNodes) {
      this.stressFree = new Float64Array(this.mesh.rest);
      for (let q = 0; q < rl.d.length; q += 4) for (let c = 0; c < 3; c++) this.stressFree[rl.d[q] * 3 + c] += rl.d[q + 1 + c] * 1e-6;
    }
    this.model = this.makeModel();
    this.cache = new SolverCache(this.model);
    this.skinAdj = skinAdjacency(this.mesh);
    this.x = new Float64Array(this.stressFree);
    this.v = new Float64Array(this.x.length);
    this.boneNodes = [];
    for (let i = 0; i < this.mesh.nNodes; i++) if (this.mesh.bone[i] !== BONE_FREE) this.boneNodes.push(i);
    this.markActiveTets();
    if (this.opts.collision && typeof source === 'string') {
      this.contact = buildContact(this.mesh, this.opts.mesh.skull && setBackTeeth(this.opts.mesh.skull, this.opts.teethSetback ?? 0), this.opts.collision);
    }
    if (this.opts.skinBending > 0) {
      this.bend = buildBending(this.mesh.skinTris, this.stressFree, this.opts.skinBending, (i) => this.mesh.bone[i] !== BONE_FREE);
      const ls = this.opts.lipBendScale ?? 1;
      if (ls !== 1 && typeof source === 'string') {
        const lip = new Set(lipLineIds('all'));
        for (let q = 0; q < this.bend.k.length; q++) if ([0, 1, 2, 3].every((a) => lip.has(this.bend!.h[q * 4 + a]))) this.bend.k[q] *= ls;
      }
    }
    // lip-rim wire (decision log 35): MediaPipe lip lines, so only on the MediaPipe mesh
    this.lipLines = typeof source === 'string';
    if ((this.opts.rimK ?? 0) > 0 && typeof source === 'string') {
      const S = this.mesh.nSurf, chains: number[][] = [];
      for (const L of this.opts.rimLayers ?? [0]) if (L <= this.mesh.layers) for (const c of lipChains(this.opts.rimLines ?? 'inner')) chains.push(c.map((id) => L * S + id));
      this.bend ??= { h: new Uint32Array(0), k: new Float64Array(0), theta0: new Float64Array(0) };
      this.bend.rim = buildRim(chains, this.stressFree, this.opts.rimK!, this.opts.rimOrder ?? 2);
    }
    if (this.bend) this.cache = this.newCache();
    this.setPose(NEUTRAL);
  }

  /** skin bending hinges (undefined when skinBending is 0) */
  bend?: Bending;

  /** lip collision state (undefined when disabled) */
  contact?: Contact;
  /** the mesh is the MediaPipe face (lip lines known) */
  private lipLines = false;
  /** whether the teeth take part in contact (setTeeth) */
  teethOn = true;

  /**
   * Remove the teeth from the simulation (on = false) or put them back: the contact set is
   * rebuilt from the skull without its teeth, so lips still collide with each other and
   * with the jaw and cranium bone, but nothing touches the teeth and the teeth wall is off.
   */
  setTeeth(on: boolean): void {
    if (on === this.teethOn || !this.opts.collision || !this.opts.mesh.skull) return;
    this.teethOn = on;
    const sk = setBackTeeth(this.opts.mesh.skull, this.opts.teethSetback ?? 0);
    const skull = on ? sk : { ...sk, parts: sk.parts.filter((p) => p.kind !== 'teeth') };
    this.contact = buildContact(this.mesh, skull, this.opts.collision);
    if (this.contact) this.contact.jaw = this.poseJaw;
  }
  /** Lip-rim wire stiffness at run time (N/m; 0 = off), decision log 35/37. MediaPipe mesh only. */
  setRimK(k: number): void {
    if (k === (this.opts.rimK ?? 0) || !this.lipLines) return;
    this.opts.rimK = k;
    if (k > 0) {
      const S = this.mesh.nSurf, chains: number[][] = [];
      for (const L of this.opts.rimLayers ?? [0]) if (L <= this.mesh.layers) for (const c of lipChains(this.opts.rimLines ?? 'inner')) chains.push(c.map((id) => L * S + id));
      this.bend ??= { h: new Uint32Array(0), k: new Float64Array(0), theta0: new Float64Array(0) };
      this.bend.rim = buildRim(chains, this.stressFree, k, this.opts.rimOrder ?? 2);
      this.rimJaw = 0;
      this.updateRimRest(this.poseJaw);
    } else if (this.bend) this.bend.rim = undefined;
    this.cache = this.newCache();
  }
  /** switch collisions off at run time (the contact set stays built) */
  collisionsEnabled = true;

  private skinAdj: { ptr: Uint32Array; idx: Uint32Array; len: Float64Array };
  private spreadCache = new Map<number, { node: number[]; w: number[] }>();

  private makeModel(): TetModel {
    const m = buildTetModel(this.stressFree, this.mesh.tets, this.opts.material);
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
      const E = this.opts.slidingLayer ?? 0;
      if (E > 0 && !this.rigFibers?.ribbons && !this.slideMask && this.opts.muscles.length) this.slideMask = slidingTets(this.mesh, fib, this.opts.muscles);
      if (E > 0 && this.slideMask) {
        const sp = snhParams({ ...this.opts.material, youngs: E });
        for (let e = 0; e < m.nt; e++) if (this.slideMask[e]) { m.mu[e] = sp.mu; m.lambda[e] = sp.lambda; }
      }
      const G = this.opts.foreheadGlide ?? 0;
      if (G > 0 && this.mesh.nFace) {
        this.glideMask ??= foreheadTets(this.mesh);
        const sp = snhParams({ ...this.opts.material, youngs: G });
        for (let e = 0; e < m.nt; e++) if (this.glideMask[e] && fib.muscle[e] < 0) { m.mu[e] = sp.mu; m.lambda[e] = sp.lambda; }
      }
    }
    return m;
  }

  clearSpreadCache(): void {
    this.spreadCache.clear();
    this.lmNodeCache.clear();
  }

  get muscleNames(): string[] {
    return this.model.fiber?.names ?? [];
  }

  setMaterial(mat: Material, skin: Material | null = this.opts.skinMaterial): void {
    this.opts.material = mat;
    this.opts.skinMaterial = skin;
    this.model = this.makeModel();
    this.markActiveTets();
    this.cache = this.newCache();
  }

  /** solver factor cache; the skin bending stiffness at rest goes into its initial Hessian */
  private newCache(): SolverCache {
    return new SolverCache(this.model, this.bend ? bendingPairs(this.bend, this.stressFree) : undefined);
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
   * Simulation node a landmark id drives. Skin ids map to the muscle under them:
   * on the generated (layered) mesh the node in landmarkLayer under that vertex; on
   * a rig the node given in the rig file, else the nearest free muscle node within
   * 15 mm. Ids that are already interior nodes are used as they are. Falls back to
   * the skin vertex if no free muscle node is found (landmarkLayer 0: always).
   */
  landmarkNode(id: number): number {
    const m = this.mesh, S = m.nSurf;
    if (id >= S || !(this.opts.landmarkLayer > 0)) return id;
    const given = m.landmarkNodes?.get(id);
    if (given !== undefined) return given;
    let v = this.lmNodeCache.get(id);
    if (v !== undefined) return v;
    v = id;
    if (m.nNodes === S * (m.layers + 1) && m.layers > 1) {
      const k = Math.min(m.layers, Math.round(this.opts.landmarkLayer));
      if (m.bone[k * S + id] === BONE_FREE) v = k * S + id;
    } else {
      const mus = this.muscleNodes();
      let best = 0.015 ** 2;
      const r = m.rest;
      for (const u of mus ?? []) {
        if (u < S || m.bone[u] !== BONE_FREE) continue;
        const d = (r[u * 3] - r[id * 3]) ** 2 + (r[u * 3 + 1] - r[id * 3 + 1]) ** 2 + (r[u * 3 + 2] - r[id * 3 + 2]) ** 2;
        if (d < best) { best = d; v = u; }
      }
    }
    this.lmNodeCache.set(id, v);
    return v;
  }
  private lmNodeCache = new Map<number, number>();

  /**
   * Nodes the pull of landmark `id` is spread over, with Gaussian weights of the
   * graph distance (normalised to 1 at the landmark node). On a muscle node the
   * binding is volumetric, as in the lab rig ("geodesic voxel binding", Beneath
   * the Skin Sec. 3.1): Dijkstra over tet edges through free interior nodes of the
   * muscle(s) that contain the landmark node, so it never reaches the skin directly,
   * another muscle, or across the mouth slit. On the skin (landmarkLayer 0) it runs
   * over skin edges as before. Radius 2.5 sigma.
   */
  spread(id: number): { node: number[]; w: number[] } {
    const sig = this.opts.landmarkSpread;
    const start = this.landmarkNode(id);
    if (!(sig > 0)) return { node: [start], w: [1] };
    let c = this.spreadCache.get(id);
    if (c) return c;
    const S = this.mesh.nSurf, r = this.mesh.rest;
    const volumetric = start >= S;
    const allowed = volumetric ? this.muscleNodesOf(start) : undefined;
    const adj = volumetric ? this.tetAdjacency() : undefined;
    const R = 2.5 * sig;
    const dist = new Map<number, number>([[start, 0]]);
    const done = new Set<number>();
    const heap: [number, number][] = [[0, start]];
    while (heap.length) {
      heap.sort((a, b) => b[0] - a[0]);
      const [d, u] = heap.pop()!;
      if (done.has(u)) continue;
      done.add(u);
      const visit = (v: number, len: number) => {
        const nd = d + len;
        if (nd <= R && nd < (dist.get(v) ?? Infinity)) {
          dist.set(v, nd);
          heap.push([nd, v]);
        }
      };
      if (adj) {
        for (const v of adj[u]) {
          if (v < S || this.mesh.bone[v] !== BONE_FREE || (allowed && !allowed.has(v))) continue;
          visit(v, Math.hypot(r[v * 3] - r[u * 3], r[v * 3 + 1] - r[u * 3 + 1], r[v * 3 + 2] - r[u * 3 + 2]));
        }
      } else {
        const { ptr, idx, len } = this.skinAdj;
        for (let q = ptr[u]; q < ptr[u + 1]; q++) visit(idx[q], len[q]);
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

  private tetAdj?: number[][];
  private tetAdjacency(): number[][] {
    if (this.tetAdj) return this.tetAdj;
    const sets: Set<number>[] = Array.from({ length: this.mesh.nNodes }, () => new Set());
    const t = this.model.tets;
    for (let e = 0; e < this.model.nt; e++)
      for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) if (a !== b) sets[t[e * 4 + a]].add(t[e * 4 + b]);
    return (this.tetAdj = sets.map((s) => [...s]));
  }

  /** every node of a muscle tet (undefined if there are no muscles) */
  private muscleNodes(): Set<number> | undefined {
    const fb = this.model.fiber;
    if (!fb) return undefined;
    const out = new Set<number>(), t = this.model.tets;
    for (let e = 0; e < this.model.nt; e++) if (fb.muscle[e] >= 0) for (let a = 0; a < 4; a++) out.add(t[e * 4 + a]);
    return out;
  }

  /** Nodes of every tet of the muscle(s) that contain node v (undefined: v is in none). */
  private muscleNodesOf(v: number): Set<number> | undefined {
    const fb = this.model.fiber;
    if (!fb) return undefined;
    const t = this.model.tets, mus = new Set<number>();
    for (let e = 0; e < this.model.nt; e++)
      if (fb.muscle[e] >= 0 && (t[e * 4] === v || t[e * 4 + 1] === v || t[e * 4 + 2] === v || t[e * 4 + 3] === v)) mus.add(fb.muscle[e]);
    if (!mus.size) return undefined;
    const out = new Set<number>();
    for (let e = 0; e < this.model.nt; e++) if (mus.has(fb.muscle[e])) for (let a = 0; a < 4; a++) out.add(t[e * 4 + a]);
    return out;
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
          k.push((this.opts.landmarkK * (this.opts.landmarkKScale?.[id] ?? 1) * sp.w[j]) / wsum);
        });
        this.attSlots.push(slot);
      }
      this.att = { node: Uint32Array.from(node), k: Float64Array.from(k), target: new Float64Array(node.length * 3) };
      this.attIds = ids;
    }
    if (this.opts.jawWarmStart && p.jaw !== this.poseJaw) this.warmStartJaw(p.jaw - this.poseJaw);
    this.poseJaw = p.jaw;
    for (let a = 0; a < nb; a++) this.boneTarget(this.boneNodes[a], p.jaw, this.att.target, a * 3);
    if (hard) {
      // move bone nodes onto the bone; they are held there (StepState.fixed)
      for (const b of this.boneNodes) this.boneTarget(b, p.jaw, this.x, b * 3);
      if (!this.fixed) {
        this.fixed = new Uint8Array(this.mesh.nNodes);
        for (const b of this.boneNodes) this.fixed[b] = 1;
      }
    }
    // Landmark targets are offsets from a kinematic carrier: lower-face nodes (below the
    // mouth line) ride on the jaw, the rest on the skull.
    let field: Map<number, number[]> | undefined;
    if (this.opts.landmarkBlend === 'blend') {
      // one displacement per node: sum_j w_j d_j / sum_j w_j over the landmarks reaching it
      field = new Map();
      ids.forEach((id, j) => {
        const d = p.landmarks[id], slot = this.attSlots[j];
        slot.nodes.forEach((v, q) => {
          const a = field!.get(v) ?? field!.set(v, [0, 0, 0, 0]).get(v)!;
          const w = slot.w[q];
          a[0] += w * d[0]; a[1] += w * d[1]; a[2] += w * d[2]; a[3] += w;
        });
      });
    }
    ids.forEach((id, j) => {
      const d = p.landmarks[id];
      const slot = this.attSlots[j];
      slot.nodes.forEach((v, q) => {
        const o = (slot.start + q) * 3;
        this.carrier(v, p.jaw, this.att.target, o);
        if (field) { const a = field.get(v)!; for (let c = 0; c < 3; c++) this.att.target[o + c] += a[c] / a[3]; }
        else for (let c = 0; c < 3; c++) this.att.target[o + c] += slot.w[q] * d[c];
      });
    });
    if (this.contact) this.contact.jaw = p.jaw;
    if (this.bend?.rim) this.updateRimRest(p.jaw, field);
    const fb = this.model.fiber;
    if (fb) {
      fb.act.fill(0);
      for (const [name, a] of Object.entries(p.muscles ?? {})) {
        const i = fb.names.indexOf(name);
        if (i >= 0) fb.act[i] = Math.min(1, Math.max(0, a));
      }
    }
  }

  private rimJaw = 0;
  /**
   * Rest values of the lip-rim wire (decision log 35), h0 = C x_ref per stencil. x_ref per
   * rimRest: 'rest' = rest mesh; 'jaw' = rest carried by the jaw with the warm start's smooth
   * weight (1 from 4 mm below the mouth line, 0 at it); 'target' = the landmark carrier plus
   * the pose's blended landmark field at the same MediaPipe id on the landmark layer.
   */
  private updateRimRest(jaw: number, field?: Map<number, number[]>): void {
    const mode = this.opts.rimRest ?? 'rest';
    if (mode === 'rest' || ((mode === 'jaw' || mode === 'carrier') && jaw === this.rimJaw)) return;
    const r = this.bend!.rim!, R = this.mesh.rest, S = this.mesh.nSurf, [, py, pz] = this.mesh.jawPivot, my = this.mesh.mouthCenter[1] - 0.001;
    const c = Math.cos(jaw), sn = Math.sin(jaw), p = new Float64Array(3);
    r.h0.fill(0);
    for (let q = 0; q < r.t.length / r.n; q++)
      for (let j = 0; j < r.n; j++) {
        const i = r.t[q * r.n + j];
        if (mode === 'jaw') {
          const w = R[i * 3 + 2] > pz ? Math.max(0, Math.min(1, (my - R[i * 3 + 1]) / 0.004)) : 0;
          const y = R[i * 3 + 1] - py, z = R[i * 3 + 2] - pz;
          p[0] = R[i * 3]; p[1] = R[i * 3 + 1] + w * (py + c * y - sn * z - R[i * 3 + 1]); p[2] = R[i * 3 + 2] + w * (pz + sn * y + c * z - R[i * 3 + 2]);
        } else {
          this.carrier(i, jaw, p, 0);
          const a = mode === 'target' ? field?.get(this.opts.landmarkLayer * S + (i % S)) : undefined;
          if (a) for (let d = 0; d < 3; d++) p[d] += a[d] / a[3];
        }
        for (let d = 0; d < 3; d++) r.h0[q * 3 + d] += r.c[j] * p[d];
      }
    this.rimJaw = jaw;
  }

  /** Rest position of node `id` carried rigidly by the jaw if it lies below the mouth line. */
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

  private Fp?: Float64Array;

  stepState(): StepState {
    const h = this.opts.h;
    const xt = new Float64Array(this.x.length);
    if (Number.isFinite(h)) for (let i = 0; i < xt.length; i++) xt[i] = this.x[i] + h * this.v[i];
    const c = this.collisionsEnabled ? this.contact : undefined;
    if (c?.wall) teethWallUpdateTags(c.wall, c.jaw, this.x);
    // dynamic frames: nodes within 1 mm of contact too (the set moves during the frame);
    // quasi-static solves: only active contacts (refreshed every 10 iterations), since a
    // stiff H0 entry on a free node slows its convergence (gravity sag: 55 -> 467 iterations)
    const band = Number.isFinite(h) ? 0.001 : 0;
    const pre = c && this.opts.contactH0 ? contactPreconditioner(c, this.x, this.opts.contactH0, band, this.opts.contactH0Dir, Number.isFinite(h) ? this.opts.contactH0LipBand : band) : undefined;
    return {
      h, xt, gravity: this.opts.gravity, att: this.att, fixed: this.opts.boneMode === 'hard' ? this.fixed : undefined,
      contact: c, contactPre: pre, bend: this.bend,
      visc: this.opts.viscosity && Number.isFinite(h) ? { c: this.opts.viscosity / h, Fp: allDefGrads(this.model, this.x, (this.Fp ??= new Float64Array(this.model.nt * 9))) } : undefined,
      // long (quasi-static) solves refresh it every 10 iterations
      contactStepFilter: !!c && !Number.isFinite(h),
      contactPreAt: pre && !Number.isFinite(h) ? (x) => contactPreconditioner(c!, x, this.opts.contactH0, band, this.opts.contactH0Dir) : undefined,
    };
  }

  /** Advance one frame (backward Euler) or solve the quasi-static equilibrium. */
  step(): SolveResult {
    const st = this.stepState();
    const xPrev = this.x.slice();
    const o = { maxIters: Math.max(this.opts.maxIters, this.leastIters), gradTol: this.opts.gradTol };
    const solve = (s: StepState, oo: typeof o) =>
      this.opts.solver === 'newton'
        ? solveNewton(this.model, s, this.x, { ...oo, project: false, precond: 'laplacian' }, this.cache)
        : solveLbfgs(this.model, s, this.x, { ...oo, history: 8, h0: 'mu2lam' }, this.cache);
    // (Newton needs no continuation: its steps are short enough once filtered)
    const res = st.contact && !Number.isFinite(st.h) && this.opts.solver === 'lbfgs' ? this.quasiStaticWithContact(st, o, solve) : solve(st, o);
    if (Number.isFinite(this.opts.h)) for (let i = 0; i < this.x.length; i++) this.v[i] = (this.x[i] - xPrev[i]) / this.opts.h;
    else this.v.fill(0);
    this.time += Number.isFinite(this.opts.h) ? this.opts.h : 0;
    this.last = res;
    return res;
  }

  /**
   * Quasi-static solve with contact, by proximal-point continuation: implicit steps of
   * pseudo time PROX_H with zero velocity, each minimising E(x) + |x - x_k|^2_M / (2 h^2),
   * until a step moves no node more than 0.05 mm; then a plain quasi-static solve from
   * there (with the contact step filter) polishes to gradTol. The fixed points of the
   * proximal map are exactly the equilibria, so the answer is unchanged; the mass term
   * and the contact step filter keep lips from passing through each other in the large
   * early steps. L-BFGS polishes slowly with contacts active (see decision log section
   * 18); solver 'newton' (with the step filter, no continuation) converges in ~100 iterations. In the app's static mode
   * (20 iterations per frame) every frame is one proximal step.
   */
  private quasiStaticWithContact(st: StepState, o: { maxIters: number; gradTol: number }, solve: (s: StepState, o: { maxIters: number; gradTol: number }) => SolveResult): SolveResult {
    const t0 = performance.now();
    let iters = 0;
    for (let k = 0; k < 200 && iters < o.maxIters; k++) {
      const xk = this.x.slice();
      const c = this.contact!;
      const sp: StepState = { ...st, h: PROX_H, xt: xk, contactPre: this.opts.contactH0 ? contactPreconditioner(c, xk, this.opts.contactH0, 0.001, this.opts.contactH0Dir) : undefined, contactPreAt: undefined, contactStepFilter: true };
      const r = solve(sp, { maxIters: Math.min(20, o.maxIters - iters), gradTol: o.gradTol });
      iters += r.iters;
      let mv = 0;
      for (let i = 0; i < xk.length; i++) mv = Math.max(mv, Math.abs(this.x[i] - xk[i]));
      if (mv < 5e-5) break;
    }
    const r = solve(st, { maxIters: Math.max(1, o.maxIters - iters), gradTol: o.gradTol });
    return { ...r, iters: iters + r.iters, computeMs: performance.now() - t0 };
  }

  /** jaw angle of the last pose set (for the warm start) */
  private poseJaw = 0;
  /** solve at least this many iterations per step, for poses that settle slowly (muscleDrive.ts) */
  leastIters = 0;

  /**
   * Rotate the current positions of the tissue below the mouth line (and in front of the
   * condyle) by d about the jaw axis, fading in over 4 mm under the mouth line (same region
   * as the landmark carrier). Only an initial guess: the solve then finds the true state.
   */
  private warmStartJaw(d: number): void {
    const r = this.mesh.rest, x = this.x, [, py, pz] = this.mesh.jawPivot, my = this.mesh.mouthCenter[1] - 0.001;
    const c = Math.cos(d), s = Math.sin(d);
    for (let i = 0; i < this.mesh.nNodes; i++) {
      const w = Math.min(1, (my - r[i * 3 + 1]) / 0.004);
      if (w <= 0 || r[i * 3 + 2] <= pz) continue;
      const y = x[i * 3 + 1] - py, z = x[i * 3 + 2] - pz;
      x[i * 3 + 1] += w * (py + c * y - s * z - x[i * 3 + 1]);
      x[i * 3 + 2] += w * (pz + s * y + c * z - x[i * 3 + 2]);
    }
  }

  reset(): void {
    this.poseJaw = 0;
    this.x.set(this.stressFree);
    this.v.fill(0);
    this.time = 0;
    this.contact?.wall?.tag.fill(0);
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
