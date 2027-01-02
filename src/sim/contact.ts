// Collisions: lips against lips, and lip tissue against the teeth and the
// alveolar bone (rigid; upper teeth with the skull, lower teeth with the jaw).
//
// Each contact is a one-sided quadratic penalty on the unsigned distance d from
// a tissue node to every triangle of the other surface within its threshold t:
//   E = sum over those triangles of 1/2 k (t - d)^2,      d = |x - c|
// c = closest point on the triangle. Each term is C1 (no inside/outside test, so
// no jumps at patch borders; summing instead of taking the nearest triangle
// avoids gradient jumps at creases). The gradient is exact by the envelope
// theorem: dd/dx = u, dd/dv_i = -b_i u with u = (x - c)/d and b the barycentrics.
// The penalty keeps surfaces ~t apart; it can only be crossed by a step larger
// than t, which quasi-static solves prevent with contactStepBound.
// Thresholds t are per node and below the rest distance (0.8 x), so the rest
// shape carries no contact force: the canonical lips are parted, and lip
// tissue may already lie close to the teeth at rest.
// Penalties need no continuous collision detection; the price is a small
// overlap of the margin ~ force / k. Decision log section 18.

import type { FaceMesh } from './faceMesh';
import { INNER_LIP_LOWER, INNER_LIP_UPPER } from './landmarks';
import type { SkullBone, SkullGeometry } from './skull';
import { buildTeethWall, teethWallColumns, teethWallEnergy, teethWallHessVec, type TeethWall } from './teethWall';

export interface ContactOptions {
  /** penalty stiffness per node (N/m) */
  k: number;
  /** clearance kept between surfaces (m) */
  margin: number;
  lips: boolean;
  teeth: boolean;
  /** one-sided front faces of the upper and lower front teeth for the lips (teethWall.ts, decision log 30) */
  teethWall?: boolean;
  /**
   * crown-triangle contact for the nodes the wall covers (decision log 35): true (default)
   * = both; false = the wall's nodes meet only the smooth wall, not the thin crown shells
   */
  crownsForWallNodes?: boolean;
}

export const DEFAULT_CONTACT: ContactOptions = { k: 2e4, margin: 0.0005, lips: true, teeth: true, teethWall: true };

/** A triangle set: vertices either simulation nodes (lips) or fixed points of a rigid bone. */
interface Surface {
  tris: Uint32Array;
  /** lips: triangle grid of the current positions (rebuilt per evaluation) */
  dyn?: { grid: Map<number, number[]>; cell: number; slack: number };
  /** lips: the surface's vertices and their positions at the last broad-phase refresh */
  verts?: Uint32Array;
  x0?: Float64Array;
  /** query stamps (dedupes candidate triangles) */
  stamp?: Uint32Array;
  /** rigid bone surfaces: vertex positions (bone frame) and a triangle grid */
  rigid?: { body: SkullBone; pos: Float64Array; grid: Map<number, number[]>; cell: number };
}

/** nodes tested against one surface, with a threshold each */
interface Pairing {
  nodes: Uint32Array;
  t: Float64Array;
  surf: Surface;
}

export interface Contact {
  k: number;
  margin: number;
  pairings: Pairing[];
  /** current jaw rotation (rad, + opens) about jawPivot; set by FaceSim.setPose */
  jaw: number;
  jawPivot: [number, number, number];
  /** all nodes that take part (pairing nodes and lip-surface vertices) */
  allNodes: Uint32Array;
  /** broad phase, one per pairing (see prepare) */
  broad?: Broad[];
  /** solid front face of the upper front teeth (lower lip only) */
  wall?: TeethWall;
}

/**
 * Broad phase per pairing: each node's distance at its own snapshot (position x0, jaw0;
 * Infinity = beyond t + BROAD_PAD) and the resulting flag cand = "may be within t + band".
 */
interface Broad {
  x0: Float64Array; jaw0: Float64Array; dist: Float64Array; cand: Uint8Array;
  /** lip-surface motion at snapshot time */
  sm0: Float64Array;
  /** nearest hit found by this evaluation's broad phase (radius t + BROAD_PAD), reused by narrow() */
  hit: (Hit | undefined)[]; fresh: Uint8Array;
}
const BROAD_PAD = 0.0015;
const LIP_CELL = 0.002;
/** contactPreconditioner looks this far beyond t; the broad phase keeps it as candidates */
const PRE_BAND = 0.001;

// ---------------------------------------------------------------- geometry
const BC: [number, number, number] = [0, 0, 0];
function setBC(u: number, v: number, w: number): [number, number, number] {
  BC[0] = u; BC[1] = v; BC[2] = w;
  return BC;
}
/** closest point on triangle abc to p: barycentrics in BC (Ericson, Real-Time Collision Detection 5.1.5) */
function closestBary(p: number[], a: number[], b: number[], c: number[]): [number, number, number] {
  const abx = b[0] - a[0], aby = b[1] - a[1], abz = b[2] - a[2], acx = c[0] - a[0], acy = c[1] - a[1], acz = c[2] - a[2];
  const apx = p[0] - a[0], apy = p[1] - a[1], apz = p[2] - a[2];
  const d1 = abx * apx + aby * apy + abz * apz, d2 = acx * apx + acy * apy + acz * apz;
  if (d1 <= 0 && d2 <= 0) return setBC(1, 0, 0);
  const bpx = p[0] - b[0], bpy = p[1] - b[1], bpz = p[2] - b[2];
  const d3 = abx * bpx + aby * bpy + abz * bpz, d4 = acx * bpx + acy * bpy + acz * bpz;
  if (d3 >= 0 && d4 <= d3) return setBC(0, 1, 0);
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) { const v = d1 / (d1 - d3); return setBC(1 - v, v, 0); }
  const cpx = p[0] - c[0], cpy = p[1] - c[1], cpz = p[2] - c[2];
  const d5 = abx * cpx + aby * cpy + abz * cpz, d6 = acx * cpx + acy * cpy + acz * cpz;
  if (d6 >= 0 && d5 <= d6) return setBC(0, 0, 1);
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) { const w = d2 / (d2 - d6); return setBC(1 - w, 0, w); }
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { const w = (d4 - d3) / (d4 - d3 + (d5 - d6)); return setBC(0, 1 - w, w); }
  const den = 1 / (va + vb + vc);
  const v = vb * den, w = vc * den;
  return setBC(1 - v - w, v, w);
}

const gkey = (i: number, j: number, k: number) => ((i + 512) * 1024 + (j + 512)) * 1024 + (k + 512);

/** world -> bone frame (inverse jaw rotation) */
function toBody(c: Contact, body: SkullBone, p: number[]): void {
  if (body === 'skull' || c.jaw === 0) return;
  const [, py, pz] = c.jawPivot, cs = Math.cos(c.jaw), sn = Math.sin(c.jaw);
  const y = p[1] - py, z = p[2] - pz;
  p[1] = py + cs * y + sn * z;
  p[2] = pz - sn * y + cs * z;
}
/** bone frame -> world for a direction */
function dirToWorld(c: Contact, body: SkullBone, u: number[]): void {
  if (body === 'skull' || c.jaw === 0) return;
  const cs = Math.cos(c.jaw), sn = Math.sin(c.jaw);
  const y = u[1], z = u[2];
  u[1] = cs * y - sn * z;
  u[2] = sn * y + cs * z;
}

export interface Hit {
  d: number;
  /** unit direction from the closest point to the node (world frame) */
  u: [number, number, number];
  b: [number, number, number];
  /** triangle vertex ids (simulation nodes; for rigid surfaces, ids into rigid.pos) */
  t: [number, number, number];
}

const P = [0, 0, 0], A = [0, 0, 0], B = [0, 0, 0], C = [0, 0, 0];
const candBuf: number[] = [];
let stampCounter = 0;
/** nearest-triangle query counters (benchmarks only) */
export const nearestStats = { calls: 0, cand: 0, brute: 0, rigid: 0 };
/** Nearest triangle of s to node i within distance r (triangles containing i are skipped). */
/** visit (optional): called with every triangle within r (u in the world frame) */
function nearest(c: Contact, s: Surface, x: ArrayLike<number>, i: number, r: number, visit?: (h: Hit) => void): Hit | undefined {
  P[0] = x[i * 3]; P[1] = x[i * 3 + 1]; P[2] = x[i * 3 + 2];
  const rig = s.rigid;
  let nCand: number;
  const gr = rig ?? s.dyn;
  if (rig) toBody(c, rig.body, P);
  // a lip grid is built at the surface snapshot; vertices have since moved by <= slack
  const reach = r + (s.dyn?.slack ?? 0) + 1e-9;
  if (gr && reach <= 4 * gr.cell) {
    candBuf.length = 0;
    // each triangle once (it is registered in every cell its box touches)
    const nt = s.tris.length / 3;
    if (!s.stamp || s.stamp.length < nt) s.stamp = new Uint32Array(nt);
    const stamp = s.stamp, stampNo = ++stampCounter;
    // triangles are registered in every cell their box touches, so the cells that meet the
    // cube of half width reach around P hold every triangle within r
    const i0 = Math.floor((P[0] - reach) / gr.cell), i1 = Math.floor((P[0] + reach) / gr.cell);
    const j0 = Math.floor((P[1] - reach) / gr.cell), j1 = Math.floor((P[1] + reach) / gr.cell);
    const k0 = Math.floor((P[2] - reach) / gr.cell), k1 = Math.floor((P[2] + reach) / gr.cell);
    for (let a = i0; a <= i1; a++) for (let b = j0; b <= j1; b++) for (let d = k0; d <= k1; d++) {
      const cell = gr.grid.get(gkey(a, b, d));
      if (cell) for (const f of cell) if (stamp[f] !== stampNo) { stamp[f] = stampNo; candBuf.push(f); }
    }
    const over = gr.grid.get(-1);
    if (over) for (const f of over) if (stamp[f] !== stampNo) { stamp[f] = stampNo; candBuf.push(f); }
    nCand = candBuf.length;
  } else nCand = -1;
  const all = nCand < 0;
  nearestStats.calls++;
  if (rig) nearestStats.rigid++;
  if (all) nearestStats.brute++;
  else nearestStats.cand += nCand;
  if (all) nCand = s.tris.length / 3;
  const pos = rig ? rig.pos : x;
  let best: Hit | undefined, bd = r * r;
  for (let q0 = 0; q0 < nCand; q0++) {
    const f = all ? q0 : candBuf[q0];
    const ta = s.tris[f * 3], tb = s.tris[f * 3 + 1], tc = s.tris[f * 3 + 2];
    if (!rig && (ta === i || tb === i || tc === i)) continue;
    for (let q = 0; q < 3; q++) { A[q] = pos[ta * 3 + q]; B[q] = pos[tb * 3 + q]; C[q] = pos[tc * 3 + q]; }
    // reject: farther from A than r + the longest edge from A
    const r0 = (P[0] - A[0]) ** 2 + (P[1] - A[1]) ** 2 + (P[2] - A[2]) ** 2;
    const eb = (B[0] - A[0]) ** 2 + (B[1] - A[1]) ** 2 + (B[2] - A[2]) ** 2, ec = (C[0] - A[0]) ** 2 + (C[1] - A[1]) ** 2 + (C[2] - A[2]) ** 2;
    const rr = r + Math.sqrt(Math.max(eb, ec));
    if (r0 > rr * rr) continue;
    const bc = closestBary(P, A, B, C);
    const dx = P[0] - (bc[0] * A[0] + bc[1] * B[0] + bc[2] * C[0]);
    const dy = P[1] - (bc[0] * A[1] + bc[1] * B[1] + bc[2] * C[1]);
    const dz = P[2] - (bc[0] * A[2] + bc[1] * B[2] + bc[2] * C[2]);
    const d2 = dx * dx + dy * dy + dz * dz;
    if (visit && d2 < r * r && d2 >= 1e-24) {
      const d = Math.sqrt(d2);
      const h: Hit = { d, u: [dx / d, dy / d, dz / d], b: [bc[0], bc[1], bc[2]], t: [ta, tb, tc] };
      if (rig) dirToWorld(c, rig.body, h.u);
      visit(h);
    }
    if (d2 >= bd || d2 < 1e-24) continue;
    bd = d2;
    const d = Math.sqrt(d2);
    best = { d, u: [dx / d, dy / d, dz / d], b: [bc[0], bc[1], bc[2]], t: [ta, tb, tc] };
  }
  if (best && rig) dirToWorld(c, rig.body, best.u);
  return best;
}

/**
 * Is node v on the inner side of the hit bone triangle? (BodyParts3D meshes are closed
 * with outward winding: positive signed volumes.) Used for reporting and node selection
 * only; the energy uses the unsigned distance.
 */
function insideRigid(c: Contact, s: Surface, x: ArrayLike<number>, v: number, hit: Hit): boolean {
  const r = s.rigid!, q = [x[v * 3], x[v * 3 + 1], x[v * 3 + 2]];
  toBody(c, r.body, q);
  const [ia, ib, ic] = hit.t.map((t) => t * 3), p = r.pos;
  const e1 = [p[ib] - p[ia], p[ib + 1] - p[ia + 1], p[ib + 2] - p[ia + 2]], e2 = [p[ic] - p[ia], p[ic + 1] - p[ia + 1], p[ic + 2] - p[ia + 2]];
  const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
  return (q[0] - p[ia]) * n[0] + (q[1] - p[ia + 1]) * n[1] + (q[2] - p[ia + 2]) * n[2] < 0;
}

/** odd number of crossings of a +z ray (forward, out of the face) with the bone surface
 * (the kept bone patch is not closed, so this is a heuristic: used with insideRigid) */
function rayParity(c: Contact, s: Surface, x: ArrayLike<number>, v: number): boolean {
  const r = s.rigid!, q = [x[v * 3], x[v * 3 + 1], x[v * 3 + 2]], p = r.pos;
  toBody(c, r.body, q);
  let n = 0;
  for (let f = 0; f < s.tris.length; f += 3) {
    const a = s.tris[f] * 3, b = s.tris[f + 1] * 3, cc = s.tris[f + 2] * 3;
    // 2D point-in-triangle in the xy plane, then the hit must lie in front (+z)
    const d1 = (q[0] - p[b]) * (p[a + 1] - p[b + 1]) - (p[a] - p[b]) * (q[1] - p[b + 1]);
    const d2 = (q[0] - p[cc]) * (p[b + 1] - p[cc + 1]) - (p[b] - p[cc]) * (q[1] - p[cc + 1]);
    const d3 = (q[0] - p[a]) * (p[cc + 1] - p[a + 1]) - (p[cc] - p[a]) * (q[1] - p[a + 1]);
    if ((d1 < 0 || d2 < 0 || d3 < 0) && (d1 > 0 || d2 > 0 || d3 > 0)) continue;
    const den = d1 + d2 + d3;
    if (den === 0) continue;
    const z = (d2 * p[a + 2] + d3 * p[b + 2] + d1 * p[cc + 2]) / den;
    if (z > q[2]) n++;
  }
  return (n & 1) === 1;
}

// ---------------------------------------------------------------- energy
/** Contact energy; if g is given, adds the gradient. Returns energy (J). */
export function contactEnergy(c: Contact, x: ArrayLike<number>, g?: Float64Array): number {
  let E = 0;
  prepare(c, x);
  c.pairings.forEach((pr, p) => {
    for (let a = 0; a < pr.nodes.length; a++) {
      const t = pr.t[a];
      if (!mayTouch(c, p, a)) continue;
      const near = c.broad![p];
      if (near.fresh[a] && !(near.hit[a] && near.hit[a]!.d < t)) continue;
      const i = pr.nodes[a] * 3, rigid = !!pr.surf.rigid;
      // sum over every triangle within t (not only the nearest): each term is C1, so the
      // sum is too; a min over triangles has gradient jumps where the nearest triangle
      // switches (creases), on which L-BFGS stalls (decision log section 18)
      nearest(c, pr.surf, x, pr.nodes[a], t, (hit) => {
        const pen = t - hit.d;
        E += 0.5 * c.k * pen * pen;
        if (!g) return;
        const f = c.k * pen;
        for (let q = 0; q < 3; q++) {
          g[i + q] -= f * hit.u[q];
          if (!rigid) for (let r = 0; r < 3; r++) g[hit.t[r] * 3 + q] += f * hit.b[r] * hit.u[q];
        }
      });
    }
  });
  if (c.wall) E += teethWallEnergy(c.wall, c.jaw, x, g);
  return E;
}

/**
 * Every node-triangle pair within its threshold + band (band <= 1 mm), for solvers that treat contacts one by one
 * (XPBD, vertex block descent; benchmarks only). t = the pair's threshold. The teeth wall is not included.
 */
export function contactHits(c: Contact, x: ArrayLike<number>, band: number, visit: (node: number, t: number, rigid: boolean, hit: Hit) => void): void {
  prepare(c, x, band);
  c.pairings.forEach((pr, p) => {
    for (let a = 0; a < pr.nodes.length; a++)
      if (mayTouch(c, p, a)) nearest(c, pr.surf, x, pr.nodes[a], pr.t[a] + band, (hit) => visit(pr.nodes[a], pr.t[a], !!pr.surf.rigid, hit));
  });
}

/** Hessian-vector product of the contact term (Gauss-Newton: k J^T J per pair, J = dd/dx). */
export function contactHessVec(c: Contact, x: ArrayLike<number>, v: ArrayLike<number>, y: Float64Array): void {
  prepare(c, x);
  c.pairings.forEach((pr, p) => {
    for (let a = 0; a < pr.nodes.length; a++) {
      const t = pr.t[a];
      if (!mayTouch(c, p, a) || !narrow(c, p, a, x, t)) continue;
      nearest(c, pr.surf, x, pr.nodes[a], t, (hit) => {
        const ids = pr.surf.rigid ? [pr.nodes[a]] : [pr.nodes[a], ...hit.t];
        const w = pr.surf.rigid ? [1] : [1, -hit.b[0], -hit.b[1], -hit.b[2]];
        let jv = 0;
        ids.forEach((id, r) => { for (let q = 0; q < 3; q++) jv += w[r] * hit.u[q] * v[id * 3 + q]; });
        ids.forEach((id, r) => { for (let q = 0; q < 3; q++) y[id * 3 + q] += c.k * jv * w[r] * hit.u[q]; });
      });
    }
  });
  if (c.wall) teethWallHessVec(c.wall, c.jaw, x, v, y);
}

/**
 * Largest step fraction alpha <= 1 along p (per-node displacement direction) for which
 * no contact node can reach the other surface: a node at distance d from it, moving
 * |p_i| while the surface's vertices move at most |p|max, keeps a positive distance if
 * alpha (|p_i| + |p|max) < d (conservative advancement, as the CCD step filter of
 * IPC, Li et al. 2020, but with distance bounds instead of exact time of impact).
 * Quasi-static solves use it: their first steps are large enough to carry the lips
 * through each other in one iteration, after which the penalty holds them crossed.
 */
export function contactStepBound(c: Contact, x: ArrayLike<number>, p: ArrayLike<number>): number {
  prepare(c, x);
  let alpha = 1;
  const R = 0.003;
  const pn = (v: number) => Math.hypot(p[v * 3], p[v * 3 + 1], p[v * 3 + 2]);
  for (const pr of c.pairings) {
    // beyond R: any surface vertex may approach by at most the largest surface step
    let ds = 0;
    if (pr.surf.verts) for (const v of pr.surf.verts) ds = Math.max(ds, pn(v));
    for (let a = 0; a < pr.nodes.length; a++) {
      if (pr.t[a] <= 0) continue;
      const v = pr.nodes[a], pv = pn(v);
      if (pv + ds === 0) continue;
      alpha = Math.min(alpha, (0.9 * R) / (pv + ds));
      // within R: per triangle, its own vertices' steps (rigid bones do not move in a solve)
      nearest(c, pr.surf, x, v, R, (h) => {
        const m = pv + (pr.surf.rigid ? 0 : Math.max(pn(h.t[0]), pn(h.t[1]), pn(h.t[2])));
        if (m > 0) alpha = Math.min(alpha, (0.9 * h.d) / m);
      });
    }
  }
  return alpha;
}

/**
 * Smallest distance between the lips and between tissue and bone (m), measured
 * against the surfaces; the number of active contacts; and the number of nodes
 * closer than 0.05 mm to the other surface (touching or crossing; with the penalty
 * on this should be 0, since thresholds keep surfaces ~t apart).
 */
export function contactReport(c: Contact, x: ArrayLike<number>): { lipMin: number; boneMin: number; active: number; touching: number } {
  let lipMin = Infinity, boneMin = Infinity, active = 0, touching = 0;
  prepare(c, x);
  for (const pr of c.pairings)
    for (let a = 0; a < pr.nodes.length; a++) {
      const hit = nearest(c, pr.surf, x, pr.nodes[a], 0.003);
      if (!hit) continue;
      if (hit.d < pr.t[a]) active++;
      if (hit.d < 5e-5) touching++;
      if (pr.surf.rigid) boneMin = Math.min(boneMin, hit.d); else lipMin = Math.min(lipMin, hit.d);
    }
  return { lipMin, boneMin, active, touching };
}

/**
 * Nodes in (or within `band` of) contact at x, for the L-BFGS initial Hessian
 * (stiffness k * scale on each: along the contact normal only ('normal', default) or
 * in all directions ('iso', before decision log 30)); key names the set. The solver adds it
 * to the Laplacian H0 as a low-rank (Woodbury) update, so no refactorisation.
 * lipBand replaces band for lip against lip: a stiff entry on lips that are near but not
 * touching resists their parting, and six iterations a frame do not undo that (the lips
 * stayed shut for up to 23 frames after an M; decision log 44).
 */
export function contactPreconditioner(c: Contact, x: ArrayLike<number>, scale: number, band = PRE_BAND, dir: 'normal' | 'iso' = 'normal', lipBand = band): ContactPre {
  const need = new Set<number>();
  // 'normal': one column per contact, k J J^T with J = the gradient of the distance
  // (u on the node, -b_i u on a lip triangle's vertices; rigid bones have none)
  const start = [0], cn: number[] = [], cw: number[] = [], cd: number[] = [];
  prepare(c, x, band);
  c.pairings.forEach((pr, p) => {
    const within = pr.surf.rigid ? band : lipBand;
    for (let a = 0; a < pr.nodes.length; a++) {
      if (!mayTouch(c, p, a)) continue;
      const hit = narrow(c, p, a, x, pr.t[a] + within);
      if (!hit || hit.d >= pr.t[a] + within) continue;
      need.add(pr.nodes[a]);
      if (!pr.surf.rigid) for (const v of hit.t) need.add(v);
      if (dir !== 'normal') continue;
      cn.push(pr.nodes[a]); cw.push(1);
      if (!pr.surf.rigid) for (let r = 0; r < 3; r++) if (hit.b[r] > 1e-6) { cn.push(hit.t[r]); cw.push(-hit.b[r]); }
      start.push(cn.length);
      cd.push(hit.u[0], hit.u[1], hit.u[2]);
    }
  });
  if (c.wall)
    teethWallColumns(c.wall, c.jaw, x, band, (v, u) => {
      need.add(v);
      if (dir !== 'normal') return;
      cn.push(v); cw.push(1); start.push(cn.length); cd.push(u[0], u[1], u[2]);
    });
  const nodes = Uint32Array.from([...need].sort((p, q) => p - q));
  let h = 0;
  for (const v of nodes) h = (h * 31 + v + 1) % 1e9;
  if (dir === 'normal')
    // the key names the node set only (normals turn a little every frame)
    return { nodes, k: c.k * scale, key: `n${scale}:${nodes.length}:${h}`, cols: { start: Int32Array.from(start), node: Uint32Array.from(cn), w: Float64Array.from(cw), dir: Float64Array.from(cd) } };
  return { nodes, k: c.k * scale, key: `${scale}:${nodes.length}:${h}` };
}

/**
 * Contact stiffness for the L-BFGS initial Hessian. Without cols: k I on each of nodes.
 * With cols: k J_c J_c^T per contact c, J_c = dir_c (x) sum_e w_e e_{node_e} for e in
 * start[c]..start[c+1] (the Gauss-Newton Hessian of the penalty on the nearest triangle).
 */
export interface ContactPre {
  nodes: Uint32Array;
  cols?: { start: Int32Array; node: Uint32Array; w: Float64Array; dir: Float64Array };
  k: number;
  key: string;
}

// ---------------------------------------------------------------- build
function rigidSurface(skull: SkullGeometry, body: SkullBone, keep: (x: number, y: number, z: number) => boolean): Surface | undefined {
  const pos: number[] = [], tris: number[] = [];
  for (const part of skull.parts.filter((p) => p.bone === body)) {
    const base = pos.length / 3;
    for (let i = 0; i < part.positions.length; i++) pos.push(part.positions[i]);
    for (let f = 0; f < part.indices.length; f += 3) {
      const t = [part.indices[f], part.indices[f + 1], part.indices[f + 2]];
      if (t.every((v) => !keep(part.positions[v * 3], part.positions[v * 3 + 1], part.positions[v * 3 + 2]))) continue;
      tris.push(base + t[0], base + t[1], base + t[2]);
    }
  }
  if (!tris.length) return undefined;
  const cell = 0.002; // teeth are finely meshed: small cells keep candidate lists short
  return { tris: Uint32Array.from(tris), rigid: { body, pos: Float64Array.from(pos), grid: triGrid(Uint32Array.from(tris), pos, cell), cell } };
}

/** register every triangle in each grid cell its bounding box touches */
function triGrid(tris: Uint32Array, pos: ArrayLike<number>, cell: number): Map<number, number[]> {
  const grid = new Map<number, number[]>();
  for (let f = 0; f < tris.length / 3; f++) {
    let lx = Infinity, ly = Infinity, lz = Infinity, hx = -Infinity, hy = -Infinity, hz = -Infinity;
    for (let r = 0; r < 3; r++) {
      const v = tris[f * 3 + r] * 3;
      lx = Math.min(lx, pos[v]); ly = Math.min(ly, pos[v + 1]); lz = Math.min(lz, pos[v + 2]);
      hx = Math.max(hx, pos[v]); hy = Math.max(hy, pos[v + 1]); hz = Math.max(hz, pos[v + 2]);
    }
    if ((Math.floor(hx / cell) - Math.floor(lx / cell) + 1) * (Math.floor(hy / cell) - Math.floor(ly / cell) + 1) * (Math.floor(hz / cell) - Math.floor(lz / cell) + 1) > 512 || !Number.isFinite(lx + ly + lz + hx + hy + hz)) {
      // a huge (badly deformed trial) triangle: kept in an overflow list every query scans
      let l = grid.get(-1);
      if (!l) grid.set(-1, (l = []));
      l.push(f);
      continue;
    }
    for (let i = Math.floor(lx / cell); i <= Math.floor(hx / cell); i++)
      for (let j = Math.floor(ly / cell); j <= Math.floor(hy / cell); j++)
        for (let k = Math.floor(lz / cell); k <= Math.floor(hz / cell); k++) {
          const key = gkey(i, j, k);
          let l = grid.get(key);
          if (!l) grid.set(key, (l = []));
          l.push(f);
        }
  }
  return grid;
}

/**
 * Per evaluation: the broad phase (lip triangle grids are rebuilt only when a lip
 * surface has moved BROAD_PAD / 2 since its snapshot; queries widen by that motion).
 * A node is a candidate unless a lower bound of its distance exceeds t + band
 * (band = 0 for the energy; contactPreconditioner looks a little further):
 *   bound = d(snapshot) - |x - x0| - (surface motion since the snapshot),
 * with surface motion bounded by the largest displacement of any lip-surface vertex
 * since the surface snapshot, now plus at the node's snapshot (lips), or
 * |jaw - jaw0| x (distance to the hinge + 1 cm) for the jaw (skull: 0). Skipping
 * non-candidates is exact. A node's snapshot is retaken when its bound fails, so each
 * evaluation queries only nodes that moved about BROAD_PAD or are near a surface.
 */
function prepare(c: Contact, x: ArrayLike<number>, band = 0): void {
  const P = c.jawPivot;
  if (!c.broad || c.broad[0]?.x0.length !== c.pairings[0]?.nodes.length * 3)
    c.broad = c.pairings.map((pr) => ({ x0: new Float64Array(pr.nodes.length * 3), jaw0: new Float64Array(pr.nodes.length), dist: new Float64Array(pr.nodes.length).fill(-Infinity), cand: new Uint8Array(pr.nodes.length), sm0: new Float64Array(pr.nodes.length), hit: [], fresh: new Uint8Array(pr.nodes.length) }));
  c.pairings.forEach((pr, p) => {
    const b = c.broad![p];
    let surfMoved = 0;
    if (!pr.surf.rigid) {
      // lips: the surface snapshot is the whole lip at the last full refresh
      const sv = pr.surf.verts!, s0 = pr.surf.x0!;
      for (let q = 0; q < sv.length; q++) {
        const v = sv[q];
        const dx = x[v * 3] - s0[q * 3], dy = x[v * 3 + 1] - s0[q * 3 + 1], dz = x[v * 3 + 2] - s0[q * 3 + 2];
        surfMoved = Math.max(surfMoved, dx * dx + dy * dy + dz * dz);
      }
      surfMoved = Math.sqrt(surfMoved);
      if (surfMoved > BROAD_PAD / 2 || !pr.surf.dyn) {
        for (let q = 0; q < sv.length; q++) for (let k = 0; k < 3; k++) s0[q * 3 + k] = x[sv[q] * 3 + k];
        pr.surf.dyn = { grid: triGrid(pr.surf.tris, x, LIP_CELL), cell: LIP_CELL, slack: 0 };
        b.dist.fill(-Infinity); // every node re-queries against the new surface snapshot
        surfMoved = 0;
      }
      pr.surf.dyn!.slack = surfMoved;
    }
    const jawBody = pr.surf.rigid?.body === 'jaw';
    b.fresh.fill(0);
    for (let a = 0; a < pr.nodes.length; a++) {
      const t = pr.t[a];
      if (t <= 0) { b.cand[a] = 0; continue; }
      const v = pr.nodes[a];
      const dx = x[v * 3] - b.x0[a * 3], dy = x[v * 3 + 1] - b.x0[a * 3 + 1], dz = x[v * 3 + 2] - b.x0[a * 3 + 2];
      // surface motion since this node's snapshot <= motion since the surface snapshot, now and then
      let motion = Math.sqrt(dx * dx + dy * dy + dz * dz) + surfMoved + b.sm0[a];
      if (jawBody) motion += Math.abs(c.jaw - b.jaw0[a]) * (Math.hypot(x[v * 3 + 1] - P[1], x[v * 3 + 2] - P[2]) + 0.01);
      if (b.dist[a] - motion > t + band) { b.cand[a] = 0; continue; }
      if (b.dist[a] === -Infinity || motion > 0) {
        // retake this node's snapshot
        // the surface can be no farther than it was plus the motion since: search only that far
        const r = Math.min(t + BROAD_PAD, b.hit[a] && b.dist[a] >= 0 ? (b.dist[a] + motion) * (1 + 1e-9) + 1e-9 : Infinity);
        const hit = nearest(c, pr.surf, x, v, r);
        b.dist[a] = hit ? hit.d : t + BROAD_PAD;
        b.hit[a] = hit; b.fresh[a] = 1;
        b.x0[a * 3] = x[v * 3]; b.x0[a * 3 + 1] = x[v * 3 + 1]; b.x0[a * 3 + 2] = x[v * 3 + 2];
        b.jaw0[a] = c.jaw;
        b.sm0[a] = surfMoved;
        b.cand[a] = b.dist[a] <= t + band ? 1 : 0;
      } else b.cand[a] = 1;
    }
  });
}
/** nearest hit within r (<= t + BROAD_PAD) for a candidate, at the x prepare() was called with */
function narrow(c: Contact, p: number, a: number, x: ArrayLike<number>, r: number): Hit | undefined {
  const b = c.broad![p];
  if (b.fresh[a]) { const h = b.hit[a]; return h && h.d < r ? h : undefined; }
  return nearest(c, c.pairings[p].surf, x, c.pairings[p].nodes[a], r);
}
/** true if node a of pairing p may be within t + band (band of the last prepare) */
function mayTouch(c: Contact, p: number, a: number): boolean {
  return c.broad![p].cand[a] === 1;
}

/** Upper (0) and lower (1) lip surfaces of the MediaPipe-topology mesh. */
function lipSurfaces(mesh: FaceMesh): [Surface, Surface] {
  const R = mesh.rest, S = mesh.nSurf, L = mesh.layers;
  const rims = [INNER_LIP_UPPER, INNER_LIP_LOWER];
  const dist2 = (i: number, j: number) => (R[i * 3] - R[j * 3]) ** 2 + (R[i * 3 + 1] - R[j * 3 + 1]) ** 2 + (R[i * 3 + 2] - R[j * 3 + 2]) ** 2;
  const rimDist = (v: number, side: number) => Math.sqrt(Math.min(...rims[side].map((r) => dist2(v, r))));
  return [0, 1].map((side) => {
    const rim = rims[side];
    const tris: number[] = [];
    // the cut wall of the mouth slit through the layers
    for (let j = 0; j + 1 < rim.length; j++)
      for (let k = 0; k < L; k++) {
        const q = [k * S + rim[j], k * S + rim[j + 1], (k + 1) * S + rim[j + 1], (k + 1) * S + rim[j]];
        tris.push(q[0], q[1], q[2], q[0], q[2], q[3]);
      }
    // vermilion (skin) and the lip's inner surface (deep layer where it is free),
    // within 10 mm of this rim and nearer to it than to the other rim
    for (let f = 0; f < mesh.skinTris.length; f += 3) {
      const t0 = [mesh.skinTris[f], mesh.skinTris[f + 1], mesh.skinTris[f + 2]];
      if (t0.some((v) => v >= S || rimDist(v, side) > 0.01 || rimDist(v, side) > rimDist(v, 1 - side) + 1e-9)) continue;
      tris.push(...t0);
      if (t0.every((v) => mesh.bone[L * S + v] === 0)) tris.push(...t0.map((v) => L * S + v));
    }
    const verts = Uint32Array.from(new Set(tris));
    return { tris: Uint32Array.from(tris), verts, x0: Float64Array.from(Array.from(verts).flatMap((v) => [R[v * 3], R[v * 3 + 1], R[v * 3 + 2]])) };
  }) as [Surface, Surface];
}

export function buildContact(mesh: FaceMesh, skull: SkullGeometry | undefined, o: ContactOptions = DEFAULT_CONTACT): Contact {
  const R = mesh.rest, S = mesh.nSurf;
  const c: Contact = { k: o.k, margin: o.margin, pairings: [], jaw: 0, jawPivot: mesh.jawPivot, allNodes: new Uint32Array(0) };
  const [, my, mz] = mesh.mouthCenter;
  const nearMouth = (x: number, y: number, z: number, pad = 0) => Math.abs(x) < 0.04 + pad && y > my - 0.045 - pad && y < my + 0.03 + pad && z > mz - 0.04 - pad;
  // corner columns belong to both lips: nodes within 2 mm of a mouth corner are left out
  const corners = INNER_LIP_UPPER.filter((v) => INNER_LIP_LOWER.includes(v));
  const nearCorner = (v: number) => corners.some((cn) => Math.hypot(R[(v % S) * 3] - R[cn * 3], R[(v % S) * 3 + 1] - R[cn * 3 + 1], R[(v % S) * 3 + 2] - R[cn * 3 + 2]) < 0.002);
  const thresholds = (nodes: number[], surf: Surface) =>
    Float64Array.from(nodes.map((v) => {
      if (!surf.rigid && !surf.dyn) surf.dyn = { grid: triGrid(surf.tris, R, LIP_CELL), cell: LIP_CELL, slack: 0 };
      const hit = nearest(c, surf, R, v, o.margin / 0.8);
      return hit ? Math.min(o.margin, 0.8 * hit.d) : o.margin;
    }));
  if (o.lips) {
    const lips = lipSurfaces(mesh);
    for (const side of [0, 1]) {
      const nodes = [...new Set(lips[side].tris)].filter((v) => mesh.bone[v] === 0 && !nearCorner(v)).sort((p, q) => p - q);
      c.pairings.push({ nodes: Uint32Array.from(nodes), t: thresholds(nodes, lips[1 - side]), surf: lips[1 - side] });
    }
  }
  if (o.teeth && o.teethWall && skull) c.wall = buildTeethWall(mesh, skull, o.k, o.margin);
  if (o.teeth && skull) {
    const tissue: number[] = [];
    const skip = o.crownsForWallNodes === false && c.wall ? new Set(c.wall.nodes) : undefined;
    for (let i = 0; i < mesh.nNodes; i++) if (mesh.bone[i] === 0 && !skip?.has(i) && nearMouth(R[i * 3], R[i * 3 + 1], R[i * 3 + 2])) tissue.push(i);
    for (const body of ['skull', 'jaw'] as SkullBone[]) {
      const surf = rigidSurface(skull, body, (x, y, z) => nearMouth(x, y, z, 0.01));
      if (!surf) continue;
      // tissue that the registered skull already overlaps at rest, or that touches it
      // (deep layer lying on the bone), is left out: an unsigned-distance penalty would
      // hold a node that is inside on the inside
      const nodes = tissue.filter((v) => {
        const hit = nearest(c, surf, R, v, 0.004);
        return !hit || (hit.d > 1e-4 && !(insideRigid(c, surf, R, v, hit) && rayParity(c, surf, R, v)));
      });
      c.pairings.push({ nodes: Uint32Array.from(nodes), t: thresholds(nodes, surf), surf });
    }
  }
  c.allNodes = Uint32Array.from([...new Set([...c.pairings.flatMap((p) => [...p.nodes, ...(p.surf.rigid ? [] : p.surf.tris)]), ...(c.wall?.nodes ?? [])])]);
  return c;
}

