// Solid front faces of the upper and lower front teeth for the lips (decision log 30, 32).
//
// The teeth contact of contact.ts is an unsigned distance to the crown triangles: it
// keeps tissue t away from the surface but cannot tell in front from behind. The crowns
// are thin shells, and the rigid TMJ hinge swings the lower lip back ~10 mm at 12 deg of
// opening, so the lip's inner (deep-layer) nodes get carried behind or into the crowns
// (closing arc of a closed-mouth lip point 1 mm in front of the upper canine passes 4 mm
// behind its front face at cusp height). A node behind a crown is then held there by the
// unsigned penalty: after a word the lower lip stayed hooked behind the teeth, low at the
// sides and the mouth open (john, Dec 10).
//
// Each wall acts only on lip tissue nodes that lie in front of the front teeth at rest.
// Two shapes, blended in x (decision log 32):
//  - middle (|x| < 6 mm, fading to the sides by 10 mm; the central incisors): a solid
//    block. A node inside it (behind the front face zf(x) + m AND on the crown side of the
//    cusp line yc(x)) pays e = d^2, d = softmin(zf + m - z, BOTTOM_BIAS (side (y - yc) + m)),
//    so it leaves by the nearer exit, front or past the biting edge. The lower lip can thus
//    tuck under the upper incisor edge for F/V (the PR 26 ramp pushed it 9-10 mm down).
//    The way out is the way in: teethWallUpdateTags records at the start of each frame
//    which side of the block every node is on (in front -> pushed forward, past the edge ->
//    pushed back past it), so a node can never cross the block. Without history (tag 0,
//    e.g. a solve from an arbitrary state) it leaves by the nearer exit, the edge exit
//    counted BOTTOM_BIAS = 3 times (bias 1 pushed a lip node down after "yeah"; the nearer
//    exit alone left a lip node 2.8 mm low after "father").
//  - sides (the lateral incisors and canines): a front face only,
//    e = s(y) sj(jaw) A^2 with A = zf + m - z > 0, where s(y) = 1 up to reach past the
//    cusp line and fades to 0 at 2 reach (WALL_CFG). Sections 30-33: reach 12 mm, and the
//    upper faces switched off between 4 and 10 deg of opening (sj); that switch let go
//    of a lip pressed several mm behind the canine face within a frame or two and made
//    the lower lip jump (section 34). Now reach 6 mm and always on: a lip that swings
//    more than 6-12 mm below the cusp line is simply past the face.
// w(x) = 1 for |x| <= 18 mm fading to 0 at 22 mm (beyond the canines the arch turns back).
// The lower wall lives in the jaw's frame. zf, yc and the ramps are C1 (Catmull-Rom
// splines, smoothsteps), so the energy is C1 like the rest of the contact model.
// ASSUMPTION (anatomy): the lips never lie behind the front teeth (they stay in the
// vestibule); the tongue is not simulated.

import type { FaceMesh } from './faceMesh';
import type { SkullBone, SkullGeometry } from './skull';

interface Wall {
  bone: SkullBone;
  /** spline samples every DX from X0: front face z and cusp line y (bone frame) */
  zf: Float64Array;
  yc: Float64Array;
  /** nowhere does the spline through zf lie in front of this z */
  zTop: number;
  /** +1: upper teeth (crown side = above the cusp line); -1: lower teeth (below it) */
  side: 1 | -1;
}

export interface TeethWall {
  nodes: Uint32Array;
  k: number;
  margin: number;
  walls: Wall[];
  jawPivot: [number, number, number];
  /**
   * per wall and node (index wall * nodes.length + j): the side a node entered the middle
   * block from, set by teethWallUpdateTags at the start of each frame. 0 = unknown (nearest
   * exit, softmin), 1 = front (pushed forward), 2 = biting edge (pushed past the edge)
   */
  tag: Int8Array;
}

const DX = 0.001, X0 = -0.026, NX = 53; // samples x = -26 .. +26 mm
/** m: softness of the block's corner (smooth minimum of the two exit depths) */
const SOFT = 0.0003;
/** m: |x| over which the middle (block) blends into the sides (front face) */
/**
 * Shape of the wall. reach: how far past the cusp line the side faces act (12 mm in
 * sections 30-33, 6 mm since 34); jawOn/jawOff: upper side faces on below jawOn and off
 * above jawOff (4 and 10 degrees in sections 30-33; Infinity = always on, since 34).
 * Benchmarks may change it (WALLCFG).
 */
export const WALL_CFG = { midIn: 0.006, midOut: 0.01, reach: 0.006, jawOn: Infinity, jawOff: Infinity };
/** the block's depth past the biting edge counts this many times (a lip inside the crown leaves through the front unless it is within ~1/BOTTOM_BIAS of the depth from the edge) */
const BOTTOM_BIAS = 3;
/** m: side faces reach this far past the cusp line, then fade out over the same distance */

/** rad: the upper side faces are on below JAW_ON and off above JAW_OFF */

const W_IN = 0.018, W_OUT = 0.022;
/** m: a tagged node's push fades out over this distance past the other face of the block */
const FADE = 0.001;

/** value and derivative of the last spline() */
let sv = 0, sd = 0;
/** Catmull-Rom value and derivative of samples f at x, into sv and sd; returns sv */
function spline(f: Float64Array, x: number): number {
  let u = (x - X0) / DX;
  u = Math.min(NX - 1.000001, Math.max(0, u));
  const i = Math.floor(u), t = u - i;
  const p0 = f[i > 0 ? i - 1 : 0], p1 = f[i], p2 = f[i + 1], p3 = f[i + 2 < NX ? i + 2 : NX - 1];
  const m1 = (p2 - p0) / 2, m2 = (p3 - p1) / 2;
  const t2 = t * t, t3 = t2 * t;
  sv = (2 * t3 - 3 * t2 + 1) * p1 + (t3 - 2 * t2 + t) * m1 + (-2 * t3 + 3 * t2) * p2 + (t3 - t2) * m2;
  const dv = (6 * t2 - 6 * t) * p1 + (3 * t2 - 4 * t + 1) * m1 + (-6 * t2 + 6 * t) * p2 + (3 * t2 - 2 * t) * m2;
  sd = dv / DX;
  return sv;
}

/** smoothstep 0 -> 1 over u in [0, 1] and its derivative */
function smooth(u: number): [number, number] {
  if (u <= 0) return [0, 0];
  if (u >= 1) return [1, 0];
  return [u * u * (3 - 2 * u), 6 * u * (1 - u)];
}

function buildWall(skull: SkullGeometry, bone: SkullBone, side: 1 | -1): Wall | undefined {
  const P: number[] = [];
  for (const p of skull.parts) if (p.kind === 'teeth' && p.bone === bone) for (let i = 0; i < p.positions.length; i++) P.push(p.positions[i]);
  if (!P.length) return undefined;
  const zf = new Float64Array(NX).fill(-Infinity), yc = new Float64Array(NX).fill(side * Infinity);
  for (let j = 0; j < NX; j++) {
    const x = X0 + j * DX;
    // cusp line: lowest point of the upper crowns, highest of the lower ones
    for (let i = 0; i < P.length; i += 3) if (Math.abs(P[i] - x) < DX) yc[j] = side > 0 ? Math.min(yc[j], P[i + 1]) : Math.max(yc[j], P[i + 1]);
    for (let i = 0; i < P.length; i += 3) if (Math.abs(P[i] - x) < DX && side * (P[i + 1] - yc[j]) < 0.006) zf[j] = Math.max(zf[j], P[i + 2]);
  }
  for (let j = 1; j < NX; j++) if (!Number.isFinite(zf[j])) { zf[j] = zf[j - 1]; yc[j] = yc[j - 1]; }
  for (let j = NX - 2; j >= 0; j--) if (!Number.isFinite(zf[j])) { zf[j] = zf[j + 1]; yc[j] = yc[j + 1]; }
  // a Hermite piece exceeds its end values by at most 4/27 (|m1| + |m2|), and |m| <= (max - min) / 2
  const hi = Math.max(...zf), zTop = hi + 0.15 * (hi - Math.min(...zf));
  return { bone, zf, yc, zTop, side };
}

export function buildTeethWall(mesh: FaceMesh, skull: SkullGeometry, k: number, margin: number): TeethWall | undefined {
  const walls = [buildWall(skull, 'skull', 1), buildWall(skull, 'jaw', -1)].filter((w): w is Wall => !!w);
  if (!walls.length) return undefined;
  const R = mesh.rest, my = mesh.mouthCenter[1];
  const nodes: number[] = [];
  // lip tissue in front of both walls at rest (with 0.3 mm to spare beyond the margin)
  for (let v = 0; v < mesh.nNodes; v++) {
    const x = R[v * 3], y = R[v * 3 + 1], z = R[v * 3 + 2];
    if (mesh.bone[v] || Math.abs(x) >= W_OUT || y < my - 0.025 || y > my + 0.02) continue;
    if (walls.every((w) => z > spline(w.zf, x) + margin + 0.0003)) nodes.push(v);
  }
  return { nodes: Uint32Array.from(nodes), k, margin, walls, jawPivot: mesh.jawPivot, tag: new Int8Array(walls.length * nodes.length) };
}

/**
 * One node against one wall, in the wall's bone frame; jaw = jaw angle (rad).
 * Returns the energy factor e and its bone-frame gradient (E = 1/2 k e): out = [e, de/dx, de/dy, de/dz].
 *
 * Middle (|x| < 6 mm, incisors): the crowns are a solid block, behind the front face
 * (a = zf(x) + m - z > 0) AND on the crown side of the cusp line (b = side (y - yc(x)) + m > 0);
 * penetration d = softmin(a, b), the shorter way out (through the front, or past the biting
 * edge), e = d^2. So the lower lip may tuck under the incisors' edge (V, F).
 * Sides (|x| > 10 mm, canines; blended in between): a front face e = s phi^2,
 * phi = a > 0, over the crown height and WALL_CFG.reach beyond the cusp line (fading out
 * over another reach). Closing pushes a lip forward again, never down: that keeps it from
 * hooking behind the canines (section 30) without pulling it down (section 32). The jaw
 * switch of sections 30-33 is off (section 34).
 */
function evalNode(w: Wall, margin: number, jaw: number, tag: number, x: number, y: number, z: number, out: Float64Array): boolean {
  const ax = Math.abs(x);
  if (ax >= W_OUT) return false;
  const near = tag === 2 ? -FADE : -4 * SOFT;
  if (w.zTop + margin - z <= near) return false; // in front of the whole face: no need to look where exactly
  const zf = spline(w.zf, x), dzf = sd;
  const A = zf + margin - z;
  if (A <= near) return false;
  const yc = spline(w.yc, x), dyc = sd;
  const Bv = w.side * (y - yc) + margin;
  const [f, df0] = smooth((W_OUT - ax) / (W_OUT - W_IN));
  const df = (df0 * -Math.sign(x)) / (W_OUT - W_IN);
  const [beta, db0] = smooth((ax - WALL_CFG.midIn) / (WALL_CFG.midOut - WALL_CFG.midIn));
  const dbeta = (db0 * Math.sign(x)) / (WALL_CFG.midOut - WALL_CFG.midIn);
  let e = 0, ex = 0, ey = 0, ez = 0;
  const w1 = (1 - beta) * f, dw1x = -dbeta * f + (1 - beta) * df;
  if (beta < 1 && tag === 1 && A > 0 && Bv > -FADE) {
    // entered from the front: pushed forward, fading out just past the biting edge
    const [g, dg0] = smooth((Bv + FADE) / FADE), dg = dg0 / FADE;
    e += w1 * g * A * A;
    ex += w1 * (2 * A * dzf * g + A * A * dg * -w.side * dyc) + dw1x * g * A * A;
    ey += w1 * A * A * dg * w.side;
    ez += w1 * 2 * A * g * -1;
  } else if (beta < 1 && tag === 2 && Bv > 0) {
    // entered past the biting edge: pushed back past it, fading out just in front of the face
    const [g, dg0] = smooth((A + FADE) / FADE), dg = dg0 / FADE;
    e += w1 * g * Bv * Bv;
    ex += w1 * (2 * Bv * -w.side * dyc * g + Bv * Bv * dg * dzf) + dw1x * g * Bv * Bv;
    ey += w1 * 2 * Bv * w.side * g;
    ez += w1 * Bv * Bv * dg * -1;
  } else if (beta < 1 && tag === 0 && A > -4 * SOFT && Bv > -4 * SOFT) {
    // unknown history: softmin(A, K B) = -mu ln(exp(-A/mu) + exp(-K B/mu)), computed stably;
    // K > 1 prefers the way out through the front unless the node is just past the biting edge
    const KB = BOTTOM_BIAS * Bv;
    const m0 = Math.min(A, KB), ea = Math.exp(-(A - m0) / SOFT), eb = Math.exp(-(KB - m0) / SOFT);
    const d = m0 - SOFT * Math.log(ea + eb);
    if (d > 0) {
      const sa = ea / (ea + eb), sb = (BOTTOM_BIAS * eb) / (ea + eb);
      e += w1 * d * d;
      ex += w1 * 2 * d * (sa * dzf - sb * w.side * dyc) + dw1x * d * d;
      ey += w1 * 2 * d * sb * w.side;
      ez += w1 * 2 * d * -sa;
    }
  }
  if (beta > 0 && A > 0) {
    // side face: s(y) = 1 to WALL_CFG.reach past the cusp line, 0 at 2 WALL_CFG.reach; on/off with the jaw (upper only)
    const [sy, dsy0] = smooth((w.side * (y - yc) + 2 * WALL_CFG.reach) / WALL_CFG.reach);
    // jaw switch (sections 30-33: on below 4°, off above 10°); off since section 34: letting go of the stored push at 10° made the lower lip jump
    const sj = w.side > 0 && Number.isFinite(WALL_CFG.jawOff) ? smooth((WALL_CFG.jawOff - jaw) / (WALL_CFG.jawOff - WALL_CFG.jawOn))[0] : 1;
    const sw = sy * sj;
    if (sw > 0) {
      const dsdy = (dsy0 * w.side) / WALL_CFG.reach, dsdx = (dsy0 * -w.side * dyc) / WALL_CFG.reach;
      const w2 = beta * f, dw2x = dbeta * f + beta * df;
      e += w2 * sw * A * A;
      ex += w2 * sw * 2 * A * dzf + (dw2x * sw + w2 * sj * dsdx) * A * A;
      ey += w2 * sj * dsdy * A * A;
      ez += w2 * sw * 2 * A * -1;
    }
  }
  if (e <= 0) return false;
  out[0] = e; out[1] = ex; out[2] = ey; out[3] = ez;
  return true;
}

const tmp = new Float64Array(4);
const B = [0, 0, 0];
/** cos and sin of the last jaw angle */
let angle = 0, cosA = 1, sinA = 0;
function setAngle(jaw: number): void {
  if (jaw !== angle) { angle = jaw; cosA = Math.cos(jaw); sinA = Math.sin(jaw); }
}
/** rotation of the wall's bone: into the world by (RC, RS) */
let RC = 1, RS = 0;

/** node position in the wall's bone frame (the jaw: rotated back by the jaw angle about the pivot) into B; sets RC, RS */
function toBone(tw: TeethWall, w: Wall, jaw: number, x: ArrayLike<number>, i: number): void {
  B[0] = x[i]; B[1] = x[i + 1]; B[2] = x[i + 2];
  if (w.bone !== 'jaw' || jaw === 0) { RC = 1; RS = 0; return; }
  setAngle(jaw);
  const py = tw.jawPivot[1], pz = tw.jawPivot[2], c = cosA, s = sinA;
  const y = B[1] - py, z = B[2] - pz;
  // inverse of y' = c y - s z, z' = s y + c z
  B[1] = py + c * y + s * z;
  B[2] = pz - s * y + c * z;
  RC = c; RS = s;
}

export function teethWallEnergy(tw: TeethWall, jaw: number, x: ArrayLike<number>, g?: Float64Array): number {
  let E = 0;
  const nN = tw.nodes.length;
  tw.walls.forEach((w, wi) => {
    for (let j = 0; j < nN; j++) {
      const i = tw.nodes[j] * 3;
      toBone(tw, w, jaw, x, i);
      const c = RC, s = RS;
      if (!evalNode(w, tw.margin, jaw, tw.tag[wi * nN + j], B[0], B[1], B[2], tmp)) continue;
      E += 0.5 * tw.k * tmp[0];
      if (!g) continue;
      // gradient in the bone frame, rotated to the world frame (g_world = Rot(jaw) g_bone)
      const h = 0.5 * tw.k, gy = h * tmp[2], gz = h * tmp[3];
      g[i] += h * tmp[1];
      g[i + 1] += c * gy - s * gz;
      g[i + 2] += s * gy + c * gz;
    }
  });
  return E;
}

/**
 * Gauss-Newton Hessian-vector product. For e = w d^2 (one term), 1/2 k e has the
 * Gauss-Newton Hessian k w J J^T = k (grad e)(grad e)^T / (4 e) (weights' gradients
 * ignored); used for both kinds of face and their blend.
 */
export function teethWallHessVec(tw: TeethWall, jaw: number, x: ArrayLike<number>, v: ArrayLike<number>, y: Float64Array): void {
  const nN = tw.nodes.length;
  tw.walls.forEach((w, wi) => {
    for (let j = 0; j < nN; j++) {
      const i = tw.nodes[j] * 3;
      toBone(tw, w, jaw, x, i);
      const c = RC, s = RS;
      if (!evalNode(w, tw.margin, jaw, tw.tag[wi * nN + j], B[0], B[1], B[2], tmp)) continue;
      const J0 = tmp[1], J1 = c * tmp[2] - s * tmp[3], J2 = s * tmp[2] + c * tmp[3];
      const jv = J0 * v[i] + J1 * v[i + 1] + J2 * v[i + 2], f = (tw.k * jv) / (4 * tmp[0]);
      y[i] += f * J0; y[i + 1] += f * J1; y[i + 2] += f * J2;
    }
  });
}

/** nodes within `band` of a face (or past it), with the unit direction of the energy's gradient (world), for the L-BFGS H0 */
export function teethWallColumns(tw: TeethWall, jaw: number, x: ArrayLike<number>, band: number, push: (node: number, u: [number, number, number]) => void): void {
  const nN = tw.nodes.length;
  tw.walls.forEach((w, wi) => {
    for (let j = 0; j < nN; j++) {
      const i = tw.nodes[j] * 3;
      toBone(tw, w, jaw, x, i);
      const c = RC, s = RS;
      if (!evalNode(w, tw.margin + band, jaw, tw.tag[wi * nN + j], B[0], B[1], B[2], tmp)) continue;
      const J0 = tmp[1], J1 = c * tmp[2] - s * tmp[3], J2 = s * tmp[2] + c * tmp[3], L = Math.hypot(J0, J1, J2);
      if (L > 0) push(tw.nodes[j], [J0 / L, J1 / L, J2 / L]);
    }
  });
}

/**
 * Record, at the start of a frame, which side of each wall's middle block every node is on:
 * in front of the front face -> 1, past the biting edge -> 2; a node inside the block keeps
 * its tag, so it is pushed back out the way it came in (a solid block cannot be crossed).
 */
export function teethWallUpdateTags(tw: TeethWall, jaw: number, x: ArrayLike<number>): void {
  const nN = tw.nodes.length;
  tw.walls.forEach((w, wi) => {
    for (let j = 0; j < nN; j++) {
      toBone(tw, w, jaw, x, tw.nodes[j] * 3);
      if (Math.abs(B[0]) >= W_OUT) continue;
      const A = spline(w.zf, B[0]) + tw.margin - B[2];
      const Bv = w.side * (B[1] - spline(w.yc, B[0])) + tw.margin;
      if (A <= 0) tw.tag[wi * nN + j] = 1;
      else if (Bv <= 0) tw.tag[wi * nN + j] = 2;
    }
  });
}
