// Solid front faces of the upper and lower front teeth for the lips (decision log 29).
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
// Each wall is one-sided: for lip tissue nodes that lie in front of the front teeth at
// rest, a penalty on how far a node is behind the front face,
//   E = 1/2 k s(y) w(x) phi^2,  phi = zf(x) + m - z  (phi > 0 only),
// with zf(x) = the most forward point of the crowns at that x (the 6 mm nearest the
// biting edge), s(y) = 1 on the crown side of the cusp line, fading to 0 over WALL_RAMP
// off it (the lips may pass freely under the upper teeth or over the lower teeth when the
// mouth is open), w(x) = 1 for |x| <= 18 mm fading to 0 at 22 mm (beyond the canines the
// arch turns back and a forward-facing wall no longer describes it). The lower wall lives
// in the jaw's frame. zf, the cusp line and the ramps are C1 (Catmull-Rom splines,
// smoothsteps), so the energy is C1 like the rest of the contact model.
// ASSUMPTION (anatomy): the lips never lie behind the front teeth (they stay in the
// vestibule); the tongue is not simulated.

import type { FaceMesh } from './faceMesh';
import type { SkullBone, SkullGeometry } from './skull';

interface Wall {
  bone: SkullBone;
  /** spline samples every DX from X0: front face z and cusp line y (bone frame) */
  zf: Float64Array;
  yc: Float64Array;
  /** +1: upper teeth (active above the cusp line - WALL_RAMP); -1: lower teeth (below the cusp line + WALL_RAMP) */
  side: 1 | -1;
}

export interface TeethWall {
  nodes: Uint32Array;
  k: number;
  margin: number;
  walls: Wall[];
  jawPivot: [number, number, number];
}

const DX = 0.001, X0 = -0.026, NX = 53; // samples x = -26 .. +26 mm
/** m: each wall fades out over this distance beyond its cusp line */
export const WALL_RAMP = 0.012;
const W_IN = 0.018, W_OUT = 0.022;

/** Catmull-Rom value and derivative of samples f at x */
function spline(f: Float64Array, x: number): [number, number] {
  let u = (x - X0) / DX;
  u = Math.min(NX - 1.000001, Math.max(0, u));
  const i = Math.floor(u), t = u - i;
  const p = (j: number) => f[Math.min(NX - 1, Math.max(0, j))];
  const p0 = p(i - 1), p1 = p(i), p2 = p(i + 1), p3 = p(i + 2);
  const m1 = (p2 - p0) / 2, m2 = (p3 - p1) / 2;
  const t2 = t * t, t3 = t2 * t;
  const v = (2 * t3 - 3 * t2 + 1) * p1 + (t3 - 2 * t2 + t) * m1 + (-2 * t3 + 3 * t2) * p2 + (t3 - t2) * m2;
  const dv = (6 * t2 - 6 * t) * p1 + (3 * t2 - 4 * t + 1) * m1 + (-6 * t2 + 6 * t) * p2 + (3 * t2 - 2 * t) * m2;
  return [v, dv / DX];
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
  return { bone, zf, yc, side };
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
    if (walls.every((w) => z > spline(w.zf, x)[0] + margin + 0.0003)) nodes.push(v);
  }
  return { nodes: Uint32Array.from(nodes), k, margin, walls, jawPivot: mesh.jawPivot };
}

/**
 * One node against one wall, in the wall's bone frame: out = [phi, dphi/dx, sw, dsw/dx, dsw/dy]
 * (dphi/dz = -1, sw = s(y) w(x)); false if the wall exerts nothing.
 */
function evalNode(w: Wall, margin: number, x: number, y: number, z: number, out: Float64Array): boolean {
  if (Math.abs(x) >= W_OUT) return false;
  const [zf, dzf] = spline(w.zf, x);
  const phi = zf + margin - z;
  if (phi <= 0) return false;
  const [yc, dyc] = spline(w.yc, x);
  // u = 0 at WALL_RAMP off the cusp line (outside the crowns), 1 at the cusp line
  const [s, ds] = smooth((w.side * (y - yc) + WALL_RAMP) / WALL_RAMP);
  if (s === 0) return false;
  const [f, df] = smooth((W_OUT - Math.abs(x)) / (W_OUT - W_IN));
  out[0] = phi; out[1] = dzf;
  out[2] = s * f;
  out[3] = ((ds * -w.side * dyc) / WALL_RAMP) * f + (s * df * -Math.sign(x)) / (W_OUT - W_IN);
  out[4] = ((ds * w.side) / WALL_RAMP) * f;
  return true;
}

const tmp = new Float64Array(5);
const B = [0, 0, 0];

/** node position in the wall's bone frame (the jaw: rotated back by the jaw angle about the pivot) into B; returns [cos, sin] */
function toBone(tw: TeethWall, w: Wall, jaw: number, x: ArrayLike<number>, i: number): [number, number] {
  B[0] = x[i]; B[1] = x[i + 1]; B[2] = x[i + 2];
  if (w.bone !== 'jaw' || jaw === 0) return [1, 0];
  const [, py, pz] = tw.jawPivot, c = Math.cos(jaw), s = Math.sin(jaw);
  const y = B[1] - py, z = B[2] - pz;
  // inverse of y' = c y - s z, z' = s y + c z
  B[1] = py + c * y + s * z;
  B[2] = pz - s * y + c * z;
  return [c, s];
}

export function teethWallEnergy(tw: TeethWall, jaw: number, x: ArrayLike<number>, g?: Float64Array): number {
  let E = 0;
  for (const w of tw.walls)
    for (const v of tw.nodes) {
      const i = v * 3;
      const [c, s] = toBone(tw, w, jaw, x, i);
      if (!evalNode(w, tw.margin, B[0], B[1], B[2], tmp)) continue;
      const [phi, dphidx, sw, dswdx, dswdy] = tmp;
      E += 0.5 * tw.k * sw * phi * phi;
      if (!g) continue;
      // gradient in the bone frame, rotated to the world frame (g_world = Rot(jaw) g_bone)
      const gy = 0.5 * tw.k * phi * phi * dswdy, gz = -tw.k * sw * phi;
      g[i] += tw.k * sw * phi * dphidx + 0.5 * tw.k * phi * phi * dswdx;
      g[i + 1] += c * gy - s * gz;
      g[i + 2] += s * gy + c * gz;
    }
  return E;
}

/** Gauss-Newton Hessian-vector product: k sw J J^T, J = grad phi (world frame) */
export function teethWallHessVec(tw: TeethWall, jaw: number, x: ArrayLike<number>, v: ArrayLike<number>, y: Float64Array): void {
  for (const w of tw.walls)
    for (const n of tw.nodes) {
      const i = n * 3;
      const [c, s] = toBone(tw, w, jaw, x, i);
      if (!evalNode(w, tw.margin, B[0], B[1], B[2], tmp)) continue;
      // J_bone = (dzf, 0, -1); in the world frame (dzf, s, -c)
      const J0 = tmp[1], J1 = s, J2 = -c;
      const jv = J0 * v[i] + J1 * v[i + 1] + J2 * v[i + 2], f = tw.k * tmp[2] * jv;
      y[i] += f * J0; y[i + 1] += f * J1; y[i + 2] += f * J2;
    }
}

/** nodes within `band` of a wall (or behind it), with the unit direction of grad phi (world), for the L-BFGS H0 */
export function teethWallColumns(tw: TeethWall, jaw: number, x: ArrayLike<number>, band: number, push: (node: number, u: [number, number, number]) => void): void {
  for (const w of tw.walls)
    for (const n of tw.nodes) {
      const i = n * 3;
      const [c, s] = toBone(tw, w, jaw, x, i);
      if (!evalNode(w, tw.margin + band, B[0], B[1], B[2], tmp) || tmp[2] < 0.5) continue;
      const L = Math.hypot(tmp[1], 1);
      push(n, [tmp[1] / L, s / L, -c / L]);
    }
}
