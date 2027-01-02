// Skin bending stiffness (decision log 25): a discrete-shell hinge energy on the skin
// surface (Grinspun et al. 2003; Bridson et al. 2003 for the angle gradient),
//   E_b = sum over interior skin edges  kb * 3|e|^2 / (A1 + A2) * (theta - theta0)^2,
// theta = signed dihedral angle at the edge, theta0 its rest value. Linear tets a few mm
// across have no resistance to folding at an element edge, which is the "tinfoil" look;
// real skin resists such bending (the lab paper's skin solve has the same term, f_bend).
// The energy is rotation invariant, so the jaw can swing the chin freely.
// Hessian: the Gauss-Newton part 2 k grad(theta) grad(theta)^T (positive semidefinite).

export interface Bending {
  /** 4 node ids per hinge: x1, x2 = the two opposite vertices, x3, x4 = the edge */
  h: Uint32Array;
  k: Float64Array;
  theta0: Float64Array;
  /**
   * Optional lip-rim "wire" (decision log 35): node stencils along a lip line with
   * E = k/2 |sum_j c_j x_j - h0|^2: order 2, c = (-1/2, 1, -1/2), resists any change of the
   * line's curvature; order 4, c = (1/4, -1, 3/2, -1, 1/4) (second difference of the second
   * difference), lets the curvature change smoothly and resists only wiggles. Quadratic with a
   * constant Hessian, so it adds exactly to the initial Hessian (pair weights -k c_i c_j). Not
   * rotation invariant: the error is ~ |R - I| |h0|, h0 being the rest value (< 1 mm).
   */
  rim?: { t: Uint32Array; n: number; c: number[]; k: number; h0: Float64Array };
}

export const RIM_STENCIL: Record<2 | 4, number[]> = { 2: [-0.5, 1, -0.5], 4: [0.25, -1, 1.5, -1, 0.25] };

/** Lip-rim wire stencils for the node chains given (every window of each chain). */
export function buildRim(chains: number[][], rest: ArrayLike<number>, k: number, order: 2 | 4 = 2): NonNullable<Bending['rim']> {
  const c = RIM_STENCIL[order], n = c.length, t: number[] = [];
  for (const ch of chains) for (let i = 0; i + n <= ch.length; i++) t.push(...ch.slice(i, i + n));
  const m = t.length / n, h0 = new Float64Array(m * 3);
  for (let q = 0; q < m; q++) for (let j = 0; j < n; j++) for (let d = 0; d < 3; d++) h0[q * 3 + d] += c[j] * rest[t[q * n + j] * 3 + d];
  return { t: Uint32Array.from(t), n, c, k, h0 };
}

function rimEnergy(r: NonNullable<Bending['rim']>, x: ArrayLike<number>, g?: Float64Array): number {
  let E = 0;
  const m = r.t.length / r.n;
  for (let q = 0; q < m; q++)
    for (let d = 0; d < 3; d++) {
      let h = -r.h0[q * 3 + d];
      for (let j = 0; j < r.n; j++) h += r.c[j] * x[r.t[q * r.n + j] * 3 + d];
      E += 0.5 * r.k * h * h;
      if (g) { const f = r.k * h; for (let j = 0; j < r.n; j++) g[r.t[q * r.n + j] * 3 + d] += f * r.c[j]; }
    }
  return E;
}

/** Signed dihedral angle of hinge q and its gradient (12 numbers) for x1..x4. */
function hinge(b: Bending, x: ArrayLike<number>, q: number, grad?: Float64Array): number {
  const i1 = b.h[q * 4] * 3, i2 = b.h[q * 4 + 1] * 3, i3 = b.h[q * 4 + 2] * 3, i4 = b.h[q * 4 + 3] * 3;
  const ex = x[i4] - x[i3], ey = x[i4 + 1] - x[i3 + 1], ez = x[i4 + 2] - x[i3 + 2];
  const el = Math.sqrt(ex * ex + ey * ey + ez * ez) || 1e-12;
  // n1 = (x1 - x3) x (x1 - x4), n2 = (x2 - x4) x (x2 - x3)
  const ax = x[i1] - x[i3], ay = x[i1 + 1] - x[i3 + 1], az = x[i1 + 2] - x[i3 + 2];
  const bx = x[i1] - x[i4], by = x[i1 + 1] - x[i4 + 1], bz = x[i1 + 2] - x[i4 + 2];
  const cx = x[i2] - x[i4], cy = x[i2 + 1] - x[i4 + 1], cz = x[i2 + 2] - x[i4 + 2];
  const dx = x[i2] - x[i3], dy = x[i2 + 1] - x[i3 + 1], dz = x[i2 + 2] - x[i3 + 2];
  const n1x = ay * bz - az * by, n1y = az * bx - ax * bz, n1z = ax * by - ay * bx;
  const n2x = cy * dz - cz * dy, n2y = cz * dx - cx * dz, n2z = cx * dy - cy * dx;
  const n1s = n1x * n1x + n1y * n1y + n1z * n1z || 1e-30, n2s = n2x * n2x + n2y * n2y + n2z * n2z || 1e-30;
  const cr = (n1y * n2z - n1z * n2y) * ex + (n1z * n2x - n1x * n2z) * ey + (n1x * n2y - n1y * n2x) * ez;
  const theta = Math.atan2(cr / el, n1x * n2x + n1y * n2y + n1z * n2z);
  if (grad) {
    const s1 = el / n1s, s2 = el / n2s;
    // Bridson, Marino, Fedkiw 2003, eq. (1)-(4)
    const p1 = (bx * ex + by * ey + bz * ez) / el / n1s, p2 = (cx * ex + cy * ey + cz * ez) / el / n2s; // (x1-x4).e, (x2-x4).e
    const r1 = (ax * ex + ay * ey + az * ez) / el / n1s, r2 = (dx * ex + dy * ey + dz * ez) / el / n2s; // (x1-x3).e, (x2-x3).e
    grad[0] = s1 * n1x; grad[1] = s1 * n1y; grad[2] = s1 * n1z;
    grad[3] = s2 * n2x; grad[4] = s2 * n2y; grad[5] = s2 * n2z;
    grad[6] = p1 * n1x + p2 * n2x; grad[7] = p1 * n1y + p2 * n2y; grad[8] = p1 * n1z + p2 * n2z;
    grad[9] = -r1 * n1x - r2 * n2x; grad[10] = -r1 * n1y - r2 * n2y; grad[11] = -r1 * n1z - r2 * n2z;
    // Bridson's u_i measure the bend in the opposite sense to theta = atan2(...) above:
    // negate (checked against central differences in test/bending.test.ts)
    for (let i = 0; i < 12; i++) grad[i] = -grad[i];
  }
  return theta;
}

/** Hinges of every interior edge of the triangle set whose four nodes are not all fixed. */
export function buildBending(tris: ArrayLike<number>, rest: ArrayLike<number>, kb: number, fixed?: (node: number) => boolean): Bending {
  const edge = new Map<string, number[]>();
  for (let t = 0; t < tris.length; t += 3)
    for (let a = 0; a < 3; a++) {
      const u = tris[t + a], v = tris[t + ((a + 1) % 3)], o = tris[t + ((a + 2) % 3)];
      const key = u < v ? `${u},${v}` : `${v},${u}`;
      (edge.get(key) ?? edge.set(key, []).get(key)!).push(o);
    }
  const h: number[] = [], k: number[] = [];
  const area = (a: number, b: number, c: number) => {
    const ux = rest[b * 3] - rest[a * 3], uy = rest[b * 3 + 1] - rest[a * 3 + 1], uz = rest[b * 3 + 2] - rest[a * 3 + 2];
    const vx = rest[c * 3] - rest[a * 3], vy = rest[c * 3 + 1] - rest[a * 3 + 1], vz = rest[c * 3 + 2] - rest[a * 3 + 2];
    return 0.5 * Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx);
  };
  for (const [key, opp] of edge) {
    if (opp.length !== 2) continue;
    const [u, v] = key.split(',').map(Number);
    const ids = [opp[0], opp[1], u, v];
    if (fixed && ids.every(fixed)) continue;
    const A = area(u, v, opp[0]) + area(u, v, opp[1]);
    const e2 = (rest[v * 3] - rest[u * 3]) ** 2 + (rest[v * 3 + 1] - rest[u * 3 + 1]) ** 2 + (rest[v * 3 + 2] - rest[u * 3 + 2]) ** 2;
    if (!(A > 1e-14)) continue;
    h.push(...ids);
    k.push((kb * 3 * e2) / A);
  }
  const b: Bending = { h: Uint32Array.from(h), k: Float64Array.from(k), theta0: new Float64Array(k.length) };
  for (let q = 0; q < k.length; q++) b.theta0[q] = hinge(b, rest, q);
  return b;
}

/** theta - theta0 of hinge q, wrapped to (-pi, pi], and its gradient (12 numbers); its energy is k[q] times the square. */
export function hingeBend(b: Bending, x: ArrayLike<number>, q: number, grad: Float64Array): number {
  const d = hinge(b, x, q, grad) - b.theta0[q];
  return d > Math.PI ? d - 2 * Math.PI : d < -Math.PI ? d + 2 * Math.PI : d;
}

const gq = new Float64Array(12);
/** Bending energy; adds its gradient to g when given. */
export function bendingEnergy(b: Bending, x: ArrayLike<number>, g?: Float64Array): number {
  let E = 0;
  for (let q = 0; q < b.k.length; q++) {
    let d = hinge(b, x, q, g ? gq : undefined) - b.theta0[q];
    if (d > Math.PI) d -= 2 * Math.PI; else if (d < -Math.PI) d += 2 * Math.PI;
    E += b.k[q] * d * d;
    if (g) {
      const f = 2 * b.k[q] * d;
      for (let a = 0; a < 4; a++) { const p = b.h[q * 4 + a] * 3; g[p] += f * gq[a * 3]; g[p + 1] += f * gq[a * 3 + 1]; g[p + 2] += f * gq[a * 3 + 2]; }
    }
  }
  if (b.rim) E += rimEnergy(b.rim, x, g);
  return E;
}

/** y += H_GN v, H_GN = sum 2 k grad(theta) grad(theta)^T at x. */
export function bendingHessVec(b: Bending, x: ArrayLike<number>, v: ArrayLike<number>, y: Float64Array): void {
  for (let q = 0; q < b.k.length; q++) {
    hinge(b, x, q, gq);
    let s = 0;
    for (let a = 0; a < 4; a++) { const p = b.h[q * 4 + a] * 3; s += gq[a * 3] * v[p] + gq[a * 3 + 1] * v[p + 1] + gq[a * 3 + 2] * v[p + 2]; }
    s *= 2 * b.k[q];
    for (let a = 0; a < 4; a++) { const p = b.h[q * 4 + a] * 3; y[p] += s * gq[a * 3]; y[p + 1] += s * gq[a * 3 + 1]; y[p + 2] += s * gq[a * 3 + 2]; }
  }
  const r = b.rim;
  if (r)
    for (let q = 0; q < r.t.length / r.n; q++)
      for (let d = 0; d < 3; d++) {
        let h = 0;
        for (let j = 0; j < r.n; j++) h += r.c[j] * v[r.t[q * r.n + j] * 3 + d];
        h *= r.k;
        for (let j = 0; j < r.n; j++) y[r.t[q * r.n + j] * 3 + d] += h * r.c[j];
      }
}

/**
 * The bending Hessian at rest as node-node "springs" for the L-BFGS initial Hessian, which
 * is a scalar (same on x, y, z) Laplacian. Near rest grad(theta) is ~ c_i n (n = normal),
 * so 2k grad grad^T ~ 2k (c c^T) (x) n n^T; we use 2k (c c^T) (x) I, an upper bound. Since
 * sum_i c_i = 0 (translation invariance), c c^T = -sum_{i<j} c_i c_j (e_i - e_j)(e_i - e_j)^T,
 * i.e. pair weights -2k c_i c_j (some negative; the sum stays positive semidefinite).
 */
export function bendingPairs(b: Bending, rest: ArrayLike<number>): { a: Uint32Array; b: Uint32Array; k: Float64Array } {
  const acc = new Map<string, number>();
  const g = new Float64Array(12);
  for (let q = 0; q < b.k.length; q++) {
    hinge(b, rest, q, g);
    // normal direction: the largest of the four gradient blocks
    let nx = 0, ny = 0, nz = 0, best = -1;
    for (let a = 0; a < 4; a++) { const l = Math.hypot(g[a * 3], g[a * 3 + 1], g[a * 3 + 2]); if (l > best) { best = l; nx = g[a * 3] / l; ny = g[a * 3 + 1] / l; nz = g[a * 3 + 2] / l; } }
    const c = [0, 1, 2, 3].map((a) => g[a * 3] * nx + g[a * 3 + 1] * ny + g[a * 3 + 2] * nz);
    const mean = (c[0] + c[1] + c[2] + c[3]) / 4;
    for (let a = 0; a < 4; a++) c[a] -= mean; // exact zero sum
    for (let i = 0; i < 4; i++)
      for (let j = i + 1; j < 4; j++) {
        const u = b.h[q * 4 + i], v = b.h[q * 4 + j];
        const key = u < v ? `${u},${v}` : `${v},${u}`;
        acc.set(key, (acc.get(key) ?? 0) - 2 * b.k[q] * c[i] * c[j]);
      }
  }
  const r = b.rim;
  if (r)
    for (let q = 0; q < r.t.length / r.n; q++)
      for (let i = 0; i < r.n; i++)
        for (let j = i + 1; j < r.n; j++) {
          const u = r.t[q * r.n + i], v = r.t[q * r.n + j];
          if (u === v) continue;
          const key = u < v ? `${u},${v}` : `${v},${u}`;
          acc.set(key, (acc.get(key) ?? 0) - r.k * r.c[i] * r.c[j]);
        }
  const A: number[] = [], B: number[] = [], K: number[] = [];
  for (const [key, k] of acc) { const [u, v] = key.split(',').map(Number); A.push(u); B.push(v); K.push(k); }
  return { a: Uint32Array.from(A), b: Uint32Array.from(B), k: Float64Array.from(K) };
}
