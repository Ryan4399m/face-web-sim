// Small dense linear-algebra kernels. Matrices are row-major plain arrays.

export type M3 = Float64Array; // length 9, row-major

export function det3(a: ArrayLike<number>): number {
  return (
    a[0] * (a[4] * a[8] - a[5] * a[7]) -
    a[1] * (a[3] * a[8] - a[5] * a[6]) +
    a[2] * (a[3] * a[7] - a[4] * a[6])
  );
}

/** out = a^{-1}; returns determinant (0 => singular, out untouched). */
export function inv3(a: ArrayLike<number>, out: Float64Array | number[]): number {
  const d = det3(a);
  if (d === 0) return 0;
  const id = 1 / d;
  out[0] = (a[4] * a[8] - a[5] * a[7]) * id;
  out[1] = (a[2] * a[7] - a[1] * a[8]) * id;
  out[2] = (a[1] * a[5] - a[2] * a[4]) * id;
  out[3] = (a[5] * a[6] - a[3] * a[8]) * id;
  out[4] = (a[0] * a[8] - a[2] * a[6]) * id;
  out[5] = (a[2] * a[3] - a[0] * a[5]) * id;
  out[6] = (a[3] * a[7] - a[4] * a[6]) * id;
  out[7] = (a[1] * a[6] - a[0] * a[7]) * id;
  out[8] = (a[0] * a[4] - a[1] * a[3]) * id;
  return d;
}

/**
 * Cyclic Jacobi eigen-decomposition of a symmetric n x n matrix (row-major).
 * On return `a` holds the eigenvalues on its diagonal and `v` the eigenvectors
 * as columns. Golub & Van Loan, Matrix Computations, 4th ed., Sec. 8.5.
 */
export function jacobiEigen(a: Float64Array, v: Float64Array, n: number, maxSweeps = 12): void {
  v.fill(0);
  for (let i = 0; i < n; i++) v[i * n + i] = 1;
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let off = 0;
    let diag = 0;
    for (let p = 0; p < n; p++) {
      diag += a[p * n + p] * a[p * n + p];
      for (let q = p + 1; q < n; q++) off += a[p * n + q] * a[p * n + q];
    }
    if (off <= 1e-30 * diag || off === 0) return;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = a[p * n + q];
        if (Math.abs(apq) < 1e-300) continue;
        const app = a[p * n + p];
        const aqq = a[q * n + q];
        const theta = (aqq - app) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = a[k * n + p];
          const akq = a[k * n + q];
          a[k * n + p] = c * akp - s * akq;
          a[k * n + q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = a[p * n + k];
          const aqk = a[q * n + k];
          a[p * n + k] = c * apk - s * aqk;
          a[q * n + k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = v[k * n + p];
          const vkq = v[k * n + q];
          v[k * n + p] = c * vkp - s * vkq;
          v[k * n + q] = s * vkp + c * vkq;
        }
      }
    }
  }
}

const tmpA9 = new Float64Array(81);
const tmpV9 = new Float64Array(81);
/** Replace symmetric n x n matrix `h` by its projection onto the PSD cone (eigenvalue clamp at 0). */
export function projectPSD(h: Float64Array, n: number): void {
  const a = n === 9 ? tmpA9 : new Float64Array(n * n);
  const v = n === 9 ? tmpV9 : new Float64Array(n * n);
  a.set(h.subarray(0, n * n));
  jacobiEigen(a, v, n);
  let anyNeg = false;
  for (let i = 0; i < n; i++) if (a[i * n + i] < 0) anyNeg = true;
  if (!anyNeg) return;
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      let s = 0;
      for (let k = 0; k < n; k++) {
        const lam = a[k * n + k];
        if (lam > 0) s += v[i * n + k] * lam * v[j * n + k];
      }
      h[i * n + j] = s;
      h[j * n + i] = s;
    }
  }
}

const sA = new Float64Array(9);
/** Left/right singular vectors of the most recent rotationSVD call (row-major). */
export const _lastU = new Float64Array(9);
export const _lastV = new Float64Array(9);
const sV = new Float64Array(9);
/**
 * SVD-based rotation extraction R = U V^T with reflection handling
 * (Irving, Teran & Fedkiw 2004, "Invertible finite elements"): if det F < 0 the
 * column of U for the smallest singular value is negated so R is a proper rotation.
 * Writes rotation to `r` and signed singular values to `sig`.
 */
export function rotationSVD(f: ArrayLike<number>, r: Float64Array, sig: Float64Array): void {
  // A = F^T F
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++) {
      let s = 0;
      for (let k = 0; k < 3; k++) s += f[k * 3 + i] * f[k * 3 + j];
      sA[i * 3 + j] = s;
    }
  jacobiEigen(sA, sV, 3, 20);
  // sort eigenvalues descending
  const idx = [0, 1, 2].sort((p, q) => sA[q * 4] - sA[p * 4]);
  const V = _lastV;
  for (let c = 0; c < 3; c++) for (let rr = 0; rr < 3; rr++) V[rr * 3 + c] = sV[rr * 3 + idx[c]];
  if (det3(V) < 0) for (let rr = 0; rr < 3; rr++) V[rr * 3 + 2] = -V[rr * 3 + 2];
  const U = _lastU;
  for (let c = 0; c < 3; c++) {
    const s = Math.sqrt(Math.max(sA[idx[c] * 4], 0));
    sig[c] = s;
    // u_c = F v_c / s
    let ux = 0, uy = 0, uz = 0;
    for (let k = 0; k < 3; k++) {
      ux += f[0 * 3 + k] * V[k * 3 + c];
      uy += f[1 * 3 + k] * V[k * 3 + c];
      uz += f[2 * 3 + k] * V[k * 3 + c];
    }
    const n = Math.hypot(ux, uy, uz);
    if (c < 2 && n > 1e-12) {
      U[c] = ux / n; U[3 + c] = uy / n; U[6 + c] = uz / n;
    } else if (c < 2) {
      // degenerate: pick any orthogonal direction
      const ax = c === 0 ? 1 : -U[3], ay = c === 0 ? 0 : U[0];
      const nn = Math.hypot(ax, ay) || 1;
      U[c] = ax / nn; U[3 + c] = ay / nn; U[6 + c] = 0;
    } else {
      // u2 = u0 x u1 (proper rotation); sign of sigma2 carries inversion
      const x = U[3] * U[7] - U[6] * U[4];
      const y = U[6] * U[1] - U[0] * U[7];
      const z = U[0] * U[4] - U[3] * U[1];
      U[2] = x; U[5] = y; U[8] = z;
      const dot = x * ux + y * uy + z * uz;
      sig[2] = dot; // signed: negative if F is inverted
    }
  }
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++) {
      let s = 0;
      for (let k = 0; k < 3; k++) s += U[i * 3 + k] * V[j * 3 + k];
      r[i * 3 + j] = s;
    }
}

/** Solve symmetric 3x3 system H x = b by Cholesky; returns false if H not PD. */
export function solveSPD3(h: ArrayLike<number>, b: ArrayLike<number>, x: Float64Array | number[]): boolean {
  const l00 = h[0];
  if (!(l00 > 0)) return false;
  const L00 = Math.sqrt(l00);
  const L10 = h[3] / L00;
  const L20 = h[6] / L00;
  const d1 = h[4] - L10 * L10;
  if (!(d1 > 0)) return false;
  const L11 = Math.sqrt(d1);
  const L21 = (h[7] - L20 * L10) / L11;
  const d2 = h[8] - L20 * L20 - L21 * L21;
  if (!(d2 > 0)) return false;
  const L22 = Math.sqrt(d2);
  const y0 = b[0] / L00;
  const y1 = (b[1] - L10 * y0) / L11;
  const y2 = (b[2] - L20 * y0 - L21 * y1) / L22;
  x[2] = y2 / L22;
  x[1] = (y1 - L21 * x[2]) / L11;
  x[0] = (y0 - L10 * x[1] - L20 * x[2]) / L00;
  return true;
}
