// Lip region of the generic face (section 26): lip tissue for the volume measures and
// the lip wireframe view, and the vermilion (red lip) area for the skin colour.

/** MediaPipe outer lip contour, in order around the mouth. */
export const LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185];

interface LipMesh { rest: ArrayLike<number>; tets: ArrayLike<number>; mouthCenter: ArrayLike<number> }

/**
 * Tets whose four nodes all lie in the lip region: an ellipse 30 mm (half width) by
 * 17 mm (half height) about the mouth centre in x/y, no deeper than 30 mm behind it.
 * Split into upper and lower lip by the tet centroid's height.
 */
export function lipTets(m: LipMesh): { upper: number[]; lower: number[] } {
  const R = m.rest, T = m.tets, my = m.mouthCenter[1], mz = m.mouthCenter[2];
  const inLip = (n: number) => (R[n * 3] / 0.03) ** 2 + ((R[n * 3 + 1] - my) / 0.017) ** 2 < 1 && R[n * 3 + 2] > mz - 0.03;
  const upper: number[] = [], lower: number[] = [];
  for (let e = 0; e < T.length / 4; e++) {
    let ok = true, cy = 0;
    for (let a = 0; a < 4; a++) { const n = T[e * 4 + a]; if (!inLip(n)) { ok = false; break; } cy += R[n * 3 + 1] / 4; }
    if (ok) (cy > my ? upper : lower).push(e);
  }
  return { upper, lower };
}

/** Unique edges (node pairs) of the given tets, for a line-segment wireframe. */
export function tetEdges(tets: ArrayLike<number>, list: readonly number[]): Uint32Array {
  const seen = new Set<number>(), out: number[] = [];
  const P = [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]];
  for (const e of list) for (const [a, b] of P) {
    let i = tets[e * 4 + a], j = tets[e * 4 + b];
    if (i > j) [i, j] = [j, i];
    const k = i * 1048576 + j; // node counts stay far below 2^20
    if (!seen.has(k)) { seen.add(k); out.push(i, j); }
  }
  return Uint32Array.from(out);
}

/**
 * Vermilion weight (0..1) of points `pts` (rest positions, same frame as `rest`):
 * 1 inside the outer lip contour (x/y) and in front of the mouth's back, fading over
 * `fade` metres outside the contour.
 */
export function lipColourWeight(rest: ArrayLike<number>, pts: ArrayLike<number>, fade = 0.0015): Float32Array {
  const poly = LIPS_OUTER.map((id) => [rest[id * 3], rest[id * 3 + 1], rest[id * 3 + 2]]);
  const zFront = Math.min(...poly.map((p) => p[2])) - 0.008;
  const n = pts.length / 3, w = new Float32Array(n);
  for (let v = 0; v < n; v++) {
    const x = pts[v * 3], y = pts[v * 3 + 1], z = pts[v * 3 + 2];
    if (z < zFront) continue;
    let inside = false, d = Infinity;
    for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
      const [xi, yi] = poly[i], [xj, yj] = poly[j];
      if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
      const ex = xj - xi, ey = yj - yi, t = Math.max(0, Math.min(1, ((x - xi) * ex + (y - yi) * ey) / (ex * ex + ey * ey)));
      d = Math.min(d, Math.hypot(x - xi - t * ex, y - yi - t * ey));
    }
    w[v] = inside ? 1 : Math.max(0, 1 - d / fade);
  }
  return w;
}
