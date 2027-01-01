// Default eyebrows for display (decision log 57).
//
// Short tapered hairs, planted between the upper and lower brow landmarks (MediaPipe
// ids). Each hair is rooted at a point of the drawn skin: it moves and turns with the
// skin there but keeps its own length and shape, as hair does when the skin under it
// stretches. They have no effect on the simulation.
//
// Growth pattern, as commonly described for the eyebrow: hairs at the inner end (head)
// stand up, along the body they lie outward, the upper ones sloping down and the lower
// ones up so that they meet in the middle, and they point out and down at the tail.
// ASSUMPTION: count, lengths, thickness, angles and colour are chosen by eye, not measured.

import { vertexNormals, wrapPoints } from './embed';

/** brow landmarks from the inner end to the tail: upper edge, lower edge (subject's right, left) */
export const BROW_EDGES = {
  R: { upper: [107, 66, 105, 63, 70], lower: [55, 65, 52, 53, 46] },
  L: { upper: [336, 296, 334, 293, 300], lower: [285, 295, 282, 283, 276] },
};

export interface BrowOptions {
  /** hairs per eyebrow */
  hairs: number;
  /** hair length at the body of the brow (m) */
  length: number;
  /** radius at the root (m); thicker than real hair (~0.04 mm) so that it survives at screen resolution */
  radius: number;
}
export const DEFAULT_BROW: BrowOptions = { hairs: 520, length: 0.0085, radius: 0.00013 };

export interface BrowMesh {
  /** root of each hair: surface triangle (3 vertices) and barycentric coordinates in it */
  tri: Uint32Array;
  bary: Float32Array;
  /** growth direction of each hair along its triangle's two edges, so that it turns with the skin */
  dir: Float32Array;
  /** every vertex relative to its root (m): along the hair, across it, out of the skin */
  local: Float32Array;
  indices: Uint32Array;
  /** brightness multiplier per vertex (rgb), so single hairs stay readable */
  colors: Float32Array;
}

/** points along a hair, and sides of its cross-section */
const SEG = 5, SIDES = 3, VERTS = SEG * SIDES;

/** Small repeatable generator: the same face always gets the same eyebrows. */
function random(seed: number): () => number {
  let s = seed;
  return () => ((s = (s * 48271) % 2147483647) / 2147483647);
}

/**
 * Plant both eyebrows on a surface (rest positions + triangles). `lm` holds the rest
 * positions of the landmarks (id * 3), so a head fitted to a person gets them in place.
 */
export function plantBrows(surface: ArrayLike<number>, tris: ArrayLike<number>, lm: ArrayLike<number>, o: BrowOptions = DEFAULT_BROW): BrowMesh {
  const sides = Object.values(BROW_EDGES);
  // only the skin within a hair's length of each brow can carry its hairs: keeps the nearest-point search fast
  const margin = 1.5 * o.length;
  const near = sides.map((e) => {
    const at = [...e.upper, ...e.lower], out: number[] = [];
    const lo = [0, 1, 2].map((k) => Math.min(...at.map((i) => lm[i * 3 + k])) - margin);
    const hi = [0, 1, 2].map((k) => Math.max(...at.map((i) => lm[i * 3 + k])) + margin);
    for (let t = 0; t < tris.length; t += 3) {
      const v = [tris[t], tris[t + 1], tris[t + 2]];
      if (v.every((i) => [0, 1, 2].every((k) => surface[i * 3 + k] > lo[k] && surface[i * 3 + k] < hi[k]))) out.push(...v);
    }
    return out;
  });
  const normals = new Float32Array(surface.length);
  vertexNormals(surface, tris, normals);

  const nh = 2 * o.hairs, rnd = random(11);
  const P = new Float64Array(nh * 3), D = new Float64Array(nh * 3); // current point and growth direction of each hair
  const step = new Float64Array(nh), lift = new Float64Array(nh), shade = new Float64Array(nh);
  const edge = (e: number[], s: number): number[] => {
    const f = Math.min(e.length - 1.001, s * (e.length - 1)), i = Math.floor(f), w = f - i;
    return [0, 1, 2].map((k) => (1 - w) * lm[e[i] * 3 + k] + w * lm[e[i + 1] * 3 + k]);
  };
  for (let h = 0; h < nh; h++) {
    const e = sides[h < o.hairs ? 0 : 1];
    // s: 0 inner end .. 1 tail; t: 0 lower edge .. 1 upper edge, denser in the middle and sparse at the inner end
    let s = 0, t = 0;
    do { s = rnd(); t = (rnd() + rnd()) / 2; } while (rnd() > Math.min(1, 0.35 + s / 0.18) * (1 - 0.35 * s));
    const a = edge(e.lower, s), b = edge(e.upper, s);
    const a2 = edge(e.lower, Math.min(1, s + 0.05)), b2 = edge(e.upper, Math.min(1, s + 0.05));
    const a1 = edge(e.lower, Math.max(0, s - 0.05)), b1 = edge(e.upper, Math.max(0, s - 0.05));
    const width = 0.72 - 0.3 * s * s; // of the landmark band
    const q = 0.5 + (t - 0.5) * width;
    const along = [0, 1, 2].map((k) => a2[k] + b2[k] - a1[k] - b1[k]);
    const up = [0, 1, 2].map((k) => b[k] - a[k]);
    const la = Math.hypot(...along), lu = Math.hypot(...up);
    // angle from "along the brow" towards "up"
    const head = Math.max(0, 1 - s / 0.3);
    const ang = (head * 68 + (1 - head) * (t < 0.5 ? 26 : -12) + (rnd() - 0.5) * 22) * (Math.PI / 180);
    for (let k = 0; k < 3; k++) {
      P[h * 3 + k] = a[k] + q * up[k];
      D[h * 3 + k] = Math.cos(ang) * (along[k] / la) + Math.sin(ang) * (up[k] / lu);
    }
    const len = o.length * (0.75 + 0.4 * rnd()) * (1 - 0.3 * head) * (1 - 0.35 * s * s);
    step[h] = len / (SEG - 1);
    lift[h] = len * (0.05 + 0.08 * rnd()); // height of the tip over the skin
    shade[h] = 0.75 + 0.6 * rnd();
  }

  const nv = nh * VERTS;
  const tri = new Uint32Array(nh * 3), bary = new Float32Array(nh * 3), dir = new Float32Array(nh * 2);
  const local = new Float32Array(nv * 3), colors = new Float32Array(nv * 3), idx: number[] = [];
  const root = new Float64Array(nh * 3), frame = new Float64Array(nh * 9); // along, across, normal at the root
  for (let j = 0; j < SEG; j++) {
    const feet = near.map((t, i) => wrapPoints(surface, t, P.subarray(i * o.hairs * 3, (i + 1) * o.hairs * 3)));
    const f = j / (SEG - 1);
    for (let h = 0; h < nh; h++) {
      const foot = feet[h < o.hairs ? 0 : 1], g = h % o.hairs;
      const q = [0, 0, 0], n = [0, 0, 0];
      for (let k = 0; k < 3; k++)
        for (let c = 0; c < 3; c++) { const v = foot.tri[g * 3 + c] * 3 + k, w = foot.b[g * 3 + c]; q[k] += w * surface[v]; n[k] += w * normals[v]; }
      const D3 = [D[h * 3], D[h * 3 + 1], D[h * 3 + 2]];
      const F = basis(D3, n);
      if (j === 0) {
        frame.set(F, h * 9);
        root.set(q, h * 3);
        for (let c = 0; c < 3; c++) { tri[h * 3 + c] = foot.tri[g * 3 + c]; bary[h * 3 + c] = foot.b[g * 3 + c]; }
        // least squares: direction = a * edge1 + b * edge2
        const V = (c: number, k: number) => surface[tri[h * 3 + c] * 3 + k];
        let uu = 0, uv = 0, vv = 0, ud = 0, vd = 0;
        for (let k = 0; k < 3; k++) { const u = V(1, k) - V(0, k), v = V(2, k) - V(0, k); uu += u * u; uv += u * v; vv += v * v; ud += u * F[k]; vd += v * F[k]; }
        const det = uu * vv - uv * uv;
        dir[h * 2] = (vv * ud - uv * vd) / det;
        dir[h * 2 + 1] = (uu * vd - uv * ud) / det;
      }
      const R = frame.subarray(h * 9, h * 9 + 9);
      const radius = o.radius * (1 - 0.85 * f * f);
      const height = o.radius * 0.5 + lift[h] * Math.sin((Math.PI / 2) * f);
      for (let c = 0; c < SIDES; c++) {
        const v = (h * SEG + j) * SIDES + c, a = (2 * Math.PI * c) / SIDES + Math.PI / 2;
        const out = height + radius * Math.sin(a), across = radius * Math.cos(a);
        for (let k = 0; k < 3; k++) {
          const e = q[k] - root[h * 3 + k] + across * F[3 + k] + out * F[6 + k];
          for (let m = 0; m < 3; m++) local[v * 3 + m] += e * R[m * 3 + k];
          colors[v * 3 + k] = shade[h];
        }
        if (j < SEG - 1) {
          const v2 = (h * SEG + j) * SIDES + ((c + 1) % SIDES);
          idx.push(v, v2, v2 + SIDES, v, v2 + SIDES, v + SIDES);
        }
      }
      for (let k = 0; k < 3; k++) { D[h * 3 + k] = F[k]; P[h * 3 + k] = q[k] + step[h] * F[k]; }
    }
  }
  return { tri, bary, dir, local, indices: Uint32Array.from(idx), colors };
}

/** Right-handed unit axes (along, across, normal), 3 numbers each: `d` made tangent to normal `n`. */
function basis(d: number[], n: number[]): number[] {
  const ln = Math.hypot(n[0], n[1], n[2]) || 1, z = [n[0] / ln, n[1] / ln, n[2] / ln];
  const dn = d[0] * z[0] + d[1] * z[1] + d[2] * z[2];
  const t = [d[0] - dn * z[0], d[1] - dn * z[1], d[2] - dn * z[2]];
  const lt = Math.hypot(t[0], t[1], t[2]) || 1, x = [t[0] / lt, t[1] / lt, t[2] / lt];
  return [...x, z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0], ...z];
}

/** Positions and shading normals (those of the skin at the root) for the current surface positions x and vertex normals n. */
export function deformBrows(b: BrowMesh, x: ArrayLike<number>, n: ArrayLike<number>, pos: Float32Array, nrm: Float32Array): void {
  const { tri, bary, dir, local } = b;
  for (let h = 0; h < tri.length / 3; h++) {
    const a = tri[h * 3] * 3, c = tri[h * 3 + 1] * 3, e = tri[h * 3 + 2] * 3;
    const wa = bary[h * 3], wc = bary[h * 3 + 1], we = bary[h * 3 + 2];
    const q = [0, 0, 0], m = [0, 0, 0], d = [0, 0, 0];
    for (let k = 0; k < 3; k++) {
      q[k] = wa * x[a + k] + wc * x[c + k] + we * x[e + k];
      m[k] = wa * n[a + k] + wc * n[c + k] + we * n[e + k];
      d[k] = dir[h * 2] * (x[c + k] - x[a + k]) + dir[h * 2 + 1] * (x[e + k] - x[a + k]);
    }
    const F = basis(d, m);
    for (let v = h * VERTS * 3; v < (h + 1) * VERTS * 3; v += 3)
      for (let k = 0; k < 3; k++) {
        pos[v + k] = q[k] + local[v] * F[k] + local[v + 1] * F[3 + k] + local[v + 2] * F[6 + k];
        nrm[v + k] = F[6 + k];
      }
  }
}
