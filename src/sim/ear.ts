// Procedural outer ear (auricle) for display (decision log 31).
//
// The simulated head has no ears (MediaPipe topology stops at the face; the cap is
// a smooth cranium). Ears barely deform in facial expressions, so they are drawn as
// rigid meshes attached to the skull, placed from anatomy rather than simulated.
// Sizes: adult auricle length ~62 mm and width ~34 mm, protrusion angle ~20-30 deg
// and long axis tilted ~15-20 deg backward (anthropometric means, e.g. Brucker et
// al. 2003, Farkas 1994; ASSUMED typical values, not measured on the user).
// Placement: the external ear canal sits ~12 mm behind and slightly above the jaw
// condyle (TMJ), so the ear is anchored there on the head surface.
//
// Shape (local frame: u = outward from the head, v = up, w = forward):
// a bean-shaped outline with a narrower lobe; a front sheet whose height carries a
// raised helix rim, an antihelix ridge, a concha bowl around the canal and a tragus
// bump; a back sheet; the two joined at the rim.

export interface EarMesh {
  positions: Float32Array;
  indices: Uint32Array;
}

export interface EarParams {
  length: number;
  width: number;
  /** protrusion angle of the back of the ear from the head (rad) */
  flare: number;
  /** backward tilt of the long axis (rad) */
  tilt: number;
}

export const DEFAULT_EAR: EarParams = { length: 0.062, width: 0.034, flare: (28 * Math.PI) / 180, tilt: (17 * Math.PI) / 180 };

/** Ear mesh in its local frame (m): origin at the ear canal, u out, v up, w forward. */
export function earMesh(p: EarParams = DEFAULT_EAR, NR = 14, NT = 56): EarMesh {
  const pos: number[] = [], idx: number[] = [];
  const g = Math.exp;
  const hy = p.length / 2, hx = p.width / 2;
  // centre of the outline relative to the canal: up 5 mm, back 13 mm
  const cv = 0.005, cw = -0.013;
  const outline = (t: number): [number, number] => {
    // t = 0 front (+w), pi/2 top, pi back, 3pi/2 bottom (lobe)
    const s = Math.sin(t), c = Math.cos(t);
    const rx = hx * (1 - 0.35 * Math.max(0, -s) ** 2) * (c > 0 ? 0.92 : 1);
    const ry = hy * (s < 0 ? 0.92 : 1);
    return [cw + rx * c, cv + ry * s];
  };
  const front = (rho: number, t: number): [number, number, number] => {
    const [ow, ov] = outline(t);
    const w = cw + rho * (ow - cw), v = cv + rho * (ov - cv);
    const back = Math.max(0, Math.cos(t + Math.PI)) * 0.6 + Math.max(0, Math.sin(t)) * 0.6; // posterior / superior weight
    let u = 0.004 + Math.tan(p.flare) * Math.max(0, -w - 0.004); // flare grows toward the back edge
    u += 0.004 * g(-(((rho - 0.92) / 0.07) ** 2)) * Math.min(1, 0.4 + back); // helix rim
    u += 0.0025 * g(-(((rho - 0.6) / 0.09) ** 2)) * Math.min(1, back); // antihelix
    u -= 0.009 * g(-((w + 0.007) ** 2 + (v + 0.001) ** 2) / 0.0095 ** 2); // concha bowl around the canal
    u += 0.003 * g(-((w - 0.004) ** 2 + (v + 0.001) ** 2) / 0.004 ** 2); // tragus
    u += 0.002 * g(-(((t - 1.5 * Math.PI) / 0.5) ** 2)) * rho; // fleshy lobe
    return [u, v, w];
  };
  const backSheet = (rho: number, t: number): [number, number, number] => {
    const [ow, ov] = outline(t);
    const w = cw + rho * (ow - cw), v = cv + rho * (ov - cv);
    const [uf] = front(Math.min(1, rho), t);
    const u = Math.min(uf - 0.0015, Math.tan(p.flare) * 0.85 * Math.max(0, -w - 0.006) - 0.002);
    return [u, v, w];
  };
  const add = (q: [number, number, number]) => { pos.push(...q); return pos.length / 3 - 1; };
  // front sheet: centre + NR rings; back sheet: centre + NR rings; rim shared
  const fc = add(front(0, 0));
  const ring = (f: typeof front, r: number) => Array.from({ length: NT }, (_, k) => add(f(r, (2 * Math.PI * k) / NT)));
  const F: number[][] = [], B: number[][] = [];
  for (let i = 1; i <= NR; i++) F.push(ring(front, i / NR));
  const bc = add(backSheet(0, 0));
  for (let i = 1; i < NR; i++) B.push(ring(backSheet, i / NR));
  B.push(F[NR - 1]); // join at the rim
  const fan = (c: number, r: number[], flip: boolean) => { for (let k = 0; k < NT; k++) { const a = r[k], b = r[(k + 1) % NT]; idx.push(...(flip ? [c, b, a] : [c, a, b])); } };
  const band = (r0: number[], r1: number[], flip: boolean) => {
    for (let k = 0; k < NT; k++) {
      const a = r0[k], b = r0[(k + 1) % NT], c = r1[k], d = r1[(k + 1) % NT];
      idx.push(...(flip ? [a, d, b, a, c, d] : [a, b, d, a, d, c]));
    }
  };
  // outward (+u) faces CCW seen from +u: in (w, v) with u toward the viewer, increasing t runs w->v
  fan(fc, F[0], true);
  for (let i = 0; i < NR - 1; i++) band(F[i], F[i + 1], true);
  fan(bc, B[0], false);
  for (let i = 0; i < NR - 1; i++) band(B[i], B[i + 1], false);
  // tilt the long axis backward about u
  const ct = Math.cos(p.tilt), st = Math.sin(p.tilt);
  for (let i = 0; i < pos.length; i += 3) {
    const v = pos[i + 1], w = pos[i + 2];
    pos[i + 1] = ct * v + st * w; // top goes back (-w)
    pos[i + 2] = -st * v + ct * w;
  }
  return { positions: Float32Array.from(pos), indices: Uint32Array.from(idx) };
}

/**
 * Place a local-frame ear on one side of the head: canal at `canal` (m, sim frame);
 * side +1 = subject's left (+x), -1 = right. u -> side * x, v -> y, w -> z.
 */
export function placeEar(e: EarMesh, canal: [number, number, number], side: 1 | -1): EarMesh {
  const out = new Float32Array(e.positions.length);
  for (let i = 0; i < out.length; i += 3) {
    out[i] = canal[0] + side * e.positions[i];
    out[i + 1] = canal[1] + e.positions[i + 1];
    out[i + 2] = canal[2] + e.positions[i + 2];
  }
  const idx = Uint32Array.from(e.indices);
  if (side < 0) for (let i = 0; i < idx.length; i += 3) { const t = idx[i + 1]; idx[i + 1] = idx[i + 2]; idx[i + 2] = t; }
  return { positions: out, indices: idx };
}

/**
 * Ear canal position: 12 mm behind the jaw condyle, at the height of the lower orbital
 * rim (Frankfort horizontal: porion and orbitale level; `orbitaleY`, else condyle + 3 mm),
 * on the head surface (largest |x| of the rest nodes within 12 mm in (y, z), minus 1 mm).
 */
export function canalPoint(condyle: ArrayLike<number>, rest: ArrayLike<number>, n: number, orbitaleY?: number): [number, number, number] {
  const y = orbitaleY ?? condyle[1] + 0.003, z = condyle[2] - 0.012, side = Math.sign(condyle[0]) || 1;
  let best = Math.abs(condyle[0]) + 0.01;
  let found = false;
  for (let i = 0; i < n; i++) {
    const x = rest[i * 3];
    if (Math.sign(x) !== side) continue;
    if (Math.hypot(rest[i * 3 + 1] - y, rest[i * 3 + 2] - z) > 0.012) continue;
    if (!found || Math.abs(x) > best) { best = Math.abs(x); found = true; }
  }
  return [side * (best - 0.001), y, z];
}
