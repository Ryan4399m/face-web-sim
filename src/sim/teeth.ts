// Display geometry for the mouth: tooth crowns (roots clipped off) and a simple tongue.
// Pure functions (no three.js) so they can be tested in Node. Units: metres, simulation frame
// (+y up, +z forward). Decision log section 22.

export interface TriMesh { positions: Float32Array; indices: Uint32Array }

/** Connected components (by shared vertex index) of a triangle mesh: one per tooth. */
export function components(nv: number, indices: ArrayLike<number>): number[][] {
  const par = new Int32Array(nv).map((_, i) => i);
  const find = (i: number): number => { while (par[i] !== i) { par[i] = par[par[i]]; i = par[i]; } return i; };
  for (let t = 0; t < indices.length; t += 3) {
    const a = find(indices[t]);
    par[find(indices[t + 1])] = a;
    par[find(indices[t + 2])] = a;
  }
  const out = new Map<number, number[]>();
  for (let i = 0; i < nv; i++) { const r = find(i); if (!out.has(r)) out.set(r, []); out.get(r)!.push(i); }
  return [...out.values()];
}

/**
 * Crown heights (incisal edge or cusp tip to the cemento-enamel junction), rounded from
 * Wheeler's dental anatomy tables: anterior teeth (incisors, canines) about 9-11 mm,
 * premolars 8-8.5 mm, molars 7-7.5 mm. A tooth counts as anterior when its centre lies
 * within 12 mm of the most forward tooth of its arch.
 */
export const CROWN_ANTERIOR = 0.010, CROWN_POSTERIOR = 0.0075, ANTERIOR_DEPTH = 0.012;

/**
 * Keep only the crowns of a dental arch: each tooth (connected component) is cut by a
 * horizontal plane one crown height from its biting end, and the cut is closed with a fan.
 * `crownUp` = true for the lower arch (crowns point up), false for the upper arch.
 * Bare roots are not seen in a living mouth (the gums and bone cover them); shown through
 * the open mouth they read as a jumble of spikes.
 */
export function crownsOnly(positions: ArrayLike<number>, indices: ArrayLike<number>, crownUp: boolean): TriMesh {
  const nv = positions.length / 3;
  const comps = components(nv, indices);
  const compOf = new Int32Array(nv);
  comps.forEach((vs, c) => vs.forEach((v) => (compOf[v] = c)));
  const zc = comps.map((vs) => vs.reduce((s, v) => s + positions[v * 3 + 2], 0) / vs.length);
  const zFront = Math.max(...zc);
  // plane height per tooth: biting end -/+ crown height
  const cut = comps.map((vs, c) => {
    let end = crownUp ? -Infinity : Infinity;
    for (const v of vs) end = crownUp ? Math.max(end, positions[v * 3 + 1]) : Math.min(end, positions[v * 3 + 1]);
    const h = zFront - zc[c] < ANTERIOR_DEPTH ? CROWN_ANTERIOR : CROWN_POSTERIOR;
    return crownUp ? end - h : end + h;
  });
  const P: number[] = [], I: number[] = [];
  const add = (x: number, y: number, z: number) => (P.push(x, y, z), P.length / 3 - 1);
  const keep = (y: number, c: number) => (crownUp ? y >= cut[c] : y <= cut[c]);
  const vmap = new Int32Array(nv).fill(-1);
  const vid = (v: number) => (vmap[v] >= 0 ? vmap[v] : (vmap[v] = add(positions[v * 3], positions[v * 3 + 1], positions[v * 3 + 2])));
  // cut points per tooth (for the cap); edge key -> new vertex so neighbours share it
  const cutPts: number[][] = comps.map(() => []);
  const edgeCut = new Map<string, number>();
  const onEdge = (a: number, b: number, c: number) => {
    const k = a < b ? `${a},${b}` : `${b},${a}`;
    let r = edgeCut.get(k);
    if (r === undefined) {
      const ya = positions[a * 3 + 1], yb = positions[b * 3 + 1], t = (cut[c] - ya) / (yb - ya);
      r = add(positions[a * 3] + t * (positions[b * 3] - positions[a * 3]), cut[c], positions[a * 3 + 2] + t * (positions[b * 3 + 2] - positions[a * 3 + 2]));
      edgeCut.set(k, r);
      cutPts[c].push(r);
    }
    return r;
  };
  for (let t = 0; t < indices.length; t += 3) {
    const tri = [indices[t], indices[t + 1], indices[t + 2]], c = compOf[tri[0]];
    const ins = tri.map((v) => keep(positions[v * 3 + 1], c));
    const n = ins.filter(Boolean).length;
    if (n === 3) { I.push(vid(tri[0]), vid(tri[1]), vid(tri[2])); continue; }
    if (n === 0) continue;
    // clip the triangle polygon against the plane (Sutherland-Hodgman, one plane), keeping winding
    const poly: number[] = [];
    for (let i = 0; i < 3; i++) {
      const a = tri[i], b = tri[(i + 1) % 3];
      if (ins[i]) poly.push(vid(a));
      if (ins[i] !== ins[(i + 1) % 3]) poly.push(onEdge(a, b, c));
    }
    for (let i = 1; i + 1 < poly.length; i++) I.push(poly[0], poly[i], poly[i + 1]);
  }
  // caps: fan from the centroid of each tooth's cut, ordered by angle in the plane
  comps.forEach((_, c) => {
    const pts = cutPts[c];
    if (pts.length < 3) return;
    let cx = 0, cz = 0;
    for (const p of pts) { cx += P[p * 3]; cz += P[p * 3 + 2]; }
    cx /= pts.length; cz /= pts.length;
    pts.sort((a, b) => Math.atan2(P[a * 3 + 2] - cz, P[a * 3] - cx) - Math.atan2(P[b * 3 + 2] - cz, P[b * 3] - cx));
    const ctr = add(cx, cut[c], cz);
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i], b = pts[(i + 1) % pts.length];
      // normal y of (ctr, a, b) = (a - ctr) x (b - ctr) . y ; the cap faces away from the crown
      const ny = (P[a * 3 + 2] - cz) * (P[b * 3] - cx) - (P[a * 3] - cx) * (P[b * 3 + 2] - cz);
      const wantUp = !crownUp;
      if ((ny > 0) === wantUp) I.push(ctr, a, b); else I.push(ctr, b, a);
    }
  });
  return { positions: Float32Array.from(P), indices: Uint32Array.from(I) };
}

export interface TongueShape {
  center: [number, number, number];
  /** semi-axes (x half-width, y half-height, z half-length), m */
  radii: [number, number, number];
}

/**
 * A resting tongue fitted inside the lower arch: its dorsum sits just below the lower
 * occlusal plane (the median crown tip height), its sides 1.5 mm inside the lingual surface
 * of the molars and its tip 4 mm behind the lower incisors. Shape and fit are
 * a visual stand-in (no tongue is simulated); the dimensions come out near adult averages
 * (about 33 mm wide between the molars, 40 mm long from the tip to the last molars); it is kept short
 * and shallow so it stays inside the head, whose underside is open in the Face Cap asset.
 */
export function tongueShape(lowerCrowns: ArrayLike<number>): TongueShape {
  const n = lowerCrowns.length / 3;
  let zMax = -Infinity, zMin = Infinity;
  const ys: number[] = [];
  for (let i = 0; i < n; i++) { zMax = Math.max(zMax, lowerCrowns[i * 3 + 2]); zMin = Math.min(zMin, lowerCrowns[i * 3 + 2]); ys.push(lowerCrowns[i * 3 + 1]); }
  ys.sort((a, b) => a - b);
  const occlusal = ys[Math.floor(0.9 * (ys.length - 1))];
  // lingual half-width: smallest |x| of the molars (more than 25 mm behind the front)
  let inner = Infinity;
  for (let i = 0; i < n; i++) if (zMax - lowerCrowns[i * 3 + 2] > 0.025) inner = Math.min(inner, Math.abs(lowerCrowns[i * 3]));
  if (!Number.isFinite(inner)) inner = 0.02;
  const rx = Math.max(0.012, inner - 0.0015), ry = 0.008;
  const front = zMax - 0.004 - 0.006, back = zMin - 0.004; // tip behind the incisors' lingual side (~6 mm thick)
  const rz = (front - back) / 2;
  return { center: [0, occlusal - 0.0015 - ry, (front + back) / 2], radii: [rx, ry, rz] };
}

/**
 * Triangulated tongue: a super-ellipsoid (exponent 2.6 in the horizontal plane, so the tip
 * and sides are fuller than an ellipsoid's), flattened on top by squashing the upper half.
 */
export function tongueMesh(s: TongueShape, seg = 40, rings = 20): TriMesh {
  const P: number[] = [], I: number[] = [];
  const e = 2 / 2.6; // super-ellipse exponent in xz
  const sp = (c: number) => Math.sign(c) * Math.abs(c) ** e;
  for (let r = 0; r <= rings; r++) {
    const v = (r / rings) * Math.PI; // 0 = top
    const cy = Math.cos(v), sy = Math.sin(v);
    for (let k = 0; k <= seg; k++) {
      const u = (k / seg) * 2 * Math.PI;
      const x = s.radii[0] * sp(Math.cos(u)) * sy;
      const z = s.radii[2] * sp(Math.sin(u)) * sy;
      const y = s.radii[1] * cy * (cy > 0 ? 0.6 : 1); // flatter dorsum
      P.push(s.center[0] + x, s.center[1] + y, s.center[2] + z);
    }
  }
  const W = seg + 1;
  for (let r = 0; r < rings; r++) for (let k = 0; k < seg; k++) {
    const a = r * W + k, b = a + 1, c = a + W, d = c + 1;
    I.push(a, b, c, b, d, c);
  }
  return { positions: Float32Array.from(P), indices: Uint32Array.from(I) };
}

/** ASSUMPTION: biting edge of the front teeth (m, head frame), middle outwards to the canine; upper edges overlap the lower ones by about 2.5 mm */
const EDGE = { upper: [-0.0494, -0.0489, -0.0496], lower: [-0.0469, -0.047, -0.0468] };

/**
 * Display only: the front teeth with their biting edges in line (decision log 56). In the source anatomy the edges rise up to
 * 3.6 mm towards the middle, the two sides differ by 1.3 mm and the upper central edges slant, which through parted lips reads as
 * missing teeth. Each tooth is shifted vertically, and the two middle upper ones sheared until their edge is level.
 */
export function evenTeeth(positions: ArrayLike<number>, indices: ArrayLike<number>, lower: boolean): Float32Array {
  const P = Float32Array.from(positions), comps = components(P.length / 3, indices), mid = (vs: number[]) => vs.reduce((s, v) => s + P[v * 3], 0) / vs.length;
  const sign = lower ? -1 : 1, x = comps.map(mid);
  for (const side of [-1, 1]) {
    const order = comps.map((_, c) => c).filter((c) => x[c] * side > 0).sort((a, b) => x[a] * side - x[b] * side).slice(0, 3);
    order.forEach((c, rank) => {
      const vs = comps[c], end = (q: number[]) => Math.min(...q.map((v) => sign * P[v * 3 + 1]));
      if (!lower && rank === 0) {
        const a = vs.filter((v) => P[v * 3] < x[c] - 1e-3), b = vs.filter((v) => P[v * 3] > x[c] + 1e-3);
        const at = (q: number[]) => q.reduce((m, v) => (P[v * 3 + 1] < P[m * 3 + 1] ? v : m), q[0]), i = at(a), j = at(b);
        const slope = (P[j * 3 + 1] - P[i * 3 + 1]) / (P[j * 3] - P[i * 3]);
        for (const v of vs) P[v * 3 + 1] -= slope * (P[v * 3] - x[c]);
      }
      const d = (lower ? EDGE.lower : EDGE.upper)[rank] - sign * end(vs);
      for (const v of vs) P[v * 3 + 1] += d;
    });
  }
  return P;
}
