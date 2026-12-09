// Builds a layered tetrahedral soft-tissue mesh from the MediaPipe canonical face
// surface. The outer layer keeps the MediaPipe vertex indices (node id == landmark id),
// so landmark targets and video measurements share one index space.
//
// Geometry assumptions (flagged, not measured): uniform tissue thickness except a
// thinner nasal dorsum; bone attachment regions are coarse anatomical masks.

import { EYE_A, EYE_B, INNER_LIP_LOWER, INNER_LIP_UPPER } from './landmarks';

export const BONE_FREE = 0;
export const BONE_SKULL = 1;
export const BONE_JAW = 2;

export interface FaceMeshOptions {
  /** Soft-tissue thickness in metres (skin + subcutaneous + muscle layer). */
  thickness: number;
  /** Thickness over the nasal dorsum in metres. */
  noseThickness: number;
  /** Number of prism layers through the thickness. */
  layers: number;
  /** Lip region semi-axes (m) in which the deep surface is NOT bone-attached. */
  lipFreeRadii: [number, number];
  /** Midpoint subdivisions of the surface before extrusion (each = 4x triangles); original ids are kept. */
  subdivide?: number;
}

export const DEFAULT_FACE_OPTIONS: FaceMeshOptions = {
  thickness: 0.012,
  noseThickness: 0.005,
  layers: 3,
  lipFreeRadii: [0.03, 0.017],
};

export interface FaceMesh {
  nNodes: number;
  nSurf: number; // nodes [0, nSurf) are the skin surface (MediaPipe ids)
  layers: number;
  rest: Float64Array; // 3 * nNodes, metres
  tets: Uint32Array; // 4 * nTets
  skinTris: Uint32Array; // surface triangles (holes for mouth/eyes cut), CCW outward
  bone: Uint8Array; // per node: BONE_FREE / BONE_SKULL / BONE_JAW
  tetTri: Uint32Array; // per tet: index of the skin triangle (in skinTris) it lies under
  tetLayer: Uint8Array; // per tet: layer, 0 = outermost (skin)
  /** Mouth centre (m) and jaw (TMJ) pivot (m) in mesh coordinates. */
  mouthCenter: [number, number, number];
  jawPivot: [number, number, number];
}

export function parseObj(text: string): { positions: number[]; faces: number[] } {
  const positions: number[] = [];
  const faces: number[] = [];
  for (const line of text.split('\n')) {
    const s = line.trim().split(/\s+/);
    if (s[0] === 'v') positions.push(+s[1], +s[2], +s[3]);
    else if (s[0] === 'f') {
      const idx = s.slice(1).map((t) => parseInt(t.split('/')[0], 10) - 1);
      for (let i = 1; i + 1 < idx.length; i++) faces.push(idx[0], idx[i], idx[i + 1]);
    }
  }
  return { positions, faces };
}

/** Undirected boundary loops of a triangle mesh (for validation). */
export function boundaryLoops(faces: ArrayLike<number>): number[][] {
  const count = new Map<string, number>();
  const key = (a: number, b: number) => (a < b ? `${a},${b}` : `${b},${a}`);
  for (let f = 0; f < faces.length; f += 3)
    for (let e = 0; e < 3; e++) {
      const k = key(faces[f + e], faces[f + ((e + 1) % 3)]);
      count.set(k, (count.get(k) ?? 0) + 1);
    }
  const adj = new Map<number, number[]>();
  for (const [k, c] of count) {
    if (c !== 1) continue;
    const [a, b] = k.split(',').map(Number);
    (adj.get(a) ?? adj.set(a, []).get(a)!).push(b);
    (adj.get(b) ?? adj.set(b, []).get(b)!).push(a);
  }
  const seen = new Set<number>();
  const loops: number[][] = [];
  for (const s of adj.keys()) {
    if (seen.has(s)) continue;
    const loop = [s];
    seen.add(s);
    let cur = s;
    for (;;) {
      const nx = adj.get(cur)!.find((n) => !seen.has(n));
      if (nx === undefined) break;
      seen.add(nx);
      loop.push(nx);
      cur = nx;
    }
    loops.push(loop);
  }
  return loops;
}

export function buildFaceMesh(objText: string, opts: FaceMeshOptions = DEFAULT_FACE_OPTIONS): FaceMesh {
  const parsed = parseObj(objText);
  let faces = parsed.faces;
  const CM = 0.01; // canonical model units are centimetres
  const P = parsed.positions.map((v) => v * CM);

  // --- cut mouth slit and eye openings: drop triangles spanned only by hole-rim vertices
  const holeSets = [new Set([...INNER_LIP_UPPER, ...INNER_LIP_LOWER]), new Set(EYE_A), new Set(EYE_B)];
  let isSkin = [];
  for (let f = 0; f < faces.length; f += 3) {
    const t = [faces[f], faces[f + 1], faces[f + 2]];
    isSkin.push(!holeSets.some((s) => t.every((v) => s.has(v))));
  }
  // --- optional midpoint subdivision (original vertex ids, i.e. MediaPipe ids, are kept)
  for (let level = 0; level < (opts.subdivide ?? 0); level++) {
    const mid = new Map<string, number>();
    const m = (a: number, b: number) => {
      const k = a < b ? `${a},${b}` : `${b},${a}`;
      let id = mid.get(k);
      if (id === undefined) {
        id = P.length / 3;
        P.push((P[a * 3] + P[b * 3]) / 2, (P[a * 3 + 1] + P[b * 3 + 1]) / 2, (P[a * 3 + 2] + P[b * 3 + 2]) / 2);
        mid.set(k, id);
      }
      return id;
    };
    const nf: number[] = [], ns: boolean[] = [];
    for (let f = 0; f < faces.length; f += 3) {
      const [a, b, c] = [faces[f], faces[f + 1], faces[f + 2]];
      const ab = m(a, b), bc = m(b, c), ca = m(c, a);
      nf.push(a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca);
      for (let q = 0; q < 4; q++) ns.push(isSkin[f / 3]);
    }
    faces = nf;
    isSkin = ns;
  }
  let skin: number[] = [];
  for (let f = 0; f < faces.length; f += 3) if (isSkin[f / 3]) skin.push(faces[f], faces[f + 1], faces[f + 2]);
  // drop subdivision vertices that only lie inside the mouth/eye openings (original ids stay)
  const nOrig = parsed.positions.length / 3;
  if (P.length / 3 > nOrig) {
    const used = new Uint8Array(P.length / 3);
    for (const v of skin) used[v] = 1;
    const remap = new Int32Array(P.length / 3);
    let next = nOrig;
    for (let v = 0; v < P.length / 3; v++) remap[v] = v < nOrig ? v : used[v] ? next++ : -1;
    const P2 = P.slice(0, nOrig * 3);
    for (let v = nOrig; v < P.length / 3; v++) if (remap[v] >= 0) P2.push(P[v * 3], P[v * 3 + 1], P[v * 3 + 2]);
    const keepFace: number[] = [];
    for (let f = 0; f < faces.length; f += 3) {
      const t = [faces[f], faces[f + 1], faces[f + 2]].map((v) => remap[v]);
      if (t.every((v) => v >= 0)) keepFace.push(...t);
    }
    skin = skin.map((v) => remap[v]);
    faces = keepFace;
    P.length = 0;
    P.push(...P2);
  }
  const nSurf = P.length / 3;

  // --- smoothed outward vertex normals (from the closed surface)
  const N = new Float64Array(nSurf * 3);
  for (let f = 0; f < faces.length; f += 3) {
    const [a, b, c] = [faces[f], faces[f + 1], faces[f + 2]];
    const ux = P[b * 3] - P[a * 3], uy = P[b * 3 + 1] - P[a * 3 + 1], uz = P[b * 3 + 2] - P[a * 3 + 2];
    const vx = P[c * 3] - P[a * 3], vy = P[c * 3 + 1] - P[a * 3 + 1], vz = P[c * 3 + 2] - P[a * 3 + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (const v of [a, b, c]) {
      N[v * 3] += nx; N[v * 3 + 1] += ny; N[v * 3 + 2] += nz;
    }
  }
  const nbrs: Set<number>[] = Array.from({ length: nSurf }, () => new Set<number>());
  for (let f = 0; f < faces.length; f += 3)
    for (let e = 0; e < 3; e++) {
      nbrs[faces[f + e]].add(faces[f + ((e + 1) % 3)]);
      nbrs[faces[f + ((e + 1) % 3)]].add(faces[f + e]);
    }
  const normalize = (arr: Float64Array) => {
    for (let v = 0; v < nSurf; v++) {
      const l = Math.hypot(arr[v * 3], arr[v * 3 + 1], arr[v * 3 + 2]) || 1;
      arr[v * 3] /= l; arr[v * 3 + 1] /= l; arr[v * 3 + 2] /= l;
    }
  };
  normalize(N);
  for (let it = 0; it < 8; it++) {
    const M = new Float64Array(N);
    for (let v = 0; v < nSurf; v++)
      for (const u of nbrs[v]) for (let k = 0; k < 3; k++) M[v * 3 + k] += N[u * 3 + k];
    N.set(M);
    normalize(N);
  }

  // --- landmarks for regions (metres)
  const at = (i: number): [number, number, number] => [P[i * 3], P[i * 3 + 1], P[i * 3 + 2]];
  const m13 = at(13), m14 = at(14);
  const mouthCenter: [number, number, number] = [0, (m13[1] + m14[1]) / 2, (m13[2] + m14[2]) / 2];
  // TMJ pivot: ~1 cm below mouth-line-to-ear level, ~ 7.5 cm behind the lips (assumption).
  const jawPivot: [number, number, number] = [0, mouthCenter[1] + 0.025, mouthCenter[2] - 0.085];

  const lipRim = [...INNER_LIP_UPPER, ...INNER_LIP_LOWER];
  const thicknessAt = (v: number) => {
    const [x, y, z] = at(v);
    const ny = at(168)[1], nz = at(1)[2]; // nasion height, nose-tip depth
    const onNose = Math.abs(x) < 0.018 && y < ny + 0.005 && y > at(2)[1] && z > nz - 0.03;
    if (onNose) return opts.noseThickness;
    // taper toward the inner lip rim, where the canonical surface folds tightly
    let d = Infinity;
    for (const r of lipRim) d = Math.min(d, Math.hypot(x - P[r * 3], y - P[r * 3 + 1], z - P[r * 3 + 2]));
    return opts.thickness * Math.min(1, 0.5 + d / 0.02);
  };

  // --- nodes: layer k (0 = skin) offset inward along -normal
  const L = opts.layers;
  const nNodes = nSurf * (L + 1);
  const rest = new Float64Array(nNodes * 3);
  for (let k = 0; k <= L; k++)
    for (let v = 0; v < nSurf; v++) {
      const d = (thicknessAt(v) * k) / L;
      for (let c = 0; c < 3; c++) rest[(k * nSurf + v) * 3 + c] = P[v * 3 + c] - d * N[v * 3 + c];
    }

  // --- tets: each skin triangle x layer is a prism split into 3 tets with a
  // globally consistent diagonal rule (sorted vertex ids) => conforming mesh.
  const tets: number[] = [];
  const tetTri: number[] = [];
  const tetLayer: number[] = [];
  for (let f = 0; f < skin.length; f += 3) {
    const [v0, v1, v2] = [skin[f], skin[f + 1], skin[f + 2]].sort((a, b) => a - b);
    for (let k = 0; k < L; k++) {
      const o = k * nSurf, u = (k + 1) * nSurf;
      const cand = [
        [o + v0, o + v1, o + v2, u + v0],
        [o + v1, o + v2, u + v0, u + v1],
        [o + v2, u + v0, u + v1, u + v2],
      ];
      for (const t of cand) {
        if (signedVolume(rest, t) < 0) [t[2], t[3]] = [t[3], t[2]];
        tets.push(...t);
        tetTri.push(f / 3);
        tetLayer.push(k);
      }
    }
  }

  // --- bone attachment classification of the deep layer and face rim
  const bone = new Uint8Array(nNodes);
  const rim = new Set<number>();
  const loops = boundaryLoops(skin);
  loops.sort((a, b) => b.length - a.length);
  for (const v of loops[0]) rim.add(v); // outer face boundary
  const classify = (v: number) => {
    const [x, y] = at(v);
    const dx = x / opts.lipFreeRadii[0], dy = (y - mouthCenter[1]) / opts.lipFreeRadii[1];
    if (dx * dx + dy * dy < 1) return BONE_FREE;
    return y < mouthCenter[1] - 0.004 ? BONE_JAW : BONE_SKULL;
  };
  for (let v = 0; v < nSurf; v++) {
    bone[L * nSurf + v] = classify(v);
    if (rim.has(v)) {
      const c = classify(v) === BONE_FREE ? BONE_SKULL : classify(v);
      for (let k = 0; k <= L; k++) bone[k * nSurf + v] = c;
    }
  }

  return {
    nNodes,
    nSurf,
    layers: L,
    rest,
    tets: Uint32Array.from(tets),
    skinTris: Uint32Array.from(skin),
    bone,
    tetTri: Uint32Array.from(tetTri),
    tetLayer: Uint8Array.from(tetLayer),
    mouthCenter,
    jawPivot,
  };
}

export function signedVolume(x: ArrayLike<number>, t: ArrayLike<number>): number {
  const a = t[0] * 3, b = t[1] * 3, c = t[2] * 3, d = t[3] * 3;
  const e1x = x[b] - x[a], e1y = x[b + 1] - x[a + 1], e1z = x[b + 2] - x[a + 2];
  const e2x = x[c] - x[a], e2y = x[c + 1] - x[a + 1], e2z = x[c + 2] - x[a + 2];
  const e3x = x[d] - x[a], e3y = x[d + 1] - x[a + 1], e3z = x[d + 2] - x[a + 2];
  return (e1x * (e2y * e3z - e2z * e3y) - e1y * (e2x * e3z - e2z * e3x) + e1z * (e2x * e3y - e2y * e3x)) / 6;
}
