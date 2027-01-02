// Builds a layered tetrahedral soft-tissue mesh from the MediaPipe canonical face
// surface. The outer layer keeps the MediaPipe vertex indices (node id == landmark id),
// so landmark targets and video measurements share one index space.
//
// Geometry assumptions (flagged, not measured): uniform tissue thickness except a
// thinner nasal dorsum; bone attachment regions are coarse anatomical masks.

import { EYE_A, EYE_B, INNER_LIP_LOWER, INNER_LIP_UPPER } from './landmarks';
import { bonePoints, PointGrid, type SkullGeometry } from './skull';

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
  /** the same below the mouth line, where the vestibule is deeper (m; default = lipFreeRadii[1]) */
  lipFreeLower?: number;
  /** with a skull: end the lip tissue TEETH_CLEARANCE in front of the teeth and alveolar bone (decision log 24) */
  fitToTeeth?: boolean;
  /**
   * with a skull: where the bone lies closer to the skin than `thickness`, end the tissue BONE_CLEARANCE in
   * front of it, over the whole face (decision log 55; default on). Off: a uniform 12 mm outside the mouth region, whose
   * deep half is inside the forehead and brow bone.
   */
  fitToBone?: boolean;
  /** Midpoint subdivisions of the surface before extrusion (each = 4x triangles); original ids are kept. */
  subdivide?: number;
  /** Close the face into a full head (cranium cap generated behind the face mask). */
  head?: HeadOptions;
  /**
   * Registered skull, mandible and teeth (public/anatomy/skull.bin). When given:
   * the jaw hinge is at the condyles, deep nodes attach to the nearer bone
   * (mandible + lower teeth = jaw, else skull), and the head cap follows the
   * cranium (scalp thickness outside the bone) instead of the ellipsoid.
   */
  skull?: SkullGeometry;
}

export interface HeadOptions {
  /** rings of the cap between the face rim and the back pole */
  rings: number;
  /** scalp soft-tissue thickness (m) over the cranium */
  scalpThickness: number;
  /**
   * 'simulate': the scalp is soft tissue on the skull like the face;
   * 'rigid': every node of the cap (and the old face rim) is fixed to the bone,
   * so the back of the head is drawn but costs (almost) nothing to simulate.
   */
  scalp: 'simulate' | 'rigid';
}

/**
 * Head shape (ASSUMPTION): ellipsoid fitted to an adult head around the MediaPipe
 * face (width 15.6 cm, height 22 cm, length 20 cm), centre in canonical metres.
 */
export const HEAD_ELLIPSOID = { center: [0, 0.01, -0.025] as [number, number, number], radii: [0.078, 0.11, 0.1] as [number, number, number] };
export const DEFAULT_HEAD: HeadOptions = { rings: 10, scalpThickness: 0.006, scalp: 'simulate' };

export const DEFAULT_FACE_OPTIONS: FaceMeshOptions = {
  thickness: 0.012,
  noseThickness: 0.005,
  layers: 3,
  lipFreeRadii: [0.03, 0.017],
};

export interface FaceMesh {
  nNodes: number;
  nSurf: number; // nodes [0, nSurf) are the skin surface (MediaPipe ids)
  /** surface vertices [0, nFace) are the face mask, the rest the generated back of the head; undefined: no such split (rig files) */
  nFace?: number;
  layers: number;
  /** landmark id -> node it drives, where a rig file says so (see FaceSim.landmarkNode) */
  landmarkNodes?: Map<number, number>;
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
  const nFace = P.length / 3; // vertices of the face mask (MediaPipe ids first)
  let faceRim: number[] = [];
  if (opts.head) {
    faceRim = boundaryLoops(skin).sort((a, b) => b.length - a.length)[0];
    const cap = buildCap(P, faceRim, opts.head.rings, opts.skull ? craniumRadius(opts.skull, opts.head.scalpThickness) : undefined);
    for (const t of cap) skin.push(t);
    for (let f = 0; f < cap.length; f += 3) faces.push(cap[f], cap[f + 1], cap[f + 2]);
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
  // With a skull: midpoint of the two condyle heads.
  const jawPivot: [number, number, number] = opts.skull ? [...opts.skull.meta.jawPivot] : [0, mouthCenter[1] + 0.025, mouthCenter[2] - 0.085];

  const lipRim = [...INNER_LIP_UPPER, ...INNER_LIP_LOWER];
  const capRing = new Float64Array(nSurf); // 0 on the face, ring fraction on the cap
  if (opts.head) {
    const C = HEAD_ELLIPSOID.center;
    for (let v = nFace; v < nSurf; v++) {
      // distance from the face rim along the cap, as a fraction of the way to the back pole
      let d = Infinity;
      for (const r of faceRim) d = Math.min(d, Math.hypot(P[v * 3] - P[r * 3], P[v * 3 + 1] - P[r * 3 + 1], P[v * 3 + 2] - P[r * 3 + 2]));
      capRing[v] = Math.min(1, d / 0.04);
      void C;
    }
  }
  // distance from a face vertex along -normal to the first tooth or bone triangle near the
  // mouth (undefined: none within the tissue thickness)
  let toothDepth: ((v: number) => number | undefined) | undefined;
  if (opts.skull && opts.fitToTeeth !== false) {
    const tris: number[] = [];
    const [, my, mz] = mouthCenter;
    for (const p of opts.skull.parts) {
      const X = p.positions, I = p.indices;
      for (let t = 0; t < I.length; t += 3) {
        const a = I[t] * 3;
        if (Math.abs(X[a]) > 0.05 || X[a + 1] < my - 0.05 || X[a + 1] > my + 0.035 || X[a + 2] < mz - 0.045) continue;
        for (let q = 0; q < 3; q++) for (let c = 0; c < 3; c++) tris.push(X[I[t + q] * 3 + c]);
      }
    }
    toothDepth = (v: number) => {
      const [x, y, z] = at(v);
      if (v >= nFace || Math.abs(x) > 0.045 || Math.abs(y - my) > 0.04) return undefined;
      return rayHit(tris, x, y, z, -N[v * 3], -N[v * 3 + 1], -N[v * 3 + 2], opts.thickness + TEETH_CLEARANCE);
    };
  }
  // the same for the bone under the rest of the face (decision log 55)
  const boneDepth = new Float64Array(nFace).fill(Infinity);
  if (opts.skull && opts.fitToBone !== false) {
    const tris: number[] = [];
    for (const p of opts.skull.parts) {
      if (p.kind !== 'bone') continue;
      for (let t = 0; t < p.indices.length; t++) for (let c = 0; c < 3; c++) tris.push(p.positions[p.indices[t] * 3 + c]);
    }
    const used = new Uint8Array(nSurf);
    for (const v of skin) used[v] = 1;
    const reach = opts.thickness + BONE_CLEARANCE;
    for (let v = 0; v < nFace; v++) {
      if (!used[v]) continue;
      const [x, y, z] = at(v), near: number[] = [];
      for (let t = 0; t < tris.length; t += 9) {
        // only triangles whose box comes within reach of the vertex
        let far = false;
        for (let c = 0; c < 3 && !far; c++) {
          const q = [x, y, z][c], a = tris[t + c], b = tris[t + 3 + c], d = tris[t + 6 + c];
          far = Math.min(a, b, d) > q + reach || Math.max(a, b, d) < q - reach;
        }
        if (!far) for (let q = 0; q < 9; q++) near.push(tris[t + q]);
      }
      boneDepth[v] = rayHit(near, x, y, z, -N[v * 3], -N[v * 3 + 1], -N[v * 3 + 2], reach) ?? Infinity;
    }
  }
  const thicknessAt = (v: number, fit = true) => {
    if (opts.head && v >= nFace) return opts.thickness + (opts.head.scalpThickness - opts.thickness) * capRing[v];
    const [x, y, z] = at(v);
    const ny = at(168)[1], nz = at(1)[2]; // nasion height, nose-tip depth
    const onNose = Math.abs(x) < 0.018 && y < ny + 0.005 && y > at(2)[1] && z > nz - 0.03;
    const onBone = Math.max(MIN_BONE_THICKNESS, boneDepth[v] - BONE_CLEARANCE);
    if (onNose) return Math.min(opts.noseThickness, onBone);
    // taper toward the inner lip rim, where the canonical surface folds tightly
    let d = Infinity;
    for (const r of lipRim) d = Math.min(d, Math.hypot(x - P[r * 3], y - P[r * 3 + 1], z - P[r * 3 + 2]));
    const t = Math.min(opts.thickness * Math.min(1, 0.5 + d / 0.02), onBone);
    // stop the tissue in front of the teeth and alveolar bone (decision log 24): the
    // canonical face is not shaped around these teeth, and 99 nodes of a uniform 12 mm
    // extrusion lay inside them at rest, where contact cannot act (it would hold them inside)
    const hit = fit ? toothDepth?.(v) : undefined;
    return hit === undefined ? t : Math.max(MIN_LIP_THICKNESS, Math.min(t, hit - TEETH_CLEARANCE));
  };

  // --- nodes: layer k (0 = skin) offset inward along -normal
  const L = opts.layers;
  const nNodes = nSurf * (L + 1);
  const rest = new Float64Array(nNodes * 3);
  const thick = new Float64Array(nSurf);
  for (let v = 0; v < nSurf; v++) thick[v] = thicknessAt(v);
  if (toothDepth) {
    // the teeth clamp is a step in thickness from one vertex to the next, which shows up as
    // folds on the skin; spread the clamp's DEFICIT (raw - clamped) by max-averaging, so it
    // falls off over a few rings (never less than the clamp, so the tissue still stays in
    // front of the teeth) without touching thin regions that are not near the teeth
    const raw = new Float64Array(nSurf);
    for (let v = 0; v < nSurf; v++) raw[v] = thicknessAt(v, false);
    const nb: number[][] = Array.from({ length: nSurf }, () => []);
    for (let f = 0; f < skin.length; f += 3)
      for (let q = 0; q < 3; q++) nb[skin[f + q]].push(skin[f + (q + 1) % 3], skin[f + (q + 2) % 3]);
    let def = raw.map((r, v) => r - thick[v]);
    for (let it = 0; it < THICKNESS_SMOOTH_ITERS; it++) {
      const prev = def;
      def = prev.slice();
      for (let v = 0; v < nFace; v++) {
        if (!nb[v].length) continue;
        let s = 0;
        for (const w of nb[v]) s += prev[w];
        def[v] = Math.max(prev[v], 0.5 * prev[v] + (0.5 * s) / nb[v].length);
      }
    }
    for (let v = 0; v < nFace; v++) thick[v] = Math.max(Math.min(raw[v], MIN_LIP_THICKNESS), raw[v] - def[v], 0);
    for (let v = 0; v < nFace; v++) thick[v] = Math.min(thick[v], thicknessAt(v));
  }
  for (let k = 0; k <= L; k++)
    for (let v = 0; v < nSurf; v++) {
      const d = (thick[v] * k) / L;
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
  if (!opts.head) {
    const loops = boundaryLoops(skin);
    loops.sort((a, b) => b.length - a.length);
    for (const v of loops[0]) rim.add(v); // outer face boundary
  } else if (opts.head.scalp === 'rigid') {
    for (const v of faceRim) rim.add(v); // the old rim stays fixed, as without the cap
    for (let v = nFace; v < nSurf; v++) rim.add(v);
  }
  let nearerBone: ((v: number) => number) | undefined;
  if (opts.skull) {
    const jawG = new PointGrid(Float32Array.from([...bonePoints(opts.skull, 'jaw')]), 0.008);
    const skullG = new PointGrid(Float32Array.from([...bonePoints(opts.skull, 'skull')]), 0.008);
    nearerBone = (v: number) => {
      const o = (L * nSurf + v) * 3; // the deep node decides
      const [x, y, z] = [rest[o], rest[o + 1], rest[o + 2]];
      const dS = skullG.nearest(x, y, z).d;
      return jawG.nearest(x, y, z, Math.min(dS, 0.2)).d < dS ? BONE_JAW : BONE_SKULL; // search the jaw only as far as the skull
    };
  }
  const classify = (v: number) => {
    const [x, y, z] = at(v);
    if (nearerBone) {
      const dx = x / opts.lipFreeRadii[0], dy = (y - mouthCenter[1]) / (y < mouthCenter[1] ? opts.lipFreeLower ?? opts.lipFreeRadii[1] : opts.lipFreeRadii[1]);
      if (v < nFace && dx * dx + dy * dy < 1) return BONE_FREE;
      return nearerBone(v);
    }
    // cap (back and underside of the head): jaw in front of the TMJ below the mouth line, else skull
    if (v >= nFace) return y < mouthCenter[1] - 0.004 && z > jawPivot[2] ? BONE_JAW : BONE_SKULL;
    const dx = x / opts.lipFreeRadii[0], dy = (y - mouthCenter[1]) / (y < mouthCenter[1] ? opts.lipFreeLower ?? opts.lipFreeRadii[1] : opts.lipFreeRadii[1]);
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
    nFace,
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

/**
 * Cranium cap: rings from the face rim toward the back pole of HEAD_ELLIPSOID,
 * by spherical interpolation of directions in ellipsoid-normalised space. New
 * vertices are appended to P; returns triangles oriented outward.
 */
/**
 * Radius of the head surface (cranium + scalp) as seen from HEAD_ELLIPSOID.center,
 * per direction: max radius of cranium vertices in its 3-degree latitude/longitude bin
 * (empty bin: mean of filled neighbours); NaN where no bone (below the skull base / face openings).
 */
function craniumRadius(g: SkullGeometry, scalp: number): (d: number[]) => number {
  const [cx, cy, cz] = HEAD_ELLIPSOID.center;
  const NB = 60, MB = 120; // 3-degree bins
  const bins = new Float64Array(NB * MB).fill(NaN);
  const pts = bonePoints(g, 'skull', 'bone');
  const bin = (d: number[]) => {
    const la = Math.min(NB - 1, Math.floor(((Math.asin(Math.max(-1, Math.min(1, d[1]))) / Math.PI) + 0.5) * NB));
    const lo = Math.min(MB - 1, Math.floor(((Math.atan2(d[0], d[2]) / Math.PI + 1) / 2) * MB));
    return [la, lo];
  };
  for (let i = 0; i < pts.length; i += 3) {
    const v = [pts[i] - cx, pts[i + 1] - cy, pts[i + 2] - cz];
    const r = Math.hypot(v[0], v[1], v[2]);
    const [la, lo] = bin(v.map((c) => c / r));
    const k = la * MB + lo;
    if (!(bins[k] >= r)) bins[k] = r;
  }
  return (d: number[]) => {
    const [la, lo] = bin(d);
    let r = bins[la * MB + lo];
    // empty bin: mean of the filled neighbours
    if (Number.isNaN(r)) {
      let s = 0, n = 0;
      for (let a = -1; a <= 1; a++)
        for (let b = -1; b <= 1; b++) {
          const l = la + a;
          if (l < 0 || l >= NB) continue;
          const x = bins[l * MB + ((lo + b + MB) % MB)];
          if (!Number.isNaN(x)) { s += x; n++; }
        }
      r = n ? s / n : NaN;
    }
    return r + scalp;
  };
}

/** smoothing passes of the cap radius field (section 28) */
const CAP_SMOOTH = 6;
function buildCap(P: number[], rim: number[], rings: number, radius?: (d: number[]) => number): number[] {
  // Decision log 28. The cap is a disk glued to the face rim: concentric rings from the
  // rim (s = 0) to the back pole (s = 1), each ring with as many vertices as its length
  // allows at the rim's edge length (so triangles stay near-equilateral and the pole has
  // valence ~6, not one vertex per rim vertex, which made a star-shaped crimp at the back).
  // Angles start at the top midline and run by rim arc length, so a mirror-symmetric rim
  // gives a mirror-symmetric cap; the cranium radius is averaged with its mirror image.
  const [cx, cy, cz] = HEAD_ELLIPSOID.center, [ax, ay, az] = HEAD_ELLIPSOID.radii;
  const pole = [0, 0, -1];
  // start the rim at its top midline vertex, oriented so the angle increases toward +x
  let n = rim.length;
  let top = 0;
  for (let i = 1; i < n; i++) if (Math.abs(P[rim[i] * 3]) < 1e-4 && P[rim[i] * 3 + 1] > P[rim[top] * 3 + 1]) top = i;
  if (!(Math.abs(P[rim[top] * 3]) < 1e-4)) for (let i = 1; i < n; i++) if (P[rim[i] * 3 + 1] > P[rim[top] * 3 + 1]) top = i;
  rim = [...rim.slice(top), ...rim.slice(0, top)];
  if (P[rim[1] * 3] < P[rim[n - 1] * 3]) rim = [rim[0], ...rim.slice(1).reverse()];
  n = rim.length;
  const dirs = rim.map((v) => {
    const q = [(P[v * 3] - cx) / ax, (P[v * 3 + 1] - cy) / ay, (P[v * 3 + 2] - cz) / az];
    const l = Math.hypot(q[0], q[1], q[2]);
    return { d: q.map((c) => c / l), rho: l };
  });
  // rim angle by arc length, symmetrised: phi(i) and 2 pi - phi(n - i) averaged
  const len = [0];
  for (let i = 1; i <= n; i++) {
    const u = rim[i - 1], v = rim[i % n];
    len.push(len[i - 1] + Math.hypot(P[u * 3] - P[v * 3], P[u * 3 + 1] - P[v * 3 + 1], P[u * 3 + 2] - P[v * 3 + 2]));
  }
  const total = len[n], spacing = total / n;
  const phi = rim.map((_, i) => (2 * Math.PI * len[i]) / total);
  const phiS = phi.map((f, i) => (i === 0 ? 0 : 0.5 * (f + (2 * Math.PI - phi[n - i]))));
  // ellipsoid-space point of the cap at (s, angle): rim direction interpolated by angle,
  // slerped toward the pole; radius blends from the rim's rho to the ellipsoid (1)
  const rimAt = (f: number) => {
    let i = 0;
    while (i + 1 < n && phiS[i + 1] <= f) i++;
    const f0 = phiS[i], f1 = i + 1 < n ? phiS[i + 1] : 2 * Math.PI, t = (f - f0) / (f1 - f0 || 1);
    const a = dirs[i], b = dirs[(i + 1) % n];
    const d = a.d.map((c, k) => c * (1 - t) + b.d[k] * t), l = Math.hypot(d[0], d[1], d[2]);
    return { d: d.map((c) => c / l), rho: a.rho * (1 - t) + b.rho * t };
  };
  const point = (s: number, f: number, k: number) => {
    const { d, rho } = rimAt(f);
    const om = Math.acos(Math.max(-1, Math.min(1, d[0] * pole[0] + d[1] * pole[1] + d[2] * pole[2])));
    const so = Math.sin(om) || 1e-9;
    const a = Math.sin((1 - s) * om) / so, b = Math.sin(s * om) / so;
    const r = rho + (1 - rho) * Math.min(1, k / 2);
    const u = [0, 1, 2].map((c) => (a * d[c] + b * pole[c]) * r);
    return [cx + u[0] * ax, cy + u[1] * ay, cz + u[2] * az];
  };
  const ringIds: number[][] = [rim];
  const ringPhi: number[][] = [phiS];
  for (let k = 1; k < rings; k++) {
    const s = k / rings;
    let per = 0, prev = point(s, 0, k);
    for (let j = 1; j <= 72; j++) {
      const q = point(s, (2 * Math.PI * j) / 72, k);
      per += Math.hypot(q[0] - prev[0], q[1] - prev[1], q[2] - prev[2]);
      prev = q;
    }
    const m = Math.max(6, Math.round(per / spacing));
    const ids: number[] = [], fs: number[] = [];
    for (let j = 0; j < m; j++) {
      const f = (2 * Math.PI * j) / m;
      ids.push(P.length / 3);
      fs.push(f);
      P.push(...point(s, f, k));
    }
    ringIds.push(ids);
    ringPhi.push(fs);
  }
  const poleId = P.length / 3;
  P.push(cx, cy, cz - az);
  const tris: number[] = [];
  const out = (a: number, b: number, c: number) => {
    // orient so the normal points away from the head centre
    const ux = P[b * 3] - P[a * 3], uy = P[b * 3 + 1] - P[a * 3 + 1], uz = P[b * 3 + 2] - P[a * 3 + 2];
    const vx = P[c * 3] - P[a * 3], vy = P[c * 3 + 1] - P[a * 3 + 1], vz = P[c * 3 + 2] - P[a * 3 + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const gx = (P[a * 3] + P[b * 3] + P[c * 3]) / 3 - cx, gy = (P[a * 3 + 1] + P[b * 3 + 1] + P[c * 3 + 1]) / 3 - cy, gz = (P[a * 3 + 2] + P[b * 3 + 2] + P[c * 3 + 2]) / 3 - cz;
    if (nx * gx + ny * gy + nz * gz >= 0) tris.push(a, b, c);
    else tris.push(a, c, b);
  };
  // zip consecutive rings by angle (advance on the ring whose next vertex has the smaller angle)
  for (let k = 0; k + 1 < ringIds.length; k++) {
    const A = ringIds[k], FA = ringPhi[k], B = ringIds[k + 1], FB = ringPhi[k + 1];
    let i = 0, j = 0;
    while (i < A.length || j < B.length) {
      const nextA = i < A.length ? (i + 1 < A.length ? FA[i + 1] : 2 * Math.PI) : Infinity;
      const nextB = j < B.length ? (j + 1 < B.length ? FB[j + 1] : 2 * Math.PI) : Infinity;
      if (nextA <= nextB) { out(A[i], A[(i + 1) % A.length], B[j % B.length]); i++; }
      else { out(A[i % A.length], B[j], B[(j + 1) % B.length]); j++; }
    }
  }
  const last = ringIds[ringIds.length - 1];
  for (let i = 0; i < last.length; i++) out(last[i], last[(i + 1) % last.length], poleId);
  if (radius) {
    // Conform the cap to the cranium: per cap vertex, the ellipsoid radius is replaced by
    // the cranium radius (+ scalp) in its direction, averaged with the mirror direction (the
    // registered skull is not exactly symmetric), faded out toward the underside (no bone
    // below the skull base; neck not modelled); then smoothed on the cap graph, rim fixed.
    const ids = [...ringIds.slice(1).flat(), poleId];
    const R = new Map<number, number>();
    for (const v of rim) R.set(v, Math.hypot(P[v * 3] - cx, P[v * 3 + 1] - cy, P[v * 3 + 2] - cz));
    const sym = (d: number[]) => {
      const a = radius(d), b = radius([-d[0], d[1], d[2]]);
      return Number.isNaN(a) ? b : Number.isNaN(b) ? a : 0.5 * (a + b);
    };
    for (const v of ids) {
      const g = [P[v * 3] - cx, P[v * 3 + 1] - cy, P[v * 3 + 2] - cz];
      const re = Math.hypot(g[0], g[1], g[2]);
      const d = g.map((c) => c / re);
      const rs = sym(d);
      const under = Math.min(1, Math.max(0, (d[1] + 0.45) / 0.35)); // 0 below dir.y -0.45, 1 above -0.1
      R.set(v, Number.isNaN(rs) ? re : re + under * (rs - re));
    }
    const nb = new Map<number, Set<number>>();
    for (let t = 0; t < tris.length; t += 3)
      for (let e = 0; e < 3; e++) {
        const u = tris[t + e], w = tris[t + ((e + 1) % 3)];
        if (!nb.has(u)) nb.set(u, new Set());
        if (!nb.has(w)) nb.set(w, new Set());
        nb.get(u)!.add(w); nb.get(w)!.add(u);
      }
    for (let it = 0; it < CAP_SMOOTH; it++) {
      const next = new Map(R);
      for (const v of ids) {
        const ns = [...nb.get(v)!];
        next.set(v, 0.5 * R.get(v)! + (0.5 * ns.reduce((a, u) => a + R.get(u)!, 0)) / ns.length);
      }
      for (const [v, r] of next) R.set(v, r);
    }
    // the zipped triangulation is not mirror-symmetric, so the smoothing is not either:
    // average each vertex with its mirror twin (same ring, angle 2 pi - phi)
    for (const ids_k of ringIds.slice(1)) {
      const m = ids_k.length;
      for (let j = 1; j < m; j++) {
        const a = ids_k[j], b = ids_k[m - j];
        if (a < b) { const r = 0.5 * (R.get(a)! + R.get(b)!); R.set(a, r); R.set(b, r); }
      }
    }
    for (const v of ids) {
      const g = [P[v * 3] - cx, P[v * 3 + 1] - cy, P[v * 3 + 2] - cz];
      const l = Math.hypot(g[0], g[1], g[2]), r = R.get(v)!;
      for (let c = 0; c < 3; c++) P[v * 3 + c] = [cx, cy, cz][c] + (g[c] / l) * r;
    }
  }
  return tris;
}

export function signedVolume(x: ArrayLike<number>, t: ArrayLike<number>): number {
  const a = t[0] * 3, b = t[1] * 3, c = t[2] * 3, d = t[3] * 3;
  const e1x = x[b] - x[a], e1y = x[b + 1] - x[a + 1], e1z = x[b + 2] - x[a + 2];
  const e2x = x[c] - x[a], e2y = x[c + 1] - x[a + 1], e2z = x[c + 2] - x[a + 2];
  const e3x = x[d] - x[a], e3y = x[d + 1] - x[a + 1], e3z = x[d + 2] - x[a + 2];
  return (e1x * (e2y * e3z - e2z * e3y) - e1y * (e2x * e3z - e2z * e3x) + e1z * (e2x * e3y - e2y * e3x)) / 6;
}

/** Tissue kept between the deepest layer and the teeth/bone in front of them (m). */
export const TEETH_CLEARANCE = 0.0015;
/** Thinnest lip tissue allowed by that clamp (m). */
export const MIN_LIP_THICKNESS = 0.004;
/** Gap between the deepest tissue layer and the bone under it (m), and the thinnest tissue over bone (m); decision log 55. */
export const BONE_CLEARANCE = 0.0005;
export const MIN_BONE_THICKNESS = 0.0025;
/** min-averaging passes over the teeth-clamped thickness field */
export const THICKNESS_SMOOTH_ITERS = 6;

/** Distance along the unit ray (o, d) to the nearest triangle of `tris` (flat xyz x 3), or undefined beyond maxT. */
export function rayHit(tris: number[], ox: number, oy: number, oz: number, dx: number, dy: number, dz: number, maxT: number): number | undefined {
  let best = maxT;
  for (let t = 0; t < tris.length; t += 9) {
    const ax = tris[t], ay = tris[t + 1], az = tris[t + 2];
    const e1x = tris[t + 3] - ax, e1y = tris[t + 4] - ay, e1z = tris[t + 5] - az;
    const e2x = tris[t + 6] - ax, e2y = tris[t + 7] - ay, e2z = tris[t + 8] - az;
    const px = dy * e2z - dz * e2y, py = dz * e2x - dx * e2z, pz = dx * e2y - dy * e2x;
    const det = e1x * px + e1y * py + e1z * pz;
    if (Math.abs(det) < 1e-18) continue;
    const sx = ox - ax, sy = oy - ay, sz = oz - az;
    const u = (sx * px + sy * py + sz * pz) / det;
    if (u < 0 || u > 1) continue;
    const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
    const w = (dx * qx + dy * qy + dz * qz) / det;
    if (w < 0 || u + w > 1) continue;
    const d = (e2x * qx + e2y * qy + e2z * qz) / det;
    if (d > 0 && d < best) best = d;
  }
  return best < maxT ? best : undefined;
}
