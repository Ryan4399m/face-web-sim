// Surfaces for visualising the inner layers: the boundary of each muscle's tets
// and the bone-attached inner surface of the tissue.

import type { FaceMesh } from './faceMesh';
import { buildTetModel, DEFAULT_MATERIAL, type Fibers, type TetModel } from './model';
import { ribbonPositions } from './anatomy';
import { deformEmbedded, displacementSmoother, embedPoints, smoothDisplacement, loopSubdivide, subdivide, taubinSmooth, type DisplacementSmoother, type Embedding } from './embed';

const FACES = [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]; // outward for a positive tet

/** Boundary triangles (outward-oriented) of the tets selected by `keep`. */
export function boundaryFaces(tets: Uint32Array, keep: (t: number) => boolean): Uint32Array {
  const seen = new Map<string, number[]>();
  const nt = tets.length / 4;
  for (let t = 0; t < nt; t++) {
    if (!keep(t)) continue;
    for (const f of FACES) {
      const tri = f.map((i) => tets[t * 4 + i]);
      const key = [...tri].sort((a, b) => a - b).join(',');
      if (seen.has(key)) seen.delete(key);
      else seen.set(key, tri);
    }
  }
  return Uint32Array.from([...seen.values()].flat());
}

export interface LayerSurfaces {
  muscles: Uint32Array[]; // per muscle instance
  bone: Uint32Array; // inner surface triangles whose nodes are all bone-attached
}

export function layerSurfaces(mesh: FaceMesh, fibers?: Fibers): LayerSurfaces {
  const muscles = (fibers?.names ?? []).map((_, mi) => boundaryFaces(mesh.tets, (t) => fibers!.muscle[t] === mi));
  const all = boundaryFaces(mesh.tets, () => true);
  const bone: number[] = [];
  const skin = new Set<number>();
  for (const v of mesh.skinTris) skin.add(v);
  for (let i = 0; i < all.length; i += 3) {
    const tri = [all[i], all[i + 1], all[i + 2]];
    if (tri.every((v) => mesh.bone[v] > 0 && !skin.has(v))) bone.push(...tri);
  }
  return { muscles, bone: Uint32Array.from(bone) };
}


export interface RenderMesh {
  rest: Float32Array;
  tris: Uint32Array;
  emb: Embedding;
  /** displacement smoothing applied after the embedding each frame (decision log 24) */
  smooth: DisplacementSmoother;
  /** drawn anatomical muscles (decision log 38): (along the fibres, across) per vertex, and whether the ends are tendon */
  uv?: Float32Array;
  tendon?: boolean;
}

/** Taubin passes on the render displacement per frame (0 = plain piecewise-linear embedding) */
/** Taubin passes on the muscle render surfaces at rest (12 before decision log 24: tet staircase outlines showed) */
export const MUSCLE_REST_SMOOTH = 40;
/** rest Taubin passes on the Loop-subdivided skin (was 6 on midpoint subdivision; section 28) */
export const SKIN_REST_SMOOTH = 2;
export const RENDER_SMOOTH_ITERS = { skin: 8, muscle: 8 };

/** out = render-mesh positions for node positions x: embedding, then displacement smoothing */
export function deformRender(r: RenderMesh, x: ArrayLike<number>, out: Float32Array): void {
  deformEmbedded(r.emb, x, out);
  if (r.smooth.iters > 0) smoothDisplacement(r.smooth, out);
}

/** Extract a sub-surface (node-indexed triangles) into its own vertex list. */
function extract(rest: Float64Array, tris: ArrayLike<number>): { pos: number[]; tris: number[] } {
  // vertices in ascending node order, so the skin keeps its node (= MediaPipe) ids
  const ids = [...new Set(Array.from(tris))].sort((a, b) => a - b);
  const map = new Map<number, number>(ids.map((v, i) => [v, i]));
  const pos: number[] = [];
  for (const v of ids) pos.push(rest[v * 3], rest[v * 3 + 1], rest[v * 3 + 2]);
  return { pos, tris: Array.from(tris, (v) => map.get(v)!) };
}

function makeRender(m: TetModel, pos: number[], tris: number[], subdivisions: number, smoothIters: number, dispIters: number, loop = false): RenderMesh {
  let s = { pos, tris };
  for (let i = 0; i < subdivisions; i++) s = loop ? loopSubdivide(s.pos, s.tris) : subdivide(s.pos, s.tris);
  if (loop) {
    // keep the surface through the simulation's skin nodes: Loop moves the original vertices
    // (approximating scheme), up to a few mm at the lips, which made the drawn lip edge drift
    // from the simulated one. Add back that offset, spread to the new vertices by midpoint
    // subdivision (same vertex order), so the skin stays smooth but interpolates the nodes.
    let off = { pos: pos.map((v, i) => v - s.pos[i]), tris };
    for (let i = 0; i < subdivisions; i++) off = subdivide(off.pos, off.tris);
    s = { pos: s.pos.map((v, i) => v + off.pos[i]), tris: s.tris };
  }
  const smooth = taubinSmooth(s.pos, s.tris, smoothIters);
  const rest = Float32Array.from(smooth);
  return { rest, tris: Uint32Array.from(s.tris), emb: embedPoints(m, smooth), smooth: displacementSmoother(rest, s.tris, dispIters) };
}

/**
 * Detailed render meshes embedded in the coarse simulation: the skin surface
 * subdivided twice and the muscle surfaces subdivided once, Taubin-smoothed at
 * rest, then bound to the tets by barycentric coordinates.
 */
export function renderMeshes(mesh: FaceMesh, m: TetModel, layers: LayerSurfaces, opts = { skinSub: 2, muscleSub: 1, skinSmooth: RENDER_SMOOTH_ITERS.skin, muscleSmooth: RENDER_SMOOTH_ITERS.muscle }): { skin: RenderMesh; muscles: RenderMesh[] } {
  // drawn points are given on the mesh as built, so bind them there even if the tissue is stress-free in another shape
  if (m.rest.some((v, i) => v !== mesh.rest[i])) m = { ...buildTetModel(mesh.rest, mesh.tets, DEFAULT_MATERIAL), fiber: m.fiber };
  const sk = extract(mesh.rest, mesh.skinTris);
  const skin = makeRender(m, sk.pos, sk.tris, opts.skinSub, SKIN_REST_SMOOTH, opts.skinSmooth, true); // Loop subdivision: smooth skin (section 28)
  const rb = m.fiber?.ribbons;
  const muscles = layers.muscles.map((t, i) => {
    // anatomical muscles (decision log 38): drawn from their own smooth shape, embedded like the skin
    if (rb?.[i] && rb[i].tris.length) return { ...makeRender(m, ribbonPositions(mesh, rb[i]), Array.from(rb[i].tris), 0, 0, opts.muscleSmooth), uv: rb[i].uv, tendon: rb[i].tendon };
    const e = extract(mesh.rest, t);
    return makeRender(m, e.pos, e.tris, opts.muscleSub, MUSCLE_REST_SMOOTH, opts.muscleSmooth);
  });
  return { skin, muscles };
}

export { deformEmbedded };
