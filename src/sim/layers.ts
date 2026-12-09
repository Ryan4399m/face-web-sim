// Surfaces for visualising the inner layers: the boundary of each muscle's tets
// and the bone-attached inner surface of the tissue.

import type { FaceMesh } from './faceMesh';
import type { Fibers, TetModel } from './model';
import { deformEmbedded, embedPoints, subdivide, taubinSmooth, type Embedding } from './embed';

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

function makeRender(m: TetModel, pos: number[], tris: number[], subdivisions: number, smoothIters: number): RenderMesh {
  let s = { pos, tris };
  for (let i = 0; i < subdivisions; i++) s = subdivide(s.pos, s.tris);
  const smooth = taubinSmooth(s.pos, s.tris, smoothIters);
  const rest = Float32Array.from(smooth);
  return { rest, tris: Uint32Array.from(s.tris), emb: embedPoints(m, smooth) };
}

/**
 * Detailed render meshes embedded in the coarse simulation: the skin surface
 * subdivided twice and the muscle surfaces subdivided once, Taubin-smoothed at
 * rest, then bound to the tets by barycentric coordinates.
 */
export function renderMeshes(mesh: FaceMesh, m: TetModel, layers: LayerSurfaces, opts = { skinSub: 2, muscleSub: 1 }): { skin: RenderMesh; muscles: RenderMesh[] } {
  const sk = extract(mesh.rest, mesh.skinTris);
  const skin = makeRender(m, sk.pos, sk.tris, opts.skinSub, 6);
  const muscles = layers.muscles.map((t) => {
    const e = extract(mesh.rest, t);
    return makeRender(m, e.pos, e.tris, opts.muscleSub, 12);
  });
  return { skin, muscles };
}

export { deformEmbedded };
