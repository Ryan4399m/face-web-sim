// Surfaces for visualising the inner layers: the boundary of each muscle's tets
// and the bone-attached inner surface of the tissue.

import type { FaceMesh } from './faceMesh';
import type { Fibers } from './model';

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
