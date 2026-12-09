// Rig file format (JSON, version 1) so a lab rig (e.g. tet meshes exported from the
// Maya + Ziva scene) can replace the generic anatomy. Loaded files stay in the
// browser: nothing is uploaded, so private lab geometry is not published.
//
// All lengths in metres, +y up, +z out of the face.
//
// {
//   "format": "face-web-sim-rig", "version": 1,
//   "nodes": [x0, y0, z0, x1, ...],              // rest positions
//   "tets": [a, b, c, d, ...],                    // positively oriented
//   "skinTris": [a, b, c, ...],                   // outward-facing skin surface (node ids)
//   "bone": [0|1|2, ...],                         // per node: 0 free, 1 skull, 2 jaw
//   "tetIsSkin": [0|1, ...],                      // per tet: 1 = skin material
//   "muscles": [{ "name": "...", "sigma": 1.5e5 }], // optional
//   "tetMuscle": [-1|i, ...],                     // per tet muscle index (optional)
//   "fiberDir": [dx, dy, dz, ...],                // per tet unit rest fibre direction (optional)
//   "jawPivot": [x, y, z],                        // TMJ axis passes through here, along +x
//   "mouthCenter": [x, y, z],                     // nodes below this y ride on the jaw as landmark carriers
//   "controls": [{ "id": nodeId, "name": "...", "node": muscleNodeId }] // draggable landmarks;
//                                                 // node (optional): the muscle node the landmark drives
// }

import { signedVolume, type FaceMesh } from './faceMesh';
import type { Fibers } from './model';
import type { NamedLandmark } from './landmarks';

export interface RigFile {
  format: 'face-web-sim-rig';
  version: 1;
  nodes: number[];
  tets: number[];
  skinTris: number[];
  bone: number[];
  tetIsSkin: number[];
  muscles?: { name: string; sigma: number }[];
  tetMuscle?: number[];
  fiberDir?: number[];
  jawPivot: [number, number, number];
  mouthCenter: [number, number, number];
  controls: NamedLandmark[];
}

export interface LoadedRig {
  mesh: FaceMesh;
  fibers?: Fibers;
  controls: NamedLandmark[];
}

export function exportRig(mesh: FaceMesh, fibers: Fibers | undefined, controls: NamedLandmark[], landmarkNode?: (id: number) => number): RigFile {
  const round = (v: number) => Math.round(v * 1e7) / 1e7; // 0.1 micrometre
  return {
    format: 'face-web-sim-rig',
    version: 1,
    nodes: Array.from(mesh.rest, round),
    tets: Array.from(mesh.tets),
    skinTris: Array.from(mesh.skinTris),
    bone: Array.from(mesh.bone),
    tetIsSkin: Array.from(mesh.tetLayer, (l) => (l === 0 ? 1 : 0)),
    muscles: fibers ? fibers.names.map((name, i) => ({ name, sigma: fibers.sigma[i] })) : undefined,
    tetMuscle: fibers ? Array.from(fibers.muscle) : undefined,
    fiberDir: fibers ? Array.from(fibers.dir, round) : undefined,
    jawPivot: mesh.jawPivot,
    mouthCenter: mesh.mouthCenter,
    controls: landmarkNode ? controls.map((c) => ({ ...c, node: landmarkNode(c.id) })) : controls,
  };
}

/** Validate a rig and renumber nodes so skin nodes come first (the renderer needs that). */
export function loadRig(r: RigFile): LoadedRig {
  if (r.format !== 'face-web-sim-rig' || r.version !== 1) throw new Error('not a face-web-sim rig v1 file');
  const n = r.nodes.length / 3;
  const nt = r.tets.length / 4;
  if (!Number.isInteger(n) || !Number.isInteger(nt) || r.skinTris.length % 3) throw new Error('array lengths are not multiples of 3/4');
  if (r.bone.length !== n) throw new Error(`bone has ${r.bone.length} entries, expected ${n}`);
  if (r.tetIsSkin.length !== nt) throw new Error(`tetIsSkin has ${r.tetIsSkin.length} entries, expected ${nt}`);
  for (const v of [...r.tets, ...r.skinTris]) if (!(v >= 0 && v < n)) throw new Error(`node index ${v} out of range`);
  // skin nodes first (ascending old id, so an already-ordered rig keeps its ids)
  const perm: number[] = [...new Set(r.skinTris)].sort((a, b) => a - b); // new -> old
  const inv = new Int32Array(n).fill(-1);
  perm.forEach((old, i) => (inv[old] = i));
  const nSurf = perm.length;
  for (let v = 0; v < n; v++) if (inv[v] < 0) { inv[v] = perm.length; perm.push(v); }
  const rest = new Float64Array(n * 3);
  const bone = new Uint8Array(n);
  perm.forEach((old, i) => {
    rest.set(r.nodes.slice(old * 3, old * 3 + 3), i * 3);
    bone[i] = r.bone[old];
  });
  const tets = Uint32Array.from(r.tets, (v) => inv[v]);
  for (let t = 0; t < nt; t++) {
    if (!(signedVolume(rest, tets.subarray(t * 4, t * 4 + 4)) > 0)) throw new Error(`tet ${t} is inverted or degenerate`);
  }
  const skinTris = Uint32Array.from(r.skinTris, (v) => inv[v]);
  if (!bone.some((b) => b > 0)) throw new Error('rig has no bone-attached nodes');
  const mesh: FaceMesh = {
    nNodes: n,
    nSurf,
    layers: 1,
    rest,
    tets,
    skinTris,
    bone,
    tetTri: new Uint32Array(nt),
    tetLayer: Uint8Array.from(r.tetIsSkin, (s) => (s ? 0 : 1)),
    mouthCenter: r.mouthCenter,
    jawPivot: r.jawPivot,
  };
  let fibers: Fibers | undefined;
  if (r.muscles?.length) {
    if (r.tetMuscle?.length !== nt || r.fiberDir?.length !== nt * 3) throw new Error('muscles need tetMuscle and fiberDir per tet');
    fibers = {
      names: r.muscles.map((m) => m.name),
      sigma: Float64Array.from(r.muscles, (m) => m.sigma),
      act: new Float64Array(r.muscles.length),
      muscle: Int16Array.from(r.tetMuscle),
      dir: Float64Array.from(r.fiberDir),
    };
  }
  const controls = r.controls.map((c) => ({ id: inv[c.id], name: c.name }));
  const lmNodes = new Map<number, number>();
  for (const c of r.controls) if (c.node !== undefined) lmNodes.set(inv[c.id], inv[c.node]);
  if (lmNodes.size) mesh.landmarkNodes = lmNodes;
  return { mesh, fibers, controls };
}
