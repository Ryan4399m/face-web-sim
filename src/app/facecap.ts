// Face Cap head as the visible skin (decision log section 21).
//
// The model is three.js's example head examples/models/gltf/facecap.glb ("model by
// Face Cap", bannaflak.com), the face the Ideavibes site shows. Its licence is not
// stated in the three.js repository, so it is NOT copied into this repo or the built
// site: the visitor's browser downloads it from the three.js GitHub repository (pinned
// tag, SHA-256 checked), as the Ideavibes site does. If the download fails, the app
// keeps its own smooth skin.

import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { KTX2Loader } from 'three/addons/loaders/KTX2Loader.js';
import { MeshoptDecoder } from 'three/addons/libs/meshopt_decoder.module.js';
import { fitFacecap, type FacecapFit } from '../sim/facecapFit';

export const FACECAP_URL = 'https://raw.githubusercontent.com/mrdoob/three.js/r187/examples/models/gltf/facecap.glb';
const FACECAP_SHA256 = '6bfce6d0fcbb5839f5102b79733007859fef7c5df6d9eb49e2264542810b5f64';
const HEAD_VERTS = 2694;

export interface FacecapAsset {
  head: THREE.Mesh;
  eyes: THREE.Mesh[];
  teeth?: THREE.Mesh;
  /** per head vertex: does the asset's own jawOpen blendshape move it (lower lip / jaw side)? */
  jawSide: Uint8Array;
  /** world-space rest positions in the glTF frame */
  headWorld: Float64Array;
  eyesWorld: Float64Array[];
  teethWorld?: Float64Array;
}

let pending: Promise<FacecapAsset> | undefined;

async function sha256(b: ArrayBuffer): Promise<string> {
  const h = await crypto.subtle.digest('SHA-256', b);
  return [...new Uint8Array(h)].map((x) => x.toString(16).padStart(2, '0')).join('');
}

function worldPositions(o: THREE.Mesh): Float64Array {
  const p = o.geometry.attributes.position, v = new THREE.Vector3(), out = new Float64Array(p.count * 3);
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i).applyMatrix4(o.matrixWorld);
    out[i * 3] = v.x; out[i * 3 + 1] = v.y; out[i * 3 + 2] = v.z;
  }
  return out;
}

/** Download and parse once (cached). */
export function loadFacecap(renderer: THREE.WebGLRenderer): Promise<FacecapAsset> {
  pending ??= (async () => {
    const res = await fetch(FACECAP_URL);
    if (!res.ok) throw new Error(`Face Cap download failed: ${res.status}`);
    const buf = await res.arrayBuffer();
    if ((await sha256(buf)) !== FACECAP_SHA256) throw new Error('Face Cap file changed (SHA-256 mismatch)');
    const ktx2 = new KTX2Loader().setTranscoderPath('./basis/').detectSupport(renderer);
    const gltf = await new GLTFLoader().setKTX2Loader(ktx2).setMeshoptDecoder(MeshoptDecoder).parseAsync(buf, './');
    gltf.scene.updateMatrixWorld(true);
    const meshes: THREE.Mesh[] = [];
    gltf.scene.traverse((o) => (o as THREE.Mesh).isMesh && meshes.push(o as THREE.Mesh));
    const head = meshes.find((m) => m.geometry.attributes.position.count === HEAD_VERTS);
    if (!head) throw new Error('Face Cap head mesh not found');
    // the eyes: the two identical-size meshes other than the head and the teeth (530 vertices each)
    const eyes = meshes.filter((m) => m !== head && m.geometry.attributes.position.count === 530);
    const teeth = meshes.find((m) => m !== head && !eyes.includes(m));
    // the asset's ARKit jawOpen blendshape tells which side of the lip line a vertex is on
    const jawSide = new Uint8Array(HEAD_VERTS);
    const k = head.morphTargetDictionary?.jawOpen;
    const morph = k !== undefined ? head.geometry.morphAttributes.position?.[k] : undefined;
    if (morph) {
      const d = new Float32Array(HEAD_VERTS);
      let mx = 0;
      for (let i = 0; i < HEAD_VERTS; i++) { d[i] = Math.hypot(morph.getX(i), morph.getY(i), morph.getZ(i)); mx = Math.max(mx, d[i]); }
      for (let i = 0; i < HEAD_VERTS; i++) jawSide[i] = d[i] > 0.25 * mx ? 1 : 0;
    }
    return { head, eyes, teeth, jawSide, headWorld: worldPositions(head), eyesWorld: eyes.map(worldPositions), teethWorld: teeth && worldPositions(teeth) };
  })();
  return pending;
}

/**
 * The Face Cap head is open underneath (no neck or skin under the jaw), so from below
 * or behind the simulation's teeth show through. Close its largest boundary loop with a
 * fan to a point 20 mm below the loop. Returns the extra vertex position and triangles.
 */
function closeBottom(pos: Float64Array, index: ArrayLike<number>): { centroid: number[]; tris: number[]; loop: number[] } {
  const next = new Map<number, number>();
  const count = new Map<string, number>();
  for (let t = 0; t < index.length; t += 3)
    for (let k = 0; k < 3; k++) {
      const a = index[t + k], b = index[t + ((k + 1) % 3)];
      const key = a < b ? `${a}_${b}` : `${b}_${a}`;
      count.set(key, (count.get(key) ?? 0) + 1);
    }
  for (let t = 0; t < index.length; t += 3)
    for (let k = 0; k < 3; k++) {
      const a = index[t + k], b = index[t + ((k + 1) % 3)];
      if (count.get(a < b ? `${a}_${b}` : `${b}_${a}`) === 1) next.set(a, b); // boundary half-edge a -> b
    }
  const seen = new Set<number>();
  let best: number[] = [];
  for (const start of next.keys()) {
    if (seen.has(start)) continue;
    const loop: number[] = [];
    for (let v: number | undefined = start; v !== undefined && !seen.has(v); v = next.get(v)) { seen.add(v); loop.push(v); }
    if (loop.length > best.length) best = loop;
  }
  const c = [0, 0, 0];
  let ymin = Infinity;
  for (const v of best) { for (let k = 0; k < 3; k++) c[k] += pos[v * 3 + k] / best.length; ymin = Math.min(ymin, pos[v * 3 + 1]); }
  // drop the apex below the loop (a short neck stub), so the jaw and teeth stay inside
  c[1] = ymin - 0.02;
  const ci = pos.length / 3;
  const tris: number[] = [];
  // same orientation as the boundary half-edges' triangles (reverse of a -> b)
  for (let i = 0; i < best.length; i++) tris.push(best[(i + 1) % best.length], best[i], ci);
  return { centroid: c, tris, loop: best };
}

/** A mesh with the asset's topology, UVs and material at the given (simulation-frame) positions. */
function bake(src: THREE.Mesh, pos: Float64Array, dynamic: boolean): THREE.Mesh {
  const g = new THREE.BufferGeometry();
  const attr = new THREE.BufferAttribute(Float32Array.from(pos), 3);
  if (dynamic) attr.setUsage(THREE.DynamicDrawUsage);
  g.setAttribute('position', attr);
  for (const name of ['uv', 'uv1']) {
    const a = src.geometry.getAttribute(name);
    if (a) g.setAttribute(name, a.clone());
  }
  g.setIndex(src.geometry.index!.clone());
  g.computeVertexNormals();
  const m = src.material as THREE.MeshStandardMaterial;
  const mat = m.clone();
  return new THREE.Mesh(g, mat);
}

/**
 * Vertex normals with UV-seam duplicates welded (same rest position), so the seams of
 * the texture layout do not show as hard shading edges. weld[i] = representative of i.
 */
export function weldMap(pos: ArrayLike<number>): Uint32Array {
  const n = pos.length / 3, weld = new Uint32Array(n), seen = new Map<string, number>();
  for (let i = 0; i < n; i++) {
    const k = `${Math.round(pos[i * 3] * 1e6)},${Math.round(pos[i * 3 + 1] * 1e6)},${Math.round(pos[i * 3 + 2] * 1e6)}`;
    const r = seen.get(k);
    if (r === undefined) { seen.set(k, i); weld[i] = i; } else weld[i] = r;
  }
  return weld;
}

export function weldedNormals(g: THREE.BufferGeometry, weld: Uint32Array): void {
  const p = g.attributes.position.array as Float32Array, idx = g.index!.array;
  let na = g.getAttribute('normal') as THREE.BufferAttribute | undefined;
  if (!na || na.count !== p.length / 3) { na = new THREE.BufferAttribute(new Float32Array(p.length), 3); g.setAttribute('normal', na); }
  const n = na.array as Float32Array;
  n.fill(0);
  for (let t = 0; t < idx.length; t += 3) {
    const a = idx[t] * 3, b = idx[t + 1] * 3, c = idx[t + 2] * 3;
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
    const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (const v of [idx[t], idx[t + 1], idx[t + 2]]) { const w = weld[v] * 3; n[w] += nx; n[w + 1] += ny; n[w + 2] += nz; }
  }
  for (let i = 0; i < weld.length; i++) {
    const w = weld[i] * 3, l = Math.hypot(n[w], n[w + 1], n[w + 2]) || 1;
    if (weld[i] === i) { n[w] /= l; n[w + 1] /= l; n[w + 2] /= l; }
  }
  for (let i = 0; i < weld.length; i++) if (weld[i] !== i) { const w = weld[i] * 3; n[i * 3] = n[w]; n[i * 3 + 1] = n[w + 1]; n[i * 3 + 2] = n[w + 2]; }
  na.needsUpdate = true;
}

/** Split a mesh into the triangles whose centroid is above / below y (upper / lower teeth). */
function splitY(m: THREE.Mesh, y: number): [THREE.Mesh, THREE.Mesh] {
  const p = m.geometry.attributes.position.array, idx = m.geometry.index!.array;
  const up: number[] = [], lo: number[] = [];
  for (let t = 0; t < idx.length; t += 3) {
    const cy = (p[idx[t] * 3 + 1] + p[idx[t + 1] * 3 + 1] + p[idx[t + 2] * 3 + 1]) / 3;
    (cy >= y ? up : lo).push(idx[t], idx[t + 1], idx[t + 2]);
  }
  return [up, lo].map((ix) => {
    const g = m.geometry.clone();
    g.setIndex(ix);
    return new THREE.Mesh(g, m.material);
  }) as [THREE.Mesh, THREE.Mesh];
}

export interface FacecapScene {
  /** upper teeth (static) and lower teeth (in the simulation frame; rotate about the jaw hinge) */
  teeth?: [THREE.Mesh, THREE.Mesh];
  /** UV-seam weld map of the head vertices (for weldedNormals) */
  weld: Uint32Array;
  /** 1 = vertex moves with the jaw in the asset's jawOpen blendshape */
  jawSide: Uint8Array;
  head: THREE.Mesh;
  eyes: THREE.Mesh[];
  fit: FacecapFit;
  /** rest positions of the head in the simulation frame (to embed) */
  headRest: Float64Array;
}

/** Register the asset to the simulation rest face and build the meshes. */
export function buildFacecap(a: FacecapAsset, simRest: ArrayLike<number>, mouthY: number): FacecapScene {
  const fit = fitFacecap(a.headWorld, a.teethWorld ? [...a.eyesWorld, a.teethWorld] : a.eyesWorld, simRest);
  // close the open underside: one extra vertex (loop centroid) and a fan
  const idx = a.head.geometry.index!.array;
  const cb = closeBottom(fit.out[0], idx);
  const pos = new Float64Array(fit.out[0].length + 3);
  pos.set(fit.out[0]); pos.set(cb.centroid, fit.out[0].length);
  const uv = a.head.geometry.getAttribute('uv');
  const closed = new THREE.Mesh(a.head.geometry.clone(), a.head.material);
  closed.geometry.setIndex([...idx, ...cb.tris]);
  if (uv) {
    const u = new Float32Array((uv.count + 1) * 2);
    for (let i = 0; i < uv.count; i++) { u[i * 2] = uv.getX(i); u[i * 2 + 1] = uv.getY(i); }
    // the centroid takes the uv of a loop vertex (the underside is plain skin)
    u[uv.count * 2] = uv.getX(cb.loop[0]); u[uv.count * 2 + 1] = uv.getY(cb.loop[0]);
    closed.geometry.setAttribute('uv', new THREE.BufferAttribute(u, 2));
  }
  fit.out[0] = pos;
  const head = bake(closed, pos, true);
  const weld = weldMap(pos);
  weldedNormals(head.geometry, weld);
  const eyes = a.eyes.map((e, i) => bake(e, fit.out[i + 1], false));
  // the asset's own teeth (crowns only): the simulation's teeth have roots, which show
  // through where this head is thinner than the generated tissue (below the ears)
  let teeth: [THREE.Mesh, THREE.Mesh] | undefined;
  if (a.teeth) teeth = splitY(bake(a.teeth, fit.out[a.eyes.length + 1], false), mouthY);
  const jawSide = new Uint8Array(pos.length / 3);
  jawSide.set(a.jawSide);
  return { weld, jawSide, head, eyes, teeth, fit, headRest: fit.out[0] };
}

/**
 * Vertices of the head's mouth interior (the bag behind the lips): inside the simulation
 * skin by more than `depth` and within `radius` of the mouth centre. Bound to the skin
 * they would be stretched across the opening between the lips, so they follow the bones
 * instead (upper: skull, lower: jaw), like the teeth.
 */
export function mouthInterior(rest: ArrayLike<number>, h: ArrayLike<number>, mouth: ArrayLike<number>, depth = 0.002, radius = 0.035): Uint32Array {
  const out: number[] = [];
  for (let v = 0; v < h.length; v++)
    if (h[v] < -depth && Math.hypot(rest[v * 3] - mouth[0], rest[v * 3 + 1] - mouth[1], rest[v * 3 + 2] - mouth[2]) < radius) out.push(v);
  return Uint32Array.from(out);
}

/** Rigid bone carry of the listed vertices: jaw-side ones rotate by jaw about the hinge (y, z). */
export function carryRigid(ids: Uint32Array, rest: ArrayLike<number>, jaw: number, pivot: ArrayLike<number>, jawSide: Uint8Array, out: Float32Array): void {
  const c = Math.cos(jaw), s = Math.sin(jaw);
  for (const v of ids) {
    const x = rest[v * 3], y = rest[v * 3 + 1], z = rest[v * 3 + 2];
    if (!jawSide[v] || jaw === 0) { out[v * 3] = x; out[v * 3 + 1] = y; out[v * 3 + 2] = z; continue; }
    const yy = y - pivot[1], zz = z - pivot[2];
    out[v * 3] = x; out[v * 3 + 1] = pivot[1] + c * yy - s * zz; out[v * 3 + 2] = pivot[2] + s * yy + c * zz;
  }
}

/**
 * Drop the mouth bag: triangles with all three vertices in `ids`, and triangles inside
 * the mouth (a vertex deeper than `depth` under the skin) that join the upper and lower
 * side of the lip line. Bound to the two lips they would be stretched across the opening
 * and hide the teeth; with them gone the open mouth shows the teeth on a dark background.
 */
export function hideMouthBag(g: THREE.BufferGeometry, ids: Uint32Array, jawSide: Uint8Array, h: ArrayLike<number>, depth = 0.0005): number {
  const set = new Set(ids), idx = g.index!.array, keep: number[] = [];
  let dropped = 0;
  for (let t = 0; t < idx.length; t += 3) {
    const v = [idx[t], idx[t + 1], idx[t + 2]];
    const bag = v.every((u) => set.has(u));
    const up = v.map((u) => jawSide[u] === 0);
    const spans = up.some((x) => x) && up.some((x) => !x) && v.some((u) => h[u] < -depth) && v.some((u) => set.has(u) || h[u] < 0);
    if (bag || spans) { dropped++; continue; }
    keep.push(v[0], v[1], v[2]);
  }
  g.setIndex(keep);
  return dropped;
}
