// Offline check of the Face Cap registration + embedding (decision log section 21).
// Run: npx tsx tools/facecap/check.ts <facecap.glb>
import { readFileSync } from 'node:fs';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { FaceSim } from '../../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../../src/sim/faceMesh';
import { decodeSkull } from '../../src/sim/skull';
import { GENERIC_MUSCLES } from '../../src/sim/anatomy';
import { fitFacecap } from '../../src/sim/facecapFit';
import { deformWrap, vertexNormals, wrapPoints } from '../../src/sim/embed';

const buf = readFileSync(process.argv[2]);
const json = JSON.parse(buf.subarray(20, 20 + buf.readUInt32LE(12)).toString());
// textures are not needed here: drop them so Node needs no image decoder
for (const m of json.materials ?? []) { if (m.pbrMetallicRoughness) { delete m.pbrMetallicRoughness.baseColorTexture; delete m.pbrMetallicRoughness.metallicRoughnessTexture; } delete m.normalTexture; delete m.emissiveTexture; delete m.occlusionTexture; }
json.textures = []; json.images = []; json.samplers = [];
json.extensionsRequired = (json.extensionsRequired ?? []).filter((e: string) => e !== 'KHR_texture_basisu');
const js = Buffer.from(JSON.stringify(json)), jsonChunk = Buffer.concat([js, Buffer.alloc((4 - (js.length % 4)) % 4, 0x20)]);
const bin = buf.subarray(20 + buf.readUInt32LE(12));
const head = Buffer.alloc(20); head.write('glTF', 0); head.writeUInt32LE(2, 4); head.writeUInt32LE(20 + jsonChunk.length + bin.length, 8); head.writeUInt32LE(jsonChunk.length, 12); head.write('JSON', 16);
const glb = Buffer.concat([head, jsonChunk, bin]);
await MeshoptDecoder.ready;
const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(glb.buffer.slice(glb.byteOffset, glb.byteOffset + glb.length), '');
gltf.scene.updateMatrixWorld(true);
const world = (o: THREE.Mesh) => { const p = o.geometry.attributes.position, v = new THREE.Vector3(), out = new Float64Array(p.count * 3); for (let i = 0; i < p.count; i++) { v.fromBufferAttribute(p, i).applyMatrix4(o.matrixWorld); out.set([v.x, v.y, v.z], i * 3); } return out; };
const meshes: THREE.Mesh[] = [];
gltf.scene.traverse((o) => (o as THREE.Mesh).isMesh && meshes.push(o as THREE.Mesh));
const headMesh = meshes.find((m) => m.geometry.attributes.position.count === 2694)!;

const obj = readFileSync(new URL('../../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../../public/anatomy/skull.bin', import.meta.url)));
const sim = new FaceSim(obj, { mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull }, muscles: GENERIC_MUSCLES });
const t0 = performance.now();
const fit = fitFacecap(world(headMesh), [], sim.mesh.rest);
const t1 = performance.now();
// the app binds the head to the simulation skin surface (wrap), as here
const wrap = wrapPoints(sim.mesh.rest, sim.mesh.skinTris, fit.out[0]);
const t2 = performance.now();
const h = [...wrap.h].map((v) => v * 1e3).sort((a, b) => a - b);
const q = (f: number) => +h[Math.floor(f * (h.length - 1))].toFixed(1);
// distance of each MediaPipe skin vertex to the nearest warped Face Cap vertex (face coverage)
let dsum = 0; const S = 468, P = fit.out[0];
for (let id = 0; id < S; id++) { let best = Infinity; for (let v = 0; v < P.length; v += 3) best = Math.min(best, Math.hypot(P[v] - sim.mesh.rest[id * 3], P[v + 1] - sim.mesh.rest[id * 3 + 1], P[v + 2] - sim.mesh.rest[id * 3 + 2])); dsum += best; }
console.log(JSON.stringify({ landmarksUsed: fit.used, anchors: fit.anchors, scale: fit.scale, rmsSimilarityMm: fit.rmsSimilarity * 1e3, rmsWarpMm: fit.rmsWarp * 1e3, fitMs: t1 - t0, wrapMs: t2 - t1, vertices: P.length / 3, offsetFromSkinMm: { p5: q(0.05), p25: q(0.25), median: q(0.5), p75: q(0.75), p95: q(0.95) }, meanNearestMm: (dsum / S) * 1e3 }));
{
  // per-frame cost of the wrap (render side), Node
  const n = new Float32Array(sim.mesh.rest.length), out = new Float32Array(fit.out[0].length);
  const R = 300, t = performance.now();
  for (let i = 0; i < R; i++) { vertexNormals(sim.mesh.rest, sim.mesh.skinTris, n); deformWrap(wrap, sim.mesh.rest, n, out); }
  console.log(`wrap per frame (normals + deform): ${((performance.now() - t) / R).toFixed(3)} ms`);
}
