// Diagnostics of the Face Cap mouth (teeth split, lip binding). Run: npx tsx tools/facecap/diag.ts <facecap.glb>
import { readFileSync } from 'node:fs';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { FaceSim } from '../../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../../src/sim/faceMesh';
import { decodeSkull } from '../../src/sim/skull';
import { GENERIC_MUSCLES } from '../../src/sim/anatomy';
import { fitFacecap } from '../../src/sim/facecapFit';

const buf = readFileSync(process.argv[2]);
const json = JSON.parse(buf.subarray(20, 20 + buf.readUInt32LE(12)).toString());
for (const m of json.materials ?? []) { if (m.pbrMetallicRoughness) { delete m.pbrMetallicRoughness.baseColorTexture; delete m.pbrMetallicRoughness.metallicRoughnessTexture; } delete m.normalTexture; delete m.emissiveTexture; delete m.occlusionTexture; }
json.textures = []; json.images = []; json.samplers = [];
json.extensionsRequired = (json.extensionsRequired ?? []).filter((e: string) => e !== 'KHR_texture_basisu');
const js = Buffer.from(JSON.stringify(json)), jsonChunk = Buffer.concat([js, Buffer.alloc((4 - (js.length % 4)) % 4, 0x20)]);
const bin = buf.subarray(20 + buf.readUInt32LE(12));
const hd = Buffer.alloc(20); hd.write('glTF', 0); hd.writeUInt32LE(2, 4); hd.writeUInt32LE(20 + jsonChunk.length + bin.length, 8); hd.writeUInt32LE(jsonChunk.length, 12); hd.write('JSON', 16);
const glb = Buffer.concat([hd, jsonChunk, bin]);
await MeshoptDecoder.ready;
const gltf = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(glb.buffer.slice(glb.byteOffset, glb.byteOffset + glb.length), '');
gltf.scene.updateMatrixWorld(true);
const world = (o: THREE.Mesh) => { const p = o.geometry.attributes.position, v = new THREE.Vector3(), out = new Float64Array(p.count * 3); for (let i = 0; i < p.count; i++) { v.fromBufferAttribute(p, i).applyMatrix4(o.matrixWorld); out.set([v.x, v.y, v.z], i * 3); } return out; };
const meshes: THREE.Mesh[] = [];
gltf.scene.traverse((o) => (o as THREE.Mesh).isMesh && meshes.push(o as THREE.Mesh));
for (const m of meshes) console.log('mesh', m.name, m.geometry.attributes.position.count, Object.keys(m.morphTargetDictionary ?? {}).length);
const headMesh = meshes.find((m) => m.geometry.attributes.position.count === 2694)!;
const eyes = meshes.filter((m) => m !== headMesh && m.geometry.attributes.position.count === 530);
const teeth = meshes.find((m) => m !== headMesh && !eyes.includes(m))!;
const obj = readFileSync(new URL('../../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../../public/anatomy/skull.bin', import.meta.url)));
const sim = new FaceSim(obj, { mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull }, muscles: GENERIC_MUSCLES });
const fit = fitFacecap(world(headMesh), [...eyes.map(world), world(teeth)], sim.mesh.rest);
const T = fit.out[3];
const mouthY = (sim as any).mouthCenter?.[1] ?? NaN;
console.log('mouthCenter', (sim as any).mouthCenter, Object.keys(sim).slice(0, 40));
const ys = [] as number[]; for (let i = 1; i < T.length; i += 3) ys.push(T[i]);
ys.sort((a, b) => a - b);
const hist = new Map<number, number>(); for (const y of ys) { const k = Math.round(y * 1e3); hist.set(k, (hist.get(k) ?? 0) + 1); }
console.log('teeth y mm histogram', [...hist.entries()].sort((a, b) => a[0] - b[0]).map(([k, n]) => `${k}:${n}`).join(' '));
console.log('sim mouthCenter mm', [...sim.mesh.mouthCenter].map((v) => (v * 1e3).toFixed(1)));
{
  const idx = teeth.geometry.index!.array, n = T.length / 3, par = new Int32Array(n).map((_, i) => i);
  const f = (i: number): number => (par[i] === i ? i : (par[i] = f(par[i])));
  for (let t = 0; t < idx.length; t += 3) { par[f(idx[t + 1])] = f(idx[t]); par[f(idx[t + 2])] = f(idx[t]); }
  const comp = new Map<number, number[]>(); for (let i = 0; i < n; i++) { const r = f(i); comp.set(r, [...(comp.get(r) ?? []), i]); }
  console.log('teeth components', comp.size);
  for (const vs of comp.values()) {
    const mn = [1e9, 1e9, 1e9], mx = [-1e9, -1e9, -1e9];
    for (const v of vs) for (let k = 0; k < 3; k++) { mn[k] = Math.min(mn[k], T[v * 3 + k]); mx[k] = Math.max(mx[k], T[v * 3 + k]); }
    console.log(vs.length, mn.map((v) => (v * 1e3).toFixed(1)).join(','), '|', mx.map((v) => (v * 1e3).toFixed(1)).join(','));
  }
}
{
  const H = fit.out[0], idx = headMesh.geometry.index!.array; let nb = 0; const mn = [1e9, 1e9, 1e9], mx = [-1e9, -1e9, -1e9];
  for (let v = 0; v < H.length / 3; v++) { for (let k = 0; k < 3; k++) { mn[k] = Math.min(mn[k], H[v * 3 + k]); mx[k] = Math.max(mx[k], H[v * 3 + k]); } if (H[v * 3 + 2] < -0.03) nb++; }
  console.log('facecap head bounds mm', mn.map((v) => (v * 1e3).toFixed(0)), mx.map((v) => (v * 1e3).toFixed(0)), 'verts behind z<-30mm', nb);
  const r = sim.mesh.rest; const rm = [1e9, 1e9, 1e9], rM = [-1e9, -1e9, -1e9];
  for (let v = 0; v < r.length / 3; v++) for (let k = 0; k < 3; k++) { rm[k] = Math.min(rm[k], r[v * 3 + k]); rM[k] = Math.max(rM[k], r[v * 3 + k]); }
  console.log('sim bounds mm', rm.map((v) => (v * 1e3).toFixed(0)), rM.map((v) => (v * 1e3).toFixed(0)));
  // sample: back-of-head profile along the midline (|x|<5mm), sorted by y
  const mid: string[] = []; for (let v = 0; v < H.length / 3; v++) if (Math.abs(H[v * 3]) < 0.004 && H[v * 3 + 2] < 0) mid.push(`${(H[v * 3 + 1] * 1e3).toFixed(0)}:${(H[v * 3 + 2] * 1e3).toFixed(0)}`);
  console.log('facecap midline back (y:z)', mid.sort((a, b) => +a.split(':')[0] - +b.split(':')[0]).join(' '));
  let big = 0; for (let t = 0; t < idx.length; t += 3) { const zc = (H[idx[t] * 3 + 2] + H[idx[t + 1] * 3 + 2] + H[idx[t + 2] * 3 + 2]) / 3; if (zc < -0.03) big++; }
  console.log('tris behind', big, 'of', idx.length / 3);
}
