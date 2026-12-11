// Landmark motion of the Face Cap ARKit expression shapes, in the simulation frame
// (decision log section 26). Run: npx tsx tools/facecap/arkit-shapes.ts <facecap.glb>
// Writes src/sim/arkitShapes.data.ts.
//
// facecap.glb (three.js example model, licence unverified, NOT committed) carries 52
// ARKit blendshapes made by an artist. Each shape at weight 1 is registered into the
// simulation frame with the same similarity + RBF warp as the Face Cap skin (section
// 21), and read at the MediaPipe landmark points found on the Face Cap head
// (facecapLandmarks.ts). Jaw shapes are split into a rigid jaw rotation about the
// simulation's condyle pivot (least squares on chin points) plus the landmark
// offsets relative to the jaw carrier, which is how poses are expressed.
import { readFileSync, writeFileSync } from 'node:fs';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'three/examples/jsm/libs/meshopt_decoder.module.js';
import { FaceSim } from '../../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../../src/sim/faceMesh';
import { decodeSkull } from '../../src/sim/skull';
import { GENERIC_MUSCLES } from '../../src/sim/anatomy';
import { fitFacecap, facecapLandmarkPoints } from '../../src/sim/facecapFit';
import { ARKIT_IDS } from '../../src/sim/arkitIds';

const SHAPES = ['browInnerUp', 'browDown_L', 'browDown_R', 'browOuterUp_L', 'browOuterUp_R', 'eyeBlink_L', 'eyeBlink_R', 'eyeSquint_L', 'eyeSquint_R', 'eyeWide_L', 'eyeWide_R',
  'cheekSquint_L', 'cheekSquint_R', 'jawOpen', 'mouthFunnel', 'mouthPucker', 'mouthRollUpper', 'mouthRollLower', 'mouthShrugUpper', 'mouthShrugLower', 'mouthClose',
  'mouthSmile_L', 'mouthSmile_R', 'mouthUpperUp_L', 'mouthUpperUp_R', 'mouthLowerDown_L', 'mouthLowerDown_R', 'mouthPress_L', 'mouthPress_R', 'mouthStretch_L', 'mouthStretch_R',
  // added for the webcam (decision log 31): MediaPipe scores these too
  'mouthFrown_L', 'mouthFrown_R', 'mouthDimple_L', 'mouthDimple_R', 'noseSneer_L', 'noseSneer_R', 'mouthLeft', 'mouthRight', 'cheekPuff'];
const CHIN = [152, 148, 377, 175, 199, 200, 176, 400];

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
let head: THREE.Mesh | undefined;
gltf.scene.traverse((o) => { const m = o as THREE.Mesh; if (m.isMesh && m.geometry.attributes.position.count === 2694) head = m; });
if (!head) throw new Error('Face Cap head mesh not found');
const geo = head.geometry, P = geo.attributes.position, dict = head.morphTargetDictionary!, morph = geo.morphAttributes.position;
const rel = geo.morphTargetsRelative;
const world = (w: (i: number, c: number) => number) => { const v = new THREE.Vector3(), out = new Float64Array(P.count * 3); for (let i = 0; i < P.count; i++) { v.set(w(i, 0), w(i, 1), w(i, 2)).applyMatrix4(head!.matrixWorld); out.set([v.x, v.y, v.z], i * 3); } return out; };
const base = world((i, c) => P.getComponent(i, c));
const shapes = SHAPES.map((n) => { const a = morph[dict[n]]; return world((i, c) => (rel ? P.getComponent(i, c) : 0) + a.getComponent(i, c)); });

const obj = readFileSync(new URL('../../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../../public/anatomy/skull.bin', import.meta.url)));
const sim = new FaceSim(obj, { mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull }, muscles: GENERIC_MUSCLES });
const R = sim.mesh.rest, [, py, pz] = sim.mesh.jawPivot, my = sim.mesh.mouthCenter[1];
const fit = fitFacecap(base, shapes, R);
console.log(`registration: scale ${fit.scale.toFixed(4)} rms similarity ${(fit.rmsSimilarity * 1e3).toFixed(2)} mm, warp ${(fit.rmsWarp * 1e3).toFixed(2)} mm`);
const q0 = facecapLandmarkPoints(fit.out[0]);

// Jaw motion of a shape: rotation a about the simulation pivot (x axis) plus a
// translation t (y, z), least squares on chin points. The Face Cap jaw also slides
// (its hinge sits elsewhere); the simulation jaw is a pure hinge, so lower-face
// landmark offsets are taken relative to the Face Cap jaw (rotation + slide), i.e.
// lip motion relative to the jaw and lower teeth, and the slide is dropped.
function jawFit(q: Float64Array): { a: number; ty: number; tz: number; rms: number } {
  let best = { a: 0, ty: 0, tz: 0, rms: Infinity };
  for (let a = -0.05; a <= 0.6; a += 0.0005) {
    const c = Math.cos(a), s = Math.sin(a); let ty = 0, tz = 0;
    const r = CHIN.map((id) => { const y = q0[id * 3 + 1] - py, z = q0[id * 3 + 2] - pz; return [q[id * 3 + 1] - (py + c * y - s * z), q[id * 3 + 2] - (pz + s * y + c * z)]; });
    for (const [u, v] of r) { ty += u / r.length; tz += v / r.length; }
    let e = 0; for (const [u, v] of r) e += (u - ty) ** 2 + (v - tz) ** 2;
    const rms = Math.sqrt(e / r.length);
    if (rms < best.rms) best = { a, ty, tz, rms };
  }
  return best;
}
const out: Record<string, { jaw: number; d: Record<number, [number, number, number]> }> = {};
// every MediaPipe landmark (for fitting shape weights to detected landmarks, blendshapeFit.ts)
const full: Record<string, { jaw: number; d: Record<number, [number, number, number]> }> = {};
const ALL = Array.from({ length: 468 }, (_, i) => i);
SHAPES.forEach((name, k) => {
  const q = facecapLandmarkPoints(fit.out[k + 1]);
  const jf = /^jaw/.test(name) ? jawFit(q) : { a: 0, ty: 0, tz: 0, rms: 0 };
  const jaw = jf.a;
  if (jaw) console.log(`  ${name}: hinge ${(jaw * 180 / Math.PI).toFixed(2)} deg + slide (${(jf.ty * 1e3).toFixed(1)}, ${(jf.tz * 1e3).toFixed(1)}) mm, chin rms ${(jf.rms * 1e3).toFixed(2)} mm`);
  const c = Math.cos(jaw), s = Math.sin(jaw), d: Record<number, [number, number, number]> = {};
  const df: Record<number, [number, number, number]> = {};
  let mx = 0;
  for (const id of ALL) {
    if (Number.isNaN(q0[id * 3])) continue;
    let cx = q0[id * 3], cy = q0[id * 3 + 1], cz = q0[id * 3 + 2];
    if (jaw && R[id * 3 + 1] < my - 0.001) { const y = cy - py, z = cz - pz; cy = py + c * y - s * z + jf.ty; cz = pz + s * y + c * z + jf.tz; }
    df[id] = [q[id * 3] - cx, q[id * 3 + 1] - cy, q[id * 3 + 2] - cz].map((x) => Math.round(x * 1e4) / 10) as [number, number, number];
  }
  full[name] = { jaw: Math.round((jaw * 180) / Math.PI * 100) / 100, d: df };
  for (const id of ARKIT_IDS) {
    // carrier of the Face Cap rest point (jaw-rotated below the mouth line, as FaceSim.carrier)
    let cx = q0[id * 3], cy = q0[id * 3 + 1], cz = q0[id * 3 + 2];
    if (jaw && R[id * 3 + 1] < my - 0.001) { const y = cy - py, z = cz - pz; cy = py + c * y - s * z + jf.ty; cz = pz + s * y + c * z + jf.tz; }
    const v: [number, number, number] = [q[id * 3] - cx, q[id * 3 + 1] - cy, q[id * 3 + 2] - cz].map((x) => Math.round(x * 1e5) / 100) as [number, number, number];
    d[id] = v; mx = Math.max(mx, Math.hypot(...v));
  }
  out[name] = { jaw: Math.round((jaw * 180) / Math.PI * 100) / 100, d };
  console.log(name.padEnd(18), 'jaw', out[name].jaw.toFixed(2), 'deg; max landmark offset', mx.toFixed(2), 'mm');
});
writeFileSync(new URL('../../src/sim/arkitShapes.data.ts', import.meta.url),
  `// Generated by tools/facecap/arkit-shapes.ts from facecap.glb (three.js r187 example; licence unverified).\n// Per ARKit shape at weight 1: jaw rotation (deg) and skin landmark offsets (mm, simulation frame, relative to the jaw carrier).\nexport const ARKIT_SHAPES: Record<string, { jaw: number; d: Record<number, [number, number, number]> }> = ${JSON.stringify(out)};\n`);
{
  // keep landmarks that some shape moves by >= 0.5 mm
  const keep = ALL.filter((id) => Object.values(full).some((f) => f.d[id] && Math.hypot(...f.d[id]) >= 0.5));
  for (const f of Object.values(full)) for (const k of Object.keys(f.d)) if (!keep.includes(+k)) delete f.d[+k];
  writeFileSync(new URL('../../src/sim/arkitShapesFull.data.ts', import.meta.url),
    `// Generated by tools/facecap/arkit-shapes.ts from facecap.glb (three.js example; licence unverified).\n// Per ARKit shape at weight 1: jaw rotation (deg) and skin offsets (mm, 0.1 mm steps, simulation frame, relative to the jaw carrier) of the ${keep.length} MediaPipe landmarks some shape moves by >= 0.5 mm.\nexport const ARKIT_SHAPES_FULL: Record<string, { jaw: number; d: Record<number, [number, number, number]> }> = ${JSON.stringify(full)};\n`);
  console.log('full shapes:', keep.length, 'landmarks');
}
if (process.env.DEBUG) {
  const q = facecapLandmarkPoints(fit.out[SHAPES.indexOf('jawOpen') + 1]);
  for (const id of [152, 14, 17, 13]) console.log(id, 'rest rel pivot (mm)', [(q0[id * 3 + 1] - py) * 1e3, (q0[id * 3 + 2] - pz) * 1e3].map((v) => v.toFixed(1)), 'raw delta', [0, 1, 2].map((c) => ((q[id * 3 + c] - q0[id * 3 + c]) * 1e3).toFixed(1)));
}
