// Prepares the in-browser face landmark detector so the site serves it itself
// (works on a lab server, no CDN at runtime). Runs before `npm run dev` / `npm run build`.
//  1. copies the MediaPipe Tasks Vision WebAssembly runtime from node_modules to public/mediapipe/
//  2. copies three.js's Basis transcoder to public/basis/ (Face Cap texture)
//  3. downloads the Face Landmarker model once to public/models/ and checks its sha256
// Neither is committed to git (see .gitignore).
import { copyFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';

const src = new URL('../node_modules/@mediapipe/tasks-vision/wasm/', import.meta.url);
const dst = new URL('../public/mediapipe/', import.meta.url);
mkdirSync(dst, { recursive: true });
for (const f of ['vision_wasm_internal.js', 'vision_wasm_internal.wasm']) copyFileSync(new URL(f, src), new URL(f, dst));
// Basis Universal transcoder (three.js, Apache-2.0) for the KTX2 texture of the Face Cap head
const basis = new URL('../public/basis/', import.meta.url);
mkdirSync(basis, { recursive: true });
for (const f of ['basis_transcoder.js', 'basis_transcoder.wasm']) copyFileSync(new URL(`../node_modules/three/examples/jsm/libs/basis/${f}`, import.meta.url), new URL(f, basis));

const MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
const MODEL_SHA256 = '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff';
const model = new URL('../public/models/face_landmarker.task', import.meta.url);
mkdirSync(new URL('../public/models/', import.meta.url), { recursive: true });
const sha = (b) => createHash('sha256').update(b).digest('hex');
if (!existsSync(model) || sha(readFileSync(model)) !== MODEL_SHA256) {
  const res = await fetch(MODEL_URL);
  if (!res.ok) throw new Error(`model download failed: ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  if (sha(buf) !== MODEL_SHA256) throw new Error('model sha256 mismatch');
  writeFileSync(model, buf);
  console.log('downloaded face_landmarker.task');
}
console.log('MediaPipe runtime and model ready in public/');
