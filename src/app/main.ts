import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CONTROL_LANDMARKS } from '../sim/landmarks';
import type { Pose } from '../sim/faceSim';
import type { FromWorker, ToWorker } from './sim.worker';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const view = $('view');

// ---------------------------------------------------------------- three.js scene
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
view.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x15171c);
const camera = new THREE.PerspectiveCamera(30, 1, 0.01, 10);
camera.position.set(0.18, 0.02, 0.5);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0, 0.02);
controls.enableDamping = true;
scene.add(new THREE.HemisphereLight(0xffffff, 0x404050, 1.4));
const key = new THREE.DirectionalLight(0xffffff, 1.6);
key.position.set(0.4, 0.6, 1);
scene.add(key);

function resize() {
  const w = view.clientWidth, h = view.clientHeight;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
addEventListener('resize', resize);

// ---------------------------------------------------------------- state
const worker = new Worker(new URL('./sim.worker.ts', import.meta.url), { type: 'module' });
const send = (m: ToWorker) => worker.postMessage(m);

let rest: Float32Array | undefined;
let skin: THREE.Mesh | undefined;
let jawPivot = [0, 0, 0];
let mouthY = 0;
const target: Pose = { jaw: 0, landmarks: {} };
const handles = new Map<number, THREE.Mesh>();
const markers = new Map<number, THREE.Mesh>();
let latest: Float32Array | undefined;

const handleGeo = new THREE.SphereGeometry(0.0028, 16, 12);
const handleMat = new THREE.MeshStandardMaterial({ color: 0xf08a3c, emissive: 0x552200 });
const activeMat = new THREE.MeshStandardMaterial({ color: 0xffd04a, emissive: 0x664400 });
const markerGeo = new THREE.SphereGeometry(0.0018, 12, 8);
const markerMat = new THREE.MeshBasicMaterial({ color: 0x4fc3ff });
const skinMat = new THREE.MeshStandardMaterial({ color: 0xe0b49a, roughness: 0.7, metalness: 0, side: THREE.DoubleSide, flatShading: false });

/** Kinematic carrier of a landmark (mirrors FaceSim.carrier): jaw-rotated below the mouth line. */
function carrier(id: number, jaw: number): THREE.Vector3 {
  const p = new THREE.Vector3(rest![id * 3], rest![id * 3 + 1], rest![id * 3 + 2]);
  if (p.y >= mouthY - 0.001 || jaw === 0) return p;
  const y = p.y - jawPivot[1], z = p.z - jawPivot[2];
  const c = Math.cos(jaw), s = Math.sin(jaw);
  return new THREE.Vector3(p.x, jawPivot[1] + c * y - s * z, jawPivot[2] + s * y + c * z);
}

function refreshMarkers() {
  for (const m of markers.values()) scene.remove(m);
  markers.clear();
  if (!rest || !$<HTMLInputElement>('showTargets').checked) return;
  for (const [id, d] of Object.entries(target.landmarks)) {
    const m = new THREE.Mesh(markerGeo, markerMat);
    m.position.copy(carrier(+id, target.jaw)).add(new THREE.Vector3(...d));
    markers.set(+id, m);
    scene.add(m);
  }
  for (const [id, h] of handles) h.material = id in target.landmarks ? activeMat : handleMat;
}

// ---------------------------------------------------------------- worker messages
worker.onmessage = (ev: MessageEvent<FromWorker>) => {
  const m = ev.data;
  if (m.type === 'ready') {
    rest = m.rest;
    jawPivot = m.jawPivot;
    mouthY = m.mouthCenter[1];
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(m.rest), 3));
    geo.setIndex(new THREE.BufferAttribute(m.tris, 1));
    geo.computeVertexNormals();
    skin = new THREE.Mesh(geo, skinMat);
    scene.add(skin);
    for (const l of CONTROL_LANDMARKS) {
      const h = new THREE.Mesh(handleGeo, handleMat);
      h.userData.id = l.id;
      h.userData.name = l.name;
      h.position.set(rest[l.id * 3], rest[l.id * 3 + 1], rest[l.id * 3 + 2]);
      handles.set(l.id, h);
      scene.add(h);
    }
    meshInfo = `${m.nNodes} nodes, ${m.nTets} tets`;
  } else if (m.type === 'frame') {
    latest = m.x;
    const s = m.stats;
    $('stats').textContent =
      `${meshInfo}\n` +
      `t = ${s.t.toFixed(2)} s   transition ${(s.progress * 100).toFixed(0)} %\n` +
      `solve ${s.ms.toFixed(1)} ms, ${s.iters} L-BFGS iters\n` +
      `|grad|∞ = ${s.gradInf.toExponential(1)} N ${s.converged ? '(converged)' : ''}\n` +
      `landmark error vs target: mean ${s.lmMean.toFixed(2)} mm, max ${s.lmMax.toFixed(2)} mm`;
  } else if (m.type === 'error') {
    $('stats').textContent = 'Error: ' + m.message;
    console.error(m.message);
  }
};
let meshInfo = '';

// relative to the page, so it works from any sub-path (GitHub Pages, lab server)
fetch('./data/canonical_face_model.obj')
  .then((r) => {
    if (!r.ok) throw new Error(`could not load mesh (${r.status})`);
    return r.text();
  })
  .then((obj) => send({ type: 'init', obj, opts: {} }))
  .catch((e) => ($('stats').textContent = String(e)));

// ---------------------------------------------------------------- landmark dragging
const ray = new THREE.Raycaster();
const ndc = new THREE.Vector2();
let dragId: number | undefined;
const dragPlane = new THREE.Plane();
const hit = new THREE.Vector3();

function pick(ev: PointerEvent): number | undefined {
  const r = renderer.domElement.getBoundingClientRect();
  ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(ndc, camera);
  const objs = [...handles.values(), ...markers.values()];
  const hits = ray.intersectObjects(objs, false);
  if (!hits.length) return undefined;
  const o = hits[0].object as THREE.Mesh;
  if (o.userData.id !== undefined) return o.userData.id;
  for (const [id, m] of markers) if (m === o) return id;
  return undefined;
}

renderer.domElement.addEventListener('pointerdown', (ev) => {
  const id = pick(ev);
  if (id === undefined) return;
  if (ev.button === 2) {
    delete target.landmarks[id];
    $<HTMLSelectElement>('preset').value = '';
    refreshMarkers();
    return;
  }
  dragId = id;
  controls.enabled = false;
  const start = markers.get(id)?.position ?? handles.get(id)!.position;
  dragPlane.setFromNormalAndCoplanarPoint(camera.getWorldDirection(new THREE.Vector3()).negate(), start);
  renderer.domElement.setPointerCapture(ev.pointerId);
});
renderer.domElement.addEventListener('pointermove', (ev) => {
  if (dragId === undefined) return;
  const r = renderer.domElement.getBoundingClientRect();
  ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(ndc, camera);
  if (!ray.ray.intersectPlane(dragPlane, hit)) return;
  const d = hit.clone().sub(carrier(dragId, target.jaw));
  // keep targets within 25 mm of the carrier (physiological range, and solver safety)
  if (d.length() > 0.025) d.setLength(0.025);
  target.landmarks[dragId] = [d.x, d.y, d.z];
  $<HTMLSelectElement>('preset').value = '';
  refreshMarkers();
});
const endDrag = () => {
  dragId = undefined;
  controls.enabled = true;
};
renderer.domElement.addEventListener('pointerup', endDrag);
renderer.domElement.addEventListener('contextmenu', (e) => e.preventDefault());

// ---------------------------------------------------------------- presets
function side(id: number) {
  return Math.sign(rest![id * 3]) || 1;
}
const PRESETS: Record<string, () => Pose> = {
  neutral: () => ({ jaw: 0, landmarks: {} }),
  smile: () => ({
    jaw: (2 * Math.PI) / 180,
    landmarks: Object.fromEntries([61, 291].map((id) => [id, [side(id) * 0.008, 0.007, -0.004]]).concat([205, 425].map((id) => [id, [side(id) * 0.002, 0.003, 0.001]]))),
  }),
  open: () => ({ jaw: (12 * Math.PI) / 180, landmarks: {} }),
  pucker: () => ({
    jaw: (2 * Math.PI) / 180,
    landmarks: { ...Object.fromEntries([61, 291].map((id) => [id, [-side(id) * 0.006, 0, 0.004]])), 0: [0, -0.001, 0.005], 17: [0, 0.001, 0.005] },
  }),
  browraise: () => ({
    jaw: 0,
    landmarks: Object.fromEntries([105, 334, 107, 336, 70, 300].map((id) => [id, [0, [105, 334].includes(id) ? 0.008 : 0.006, 0.001]])),
  }),
};

// ---------------------------------------------------------------- controls
const jaw = $<HTMLInputElement>('jaw');
const setJawLabel = () => ($('jawVal').textContent = `${(+jaw.value).toFixed(1)}°`);
jaw.oninput = () => {
  target.jaw = (+jaw.value * Math.PI) / 180;
  setJawLabel();
  refreshMarkers();
};
$<HTMLSelectElement>('preset').onchange = (e) => {
  const v = (e.target as HTMLSelectElement).value;
  if (!v || !rest) return;
  const p = PRESETS[v]();
  target.jaw = p.jaw;
  target.landmarks = p.landmarks;
  jaw.value = String((p.jaw * 180) / Math.PI);
  setJawLabel();
  refreshMarkers();
};
const dur = $<HTMLInputElement>('dur');
dur.oninput = () => ($('durVal').textContent = `${(+dur.value).toFixed(2)} s`);
$('go').onclick = () => send({ type: 'goto', pose: structuredClone(target), duration: +dur.value });
$('clear').onclick = () => {
  target.landmarks = {};
  $<HTMLSelectElement>('preset').value = '';
  refreshMarkers();
};
$('reset').onclick = () => {
  send({ type: 'reset' });
  target.jaw = 0;
  target.landmarks = {};
  jaw.value = '0';
  setJawLabel();
  refreshMarkers();
};
let paused = false;
$('pause').onclick = () => {
  paused = !paused;
  $('pause').textContent = paused ? 'Resume' : 'Pause';
  send({ type: 'pause', paused });
};
$<HTMLSelectElement>('mode').onchange = (e) => send({ type: 'params', mode: (e.target as HTMLSelectElement).value as 'dynamic' | 'static', maxIters: (e.target as HTMLSelectElement).value === 'static' ? 20 : 6 });
const E = $<HTMLInputElement>('E'), nu = $<HTMLInputElement>('nu');
const sendMat = () => {
  $('EVal').textContent = `${E.value} kPa`;
  $('nuVal').textContent = (+nu.value).toFixed(2);
  send({ type: 'material', material: { youngs: +E.value * 1e3, poisson: +nu.value, density: 1050 } });
};
E.onchange = sendMat;
nu.onchange = sendMat;
E.oninput = () => ($('EVal').textContent = `${E.value} kPa`);
nu.oninput = () => ($('nuVal').textContent = (+nu.value).toFixed(2));
const k = $<HTMLInputElement>('k');
k.oninput = () => ($('kVal').textContent = `${k.value} N/m`);
k.onchange = () => send({ type: 'params', landmarkK: +k.value });
$<HTMLInputElement>('gravity').onchange = (e) => send({ type: 'params', gravityOn: (e.target as HTMLInputElement).checked });
$<HTMLInputElement>('showTargets').onchange = refreshMarkers;
$<HTMLInputElement>('wire').onchange = (e) => (skinMat.wireframe = (e.target as HTMLInputElement).checked);

// ---------------------------------------------------------------- render loop
function frame() {
  requestAnimationFrame(frame);
  if (skin && latest) {
    const pos = skin.geometry.getAttribute('position') as THREE.BufferAttribute;
    (pos.array as Float32Array).set(latest);
    pos.needsUpdate = true;
    skin.geometry.computeVertexNormals();
    for (const [id, h] of handles) h.position.set(latest[id * 3], latest[id * 3 + 1], latest[id * 3 + 2]);
    latest = undefined;
  }
  controls.update();
  renderer.render(scene, camera);
}
resize();
frame();
