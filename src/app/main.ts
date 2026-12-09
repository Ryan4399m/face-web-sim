import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { RigFile } from '../sim/rig';
import { deformEmbedded, type RenderMesh } from '../sim/layers';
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
const target: Pose = { jaw: 0, landmarks: {}, muscles: {} };
let muscleNames: string[] = [];
let tetInfo = '';
const handles = new Map<number, THREE.Mesh>();
const markers = new Map<number, THREE.Mesh>();
let latest: Float32Array | undefined;
let latestAct: Float32Array | undefined;
let lastX: Float32Array | undefined;
let posAttr: THREE.BufferAttribute | undefined;
const muscleMeshes: THREE.Mesh[] = [];
let boneMesh: THREE.Mesh | undefined;
// smooth render meshes embedded in the simulation tets (deformed on this thread)
interface Embedded { mesh: THREE.Mesh; emb: RenderMesh['emb']; pos: THREE.BufferAttribute }
let skinRender: Embedded | undefined;
const muscleRenders: Embedded[] = [];
let deformMs = 0;
const boneMat = new THREE.MeshStandardMaterial({ color: 0xe8dfc6, roughness: 0.9, side: THREE.DoubleSide });
const MUSCLE_REST = new THREE.Color(0xb86b6b), MUSCLE_ACTIVE = new THREE.Color(0xe0141e);

const handleGeo = new THREE.SphereGeometry(0.0028, 16, 12);
const handleMat = new THREE.MeshStandardMaterial({ color: 0xf08a3c, emissive: 0x552200 });
const activeMat = new THREE.MeshStandardMaterial({ color: 0xffd04a, emissive: 0x664400 });
const markerGeo = new THREE.SphereGeometry(0.0018, 12, 8);
const markerMat = new THREE.MeshBasicMaterial({ color: 0x4fc3ff });
const skinMat = new THREE.MeshStandardMaterial({ color: 0xe0b49a, vertexColors: false, roughness: 0.7, metalness: 0, side: THREE.DoubleSide, flatShading: false });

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
    // (re)build scene for a new rig
    if (skin) { scene.remove(skin); skin.geometry.dispose(); }
    for (const h of handles.values()) scene.remove(h);
    handles.clear();
    target.jaw = 0; target.landmarks = {}; target.muscles = {};
    rest = m.rest;
    jawPivot = m.jawPivot;
    mouthY = m.mouthCenter[1];
    for (const mm of muscleMeshes) { scene.remove(mm); mm.geometry.dispose(); (mm.material as THREE.Material).dispose(); }
    muscleMeshes.length = 0;
    if (boneMesh) { scene.remove(boneMesh); boneMesh.geometry.dispose(); }
    // one shared position buffer (all nodes) for skin, muscles and bone
    posAttr = new THREE.BufferAttribute(new Float32Array(m.rest), 3);
    posAttr.setUsage(THREE.DynamicDrawUsage);
    const layerGeo = (tris: Uint32Array) => {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', posAttr!);
      g.setIndex(new THREE.BufferAttribute(tris, 1));
      g.computeVertexNormals();
      return g;
    };
    const geo = layerGeo(m.tris);
    geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(m.rest.length).fill(1), 3));
    skin = new THREE.Mesh(geo, skinMat);
    skin.renderOrder = 2; // draw after inner layers so transparency blends over them
    scene.add(skin);
    m.muscleTris.forEach((tris: Uint32Array) => {
      const mm = new THREE.Mesh(layerGeo(tris), new THREE.MeshStandardMaterial({ color: MUSCLE_REST.clone(), roughness: 0.6, side: THREE.DoubleSide }));
      mm.visible = $<HTMLInputElement>('showMuscleMesh').checked;
      muscleMeshes.push(mm);
      scene.add(mm);
    });
    for (const e of [skinRender, ...muscleRenders]) if (e) { scene.remove(e.mesh); e.mesh.geometry.dispose(); }
    muscleRenders.length = 0;
    const embedded = (r: RenderMesh, mat: THREE.Material): Embedded => {
      const g = new THREE.BufferGeometry();
      const pos = new THREE.BufferAttribute(new Float32Array(r.rest), 3);
      pos.setUsage(THREE.DynamicDrawUsage);
      g.setAttribute('position', pos);
      g.setIndex(new THREE.BufferAttribute(r.tris, 1));
      g.computeVertexNormals();
      const mesh = new THREE.Mesh(g, mat);
      scene.add(mesh);
      return { mesh, emb: r.emb, pos };
    };
    skinRender = embedded(m.render.skin, skinMat);
    skinRender.mesh.renderOrder = 2;
    m.render.muscles.forEach((r: RenderMesh, i: number) => muscleRenders.push(embedded(r, muscleMeshes[i].material as THREE.Material)));
    renderInfo = `render: ${m.render.skin.rest.length / 3 + m.render.muscles.reduce((a: number, r: RenderMesh) => a + r.rest.length / 3, 0)} embedded vertices (built in ${m.renderBuildMs.toFixed(0)} ms)`;
    applyVisibility();
    boneMesh = new THREE.Mesh(layerGeo(m.boneTris), boneMat);
    boneMesh.visible = $<HTMLInputElement>('showBone').checked;
    scene.add(boneMesh);
    for (const l of m.controls) {
      const h = new THREE.Mesh(handleGeo, handleMat);
      h.userData.id = l.id;
      h.userData.name = l.name;
      h.position.set(rest[l.id * 3], rest[l.id * 3 + 1], rest[l.id * 3 + 2]);
      handles.set(l.id, h);
      scene.add(h);
    }
    muscleNames = m.muscles;
    buildMuscleSliders();
    meshInfo = `${m.nNodes} nodes, ${m.nTets} tets, ${m.muscles.length} muscles`;
    tetInfo = m.source === 'rig' ? 'Loaded rig (local only, not uploaded).' : 'Generic anatomy on the MediaPipe face.';
    $('rigInfo').textContent = tetInfo;
    jaw.value = '0';
    setJawLabel();
    refreshMarkers();
  } else if (m.type === 'rig') {
    const blob = new Blob([m.json], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'face-rig.json';
    a.click();
    URL.revokeObjectURL(a.href);
  } else if (m.type === 'frame') {
    latest = m.x;
    latestAct = m.act;
    const s = m.stats;
    $('stats').textContent =
      `${meshInfo}\n${renderInfo}, deform ${deformMs.toFixed(2)} ms/frame\n` +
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
let renderInfo = '';
let genericObj = '';

// relative to the page, so it works from any sub-path (GitHub Pages, lab server)
fetch('./data/canonical_face_model.obj')
  .then((r) => {
    if (!r.ok) throw new Error(`could not load mesh (${r.status})`);
    return r.text();
  })
  .then((obj) => {
    genericObj = obj;
    send({ type: 'init', obj, opts: {} });
  })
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
const both = (name: string, a: number) => ({ [`${name} R`]: a, [`${name} L`]: a });
const PRESETS: Record<string, () => Pose> = {
  neutral: () => ({ jaw: 0, landmarks: {}, muscles: {} }),
  smileMuscle: () => ({ jaw: (2 * Math.PI) / 180, landmarks: {}, muscles: { ...both('zygomaticus major', 0.9), ...both('levator labii', 0.3), ...both('risorius', 0.3) } }),
  open: () => ({ jaw: (12 * Math.PI) / 180, landmarks: {}, muscles: {} }),
  pucker: () => ({ jaw: 0, landmarks: {}, muscles: { 'orbicularis oris': 0.9 } }),
  browraise: () => ({ jaw: 0, landmarks: {}, muscles: both('frontalis', 0.9) }),
  frown: () => ({ jaw: 0, landmarks: {}, muscles: { ...both('corrugator', 1), ...both('depressor anguli oris', 0.8), ...both('depressor labii inf.', 0.4) } }),
  close: () => ({ jaw: 0, landmarks: {}, muscles: both('orbicularis oculi', 1) }),
  smile: () => ({
    jaw: (2 * Math.PI) / 180,
    landmarks: Object.fromEntries([61, 291].map((id) => [id, [side(id) * 0.008, 0.007, -0.004]]).concat([205, 425].map((id) => [id, [side(id) * 0.002, 0.003, 0.001]]))),
    muscles: {},
  }),
};

// ---------------------------------------------------------------- muscle sliders
function buildMuscleSliders() {
  const box = $('muscles');
  box.innerHTML = '';
  if (!muscleNames.length) {
    box.textContent = 'This rig has no muscles.';
    return;
  }
  for (const name of muscleNames) {
    const lab = document.createElement('label');
    lab.className = 'muscle';
    lab.innerHTML = `${name} <span>0.00</span><input type="range" min="0" max="1" step="0.05" value="0" />`;
    const input = lab.querySelector('input')!;
    input.dataset.muscle = name;
    input.oninput = () => {
      const v = +input.value;
      const names = [name];
      const pair = name.endsWith(' R') ? name.slice(0, -2) + ' L' : name.endsWith(' L') ? name.slice(0, -2) + ' R' : '';
      if (pair && $<HTMLInputElement>('sym').checked && muscleNames.includes(pair)) names.push(pair);
      for (const n of names) target.muscles![n] = v;
      $<HTMLSelectElement>('preset').value = '';
      syncMuscleSliders();
    };
    box.appendChild(lab);
  }
}
function syncMuscleSliders() {
  for (const input of $('muscles').querySelectorAll<HTMLInputElement>('input')) {
    const v = target.muscles?.[input.dataset.muscle!] ?? 0;
    input.value = String(v);
    input.previousElementSibling!.textContent = v.toFixed(2);
  }
}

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
  target.muscles = { ...(p.muscles ?? {}) };
  jaw.value = String((p.jaw * 180) / Math.PI);
  setJawLabel();
  syncMuscleSliders();
  refreshMarkers();
};
const dur = $<HTMLInputElement>('dur');
dur.oninput = () => ($('durVal').textContent = `${(+dur.value).toFixed(2)} s`);
$('go').onclick = () => send({ type: 'goto', pose: structuredClone(target), duration: +dur.value });
$('clear').onclick = () => {
  target.landmarks = {};
  target.muscles = {};
  syncMuscleSliders();
  $<HTMLSelectElement>('preset').value = '';
  refreshMarkers();
};
$('reset').onclick = () => {
  send({ type: 'reset' });
  target.jaw = 0;
  target.landmarks = {};
  target.muscles = {};
  jaw.value = '0';
  setJawLabel();
  syncMuscleSliders();
  refreshMarkers();
};
let paused = false;
$('pause').onclick = () => {
  paused = !paused;
  $('pause').textContent = paused ? 'Resume' : 'Pause';
  send({ type: 'pause', paused });
};
$<HTMLSelectElement>('mode').onchange = (e) => send({ type: 'params', mode: (e.target as HTMLSelectElement).value as 'dynamic' | 'static', maxIters: (e.target as HTMLSelectElement).value === 'static' ? 20 : 6 });
const E = $<HTMLInputElement>('E'), nu = $<HTMLInputElement>('nu'), ESkin = $<HTMLInputElement>('ESkin');
const labelMat = () => {
  $('EVal').textContent = `${E.value} kPa`;
  $('ESkinVal').textContent = `${ESkin.value} kPa`;
  $('nuVal').textContent = (+nu.value).toFixed(2);
};
const sendMat = () => {
  labelMat();
  send({
    type: 'material',
    material: { youngs: +E.value * 1e3, poisson: +nu.value, density: 1050 },
    skin: { youngs: +ESkin.value * 1e3, poisson: +nu.value, density: 1100 },
  });
};
for (const el of [E, nu, ESkin]) {
  el.onchange = sendMat;
  el.oninput = labelMat;
}
const spread = $<HTMLInputElement>('spread');
spread.oninput = () => ($('spreadVal').textContent = `${(+spread.value).toFixed(1)} mm`);
spread.onchange = () => send({ type: 'params', landmarkSpread: +spread.value / 1000 });
const opacity = $<HTMLInputElement>('opacity');
const setOpacity = (v: number) => {
  opacity.value = String(v);
  $('opVal').textContent = v.toFixed(2);
  skinMat.opacity = v;
  skinMat.transparent = v < 1;
  skinMat.depthWrite = v >= 1;
  skinMat.needsUpdate = true;
  applyVisibility();
};
opacity.oninput = () => setOpacity(+opacity.value);
const setLayer = (id: 'showMuscleMesh' | 'showBone' | 'smooth', on: boolean) => {
  $<HTMLInputElement>(id).checked = on;
  applyVisibility();
  latest ??= lastX?.slice(); // refresh geometry once
};
$<HTMLInputElement>('smooth').onchange = (e) => setLayer('smooth', (e.target as HTMLInputElement).checked);
$<HTMLInputElement>('allMuscles').onchange = (e) =>
  genericObj && send({ type: 'init', obj: genericObj, opts: {}, allMuscles: (e.target as HTMLInputElement).checked });
$<HTMLInputElement>('showMuscleMesh').onchange = (e) => setLayer('showMuscleMesh', (e.target as HTMLInputElement).checked);
$<HTMLInputElement>('showBone').onchange = (e) => setLayer('showBone', (e.target as HTMLInputElement).checked);
$('xray').onclick = () => { setOpacity(0.25); setLayer('showMuscleMesh', true); setLayer('showBone', true); };
$('skinView').onclick = () => { setOpacity(1); setLayer('showMuscleMesh', false); setLayer('showBone', false); };
$<HTMLInputElement>('rigFile').onchange = async (e) => {
  const f = (e.target as HTMLInputElement).files?.[0];
  if (!f) return;
  try {
    const rig = JSON.parse(await f.text()) as RigFile;
    send({ type: 'init', rig, opts: {} });
  } catch (err) {
    $('rigInfo').textContent = 'Could not read rig: ' + String(err);
  }
};
$('rigExport').onclick = () => send({ type: 'exportRig' });
$('rigGeneric').onclick = () => genericObj && send({ type: 'init', obj: genericObj, opts: {}, allMuscles: $<HTMLInputElement>('allMuscles').checked });

const k = $<HTMLInputElement>('k');
k.oninput = () => ($('kVal').textContent = `${k.value} N/m`);
k.onchange = () => send({ type: 'params', landmarkK: +k.value });
$<HTMLInputElement>('gravity').onchange = (e) => send({ type: 'params', gravityOn: (e.target as HTMLInputElement).checked });
$<HTMLInputElement>('showTargets').onchange = refreshMarkers;
$<HTMLInputElement>('wire').onchange = (e) => (skinMat.wireframe = (e.target as HTMLInputElement).checked);

// ---------------------------------------------------------------- render loop
function frame() {
  requestAnimationFrame(frame);
  if (skin && latest && posAttr) {
    (posAttr.array as Float32Array).set(latest);
    posAttr.needsUpdate = true;
    skin.geometry.computeVertexNormals();
    if (boneMesh?.visible) boneMesh.geometry.computeVertexNormals();
    muscleMeshes.forEach((mm, i) => {
      if (mm.visible) mm.geometry.computeVertexNormals();
      const a = latestAct?.[i] ?? 0;
      (mm.material as THREE.MeshStandardMaterial).color.copy(MUSCLE_REST).lerp(MUSCLE_ACTIVE, Math.min(1, a));
    });
    const td = performance.now();
    for (const e of [skinRender, ...muscleRenders]) {
      if (!e || !e.mesh.visible) continue;
      deformEmbedded(e.emb, latest, e.pos.array as Float32Array);
      e.pos.needsUpdate = true;
      e.mesh.geometry.computeVertexNormals();
    }
    deformMs = performance.now() - td;
    for (const [id, h] of handles) h.position.set(latest[id * 3], latest[id * 3 + 1], latest[id * 3 + 2]);
    lastX = latest;
    latest = undefined;
  }
  controls.update();
  renderer.render(scene, camera);
}
resize();
frame();

function applyVisibility() {
  const smooth = $<HTMLInputElement>('smooth').checked;
  const muscles = $<HTMLInputElement>('showMuscleMesh').checked;
  const skinOn = +opacity.value > 0;
  if (skin) skin.visible = skinOn && !smooth;
  if (skinRender) skinRender.mesh.visible = skinOn && smooth;
  muscleMeshes.forEach((mm) => (mm.visible = muscles && !smooth));
  muscleRenders.forEach((r) => (r.mesh.visible = muscles && smooth));
  if (boneMesh) boneMesh.visible = $<HTMLInputElement>('showBone').checked;
}
