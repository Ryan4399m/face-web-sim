import { lipColourWeight } from '../sim/lipRegion';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { RigFile } from '../sim/rig';
import { deformRender, type RenderMesh } from '../sim/layers';
import { deformWrap, wrapPoints, type Wrap } from '../sim/embed';
import { DEFAULT_SIM_OPTIONS, type FaceSimOptions, type Pose } from '../sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../sim/faceMesh';
import { EYE_A, EYE_B } from '../sim/landmarks';
import { decodeSkull, TEETH_SETBACK, type SkullGeometry } from '../sim/skull';
import { RIM_K } from '../sim/lipLines';
import { LAB_MUSCLES, muscleNames as defNames, ORIS_PARTS } from '../sim/anatomy';
import { DEFAULT_MATERIAL } from '../sim/model';
import { MUSCLE_ONLY } from '../sim/muscleDrive';
import { LAB_POSES, labPose, labSkinPose, route, transition } from '../sim/labPoses';
import { DEFAULT_VISEMES, visemeSkinPose, makeTimeline, syllableJaw, textToVisemes, timelineKeys, timelineLength, VISEME_PARAMS, visemePose, type TimelineItem, type Viseme } from '../sim/visemes';
import type { FromWorker, ToWorker } from './sim.worker';
import { initPhotoPanel } from './photoPanel';
import { fitShapeWarp, landmarkNeighbours, mirrorMap, shapeOffsets, warpSkull, type ShapeWarp } from '../sim/headShape';
import { canalPoint, earMesh, placeEar } from '../sim/ear';
import { applyGains, setDrive } from '../sim/muscleTargets';
import { initVoicePanel } from './voicePanel';
import { MEASURED_VISEMES, parseDictionary, speechSegments, speechTimeline, textToSounds, type Dictionary } from '../sim/speech';
import { crownsOnly, tongueMesh, tongueShape, type TriMesh } from '../sim/teeth';
import { buildFacecap, hideMouthBag, loadFacecap, weldedNormals, type FacecapScene } from './facecap';
import { innerLip, mouthBag, nearLipLine } from '../sim/facecapFit';
import { SkinLook, type LookMode } from './skinLook';
import { chartMask, delight, demoAlbedo, fitSplats, mediapipeUV, resample, skinRenderUV, unwrapPhoto, type Img } from '../sim/appearance';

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
(window as unknown as { __view: unknown }).__view = { camera, controls, facecap: () => facecap }; // for screenshots / debugging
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
/** anything that moves the face another way ends the voice that is playing */
const ENDS_VOICE = new Set<ToWorker['type']>(['init', 'goto', 'reset', 'speak', 'play', 'stop', 'pause']);
let voice: { silence: () => void } | undefined;
const send = (m: ToWorker) => { if (ENDS_VOICE.has(m.type)) voice?.silence(); worker.postMessage(m); };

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
interface Embedded { mesh: THREE.Mesh; r: RenderMesh; pos: THREE.BufferAttribute }
let skinRender: Embedded | undefined;
const muscleRenders: Embedded[] = [];
let deformMs = 0;
// skin looks (decision log 29): colour from the demo skin or a photo, carried by a texture or splats
const look = new SkinLook(renderer);
scene.add(look.group);
let lookUV: { uv: Float32Array; tris: Uint32Array } | undefined;
let skinRUV: Float32Array | undefined;
let demoImg: Img | undefined;
let photoImg: Img | undefined;
let lookReady = false;
const boneMat = new THREE.MeshStandardMaterial({ color: 0xe8dfc6, roughness: 0.9, side: THREE.DoubleSide });
const MUSCLE_REST = new THREE.Color(0xb86b6b), MUSCLE_ACTIVE = new THREE.Color(0xe0141e);
/**
 * Fibre texture for the drawn anatomical muscles (decision log 38): grey, tinted by the muscle
 * colour; u runs along the fibres, v across them, so fascicles show as lines along the muscle
 * and the edges darken a little to read as rounded bellies.
 */
function fibreTexture(): THREE.Texture {
  const W = 256, H = 128, c = document.createElement('canvas');
  c.width = W; c.height = H;
  const g = c.getContext('2d')!, img = g.createImageData(W, H);
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  const fasc = Array.from({ length: 24 }, () => 0.8 + 0.2 * rnd()); // fascicle brightness
  const fine = Array.from({ length: H }, () => rnd());
  for (let y = 0; y < H; y++) {
    const v = y / (H - 1), fi = Math.min(23, Math.floor(v * 24)), fv = v * 24 - fi;
    const groove = 1 - 0.22 * Math.exp(-((fv - 0) ** 2) / 0.004) - 0.22 * Math.exp(-((fv - 1) ** 2) / 0.004);
    const edge = 0.75 + 0.25 * Math.sin(Math.PI * v);
    for (let x = 0; x < W; x++) {
      const along = 0.97 + 0.03 * Math.sin(x * 0.37 + fine[y] * 40);
      const b = Math.max(0, Math.min(1, fasc[fi] * groove * edge * along * (0.93 + 0.07 * fine[y])));
      const o = (y * W + x) * 4;
      img.data[o] = img.data[o + 1] = img.data[o + 2] = Math.round(255 * b);
      img.data[o + 3] = 255;
    }
  }
  g.putImageData(img, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}
let fibreTex: THREE.Texture | undefined;

// ---------------------------------------------------------------- skull, jaw and teeth (display; BodyParts3D, CC BY-SA 2.1 JP)
let skullGeo: SkullGeometry | undefined;
const skullBoneMat = new THREE.MeshStandardMaterial({ color: 0xe3d9bf, roughness: 0.85 });
const teethMat = new THREE.MeshStandardMaterial({ color: 0xf3efe4, roughness: 0.35 });
const skullGroup = new THREE.Group(); // moves with the skull (static)
const jawGroup = new THREE.Group(); // rotates about the TMJ hinge
const tongueMat = new THREE.MeshStandardMaterial({ color: 0xb8545c, roughness: 0.55 });
const teethMeshes: THREE.Mesh[] = [], skullBoneMeshes: THREE.Mesh[] = [];
let upperTeeth: THREE.Mesh | undefined, tongue: THREE.Mesh | undefined;
scene.add(skullGroup);
skullGroup.add(jawGroup);
function clearSkullMeshes() {
  for (const m of [...teethMeshes, ...skullBoneMeshes, ...(tongue ? [tongue] : [])]) { m.parent?.remove(m); m.geometry.dispose(); }
  teethMeshes.length = 0; skullBoneMeshes.length = 0; tongue = undefined; upperTeeth = undefined;
}
function buildSkullMeshes(g: SkullGeometry) {
  const meshOf = (m: TriMesh) => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(m.positions, 3));
    geo.setIndex(new THREE.BufferAttribute(m.indices, 1));
    geo.computeVertexNormals();
    return geo;
  };
  for (const p of g.parts) {
    // teeth: crowns only (bare roots showed through the open mouth as a jumble of spikes)
    const tm = p.kind === 'teeth' ? crownsOnly(p.positions, p.indices, p.bone === 'jaw') : p;
    const geo = meshOf(tm);
    const mesh = new THREE.Mesh(geo, p.kind === 'teeth' ? teethMat : skullBoneMat);
    (p.kind === 'teeth' ? teethMeshes : skullBoneMeshes).push(mesh);
    if (p.kind === 'teeth' && p.bone === 'skull') upperTeeth = mesh;
    if (p.kind === 'teeth') mesh.position.z -= TEETH_SETBACK; // drawn where the simulation has them (decision log 37)
    if (p.kind === 'teeth' && p.bone === 'jaw') {
      // a resting tongue inside the lower arch (display only), so the open mouth does not
      // look straight past the lower molars into an empty head
      const tg = meshOf(tongueMesh(tongueShape(tm.positions)));
      const [, py, pz] = g.meta.jawPivot;
      tg.translate(0, -py, -pz);
      tongue = new THREE.Mesh(tg, tongueMat);
      jawGroup.add(tongue);
    }
    if (p.bone === 'jaw') {
      // children of the jaw group are expressed relative to the hinge
      const [, py, pz] = g.meta.jawPivot;
      geo.translate(0, -py, -pz);
      jawGroup.add(mesh);
    } else skullGroup.add(mesh);
  }
  const [, py, pz] = g.meta.jawPivot;
  jawGroup.position.set(0, py, pz);
}
/** jaw angle (rad, + opens) as in FaceSim.boneTarget: y' = c*y - s*z, z' = s*y + c*z about the hinge => rotation +angle about x */
const setSkullJaw = (a: number) => jawGroup.rotation.set(a, 0, 0);

const handleGeo = new THREE.SphereGeometry(0.0028, 16, 12);
const handleMat = new THREE.MeshStandardMaterial({ color: 0xf08a3c, emissive: 0x552200, depthTest: false, transparent: true, opacity: 0.9 });
const activeMat = new THREE.MeshStandardMaterial({ color: 0xffd04a, emissive: 0x664400, depthTest: false, transparent: true, opacity: 0.95 });
const markerGeo = new THREE.SphereGeometry(0.0018, 12, 8);
const markerMat = new THREE.MeshBasicMaterial({ color: 0x4fc3ff, depthTest: false, transparent: true });
const goalMat = new THREE.MeshBasicMaterial({ color: 0x5ee07a, depthTest: false, transparent: true });
const skinMat = new THREE.MeshStandardMaterial({ color: 0xe0b49a, vertexColors: true, roughness: 0.7, metalness: 0, side: THREE.FrontSide, flatShading: false });
// ---------------------------------------------------------------- ears (display only, rigid on the skull; src/sim/ear.ts)
const earMat = new THREE.MeshStandardMaterial({ color: 0xe0b49a, roughness: 0.7, metalness: 0, side: THREE.DoubleSide });
const ears: THREE.Mesh[] = [];
function buildEars(restAll: Float32Array) {
  for (const e of ears) { scene.remove(e); e.geometry.dispose(); }
  ears.length = 0;
  if (!skullGeo || isRig) return;
  const g = headShape ? warpSkull(headShape, skullGeo, shapeStrength) : skullGeo;
  const local = earMesh();
  for (const c of g.meta.condyles) {
    const side = (Math.sign(c[0]) || 1) as 1 | -1;
    // orbitale ~ 6 mm below the lower-lid landmarks (230 / 450)
    const orbY = (restAll[230 * 3 + 1] + restAll[450 * 3 + 1]) / 2 - 0.006;
    const m = placeEar(local, canalPoint(c, restAll, restAll.length / 3, orbY), side);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(m.positions, 3));
    geo.setIndex(new THREE.BufferAttribute(m.indices, 1));
    geo.computeVertexNormals();
    const mesh = new THREE.Mesh(geo, earMat);
    ears.push(mesh);
    scene.add(mesh);
  }
}
// ---------------------------------------------------------------- head fitted to a person (src/sim/headShape.ts)
let headShape: ShapeWarp | undefined;
let shapeStrength = 1;
let genericRest: Float32Array | undefined; // 468 landmark rest points of the generic head
let shapeNb: number[][] | undefined, shapeMirror: Int32Array | undefined;
// inside of the head (seen through the mouth and eye openings): dark, drawn on back faces
const innerMat = new THREE.MeshBasicMaterial({ color: 0x2a1616, side: THREE.BackSide });
// vermilion: skin colour multiplier on the red of the lips (section 26)
const LIP_TINT = [0.9, 0.6, 0.64];
function lipColours(w: Float32Array): Float32Array {
  const c = new Float32Array(w.length * 3);
  for (let v = 0; v < w.length; v++) for (let k = 0; k < 3; k++) c[v * 3 + k] = 1 + w[v] * (LIP_TINT[k] - 1);
  return c;
}
// lip wireframe: edges of the lip tets (all tissue layers), drawn through the skin
const lipWireMat = new THREE.LineBasicMaterial({ color: 0x35d0ff, transparent: true, opacity: 0.55, depthTest: false });
let lipWire: THREE.LineSegments | undefined;
const eyeMat = new THREE.MeshStandardMaterial({ color: 0xeeeae2, roughness: 0.25 });
const irisMat = new THREE.MeshStandardMaterial({ color: 0x3b2a20, roughness: 0.3 });
const eyes = new THREE.Group();
scene.add(eyes);
/** Simple static eyeballs behind the eye openings (display only, not simulated). */
function placeEyes(r: Float32Array) {
  eyes.clear();
  for (const loop of [EYE_A, EYE_B]) {
    const c = [0, 1, 2].map((k) => loop.reduce((a, id) => a + r[id * 3 + k], 0) / loop.length);
    const w = Math.max(...loop.map((id) => r[id * 3])) - Math.min(...loop.map((id) => r[id * 3]));
    const R = 0.6 * w;
    const ball = new THREE.Mesh(new THREE.SphereGeometry(R, 32, 16), eyeMat);
    ball.position.set(c[0], c[1], c[2] - 0.75 * R);
    const iris = new THREE.Mesh(new THREE.SphereGeometry(0.42 * R, 24, 12), irisMat);
    iris.position.set(0, 0, 0.68 * R);
    ball.add(iris);
    eyes.add(ball);
  }
}

/** Kinematic carrier of a landmark (mirrors FaceSim.carrier): jaw-rotated below the mouth line. */
/** simulation node a landmark id drives (on the muscle under the skin vertex) */
let landmarkNode: Int32Array | undefined;
const lmNode = (id: number) => landmarkNode?.[id] ?? id;

function carrier(id: number, jaw: number, onSkin = false): THREE.Vector3 {
  const v = onSkin ? id : lmNode(id);
  const p = new THREE.Vector3(rest![v * 3], rest![v * 3 + 1], rest![v * 3 + 2]);
  if (p.y >= mouthY - 0.001 || jaw === 0) return p;
  const y = p.y - jawPivot[1], z = p.z - jawPivot[2];
  const c = Math.cos(jaw), s = Math.sin(jaw);
  return new THREE.Vector3(p.x, jawPivot[1] + c * y - s * z, jawPivot[2] + s * y + c * z);
}

/**
 * Skin pose of the current preset (viseme or lab pose): where the skin at each landmark
 * should go. The landmark targets themselves sit on the muscle and are fitted to
 * overshoot (section 20), so for presets the markers show this skin goal instead.
 * Cleared as soon as a target is edited by hand.
 */
let skinGoal: Pose['landmarks'] | undefined;
function refreshMarkers() {
  for (const m of markers.values()) scene.remove(m);
  markers.clear();
  if (!rest || !$<HTMLInputElement>('showTargets').checked) return;
  const goal = skinGoal;
  for (const [id, d] of Object.entries(goal ?? target.landmarks)) {
    const m = new THREE.Mesh(markerGeo, goal ? goalMat : markerMat);
    m.renderOrder = 10;
    m.position.copy(carrier(+id, target.jaw, !!goal)).add(new THREE.Vector3(...d));
    markers.set(+id, m);
    scene.add(m);
  }
  for (const [id, h] of handles) h.material = id in target.landmarks ? activeMat : handleMat;
}

// ---------------------------------------------------------------- Face Cap head as the visible skin
// Behind the Face Cap head: the simulation's smooth skin, drawn 3 mm inside its true
// position in a matching grey. The asset is a face mask with a coarse, flat back and an
// open underside; the simulated head (face + cranium cap) closes those gaps (decision log 22).
const FC_BACK_INSET = 0.003; // m; the Face Cap lies within about 1 mm of the skin on the face
const facecapBackMat = new THREE.MeshStandardMaterial({ color: 0x8f8f8f, roughness: 0.75 });
facecapBackMat.onBeforeCompile = (sh) => {
  sh.vertexShader = sh.vertexShader.replace('#include <begin_vertex>', `vec3 transformed = vec3(position) - normalize(objectNormal) * ${FC_BACK_INSET.toFixed(4)};`);
};
let skinBacking: THREE.Mesh | undefined;
let facecap: (FacecapScene & { wrap: Wrap; mouth: Uint32Array }) | undefined;
let facecapStatus = '';
let skinTris: Uint32Array | undefined;
function clearFacecap() {
  if (!facecap) return;
  for (const m of [facecap.head, ...facecap.eyes]) { scene.remove(m); m.geometry.dispose(); }
  if (facecap.teeth) { facecap.teeth.parent?.remove(facecap.teeth); facecap.teeth.geometry.dispose(); }
  facecap = undefined;
}
function setupFacecap(r: Float32Array, tris: Uint32Array) {
  clearFacecap();
  if (!$<HTMLInputElement>('facecap').checked || isRig) { applyVisibility(); return; }
  facecapStatus = 'Face Cap head: downloading...';
  $('facecapInfo').textContent = facecapStatus;
  loadFacecap(renderer)
    .then((a) => {
      if (rest !== r) return; // the simulation was rebuilt meanwhile
      const f = buildFacecap(a, r);
      const t = performance.now();
      // bound to the simulation skin surface (wrap), not extrapolated from tets
      // near the lip line, points on the asset's upper side (not moved by its jawOpen
      // blendshape) bind only to triangles above the simulation's lip line and vice versa:
      // at rest the lips touch, and a point bound to the other lip would be stretched
      // across the opening when the mouth opens (decision log 21, narrowed in 22)
      const P = f.headRest, lip = innerLip(r);
      const wrap = wrapPoints(r, tris, P, (p, t) => {
        if (!nearLipLine(P[p * 3], P[p * 3 + 1], lip)) return true;
        const cy = (r[tris[t * 3] * 3 + 1] + r[tris[t * 3 + 1] * 3 + 1] + r[tris[t * 3 + 2] * 3 + 1]) / 3;
        return (f.jawSide[p] === 0) === (cy >= mouthY);
      });
      // the mouth bag (behind the lips) is dropped: the open mouth shows the teeth and
      // tongue against the head's dark inside instead
      const mouth = mouthBag(P, lip);
      hideMouthBag(f.head.geometry, mouth, f.jawSide, wrap.h);
      facecap = { ...f, wrap, mouth };
    
      f.head.renderOrder = 2;
      // front faces textured, the inside (seen through the open mouth) dark like the skin's
      (f.head.material as THREE.Material).side = THREE.FrontSide;
      f.head.add(new THREE.Mesh(f.head.geometry, innerMat));
      for (const m of [f.head, ...f.eyes]) scene.add(m);
      // upper arch only; the lower arch stays the anatomy's (BodyParts3D crowns on the jaw)
      if (f.teeth) skullGroup.add(f.teeth);
      facecapStatus = `Face Cap head: ${f.fit.used} landmarks, ${(f.fit.rmsWarp * 1e3).toFixed(2)} mm rms after registration; wrapped on the skin in ${(performance.now() - t).toFixed(0)} ms`;
      applyVisibility();
      setOpacity(+opacity.value);
    })
    .catch((e) => {
      facecapStatus = `Face Cap head not loaded (${e instanceof Error ? e.message : e}); showing the simulation skin.`;
      console.warn(e);
    })
    .finally(() => ($('facecapInfo').textContent = facecapStatus));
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
    if (!headShape && m.source === 'generic') genericRest = m.rest.slice(0, 468 * 3);
    shapeStrength = m.shapeFit?.strength ?? 1;
    if (headShape && m.shapeFit && skullGeo) {
      clearSkullMeshes();
      buildSkullMeshes(warpSkull(headShape, skullGeo, m.shapeFit.strength));
      if (m.shapeFit.relaxed || m.shapeFit.strength < 1) console.info(`head fit: ${m.shapeFit.relaxed} nodes relaxed, strength ${m.shapeFit.strength.toFixed(2)}`);
    }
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
    geo.setAttribute('color', new THREE.BufferAttribute(m.source === 'generic' ? lipColours(lipColourWeight(m.rest, m.rest)) : new Float32Array(m.rest.length).fill(1), 3));
    if (lipWire) { scene.remove(lipWire); lipWire.geometry.dispose(); }
    {
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', posAttr);
      g.setIndex(new THREE.BufferAttribute(m.lipEdges, 1));
      lipWire = new THREE.LineSegments(g, lipWireMat);
      lipWire.renderOrder = 11;
      lipWire.frustumCulled = false;
      scene.add(lipWire);
    }
    skin = new THREE.Mesh(geo, skinMat);
    skin.renderOrder = 2; // draw after inner layers so transparency blends over them
    skin.add(new THREE.Mesh(geo, innerMat));
    scene.add(skin);
    if (m.source === 'generic') placeEyes(m.rest); else eyes.clear();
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
      return { mesh, r, pos };
    };
    skinRender = embedded(m.render.skin, skinMat);
    lookReady = false;
    skinRUV = undefined;
    if (m.source === 'generic' && genericObj) {
      lookUV ??= mediapipeUV(genericObj);
      const r = skinRenderUV(m.rest, m.tris, lookUV.uv);
      if (r.length === m.render.skin.rest.length) skinRUV = r;
    }
    skinRender.mesh.geometry.setAttribute('color', new THREE.BufferAttribute(m.source === 'generic' ? lipColours(lipColourWeight(m.rest, m.render.skin.rest)) : new Float32Array(m.render.skin.rest.length).fill(1), 3));
    skinRender.mesh.renderOrder = 2;
    skinRender.mesh.add(new THREE.Mesh(skinRender.mesh.geometry, innerMat));
    if (skinBacking) scene.remove(skinBacking);
    skinBacking = new THREE.Mesh(skinRender.mesh.geometry, facecapBackMat);
    scene.add(skinBacking);
    m.render.muscles.forEach((r: RenderMesh, i: number) => {
      const e = embedded(r, muscleMeshes[i].material as THREE.Material);
      if (r.uv) {
        // anatomical muscle shape: fibre texture along the muscle (decision log 38)
        e.mesh.geometry.setAttribute('uv', new THREE.BufferAttribute(r.uv, 2));
        const mat = (muscleMeshes[i].material as THREE.MeshStandardMaterial);
        mat.map = fibreTex ??= fibreTexture();
        mat.roughness = 0.5;
        mat.needsUpdate = true;
        muscleMeshes[i].geometry.setAttribute('uv', new THREE.BufferAttribute(new Float32Array((m.rest.length / 3) * 2).fill(0.5), 2));
      }
      muscleRenders.push(e);
    });
    renderInfo = `render: ${m.render.skin.rest.length / 3 + m.render.muscles.reduce((a: number, r: RenderMesh) => a + r.rest.length / 3, 0)} embedded vertices (built in ${m.renderBuildMs.toFixed(0)} ms)`;
    applyVisibility();
    boneMesh = new THREE.Mesh(layerGeo(m.boneTris), boneMat);
    boneMesh.visible = $<HTMLInputElement>('showBone').checked;
    scene.add(boneMesh);
    landmarkNode = m.landmarkNode;
    for (const l of m.controls) {
      const h = new THREE.Mesh(handleGeo, handleMat);
      h.userData.id = l.id;
      h.userData.name = l.name;
      // handles sit on the muscle, under the skin: drawn on top so they stay visible
      h.renderOrder = 10;
      const v = lmNode(l.id);
      h.position.set(rest[v * 3], rest[v * 3 + 1], rest[v * 3 + 2]);
      h.visible = $<HTMLInputElement>('showHandles').checked;
      handles.set(l.id, h);
      scene.add(h);
    }
    muscleNames = m.muscles;
    isRig = m.source === 'rig';
    applyVisibility();
    buildMuscleSliders();
    meshInfo = `${m.nNodes} nodes, ${m.nTets} tets, ${m.muscles.length} muscles`;
    tetInfo = m.source === 'rig' ? 'Loaded rig (local only, not uploaded).' : 'Generic anatomy on the MediaPipe face.';
    $('rigInfo').textContent = tetInfo;
    jaw.value = '0';
    setJawLabel();
    refreshMarkers();
    skinTris = m.tris;
    buildEars(m.rest);
    setupFacecap(m.rest, m.tris);
    if (m.source === 'generic') goNeutral();
    if ($<HTMLSelectElement>('skinLook').value !== 'shaded') void rebuildLook();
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
    updatePlayhead(s.play);
    if (++actFrame % 6 === 0) for (const e of $('muscles').querySelectorAll<HTMLElement>('.now')) { const a = m.act[muscleNames.indexOf(e.dataset.muscle!)] ?? 0; e.textContent = a >= 0.005 ? `now ${a.toFixed(2)}` : ''; }
    setSkullJaw(isRig ? 0 : s.jaw);
    $('stats').textContent =
      `${meshInfo}\n${renderInfo}, deform ${deformMs.toFixed(2)} ms/frame${look.mode !== 'shaded' && lookReady ? `, skin look ${look.cpuMs.toFixed(2)} ms` : ''}\n` +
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
let actFrame = 0;
/** Mesh options for the generic anatomy from the Head selector. */
function genericOpts(): Partial<FaceSimOptions> {
  const mode = (document.getElementById('headMode') as HTMLSelectElement | null)?.value ?? 'rigid';
  const base = { ...DEFAULT_FACE_OPTIONS, skull: skullGeo };
  return { shape: headShape, teethSetback: TEETH_SETBACK, mesh: mode === 'face' ? base : { ...base, head: { ...DEFAULT_HEAD, scalp: mode === 'simulate' ? 'simulate' : 'rigid' } } };
}
/** Muscles and the jaw alone move the face (decision log 50); off = landmark springs help, as before. */
const musclesOnly = () => $<HTMLInputElement>('musclesOnly').checked;
/** Build the generic face with the chosen drive. */
function initGeneric() {
  if (!genericObj) return;
  setDrive(musclesOnly() ? 'muscles' : 'springs');
  send({ type: 'init', obj: genericObj, opts: genericOpts(), drive: musclesOnly() ? 'muscles' : 'springs' });
}
let isRig = false;
let renderInfo = '';
let genericObj = '';

// relative to the page, so it works from any sub-path (GitHub Pages, lab server)
const loadSkull = fetch('./anatomy/skull.bin')
  .then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error(`skull ${r.status}`))))
  .then((b) => {
    skullGeo = decodeSkull(b);
    buildSkullMeshes(skullGeo);
    applyVisibility();
  })
  .catch((e) => console.warn('skull not loaded, using the approximate head shape:', e));
Promise.all([
  fetch('./data/canonical_face_model.obj').then((r) => {
    if (!r.ok) throw new Error(`could not load mesh (${r.status})`);
    return r.text();
  }),
  loadSkull,
])
  .then(([obj]) => {
    genericObj = obj;
    initGeneric();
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
  const objs = [...handles.values(), ...markers.values()].filter((o) => o.visible);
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
    skinGoal = undefined;
    delete target.landmarks[id];
    $<HTMLSelectElement>('preset').value = '';
    refreshMarkers();
    return;
  }
  if (skinGoal) { skinGoal = undefined; refreshMarkers(); }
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
  neutral: () => visemePose(visemes.find((r) => r.name === 'rest') ?? DEFAULT_VISEMES[0], sideOf), // lips closed (section 27)
  smileMuscle: () => ({ jaw: (2 * Math.PI) / 180, landmarks: {}, muscles: { ...both('zygomaticus major', 0.9), ...both('levator labii', 0.3), ...both('risorius', 0.3) } }),
  open: () => ({ jaw: (12 * Math.PI) / 180, landmarks: {}, muscles: {} }),
  pucker: () => ({ jaw: 0, landmarks: {}, muscles: { 'orbicularis oris': 0.9, [ORIS_PARTS[2]]: 0.9, [ORIS_PARTS[3]]: 0.4 } }), // one ring, or its parts in the muscles-only face
  browraise: () => ({ jaw: 0, landmarks: {}, muscles: both('frontalis', 0.9) }),
  frown: () => ({ jaw: 0, landmarks: {}, muscles: { ...both('corrugator', 1), ...both('depressor anguli oris', 0.8), ...both('depressor labii inf.', 0.4) } }),
  close: () => ({ jaw: 0, landmarks: {}, muscles: both('orbicularis oculi', 1) }),
  smile: () => ({
    jaw: (2 * Math.PI) / 180,
    landmarks: Object.fromEntries([61, 291].map((id) => [id, [side(id) * 0.008, 0.007, -0.004]])),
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
  const landmarkDriven = new Set([...defNames(LAB_MUSCLES), ...ORIS_PARTS]);
  const showAll = isRig || $<HTMLInputElement>('allMuscles').checked;
  for (const name of muscleNames) {
    if (!showAll && !landmarkDriven.has(name)) continue;
    const lab = document.createElement('label');
    lab.className = 'muscle';
    lab.innerHTML = `${name} <em class="now" title="activation right now"></em><span>0.00</span><input type="range" min="0" max="1" step="0.05" value="0" />`;
    const input = lab.querySelector('input')!;
    input.dataset.muscle = name;
    lab.querySelector<HTMLElement>('.now')!.dataset.muscle = name;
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
  skinGoal = undefined;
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
$('go').onclick = () => { lastSent = structuredClone(target); labGroup = undefined; showLab(); send({ type: 'goto', pose: structuredClone(target), duration: +dur.value }); };
$('clear').onclick = () => {
  skinGoal = undefined;
  target.landmarks = {};
  target.muscles = {};
  syncMuscleSliders();
  $<HTMLSelectElement>('preset').value = '';
  refreshMarkers();
};
$('reset').onclick = () => {
  send({ type: 'reset' });
  goNeutral();
};
/** Neutral face = the 'rest' viseme: lips closed (the mesh itself has them 5.5 mm apart; decision log 27). */
function goNeutral() {
  const v = visemes.find((r) => r.name === 'rest') ?? DEFAULT_VISEMES[0];
  const p = visemePose(v, sideOf);
  send({ type: 'goto', pose: structuredClone(p), duration: 0.3 });
  lastSent = structuredClone(p);
  labGroup = 'AU0';
  showLab();
  skinGoal = visemeSkinPose(v, sideOf).landmarks;
  target.jaw = p.jaw;
  target.landmarks = structuredClone(p.landmarks);
  target.muscles = structuredClone(p.muscles ?? {});
  jaw.value = String(v.jaw);
  setJawLabel();
  syncMuscleSliders();
  refreshMarkers();
}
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
$<HTMLInputElement>('musclesOnly').onchange = () => {
  const on = musclesOnly();
  const m = on ? MUSCLE_ONLY.material! : DEFAULT_MATERIAL, s = on ? MUSCLE_ONLY.skinMaterial! : DEFAULT_SIM_OPTIONS.skinMaterial!;
  E.value = String(m.youngs / 1e3); ESkin.value = String(s.youngs / 1e3); nu.value = String(m.poisson);
  labelMat();
  $<HTMLInputElement>('rimWire').checked = !on;
  send({ type: 'params', rimK: on ? 0 : RIM_K });
  for (const id of ['k', 'spread']) $<HTMLInputElement>(id).disabled = on;
  initGeneric();
};
for (const id of ['k', 'spread']) $<HTMLInputElement>(id).disabled = musclesOnly();
const spread = $<HTMLInputElement>('spread');
spread.oninput = () => ($('spreadVal').textContent = `${(+spread.value).toFixed(1)} mm`);
spread.onchange = () => send({ type: 'params', landmarkSpread: +spread.value / 1000 });
const opacity = $<HTMLInputElement>('opacity');
const setOpacity = (v: number) => {
  opacity.value = String(v);
  $('opVal').textContent = v.toFixed(2);
  skinMat.opacity = v;
  skinMat.transparent = v < 1;
  innerMat.visible = v >= 1; // see-through skin: show the inner layers, not the dark inside
  skinMat.depthWrite = v >= 1;
  skinMat.needsUpdate = true;
  for (const lm of look.meshMaterials) { lm.opacity = v; lm.transparent = v < 1; lm.depthWrite = v >= 1; lm.needsUpdate = true; }
  if (facecap) {
    const fm = facecap.head.material as THREE.MeshStandardMaterial;
    fm.opacity = v; fm.transparent = v < 1; fm.depthWrite = v >= 1; fm.needsUpdate = true;
  }
  applyVisibility();
};
opacity.oninput = () => setOpacity(+opacity.value);
const setLayer = (id: 'showMuscleMesh' | 'showBone' | 'smooth', on: boolean) => {
  $<HTMLInputElement>(id).checked = on;
  applyVisibility();
  latest ??= lastX?.slice(); // refresh geometry once
};
$<HTMLInputElement>('smooth').onchange = (e) => setLayer('smooth', (e.target as HTMLInputElement).checked);
$<HTMLInputElement>('allMuscles').onchange = () => { buildMuscleSliders(); syncMuscleSliders(); };
$<HTMLInputElement>('showMuscleMesh').onchange = (e) => setLayer('showMuscleMesh', (e.target as HTMLInputElement).checked);
$<HTMLInputElement>('showBone').onchange = (e) => setLayer('showBone', (e.target as HTMLInputElement).checked);
$<HTMLInputElement>('showSkull').onchange = () => applyVisibility();
$<HTMLInputElement>('showTeeth').onchange = () => applyVisibility();
$<HTMLInputElement>('showEars').onchange = () => applyVisibility();
$<HTMLInputElement>('lipWire').onchange = () => applyVisibility();
$('xray').onclick = () => { setOpacity(0.25); setLayer('showMuscleMesh', true); $<HTMLInputElement>('showSkull').checked = true; applyVisibility(); };
$('skinView').onclick = () => { setOpacity(1); setLayer('showMuscleMesh', false); setLayer('showBone', false); $<HTMLInputElement>('showSkull').checked = false; applyVisibility(); };
$<HTMLInputElement>('rigFile').onchange = async (e) => {
  const f = (e.target as HTMLInputElement).files?.[0];
  if (!f) return;
  try {
    const rig = JSON.parse(await f.text()) as RigFile;
    setDrive('springs'); // a rig brings its own muscles, without a table of what they do
    send({ type: 'init', rig, opts: {}, drive: 'springs' });
  } catch (err) {
    $('rigInfo').textContent = 'Could not read rig: ' + String(err);
  }
};
$('rigExport').onclick = () => send({ type: 'exportRig' });
$('rigGeneric').onclick = () => initGeneric();
$<HTMLSelectElement>('headMode').onchange = () => initGeneric();

// ---------------------------------------------------------------- target from photo / webcam
initPhotoPanel(
  {
    rig: () => (rest ? { rest, jawPivot, mouthY } : undefined),
    apply: (skinPose, solve, duration, muscle) => {
      // a skin pose (old landmark method) gets the per-landmark gains (section 20); the shape
      // methods already come as muscle targets + activations from the fitted basis (section 31)
      const pose = muscle ? skinPose : applyGains(skinPose);
      target.muscles = { ...(pose.muscles ?? {}) };
      target.jaw = pose.jaw;
      target.landmarks = pose.landmarks;
      jaw.value = String((pose.jaw * 180) / Math.PI);
      setJawLabel();
      $<HTMLSelectElement>('preset').value = '';
      syncMuscleSliders();
      refreshMarkers();
      if (solve) send({ type: 'goto', pose: structuredClone(target), duration: duration ?? +dur.value });
    },
    fitHead: (aligned) => {
      if (!genericObj || !skullGeo) return 'The generic head is still loading.';
      let msg: string;
      if (aligned) {
        if (!genericRest) return 'The generic head is still loading.';
        const t = performance.now();
        shapeNb ??= landmarkNeighbours(skinTris!);
        shapeMirror ??= mirrorMap(genericRest);
        const off = shapeOffsets(aligned, genericRest, shapeNb, {}, shapeMirror);
        headShape = fitShapeWarp(Float64Array.from(genericRest), off);
        let mx = 0, ms = 0;
        for (let i = 0; i < 468; i++) { const d = Math.hypot(off[i * 3], off[i * 3 + 1], off[i * 3 + 2]); mx = Math.max(mx, d); ms += d * d / 468; }
        msg = `Head fitted to the face: landmark shift RMS ${(Math.sqrt(ms) * 1e3).toFixed(1)} mm, max ${(mx * 1e3).toFixed(1)} mm (fit ${(performance.now() - t).toFixed(0)} ms). Front-view proportions only: a single photo does not measure depth (decision log 31).`;
      } else {
        headShape = undefined;
        msg = 'Generic head restored.';
      }
      if (!headShape) { clearSkullMeshes(); buildSkullMeshes(skullGeo); applyVisibility(); }
      // with a shape, the skull display is rebuilt when the worker reports the warp strength it used
      initGeneric();
      return msg;
    },
    tone: (t) => {
      skinMat.color.setRGB(...t.albedo);
      earMat.color.copy(skinMat.color);
    },
    skin: (photo, lms) => {
      if (!lookUV) return;
      const un = unwrapPhoto(photo, lms, lookUV.uv, lookUV.tris, 1024);
      // remove the photo's own shading so the scene lights do not shade the face twice (decision log 29)
      photoImg = delight(un, un.seen, 24);
      const srcSel = $<HTMLSelectElement>('skinSource');
      srcSel.options[1].disabled = false;
      srcSel.value = 'photo';
      const lookSel = $<HTMLSelectElement>('skinLook');
      if (lookSel.value === 'shaded') lookSel.value = 'baked';
      void rebuildLook(true);
    },
  },
  $('go').closest('section')!,
);

const k = $<HTMLInputElement>('k');
k.oninput = () => ($('kVal').textContent = `${k.value} N/m`);
k.onchange = () => send({ type: 'params', landmarkK: +k.value });
$<HTMLInputElement>('gravity').onchange = (e) => send({ type: 'params', gravityOn: (e.target as HTMLInputElement).checked });
$<HTMLInputElement>('collisions').onchange = (e) => send({ type: 'params', collisions: (e.target as HTMLInputElement).checked });
$<HTMLInputElement>('showTargets').onchange = refreshMarkers;
// one switch for a clean view: handles and target markers together (the landmarks still act)
$<HTMLInputElement>('hideMarkers').onchange = (e) => {
  const hide = (e.target as HTMLInputElement).checked;
  for (const id of ['showHandles', 'showTargets']) {
    const b = $<HTMLInputElement>(id);
    b.checked = !hide;
    b.dispatchEvent(new Event('change'));
  }
};
// remove the teeth from the simulation as well as from the view
$<HTMLInputElement>('removeTeeth').onchange = (e) => {
  const removed = (e.target as HTMLInputElement).checked;
  send({ type: 'params', teeth: !removed });
  const show = $<HTMLInputElement>('showTeeth');
  if (removed) show.checked = false;
  show.disabled = removed;
  applyVisibility();
};
$<HTMLInputElement>('rimWire').onchange = (e) => send({ type: 'params', rimK: (e.target as HTMLInputElement).checked ? RIM_K : 0 });
$<HTMLInputElement>('showHandles').onchange = (e) => { for (const h of handles.values()) h.visible = (e.target as HTMLInputElement).checked; };
$<HTMLInputElement>('facecap').onchange = () => rest && skinTris && setupFacecap(rest, skinTris);
/** (Re)build the skin look's colours and splats for the current skin; cheap when only the mode changes. */
async function rebuildLook(rebuild = false) {
  look.mode = $<HTMLSelectElement>('skinLook').value as LookMode;
  const info = $('lookInfo');
  if (look.mode === 'shaded') { info.textContent = ''; applyVisibility(); return; }
  if (!skinRender || !skinRUV || !lookUV) { info.textContent = 'Skin looks need the generic face (a loaded rig has no UV chart).'; applyVisibility(); return; }
  if (!lookReady || rebuild) {
    info.textContent = 'Building skin colours and splats...';
    await new Promise((r) => setTimeout(r, 30)); // let the message paint
    const t0 = performance.now();
    const usePhoto = $<HTMLSelectElement>('skinSource').value === 'photo' && photoImg;
    const src = usePhoto ? photoImg! : (demoImg ??= demoAlbedo(1024, lookUV.uv, lookUV.tris));
    const tAlb = performance.now() - t0;
    const FIT = 512;
    const fit = { ...resample(src, FIT).small, mask: chartMask(FIT, lookUV.uv, lookUV.tris) };
    const t1 = performance.now();
    const splats = fitSplats(fit, +$<HTMLSelectElement>('splatK').value, { overlap: 0.4, maxAspect: 4 });
    const fitMs = performance.now() - t1;
    look.setSkin(skinRender.mesh.geometry, skinRUV, skinRender.r.tris);
    look.setAppearance(src, splats, FIT);
    lookReady = true;
    info.textContent = `${usePhoto ? 'photo' : 'demo skin'}: ${splats.length} splats (${look.splatCount} on the skin, ${(splats.length * 9 / 1024).toFixed(0)} KB stored); ` +
      `colours ${tAlb.toFixed(0)} ms, fit ${fitMs.toFixed(0)} ms, bake ${look.bakeMs.toFixed(0)} ms`;
  }
  applyVisibility();
  latest ??= lastX?.slice();
}
$<HTMLSelectElement>('skinLook').onchange = () => void rebuildLook();
$<HTMLSelectElement>('skinSource').onchange = () => void rebuildLook(true);
$<HTMLSelectElement>('splatK').onchange = () => void rebuildLook(true);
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
      if (!e || !(e.mesh.visible || (e === skinRender && (skinBacking?.visible || look.group.visible)))) continue;
      deformRender(e.r, latest, e.pos.array as Float32Array);
      e.pos.needsUpdate = true;
      e.mesh.geometry.computeVertexNormals();
    }
    if (facecap && facecap.head.visible) {
      const pa = facecap.head.geometry.attributes.position as THREE.BufferAttribute;
      deformWrap(facecap.wrap, latest, skin.geometry.attributes.normal.array as Float32Array, pa.array as Float32Array);
      pa.needsUpdate = true;
      weldedNormals(facecap.head.geometry, facecap.weld);
    }
    deformMs = performance.now() - td;
    for (const [id, h] of handles) {
      const v = lmNode(id);
      h.position.set(latest[v * 3], latest[v * 3 + 1], latest[v * 3 + 2]);
    }
    lastX = latest;
    latest = undefined;
  }
  controls.update();
  // per-frame work of the live looks only (texture looks cost nothing extra)
  if (lookReady && skinRender && (look.mode === 'splats' ? skinRender.mesh.visible : (look.mode === 'dense' || look.mode === 'rects') && look.group.visible)) {
    look.update(skinRender.pos.array as Float32Array, skinRender.mesh.geometry.attributes.normal.array as Float32Array, camera);
    look.prepass(camera);
  }
  renderer.render(scene, camera);
}
resize();
frame();

function applyVisibility() {
  const smooth = $<HTMLInputElement>('smooth').checked;
  const muscles = $<HTMLInputElement>('showMuscleMesh').checked;
  const skinOn = +opacity.value > 0;
  const fc = !!facecap && smooth && $<HTMLInputElement>('facecap').checked;
  if (skin) skin.visible = skinOn && !smooth;
  const lookOn = lookReady && look.mode !== 'shaded' && !isRig;
  if (skinRender) {
    skinRender.mesh.material = (lookOn && look.material()) || skinMat;
    skinRender.mesh.visible = skinOn && smooth && !fc && (!lookOn || look.meshVisible);
  }
  look.group.visible = lookOn && !look.meshVisible && skinOn && smooth && !fc;
  if (!look.group.visible) look.syncVisibility();
  if (skinBacking) skinBacking.visible = skinOn && fc && +opacity.value >= 1;
  if (facecap) {
    facecap.head.visible = skinOn && fc;
    facecap.eyes.forEach((e) => (e.visible = fc));
  }
  eyes.visible = !fc;
  muscleMeshes.forEach((mm) => (mm.visible = muscles && !smooth));
  muscleRenders.forEach((r) => (r.mesh.visible = muscles && smooth));
  if (boneMesh) boneMesh.visible = $<HTMLInputElement>('showBone').checked;
  if (lipWire) lipWire.visible = $<HTMLInputElement>('lipWire').checked;
  // the skull belongs to the generic anatomy (a loaded lab rig brings its own bones)
  skullGroup.visible = !isRig;
  const showSkull = $<HTMLInputElement>('showSkull').checked;
  skullBoneMeshes.forEach((m) => (m.visible = showSkull));
  // with the Face Cap head its own upper teeth replace the anatomy's (they match its lips);
  // the lower arch is always the anatomy's
  const showTeeth = $<HTMLInputElement>('showTeeth').checked && !$<HTMLInputElement>('removeTeeth').checked;
  const fcTeeth = !!facecap?.teeth?.parent && fc;
  teethMeshes.forEach((m) => (m.visible = showTeeth && !(fcTeeth && m === upperTeeth)));
  if (facecap?.teeth) facecap.teeth.visible = showTeeth && fcTeeth;
  if (tongue) tongue.visible = showTeeth;
  const showEars = $<HTMLInputElement>('showEars').checked && skinOn && !isRig;
  ears.forEach((e) => (e.visible = showEars));
}

// ---------------------------------------------------------------- phonemes, words and timeline
const VKEY = 'face-web-sim.visemes.v3'; // v2: O, W, U more closed; lab phoneme rows. v3: rest closed
let visemes: Viseme[] = loadVisemes(); // hand-set table: lab poses, the rest pose, and speech when "measured" is off
// Mouth shapes fitted to recorded speakers (decision log 43); rows the user added to the hand-set table come along
const MKEY = 'face-web-sim.speech.v1';
let spoken: Viseme[] = loadSpoken();
const measured = () => $<HTMLInputElement>('measuredSpeech').checked;
const phonemes = () => (measured() ? spoken : visemes);
function loadSpoken(): Viseme[] {
  let v: Viseme[] | undefined;
  try {
    const j = JSON.parse(localStorage.getItem(MKEY) ?? 'null');
    if (Array.isArray(j) && j.every((r) => typeof r.name === 'string')) v = j;
  } catch { /* fall through */ }
  const own = visemes.filter((r) => !DEFAULT_VISEMES.some((d) => d.name === r.name));
  v ??= structuredClone(MEASURED_VISEMES);
  for (const d of [...MEASURED_VISEMES, ...own]) if (!v.some((r) => r.name === d.name)) v.push(structuredClone(d));
  return v;
}
let dictionary: Promise<Dictionary> | undefined;
/** pronunciations, loaded the first time a word is spoken; empty (spelling rules only) if the file cannot be read */
const loadDictionary = () => (dictionary ??= fetch('data/cmudict.txt').then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.text(); }).then(parseDictionary).catch(() => { dictionary = undefined; return new Map<string, string>(); }));
let tl: TimelineItem[] = [];
let tlTotal = 0;
let tlRate = 1; // speaking rate the timeline was made with
let playing = false;

function loadVisemes(): Viseme[] {
  try {
    const v = JSON.parse(localStorage.getItem(VKEY) ?? 'null');
    if (Array.isArray(v) && v.every((r) => typeof r.name === 'string')) {
      // a saved K still at the old default takes the new, more closed one (decision log 41)
      const k = v.find((r: Viseme) => r.name === 'K');
      if (k && k.jaw === 6 && k.spread === 1 && !k.protrude && !k.close && !k.tuck) Object.assign(k, DEFAULT_VISEMES.find((r) => r.name === 'K'));
      // keep the user's rows, add default rows they do not have yet
      for (const d of DEFAULT_VISEMES) if (!v.some((r: Viseme) => r.name === d.name)) v.push(structuredClone(d));
      return v;
    }
  } catch { /* fall through */ }
  return structuredClone(DEFAULT_VISEMES);
}
const saveVisemes = () => { localStorage.setItem(VKEY, JSON.stringify(visemes)); localStorage.setItem(MKEY, JSON.stringify(spoken)); };
const sideOf = (id: number) => (rest ? side(id) : id === 61 ? -1 : 1);

function buildVisemeTable() {
  const t = $<HTMLTableElement>('visemeTable');
  t.innerHTML = '<tr><th></th><th>jaw°</th><th>spread</th><th>fwd</th><th>close</th><th>tuck</th><th>lift</th><th></th></tr>';
  phonemes().forEach((v, i) => {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td class="name" title="${v.kind === 'v' ? 'vowel' : 'consonant'}">${v.name}</td>` +
      [...VISEME_PARAMS, 'lift' as const].map((p) => `<td><input type="number" step="0.1" data-p="${p}" value="${v[p] ?? 0}" /></td>`).join('') +
      '<td><button data-a="preview" title="preview">▶</button><button data-a="add" title="add to timeline">+</button></td>';
    tr.querySelectorAll<HTMLInputElement>('input').forEach((inp) => {
      inp.onchange = () => {
        (v as unknown as Record<string, number>)[inp.dataset.p!] = +inp.value || 0;
        saveVisemes();
        previewViseme(v);
      };
    });
    tr.querySelector<HTMLButtonElement>('[data-a=preview]')!.onclick = () => previewViseme(v);
    tr.querySelector<HTMLButtonElement>('[data-a=add]')!.onclick = () => {
      if (!tl.length) tl = [{ name: 'rest', duration: 0.2 }];
      else if (tl[tl.length - 1].name === 'rest' && tl.length > 1) tl.pop();
      tl.push({ name: v.name, duration: measured() ? 0.1 : v.kind === 'v' ? 0.16 : 0.09 }, { name: 'rest', duration: 0.3 });
      renderTimeline();
    };
    t.appendChild(tr);
    void i;
  });
}

function previewViseme(v: Viseme) {
  const p = visemePose(v, sideOf);
  skinGoal = visemeSkinPose(v, sideOf).landmarks;
  target.jaw = p.jaw;
  target.landmarks = p.landmarks;
  target.muscles = { ...(p.muscles ?? {}) };
  jaw.value = String(v.jaw);
  setJawLabel();
  syncMuscleSliders();
  refreshMarkers();
  send({ type: 'goto', pose: structuredClone(p), duration: 0.25 });
  lastSent = structuredClone(p);
  labGroup = measured() ? undefined : LAB_POSES.find((l) => l.phoneme === v.name)?.group;
  showLab();
}

function renderTimeline() {
  const track = $('tlTrack');
  for (const el of [...track.querySelectorAll('.tlblock')]) el.remove();
  tlTotal = timelineLength(tl);
  const kind = new Map(phonemes().map((v) => [v.name, v.kind]));
  const jaws = !measured() && $<HTMLInputElement>('jawRule').checked ? syllableJaw(tl.map((it) => it.name), visemes) : tl.map((it) => phonemes().find((v) => v.name === it.name)?.jaw ?? 0);
  tl.forEach((it, i) => {
    const b = document.createElement('div');
    b.className = 'tlblock ' + (it.name === 'rest' ? 'rest' : kind.get(it.name) === 'v' ? 'v' : '');
    b.style.width = `${(100 * it.duration) / (tlTotal || 1)}%`;
    b.textContent = it.name === 'rest' ? '·' : it.name;
    b.title = `${it.name}: ${(it.duration * 1000).toFixed(0)} ms, jaw ${jaws[i].toFixed(1)}°`;
    b.ondblclick = () => { tl.splice(i, 1); renderTimeline(); };
    const grip = document.createElement('div');
    grip.className = 'grip';
    grip.onpointerdown = (e) => {
      e.stopPropagation();
      grip.setPointerCapture(e.pointerId);
      const x0 = e.clientX, d0 = it.duration, pxPerS = track.clientWidth / tlTotal;
      grip.onpointermove = (ev) => {
        it.duration = Math.max(0.03, d0 + (ev.clientX - x0) / pxPerS);
        b.title = `${it.name}: ${(it.duration * 1000).toFixed(0)} ms`;
        $('tlInfo').textContent = b.title;
      };
      grip.onpointerup = () => { grip.onpointermove = null; renderTimeline(); };
    };
    b.appendChild(grip);
    track.appendChild(b);
  });
  $('tlInfo').textContent = tl.length ? `${tl.filter((x) => x.name !== 'rest').map((x) => x.name).join(' ')}  (${tlTotal.toFixed(2)} s)` : 'Timeline empty: add phonemes with + or make one from a word.';
}

function updatePlayhead(t: number) {
  const head = $('tlHead');
  if (t < 0 || !tlTotal) {
    if (playing) { playing = false; head.style.left = '0'; }
    return;
  }
  playing = true;
  head.style.left = `${Math.min(100, (100 * t) / tlTotal)}%`;
}

$('tlPlay').onclick = () => {
  if (!tl.length || !rest) return;
  if (measured()) {
    const segments = speechSegments(tl, spoken, sideOf, +$<HTMLInputElement>('speechSize').value, +$<HTMLInputElement>('speechLips').value);
    send({ type: 'speak', segments, stretch: 1 / tlRate });
    lastSent = structuredClone(segments[segments.length - 1].pose);
    labGroup = undefined;
    showLab();
    return;
  }
  const keys = timelineKeys(tl, visemes, sideOf, $<HTMLInputElement>('jawRule').checked);
  send({ type: 'play', keys, smooth: +speechSmooth.value / 1e3 / tlRate }); // faster speech, shorter smoothing
  lastSent = structuredClone(keys[keys.length - 1].pose);
  labGroup = undefined;
  showLab();
};
$('jawRule').onchange = renderTimeline;
$('tlStop').onclick = () => send({ type: 'stop' });
$('tlClear').onclick = () => { tl = []; tlRate = 1; renderTimeline(); };
const speechSmooth = $<HTMLInputElement>('speechSmooth');
speechSmooth.oninput = () => ($('speechSmoothVal').textContent = `${speechSmooth.value} ms`);
const rate = $<HTMLInputElement>('rate');
rate.oninput = () => ($('rateVal').textContent = `${(+rate.value).toFixed(2)}×`);
const speechSize = $<HTMLInputElement>('speechSize');
speechSize.oninput = () => ($('speechSizeVal').textContent = `${(+speechSize.value).toFixed(2)}×`);
const speechLips = $<HTMLInputElement>('speechLips');
speechLips.oninput = () => ($('speechLipsVal').textContent = `${(+speechLips.value).toFixed(2)}`);
/** the two speech modes have different phoneme names, so the timeline starts over */
$('measuredSpeech').onchange = () => {
  $('measuredOnly').hidden = !measured();
  $('handSetOnly').hidden = measured();
  tl = [];
  buildVisemeTable();
  renderTimeline();
};
$('makeTimeline').onclick = async () => {
  try {
    if (measured()) {
      const phonemeMode = $<HTMLInputElement>('phonemeMode').checked;
      const dict = phonemeMode ? new Map<string, string>() : await loadDictionary();
      const { sounds, guessed } = textToSounds($<HTMLInputElement>('wordText').value, spoken, phonemeMode, dict);
      tlRate = +rate.value;
      tl = sounds.length ? speechTimeline(sounds, spoken, tlRate, $<HTMLInputElement>('evenSpacing').checked) : [];
      $('wordInfo').textContent = !sounds.length ? 'No phonemes found.' : `Phonemes: ${sounds.map((s) => s.name).join(' ')}.` + (guessed.length ? ` ${dict.size ? 'Not in the dictionary' : 'The dictionary could not be loaded'}, guessed from the spelling: ${guessed.join(', ')}. Tick "Text is phoneme names" to spell exactly.` : '');
      renderTimeline();
      return;
    }
    const names = textToVisemes($<HTMLInputElement>('wordText').value, visemes, $<HTMLInputElement>('phonemeMode').checked);
    tlRate = +rate.value;
    tl = makeTimeline(names, visemes, tlRate, $<HTMLInputElement>('evenSpacing').checked);
    $('wordInfo').textContent = names.length ? `Phonemes: ${names.filter((n) => n !== 'rest').join(' ')}. Spelling rules are a rough English approximation; tick "Text is phoneme names" to spell exactly.` : 'No phonemes found.';
    renderTimeline();
  } catch (e) {
    $('wordInfo').textContent = String((e as Error).message);
  }
};
$('addViseme').onclick = () => {
  const name = $<HTMLInputElement>('newViseme').value.trim();
  if (!name || phonemes().some((v) => v.name.toLowerCase() === name.toLowerCase())) return;
  phonemes().push({ name, jaw: 0, spread: 0, protrude: 0, close: 0, tuck: 0, kind: 'c' });
  $<HTMLInputElement>('newViseme').value = '';
  saveVisemes();
  buildVisemeTable();
};
$('resetVisemes').onclick = () => { if (measured()) spoken = structuredClone(MEASURED_VISEMES); else visemes = structuredClone(DEFAULT_VISEMES); saveVisemes(); buildVisemeTable(); };
$('downloadVisemes').onclick = () => {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify({ format: 'face-web-sim visemes', version: 1, units: 'jaw degrees; others mm', visemes: phonemes() }, null, 1)], { type: 'application/json' }));
  a.download = 'phoneme-table.json';
  a.click();
  URL.revokeObjectURL(a.href);
};
$<HTMLInputElement>('loadVisemes').onchange = async (e) => {
  const f = (e.target as HTMLInputElement).files?.[0];
  if (!f) return;
  try {
    const j = JSON.parse(await f.text());
    const v = Array.isArray(j) ? j : j.visemes;
    if (!Array.isArray(v) || !v.every((r: Viseme) => typeof r.name === 'string' && VISEME_PARAMS.every((p) => typeof r[p] === 'number'))) throw new Error('expected a list of phonemes with jaw, spread, protrude, close, tuck');
    const rows = v.map((r: Viseme) => ({ ...r, kind: r.kind === 'v' ? 'v' : 'c' }) as Viseme);
    if (measured()) spoken = rows; else visemes = rows;
    saveVisemes();
    buildVisemeTable();
  } catch (err) {
    $('wordInfo').textContent = 'Could not load table: ' + String((err as Error).message);
  }
};
buildVisemeTable();
renderTimeline();

// ---------------------------------------------------------------- lab pose set (lab paper Tables 1 and 2)
let lastSent: Pose = { jaw: 0, landmarks: {}, muscles: {} };
let labGroup: string | undefined = 'AU0';
const labSel = $<HTMLSelectElement>('labPose');
labSel.innerHTML = LAB_POSES.map((p, i) => `<option value="${i}">${p.index}. ${p.name}: ${p.description}</option>`).join('');
function showLab(msg = '') {
  const cur = labGroup ? LAB_POSES.find((p) => p.group === labGroup)?.name ?? labGroup : 'custom pose (not in the lab set)';
  $('labInfo').textContent = `Current: ${cur}${msg ? '. ' + msg : ''}`;
}
$('labGo').onclick = () => {
  if (!rest) return;
  const p = LAB_POSES[+labSel.value];
  const poseOf = (g: string) => labPose(LAB_POSES.find((q) => q.group === g)!, visemes, sideOf);
  const d = +dur.value || 0.4;
  let path: string[];
  let msg: string;
  if (labGroup) {
    path = route(labGroup, p.group);
    const k = transition(labGroup, p.group);
    msg = k === 'verified' ? 'Verified transition, direct.' : k === 'same' ? 'Already there.' : path.length === 3 ? `${k === 'restricted' ? 'Restricted' : 'No verified path'} in the lab matrix, so it went through neutral.` : `${k === 'restricted' ? 'Restricted' : 'No verified path'} in the lab matrix; direct to neutral.`;
  } else {
    path = ['', p.group];
    msg = 'From a custom pose: direct.';
  }
  const keys = [{ t: 0, pose: structuredClone(lastSent) }];
  path.slice(1).forEach((g, i) => keys.push({ t: (i + 1) * d, pose: poseOf(g) }));
  send({ type: 'play', keys });
  const final = keys[keys.length - 1].pose;
  lastSent = structuredClone(final);
  target.jaw = final.jaw;
  target.landmarks = structuredClone(final.landmarks);
  skinGoal = labSkinPose(p, visemes, sideOf).landmarks;
  target.muscles = structuredClone(final.muscles ?? {});
  jaw.value = String((final.jaw * 180) / Math.PI);
  setJawLabel();
  syncMuscleSliders();
  refreshMarkers();
  labGroup = p.group;
  showLab(msg);
};
showLab();

voice = initVoicePanel({
  sideOf, ready: () => !!rest, stop: () => send({ type: 'stop' }),
  play: (poses, fps) => { send({ type: 'track', poses, fps }); lastSent = structuredClone(poses[poses.length - 1]); labGroup = undefined; showLab(); },
});
