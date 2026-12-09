// Browser half of bench/photo-eval.ts: renders a simulated face with three.js
// and runs the MediaPipe Face Landmarker on the rendered image.
import * as THREE from 'three';
import { FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';

const S = 768;
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setSize(S, S);
renderer.setPixelRatio(1);
document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x30343c);
scene.add(new THREE.HemisphereLight(0xffffff, 0x404050, 1.2));
const key = new THREE.DirectionalLight(0xffffff, 1.8);
key.position.set(0.3, 0.5, 1);
scene.add(key);
const mat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.75, side: THREE.DoubleSide });
let mesh: THREE.Mesh | undefined;
const neckMat = new THREE.MeshStandardMaterial({ color: 0xb98a74, roughness: 0.8 });
const eyeMat = new THREE.MeshStandardMaterial({ color: 0x1a1210, roughness: 0.3 });

let lm: FaceLandmarker;
async function init() {
  const files = await FilesetResolver.forVisionTasks('/mediapipe');
  lm = await FaceLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: '/models/face_landmarker.task', delegate: 'CPU' },
    runningMode: 'IMAGE',
    numFaces: 1,
  });
}

interface Shot { neck?: boolean; pos: number[]; tris: number[]; colors: number[]; eyes: number[][]; yaw: number; pitch: number; persp: boolean; dist: number }

/** Returns the image size, the detected landmarks, detection time and the true projected pixel position of every vertex. */
async function shoot(s: Shot) {
  if (mesh) { scene.remove(mesh); mesh.geometry.dispose(); }
  for (const c of [...scene.children]) if (c.userData.eye) scene.remove(c);
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(s.pos, 3));
  g.setIndex(s.tris);
  g.setAttribute('color', new THREE.Float32BufferAttribute(s.colors, 3));
  g.computeVertexNormals();
  mesh = new THREE.Mesh(g, mat);
  const head = new THREE.Group();
  head.add(mesh);
  // dark eyeballs behind the eye openings (the canonical mesh has holes there)
  for (const e of s.eyes) {
    const b = new THREE.Mesh(new THREE.SphereGeometry(0.012, 24, 16), eyeMat);
    b.position.set(e[0], e[1], e[2] - 0.011);
    head.add(b);
  }
  if (s.neck) {
    // static neck behind the jaw so the chin is not the image silhouette (real photos have a neck)
    const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.055, 0.2, 32), neckMat);
    neck.position.set(0, -0.12, -0.045);
    head.add(neck);
  }
  head.rotation.set(s.pitch, s.yaw, 0);
  head.userData.eye = true;
  scene.add(head);
  const cam = s.persp ? new THREE.PerspectiveCamera(2 * Math.atan(0.11 / s.dist) * 180 / Math.PI, 1, 0.01, 10) : new THREE.OrthographicCamera(-0.11, 0.11, 0.11, -0.11, 0.01, 10);
  cam.position.set(0, 0.0, s.dist);
  cam.lookAt(0, 0, 0);
  renderer.render(scene, cam);
  const t = performance.now();
  const res = lm.detect(renderer.domElement);
  const ms = performance.now() - t;
  head.updateMatrixWorld(true);
  const proj: number[] = [];
  const v = new THREE.Vector3();
  for (let i = 0; i < s.pos.length / 3; i++) {
    v.set(s.pos[i * 3], s.pos[i * 3 + 1], s.pos[i * 3 + 2]).applyMatrix4(mesh.matrixWorld).project(cam);
    proj.push((v.x + 1) / 2, (1 - v.y) / 2);
  }
  return { size: S, lms: res.faceLandmarks[0] ?? null, ms, proj, png: renderer.domElement.toDataURL('image/png') };
}

(window as unknown as Record<string, unknown>).shoot = shoot;
init().then(() => ((window as unknown as Record<string, unknown>).ready = true));
