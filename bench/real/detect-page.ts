// Browser half of bench/real-faces.ts: runs the MediaPipe Face Landmarker (same
// model and options as the app) on a photo and returns landmarks, the 52
// expression scores and the facial transformation matrix.
import { FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';
import { skinTone } from '../../src/sim/skinTone';

let lm: FaceLandmarker;
async function init() {
  const files = await FilesetResolver.forVisionTasks('/mediapipe');
  lm = await FaceLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: '/models/face_landmarker.task', delegate: 'CPU' },
    runningMode: 'IMAGE',
    numFaces: 1,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true,
  });
}

/** dataUrl: the image; maxSide: downscale so the long side is at most this (webcam-like resolution) */
async function detect(dataUrl: string, maxSide: number) {
  const img = new Image();
  img.src = dataUrl;
  await img.decode();
  const sc = Math.min(1, maxSide / Math.max(img.width, img.height));
  const c = document.createElement('canvas');
  c.width = Math.round(img.width * sc);
  c.height = Math.round(img.height * sc);
  c.getContext('2d')!.drawImage(img, 0, 0, c.width, c.height);
  const t = performance.now();
  const r = lm.detect(c);
  const ms = performance.now() - t;
  const shapes: Record<string, number> = {};
  for (const cat of r.faceBlendshapes[0]?.categories ?? []) shapes[cat.categoryName] = cat.score;
  const lms = r.faceLandmarks[0] ?? null;
  const tone = lms ? skinTone(c.getContext('2d')!.getImageData(0, 0, c.width, c.height), lms) : null;
  return { w: c.width, h: c.height, scale: sc, ms, lms, shapes, matrix: r.facialTransformationMatrixes[0]?.data ?? null, tone };
}
(window as unknown as Record<string, unknown>).detect = detect;
init().then(() => ((window as unknown as Record<string, unknown>).ready = true));
