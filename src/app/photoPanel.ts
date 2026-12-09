// "Target from photo" panel: detect a face in an uploaded image or the webcam
// with the MediaPipe Face Landmarker (runs locally in WebAssembly; nothing is
// uploaded), convert it to a target pose (src/sim/photoPose.ts), and hand it to
// the app. The ~4 MB model and ~15 MB runtime load only when first used.

import type { FaceLandmarker } from '@mediapipe/tasks-vision';
import type { Pose } from '../sim/faceSim';
import { alignDetection, photoToPose, PHOTO_REGIONS, RIGID_IDS, IRIS_DIAMETER_M, type NormLandmark, type PhotoFit } from '../sim/photoPose';

export interface PhotoHost {
  /** current rig: rest positions (m), TMJ pivot, mouth-line height; undefined while loading */
  rig(): { rest: ArrayLike<number>; jawPivot: number[]; mouthY: number } | undefined;
  /** replace the jaw and landmark targets; solve = also start the transition */
  apply(pose: Pose, solve: boolean, duration?: number): void;
}

const REGION_COLOR: Record<string, string> = { brows: '#7bd88f', eyelids: '#4fc3ff', lips: '#ff6b8a' };

export function initPhotoPanel(host: PhotoHost, after: HTMLElement): void {
  const sec = document.createElement('section');
  sec.innerHTML = `
    <h2>Target from photo</h2>
    <p class="hint">Detects 478 face landmarks in a photo or the webcam (MediaPipe Face Landmarker, runs in this browser, nothing is uploaded), removes head pose, and sets targets for the lab-driven regions only: brows, eyelids, lips, plus jaw opening.</p>
    <div class="row">
      <label class="button">Open image<input id="phFile" type="file" accept="image/*" hidden /></label>
      <button id="phCam">Webcam</button>
    </div>
    <canvas id="phCanvas" width="288" height="0" style="width:100%;display:none;border-radius:5px;background:#000"></canvas>
    <video id="phVideo" playsinline muted style="display:none"></video>
    <div class="row">
      <button id="phNeutral" title="Store this face as the person's neutral; later photos are measured relative to it">Set as neutral</button>
      <button id="phApply" class="primary">Use as target</button>
    </div>
    <label>Expression strength <span id="phGainVal">1.50</span>
      <input id="phGain" type="range" min="0" max="2.5" step="0.05" value="1.5" />
    </label>
    <p class="hint">The detector reports about 60 % of the true motion (measured on rendered faces, decision log 14), so 1.5 is the default. For best results take a neutral photo first, with the same camera and head angle.</p>
    <label class="check"><input id="phSolve" type="checkbox" checked /> Solve immediately</label>
    <label class="check"><input id="phLive" type="checkbox" /> Live follow (webcam, ~10 targets/s)</label>
    <pre id="phStats">Open an image or start the webcam.</pre>`;
  after.insertAdjacentElement('afterend', sec);
  const $ = <T extends HTMLElement>(id: string) => sec.querySelector('#' + id) as T;
  const canvas = $<HTMLCanvasElement>('phCanvas');
  const ctx = canvas.getContext('2d')!;
  const video = $<HTMLVideoElement>('phVideo');
  const stats = $('phStats');

  let landmarker: FaceLandmarker | undefined;
  let loading: Promise<FaceLandmarker> | undefined;
  let mode: 'IMAGE' | 'VIDEO' = 'IMAGE';
  let lastFit: PhotoFit | undefined;
  let neutral: Float64Array | undefined;
  let detectMs = 0;
  let stream: MediaStream | undefined;
  let lastLive = 0;

  async function getLandmarker(): Promise<FaceLandmarker> {
    if (landmarker) return landmarker;
    loading ??= (async () => {
      stats.textContent = 'Loading face landmark model…';
      const t = performance.now();
      const { FaceLandmarker, FilesetResolver } = await import('@mediapipe/tasks-vision');
      const base = new URL('./', document.baseURI).href; // relative: works on Pages or a lab server sub-path
      const files = await FilesetResolver.forVisionTasks(base + 'mediapipe');
      const opts = { runningMode: 'IMAGE' as const, numFaces: 1, outputFaceBlendshapes: false, outputFacialTransformationMatrixes: false };
      let lm: FaceLandmarker;
      try {
        lm = await FaceLandmarker.createFromOptions(files, { ...opts, baseOptions: { modelAssetPath: base + 'models/face_landmarker.task', delegate: 'GPU' } });
      } catch {
        lm = await FaceLandmarker.createFromOptions(files, { ...opts, baseOptions: { modelAssetPath: base + 'models/face_landmarker.task', delegate: 'CPU' } });
      }
      stats.textContent = `Model loaded in ${(performance.now() - t).toFixed(0)} ms.`;
      landmarker = lm;
      return lm;
    })();
    return loading;
  }

  async function setMode(m: 'IMAGE' | 'VIDEO') {
    const lm = await getLandmarker();
    if (mode !== m) await lm.setOptions({ runningMode: m });
    mode = m;
  }

  function draw(src: CanvasImageSource, w: number, h: number, lms?: NormLandmark[], mirror = false) {
    canvas.style.display = 'block';
    canvas.width = 288 * 2;
    canvas.height = Math.round((canvas.width * h) / w);
    ctx.save();
    if (mirror) { ctx.translate(canvas.width, 0); ctx.scale(-1, 1); }
    ctx.drawImage(src, 0, 0, canvas.width, canvas.height);
    if (lms) {
      const dot = (i: number, r: number, c: string) => {
        ctx.fillStyle = c;
        ctx.beginPath();
        ctx.arc(lms[i].x * canvas.width, lms[i].y * canvas.height, r, 0, 2 * Math.PI);
        ctx.fill();
      };
      for (let i = 0; i < 468; i++) dot(i, 1.2, 'rgba(255,255,255,0.35)');
      for (const i of RIGID_IDS) dot(i, 3, '#f0a35e');
      for (const [reg, ids] of Object.entries(PHOTO_REGIONS)) for (const i of ids) dot(i, 3.5, REGION_COLOR[reg]);
    }
    ctx.restore();
  }

  function report(fit: PhotoFit | undefined, pose?: Pose) {
    if (!fit) {
      stats.textContent = `No face found (${detectMs.toFixed(0)} ms).`;
      return;
    }
    const deg = 180 / Math.PI;
    const h = fit.head;
    const lines = [
      `detect ${detectMs.toFixed(0)} ms   head yaw ${(h.yaw * deg).toFixed(0)}°, pitch ${(h.pitch * deg).toFixed(0)}°, roll ${(h.roll * deg).toFixed(0)}°`,
      `pose-removal fit residual (RMS, ${RIGID_IDS.length} bony points): ${(fit.sim.rms * 1000).toFixed(2)} mm`,
    ];
    if (fit.irisDiameter) lines.push(`iris ${(fit.irisDiameter * 1000).toFixed(1)} mm in mesh units (adult mean ${(IRIS_DIAMETER_M * 1000).toFixed(1)} mm)`);
    lines.push(neutral ? 'relative to: your neutral photo' : 'relative to: generic mesh (set a neutral for better results)');
    if (pose) {
      const mags = Object.values(pose.landmarks).map((d) => Math.hypot(...d) * 1000);
      lines.push(`jaw ${(pose.jaw * deg).toFixed(1)}°, ${mags.length} targets, offset mean ${(mags.reduce((a, b) => a + b, 0) / mags.length).toFixed(1)} mm, max ${Math.max(...mags).toFixed(1)} mm`);
    }
    if (Math.abs(h.yaw * deg) > 30 || Math.abs(h.pitch * deg) > 25) lines.push('warning: strong head turn, landmark depth is less reliable');
    stats.textContent = lines.join('\n');
  }

  function toPose(fit: PhotoFit): Pose | undefined {
    const rig = host.rig();
    if (!rig) return undefined;
    return photoToPose(fit, rig.rest, rig.jawPivot, rig.mouthY, { neutral, gain: +$<HTMLInputElement>('phGain').value });
  }

  function process(lms: NormLandmark[] | undefined, w: number, h: number): PhotoFit | undefined {
    const rig = host.rig();
    if (!lms || !rig) return undefined;
    return alignDetection(lms, w, h, rig.rest);
  }

  $<HTMLInputElement>('phFile').onchange = async (e) => {
    const f = (e.target as HTMLInputElement).files?.[0];
    if (!f) return;
    stopCam();
    const img = await createImageBitmap(f);
    draw(img, img.width, img.height);
    await setMode('IMAGE');
    const t = performance.now();
    const res = landmarker!.detect(img);
    detectMs = performance.now() - t;
    const lms = res.faceLandmarks[0];
    lastFit = process(lms, img.width, img.height);
    draw(img, img.width, img.height, lms);
    report(lastFit, lastFit && toPose(lastFit));
  };

  function stopCam() {
    stream?.getTracks().forEach((t) => t.stop());
    stream = undefined;
    $('phCam').textContent = 'Webcam';
  }

  $('phCam').onclick = async () => {
    if (stream) return stopCam();
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720, facingMode: 'user' } });
    } catch (err) {
      stats.textContent = 'Webcam not available: ' + String(err);
      return;
    }
    video.srcObject = stream;
    await video.play();
    $('phCam').textContent = 'Stop webcam';
    await setMode('VIDEO');
    const loop = () => {
      if (!stream) return;
      if (video.readyState >= 2) {
        const t = performance.now();
        const res = landmarker!.detectForVideo(video, t);
        detectMs = performance.now() - t;
        const lms = res.faceLandmarks[0];
        lastFit = process(lms, video.videoWidth, video.videoHeight);
        draw(video, video.videoWidth, video.videoHeight, lms, true);
        const pose = lastFit && toPose(lastFit);
        report(lastFit, pose);
        if (pose && $<HTMLInputElement>('phLive').checked && t - lastLive > 100) {
          lastLive = t;
          host.apply(pose, true, 0.1);
        }
      }
      requestAnimationFrame(loop);
    };
    loop();
  };

  $('phNeutral').onclick = () => {
    if (!lastFit) return;
    neutral = lastFit.aligned.slice();
    report(lastFit, toPose(lastFit));
  };
  $('phApply').onclick = () => {
    const pose = lastFit && toPose(lastFit);
    if (pose) host.apply(pose, $<HTMLInputElement>('phSolve').checked);
  };
  const gain = $<HTMLInputElement>('phGain');
  gain.oninput = () => {
    $('phGainVal').textContent = (+gain.value).toFixed(2);
    if (lastFit) report(lastFit, toPose(lastFit));
  };
}
