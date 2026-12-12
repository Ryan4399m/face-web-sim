// "Target from photo" panel: detect a face in an uploaded image or the webcam
// with the MediaPipe Face Landmarker (runs locally in WebAssembly; nothing is
// uploaded), convert it to a target pose (src/sim/photoPose.ts), and hand it to
// the app. The ~4 MB model and ~15 MB runtime load only when first used.

import type { FaceLandmarker } from '@mediapipe/tasks-vision';
import type { Pose } from '../sim/faceSim';
import { alignDetection, photoToPose, PHOTO_REGIONS, RIGID_IDS, IRIS_DIAMETER_M, type NormLandmark, type PhotoFit } from '../sim/photoPose';
import { blendshapePose, scoresToWeights } from '../sim/blendshapePose';
import { LAB_LANDMARKS } from '../sim/labPoses';
import { OneEuro } from '../sim/oneEuro';
import { skinTone, type SkinTone } from '../sim/skinTone';

export interface PhotoHost {
  /** current rig: rest positions (m), TMJ pivot, mouth-line height; undefined while loading */
  rig(): { rest: ArrayLike<number>; jawPivot: number[]; mouthY: number } | undefined;
  /** replace the jaw and landmark targets; solve = also start the transition. muscle = the pose already holds
   *  muscle-layer targets and activations (else it is a skin pose and gets the per-landmark gains) */
  apply(pose: Pose, solve: boolean, duration?: number, muscle?: boolean): void;
  /** use the photo's colours as the skin (decision log 29): pixels + the 478 detected landmarks */
  skin?(photo: ImageData, lms: NormLandmark[]): void;
  /** reshape the head to this person's aligned neutral face (468 points, sim frame); undefined = generic head */
  fitHead?(alignedNeutral: Float64Array | undefined): string;
  /** set the skin colour from the photo (linear RGB albedo estimate) */
  tone?(t: SkinTone): void;
}

const REGION_COLOR: Record<string, string> = { brows: '#7bd88f', eyelids: '#4fc3ff', lips: '#ff6b8a' };

function scoresOf(res: { faceBlendshapes?: { categories: { categoryName: string; score: number }[] }[] }): Record<string, number> | undefined {
  const cats = res.faceBlendshapes?.[0]?.categories;
  if (!cats?.length) return undefined;
  const o: Record<string, number> = {};
  for (const c of cats) o[c.categoryName] = c.score;
  return o;
}

export function initPhotoPanel(host: PhotoHost, after: HTMLElement): void {
  const sec = document.createElement('section');
  sec.innerHTML = `
    <h2>Target from photo</h2>
    <p class="hint">Detects 478 face landmarks in a photo or the webcam (MediaPipe Face Landmarker, runs in this browser, nothing is uploaded), removes head pose, and sets targets for the lab-driven regions only: brows, eyelids, lips, plus jaw opening.</p>
    <div class="row">
      <label class="button">Open image<input id="phFile" type="file" accept="image/*" hidden /></label>
      <button id="phCam">Start webcam</button>
    </div>
    <canvas id="phCanvas" width="288" height="0" style="width:100%;display:none;border-radius:5px;background:#000"></canvas>
    <video id="phVideo" playsinline muted autoplay style="position:absolute;width:1px;height:1px;opacity:0;pointer-events:none"></video>
    <div class="row">
      <button id="phNeutral" title="Store this face as the person's neutral; later photos are measured relative to it">Set as neutral</button>
      <button id="phApply" class="primary">Use as target</button>
    </div>
    <div class="row">
      <button id="phHead" title="Reshape the simulated head (face proportions, jaw, nose; skull, jaw and muscles follow) to the neutral face. Uses the neutral if set, else this photo.">Fit head to this face</button>
      <button id="phHeadReset" title="Back to the generic head">Generic head</button>
    </div>
    <div class="row">
      <button id="phTone" title="Skin colour from the cheeks and forehead, white-balanced on the whites of the eyes (look at the camera with eyes open)">Match skin colour</button>
      <input id="phToneCol" type="color" value="#e0b49a" title="Skin colour (adjust by hand)" style="width:44px;padding:0;border:none;background:none" />
      <button id="phSkin" title="Unwraps the photo onto the face's UV chart and switches the skin look to it (Layers panel). Stays in this browser.">Photo as skin texture</button>
    </div>
    <label>Method
      <select id="phMethod">
        <option value="fit" selected>Expression shapes fitted to landmarks + scores (best)</option>
        <option value="scores">Expression scores only (MediaPipe blendshapes)</option>
        <option value="landmarks">Landmark offsets (old method)</option>
      </select>
    </label>
    <label>Expression strength <span id="phGainVal">1.00</span>
      <input id="phGain" type="range" min="0" max="2.5" step="0.05" value="1" />
    </label>
    <p class="hint">Everything is measured from your neutral (captured 3 s after the webcam starts, or "Set as neutral"). The default fits 40 ARKit-style expression shapes to how your landmarks moved, guided by MediaPipe's expression scores; on real faces with measured 3-D motion it recovered about half the motion, the old method made it worse (decision log 31). Live follow is smoothed with a One-Euro filter.</p>
    <label class="check"><input id="phSolve" type="checkbox" checked /> Solve immediately</label>
    <label class="check"><input id="phLive" type="checkbox" checked /> Live follow (webcam drives the face, ~10 targets/s)</label>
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
  let lastShot: { src: CanvasImageSource; w: number; h: number; lms: NormLandmark[] } | undefined;
  let neutral: Float64Array | undefined;
  let neutralScores: Record<string, number> | undefined;
  // the fitted-shape method needs a 300 KB shape table: loaded with the face model
  let fitMod: typeof import('../sim/blendshapeFit') | undefined;
  let basis: import('../sim/blendshapeFit').ShapeBasis | undefined;
  let basisRest: ArrayLike<number> | undefined;
  let lastScores: Record<string, number> | undefined;
  // jitter filter on the pose (per value); reset when the stream restarts
  let filt = new Map<string, OneEuro>();
  const smooth = (key: string, v: number, t: number) => {
    let f = filt.get(key);
    if (!f) filt.set(key, (f = new OneEuro(1.0, 0.05)));
    return f.filter(v, t);
  };
  let detectMs = 0;
  let stream: MediaStream | undefined;
  let lastLive = 0;
  let delegate: 'GPU' | 'CPU' = 'GPU';
  let gpuFailed = false;
  let neutralCountdown = 0; // timestamp (ms) when the webcam neutral is captured; 0 = off

  async function getLandmarker(forceCpu = false): Promise<FaceLandmarker> {
    if (landmarker && !forceCpu) return landmarker;
    if (forceCpu) { landmarker?.close(); landmarker = undefined; loading = undefined; mode = 'IMAGE'; }
    loading ??= (async () => {
      stats.textContent = 'Loading face landmark model…';
      const t = performance.now();
      const [{ FaceLandmarker, FilesetResolver }, fm] = await Promise.all([import('@mediapipe/tasks-vision'), import('../sim/blendshapeFit')]);
      fitMod = fm;
      const base = new URL('./', document.baseURI).href; // relative: works on Pages or a lab server sub-path
      const files = await FilesetResolver.forVisionTasks(base + 'mediapipe');
      const opts = { runningMode: 'IMAGE' as const, numFaces: 1, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: false };
      let lm: FaceLandmarker;
      try {
        if (forceCpu) throw new Error('CPU requested');
        lm = await FaceLandmarker.createFromOptions(files, { ...opts, baseOptions: { modelAssetPath: base + 'models/face_landmarker.task', delegate: 'GPU' } });
        delegate = 'GPU';
      } catch {
        delegate = 'CPU';
        lm = await FaceLandmarker.createFromOptions(files, { ...opts, baseOptions: { modelAssetPath: base + 'models/face_landmarker.task', delegate: 'CPU' } });
      }
      stats.textContent = `Model loaded in ${(performance.now() - t).toFixed(0)} ms (${delegate}).`;
      landmarker = lm;
      return lm;
    })();
    try {
      return await loading;
    } catch (err) {
      loading = undefined; // allow a retry
      throw new Error('could not load the face landmark model: ' + String(err));
    }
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
    lines.push(neutral ? 'relative to: your neutral photo' : 'relative to: generic face (set a neutral: the default method needs one, scores are used until then)');
    if (lastScores) {
      const top = Object.entries(scoresToWeights(lastScores, neutralScores)).filter(([, v]) => v > 0.05).sort((a, b) => b[1] - a[1]).slice(0, 4);
      lines.push('scores: ' + (top.length ? top.map(([k, v]) => `${k} ${v.toFixed(2)}`).join(', ') : 'neutral'));
    }
    if (pose) {
      const mags = Object.values(pose.landmarks).map((d) => Math.hypot(...d) * 1000);
      lines.push(`jaw ${(pose.jaw * deg).toFixed(1)}°, ${mags.length} targets, offset mean ${(mags.reduce((a, b) => a + b, 0) / mags.length).toFixed(1)} mm, max ${Math.max(...mags).toFixed(1)} mm`);
    }
    if (Math.abs(h.yaw * deg) > 30 || Math.abs(h.pitch * deg) > 25) lines.push('warning: strong head turn, landmark depth is less reliable');
    stats.textContent = lines.join('\n');
  }

  /** last pose's ARKit weights (fit / scores methods): drive the muscle basis */
  let lastWeights: Record<string, number> | undefined;
  function musclePose(pose: Pose): { pose: Pose; muscle: boolean } {
    if (!lastWeights || !fitMod) return { pose, muscle: false };
    return { pose: fitMod.arkitMusclePose(lastWeights, pose.jaw, LAB_LANDMARKS), muscle: true };
  }
  function toPose(fit: PhotoFit, tSec?: number): Pose | undefined {
    const rig = host.rig();
    if (!rig) return undefined;
    const gain = +$<HTMLInputElement>('phGain').value;
    let pose: Pose;
    const method = $<HTMLSelectElement>('phMethod').value;
    if (method === 'fit' && neutral && fitMod) {
      // expression shapes fitted to the measured landmark motion, MediaPipe scores as prior (blendshapeFit.ts)
      if (!basis || basisRest !== rig.rest) { basis = fitMod.shapeBasis(rig.rest, rig.jawPivot, rig.mouthY); basisRest = rig.rest; }
      const u = new Float64Array(468 * 3);
      for (let i = 0; i < u.length; i++) u[i] = fit.aligned[i] - neutral[i];
      const prior = lastScores ? scoresToWeights(lastScores, neutralScores) : {};
      const w = fitMod.fitWeights(basis, u, prior);
      if (gain !== 1) for (const k of Object.keys(w)) w[k] = Math.min(1, w[k] * gain);
      lastWeights = w;
      pose = fitMod.fittedPose(w, LAB_LANDMARKS);
    } else if (method !== 'landmarks' && lastScores) {
      lastWeights = scoresToWeights(lastScores, neutralScores, gain);
      pose = blendshapePose(lastWeights, LAB_LANDMARKS);
    } else {
      lastWeights = undefined;
      pose = photoToPose(fit, rig.rest, rig.jawPivot, rig.mouthY, { neutral, gain });
    }
    if (tSec === undefined) return pose;
    // live: One-Euro filter every value (Casiez et al. 2012): shape weights (x100), else landmark offsets (mm), jaw (deg);
    // min cutoff 1 Hz, rising 0.05 Hz per unit/s
    pose.jaw = (smooth('jaw', (pose.jaw * 180) / Math.PI, tSec) * Math.PI) / 180;
    if (lastWeights) {
      for (const k of Object.keys(lastWeights)) lastWeights[k] = Math.min(1, Math.max(0, smooth('w:' + k, lastWeights[k] * 100, tSec) / 100));
      return { ...fitMod!.fittedPose(lastWeights, LAB_LANDMARKS), jaw: pose.jaw };
    }
    for (const [id, d] of Object.entries(pose.landmarks)) for (let c = 0; c < 3; c++) d[c] = smooth(id + ':' + c, d[c] * 1e3, tSec) * 1e-3;
    return pose;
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
    let res, t;
    try {
      await setMode('IMAGE');
      t = performance.now();
      res = landmarker!.detect(img);
    } catch (err) {
      stats.textContent = 'Face detection failed: ' + String(err);
      return;
    }
    detectMs = performance.now() - t;
    const lms = res.faceLandmarks[0];
    lastScores = scoresOf(res);
    lastFit = process(lms, img.width, img.height);
    lastShot = lms ? { src: img, w: img.width, h: img.height, lms } : undefined;
    draw(img, img.width, img.height, lms);
    report(lastFit, lastFit && toPose(lastFit));
  };

  function stopCam() {
    stream?.getTracks().forEach((t) => t.stop());
    stream = undefined;
    neutralCountdown = 0;
    $('phCam').textContent = 'Start webcam';
  }

  $('phCam').onclick = () => (stream ? stopCam() : startCam());
  // the Live follow box also starts the camera: checking it alone used to do nothing
  $<HTMLInputElement>('phLive').onchange = (e) => {
    if ((e.target as HTMLInputElement).checked && !stream) startCam();
  };

  async function startCam() {
    if (stream) return;
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      stats.textContent = 'Webcam needs a secure page (https:// or http://localhost). Open the site over https.';
      return;
    }
    try {
      stats.textContent = 'Asking for camera permission…';
      stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' }, audio: false });
    } catch (err) {
      const name = (err as DOMException)?.name;
      stats.textContent =
        name === 'NotAllowedError' ? 'Camera permission was blocked. Allow the camera for this site (lock icon in the address bar, and on macOS System Settings > Privacy > Camera for the browser), then try again.'
        : name === 'NotFoundError' || name === 'OverconstrainedError' ? 'No camera found.'
        : name === 'NotReadableError' ? 'The camera is in use by another app (Zoom, Teams, Photo Booth…). Close it and try again.'
        : 'Webcam not available: ' + String(err);
      stream = undefined;
      return;
    }
    $('phCam').textContent = 'Stop webcam';
    try {
      video.srcObject = stream;
      await video.play();
      await setMode('VIDEO');
    } catch (err) {
      stats.textContent = String(err);
      stopCam();
      return;
    }
    // capture this person's neutral with this camera (a neutral from another camera/view adds error, decision log 14.3)
    neutral = undefined;
    neutralScores = undefined;
    filt = new Map();
    neutralCountdown = performance.now() + 3000;
    let lastTs = 0;
    const loop = async () => {
      if (!stream) return;
      try {
        if (video.readyState >= 2 && video.videoWidth > 0) {
          const t = performance.now();
          const ts = Math.max(t, lastTs + 1); // MediaPipe needs strictly increasing timestamps
          lastTs = ts;
          const res = landmarker!.detectForVideo(video, ts);
          detectMs = performance.now() - t;
          const lms = res.faceLandmarks[0];
          lastScores = scoresOf(res);
          lastFit = process(lms, video.videoWidth, video.videoHeight);
          lastShot = lms ? { src: video, w: video.videoWidth, h: video.videoHeight, lms } : undefined;
          draw(video, video.videoWidth, video.videoHeight, lms, true);
          if (neutralCountdown) {
            const left = (neutralCountdown - t) / 1000;
            if (left <= 0 && lastFit) {
              neutral = lastFit.aligned.slice();
              neutralScores = lastScores;
              neutralCountdown = 0;
            } else {
              report(lastFit);
              stats.textContent = `Keep a relaxed, neutral face and look at the camera: capturing your neutral in ${Math.max(0, left).toFixed(1)} s\n` + stats.textContent;
            }
          }
          if (!neutralCountdown) {
            const pose = lastFit && toPose(lastFit, t / 1000);
            report(lastFit, pose);
            if (pose && $<HTMLInputElement>('phLive').checked && t - lastLive > 100) {
              lastLive = t;
              const mp = musclePose(pose);
              host.apply(mp.pose, true, 0.1, mp.muscle);
            }
          }
        }
      } catch (err) {
        // GPU inference can fail at run time on some browsers/drivers: fall back to CPU once
        if (delegate === 'GPU' && !gpuFailed) {
          gpuFailed = true;
          stats.textContent = 'GPU face tracking failed, switching to CPU…';
          console.warn('face landmarker (GPU) failed, retrying on CPU', err);
          try {
            await getLandmarker(true);
            await setMode('VIDEO');
          } catch (e2) {
            stats.textContent = 'Face tracking failed: ' + String(e2);
            stopCam();
            return;
          }
        } else {
          stats.textContent = 'Face tracking failed: ' + String(err);
          console.error(err);
          stopCam();
          return;
        }
      }
      requestAnimationFrame(loop);
    };
    loop();
  }

  $('phSkin').onclick = () => {
    if (!lastShot || !host.skin) { stats.textContent = 'Open an image or start the webcam first (a face must be detected).'; return; }
    // native resolution, at most 1280 px on the long side; not mirrored (landmarks are in source coordinates)
    const sc = Math.min(1, 1280 / Math.max(lastShot.w, lastShot.h));
    const c = document.createElement('canvas');
    c.width = Math.round(lastShot.w * sc); c.height = Math.round(lastShot.h * sc);
    const g = c.getContext('2d')!;
    g.drawImage(lastShot.src, 0, 0, c.width, c.height);
    host.skin(g.getImageData(0, 0, c.width, c.height), lastShot.lms);
  };
  $('phHead').onclick = () => {
    if (!lastFit || !host.fitHead) { stats.textContent = 'Open an image or start the webcam first (a face must be detected).'; return; }
    stats.textContent = host.fitHead(neutral ?? lastFit.aligned);
  };
  $('phHeadReset').onclick = () => { if (host.fitHead) stats.textContent = host.fitHead(undefined); };
  $('phTone').onclick = () => {
    if (!lastShot || !host.tone) { stats.textContent = 'Open an image or start the webcam first (a face must be detected).'; return; }
    const sc = Math.min(1, 1280 / Math.max(lastShot.w, lastShot.h));
    const c = document.createElement('canvas');
    c.width = Math.round(lastShot.w * sc); c.height = Math.round(lastShot.h * sc);
    const g = c.getContext('2d')!;
    g.drawImage(lastShot.src, 0, 0, c.width, c.height);
    const t = skinTone(g.getImageData(0, 0, c.width, c.height), lastShot.lms);
    host.tone(t);
    const hex = (c: number) => { const v = c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055; return Math.round(255 * Math.min(1, v)).toString(16).padStart(2, '0'); };
    $<HTMLInputElement>('phToneCol').value = '#' + t.albedo.map(hex).join('');
    stats.textContent = t.note;
  };
  $<HTMLInputElement>('phToneCol').oninput = (e) => {
    const h = (e.target as HTMLInputElement).value;
    const lin = (i: number) => { const v = parseInt(h.slice(i, i + 2), 16) / 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
    host.tone?.({ albedo: [lin(1), lin(3), lin(5)], skin: [lin(1), lin(3), lin(5)], pixels: 0, note: 'set by hand' });
  };
  $('phNeutral').onclick = () => {
    if (!lastFit) return;
    neutral = lastFit.aligned.slice();
    neutralScores = lastScores;
    report(lastFit, toPose(lastFit));
  };
  $('phApply').onclick = () => {
    const pose = lastFit && toPose(lastFit);
    if (pose) { const mp = musclePose(pose); host.apply(mp.pose, $<HTMLInputElement>('phSolve').checked, undefined, mp.muscle); }
  };
  const gain = $<HTMLInputElement>('phGain');
  gain.oninput = () => {
    $('phGainVal').textContent = (+gain.value).toFixed(2);
    if (lastFit) report(lastFit, toPose(lastFit));
  };
}
