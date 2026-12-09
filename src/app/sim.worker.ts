/// <reference lib="webworker" />
// Runs the FEM solver off the main thread. Advances one frame per tick at the
// simulation rate and posts skin positions + solver stats back.

import { FaceSim, lerpPose, minJerk, NEUTRAL, type FaceSimOptions, type Pose } from '../sim/faceSim';
import type { Material } from '../sim/model';

export type ToWorker =
  | { type: 'init'; obj: string; opts: Partial<FaceSimOptions> }
  | { type: 'goto'; pose: Pose; duration: number }
  | { type: 'material'; material: Material }
  | { type: 'params'; landmarkK?: number; gravityOn?: boolean; mode?: 'dynamic' | 'static'; maxIters?: number }
  | { type: 'reset' }
  | { type: 'pause'; paused: boolean };

export interface FrameStats {
  t: number;
  ms: number;
  iters: number;
  gradInf: number;
  converged: boolean;
  progress: number;
  /** mean / max distance of controlled landmarks from their targets (mm) */
  lmMean: number;
  lmMax: number;
}

export type FromWorker =
  | { type: 'ready'; rest: Float32Array; tris: Uint32Array; nSurf: number; nNodes: number; nTets: number; jawPivot: number[]; mouthCenter: number[] }
  | { type: 'frame'; x: Float32Array; stats: FrameStats }
  | { type: 'error'; message: string };

let sim: FaceSim | undefined;
let from: Pose = NEUTRAL;
let to: Pose = NEUTRAL;
let current: Pose = NEUTRAL;
let t0 = 0;
let duration = 0.4;
let paused = false;
let elapsed = 0;
const H = 1 / 60;
let gravityOn = true;

const post = (m: FromWorker, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(m, transfer);

function tick() {
  if (!sim || paused) return;
  elapsed += H;
  const u = duration > 0 ? (elapsed - t0) / duration : 1;
  const s = minJerk(u);
  current = lerpPose(from, to, s);
  sim.setPose(current);
  const r = sim.step();
  const n = sim.mesh.nSurf;
  const x = new Float32Array(n * 3);
  for (let i = 0; i < n * 3; i++) x[i] = sim.x[i];
  // landmark tracking error vs the *final* target
  let sum = 0, mx = 0, cnt = 0;
  const tgt = new Float64Array(3);
  for (const [id, d] of Object.entries(to.landmarks)) {
    const i = Number(id);
    sim.carrier(i, to.jaw, tgt, 0);
    const e = Math.hypot(sim.x[i * 3] - tgt[0] - d[0], sim.x[i * 3 + 1] - tgt[1] - d[1], sim.x[i * 3 + 2] - tgt[2] - d[2]) * 1e3;
    sum += e; mx = Math.max(mx, e); cnt++;
  }
  post(
    {
      type: 'frame',
      x,
      stats: { t: elapsed, ms: r.computeMs, iters: r.iters, gradInf: r.gradInf, converged: r.converged, progress: Math.min(1, Math.max(0, u)), lmMean: cnt ? sum / cnt : 0, lmMax: mx },
    },
    [x.buffer],
  );
}

let timer: ReturnType<typeof setTimeout> | undefined;
function loop() {
  const start = performance.now();
  try {
    tick();
  } catch (e) {
    post({ type: 'error', message: String(e) });
  }
  const spent = performance.now() - start;
  timer = setTimeout(loop, Math.max(0, H * 1000 - spent));
}

self.onmessage = (ev: MessageEvent<ToWorker>) => {
  const m = ev.data;
  try {
    switch (m.type) {
      case 'init': {
        sim = new FaceSim(m.obj, m.opts);
        const n = sim.mesh.nSurf;
        post({
          type: 'ready',
          rest: Float32Array.from(sim.mesh.rest.subarray(0, n * 3)),
          tris: sim.mesh.skinTris,
          nSurf: n,
          nNodes: sim.mesh.nNodes,
          nTets: sim.model.nt,
          jawPivot: [...sim.mesh.jawPivot],
          mouthCenter: [...sim.mesh.mouthCenter],
        });
        if (timer === undefined) loop();
        break;
      }
      case 'goto':
        from = current;
        to = m.pose;
        duration = m.duration;
        t0 = elapsed;
        break;
      case 'material':
        sim?.setMaterial(m.material);
        break;
      case 'params':
        if (!sim) break;
        if (m.landmarkK !== undefined) {
          sim.opts.landmarkK = m.landmarkK;
          sim.invalidateAttachments();
          sim.setPose(current);
        }
        if (m.gravityOn !== undefined) {
          gravityOn = m.gravityOn;
          sim.opts.gravity = gravityOn ? [0, -9.81, 0] : [0, 0, 0];
        }
        if (m.mode) {
          sim.opts.h = m.mode === 'dynamic' ? H : Infinity;
          sim.v.fill(0);
        }
        if (m.maxIters) sim.opts.maxIters = m.maxIters;
        break;
      case 'reset':
        sim?.reset();
        from = to = current = NEUTRAL;
        break;
      case 'pause':
        paused = m.paused;
        break;
    }
  } catch (e) {
    post({ type: 'error', message: String(e) });
  }
};
