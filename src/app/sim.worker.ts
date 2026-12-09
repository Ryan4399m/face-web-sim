/// <reference lib="webworker" />
// Runs the FEM solver off the main thread. Advances one frame per tick at the
// simulation rate and posts skin positions + solver stats back.

import { FaceSim, lerpPose, minJerk, NEUTRAL, type FaceSimOptions, type Pose } from '../sim/faceSim';
import type { Material } from '../sim/model';
import { exportRig, loadRig, type RigFile } from '../sim/rig';
import { CONTROL_LANDMARKS, type NamedLandmark } from '../sim/landmarks';
import { layerSurfaces } from '../sim/layers';

export type ToWorker =
  | { type: 'init'; obj?: string; rig?: RigFile; opts: Partial<FaceSimOptions> }
  | { type: 'exportRig' }
  | { type: 'muscleMap' }
  | { type: 'goto'; pose: Pose; duration: number }
  | { type: 'material'; material: Material; skin: Material }
  | { type: 'params'; landmarkK?: number; landmarkSpread?: number; gravityOn?: boolean; mode?: 'dynamic' | 'static'; maxIters?: number }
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
  | { type: 'ready'; rest: Float32Array; tris: Uint32Array; nSurf: number; nNodes: number; nTets: number; jawPivot: number[]; mouthCenter: number[]; controls: NamedLandmark[]; muscles: string[]; source: 'generic' | 'rig'; muscleTris: Uint32Array[]; boneTris: Uint32Array }
  | { type: 'rig'; json: string }
  | { type: 'muscleMap'; colors: Float32Array }
  | { type: 'frame'; x: Float32Array; act: Float32Array; stats: FrameStats }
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
let controls: NamedLandmark[] = CONTROL_LANDMARKS;

const post = (m: FromWorker, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(m, transfer);

function tick() {
  if (!sim || paused) return;
  elapsed += H;
  const u = duration > 0 ? (elapsed - t0) / duration : 1;
  const s = minJerk(u);
  current = lerpPose(from, to, s);
  sim.setPose(current);
  const r = sim.step();
  const x = Float32Array.from(sim.x); // all nodes: skin first, then inner layers
  const act = Float32Array.from(sim.model.fiber?.act ?? []);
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
      act,
      stats: { t: elapsed, ms: r.computeMs, iters: r.iters, gradInf: r.gradInf, converged: r.converged, progress: Math.min(1, Math.max(0, u)), lmMean: cnt ? sum / cnt : 0, lmMax: mx },
    },
    [x.buffer, act.buffer],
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
        const loaded = m.rig ? loadRig(m.rig) : undefined;
        controls = loaded ? loaded.controls : CONTROL_LANDMARKS;
        sim = new FaceSim(loaded ?? m.obj!, m.opts);
        from = to = current = NEUTRAL;
        elapsed = 0;
        t0 = 0;
        const n = sim.mesh.nSurf;
        const layers = layerSurfaces(sim.mesh, sim.model.fiber);
        post({
          type: 'ready',
          rest: Float32Array.from(sim.mesh.rest),
          muscleTris: layers.muscles,
          boneTris: layers.bone,
          tris: sim.mesh.skinTris,
          nSurf: n,
          nNodes: sim.mesh.nNodes,
          nTets: sim.model.nt,
          jawPivot: [...sim.mesh.jawPivot],
          mouthCenter: [...sim.mesh.mouthCenter],
          controls,
          muscles: sim.muscleNames,
          source: loaded ? 'rig' : 'generic',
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
        sim?.setMaterial(m.material, m.skin);
        sim?.setPose(current);
        break;
      case 'muscleMap':
        if (sim) post({ type: 'muscleMap', colors: skinMuscleMap(sim) });
        break;
      case 'exportRig':
        if (sim) post({ type: 'rig', json: JSON.stringify(exportRig(sim.mesh, sim.model.fiber, controls)) });
        break;
      case 'params':
        if (!sim) break;
        if (m.landmarkK !== undefined) {
          sim.opts.landmarkK = m.landmarkK;
          sim.invalidateAttachments();
          sim.setPose(current);
        }
        if (m.landmarkSpread !== undefined) {
          sim.opts.landmarkSpread = m.landmarkSpread;
          sim.clearSpreadCache();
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

/** Per skin node: index of the most common muscle among tets within two tet-hops (-1 = none). */
function skinMuscleMap(s: FaceSim): Float32Array {
  const m = s.model, fb = m.fiber;
  const out = new Float32Array(s.mesh.nSurf).fill(-1);
  if (!fb) return out;
  for (let i = 0; i < s.mesh.nSurf; i++) {
    const near = new Set<number>();
    for (let q = m.nodeTetPtr[i]; q < m.nodeTetPtr[i + 1]; q++) {
      const e = m.nodeTetIdx[q] >> 2;
      for (let a = 0; a < 4; a++) {
        const v = m.tets[e * 4 + a];
        for (let r = m.nodeTetPtr[v]; r < m.nodeTetPtr[v + 1]; r++) near.add(m.nodeTetIdx[r] >> 2);
      }
    }
    const count = new Map<number, number>();
    let deep = 0;
    for (const e of near) {
      if (s.mesh.tetLayer[e] === 0) continue; // skin tets carry no muscle
      deep++;
      if (fb.muscle[e] >= 0) count.set(fb.muscle[e], (count.get(fb.muscle[e]) ?? 0) + 1);
    }
    let best = -1, bc = 0;
    for (const [k, c] of count) if (c > bc) { best = k; bc = c; }
    out[i] = bc >= 0.5 * deep ? best : -1; // majority of the tissue under this node
  }
  return out;
}
