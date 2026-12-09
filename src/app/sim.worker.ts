/// <reference lib="webworker" />
// Runs the FEM solver off the main thread. Advances one frame per tick at the
// simulation rate and posts skin positions + solver stats back.

import { FaceSim, lerpPose, minJerk, NEUTRAL, type FaceSimOptions, type Pose } from '../sim/faceSim';
import type { Material } from '../sim/model';
import { exportRig, loadRig, type RigFile } from '../sim/rig';
import { CONTROL_LANDMARKS, type NamedLandmark } from '../sim/landmarks';
import { layerSurfaces, renderMeshes, type RenderMesh } from '../sim/layers';
import { GENERIC_MUSCLES, LAB_MUSCLES } from '../sim/anatomy';

export type ToWorker =
  | { type: 'init'; obj?: string; rig?: RigFile; opts: Partial<FaceSimOptions>; allMuscles?: boolean }
  | { type: 'exportRig' }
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
  | { type: 'ready'; rest: Float32Array; tris: Uint32Array; nSurf: number; nNodes: number; nTets: number; jawPivot: number[]; mouthCenter: number[]; controls: NamedLandmark[]; muscles: string[]; source: 'generic' | 'rig'; muscleTris: Uint32Array[]; boneTris: Uint32Array; render: { skin: RenderMesh; muscles: RenderMesh[] }; renderBuildMs: number }
  | { type: 'rig'; json: string }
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
        sim = new FaceSim(loaded ?? m.obj!, { ...m.opts, muscles: m.allMuscles ? GENERIC_MUSCLES : LAB_MUSCLES });
        from = to = current = NEUTRAL;
        elapsed = 0;
        t0 = 0;
        const n = sim.mesh.nSurf;
        const layers = layerSurfaces(sim.mesh, sim.model.fiber);
        const tr = performance.now();
        const render = renderMeshes(sim.mesh, sim.model, layers);
        const renderBuildMs = performance.now() - tr;
        post({
          type: 'ready',
          rest: Float32Array.from(sim.mesh.rest),
          muscleTris: layers.muscles,
          boneTris: layers.bone,
          render,
          renderBuildMs,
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

