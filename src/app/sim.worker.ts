/// <reference lib="webworker" />
// Runs the FEM solver off the main thread. Advances one frame per tick at the
// simulation rate and posts skin positions + solver stats back.

import { lipTets, tetEdges } from '../sim/lipRegion';
import { FaceSim, lerpPose, minJerk, NEUTRAL, type FaceSimOptions, type Pose } from '../sim/faceSim';
import type { Material } from '../sim/model';
import { exportRig, loadRig, type RigFile } from '../sim/rig';
import { CONTROL_LANDMARKS, type NamedLandmark } from '../sim/landmarks';
import { layerSurfaces, renderMeshes, type RenderMesh } from '../sim/layers';
import { GENERIC_MUSCLES } from '../sim/anatomy';
import { poseAt, smoothTimeline, type TimelineKey } from '../sim/visemes';
import { coarticulate, type SpeechSegment } from '../sim/speech';
import { poseInTrack } from '../sim/voicePose';

export type ToWorker =
  | { type: 'init'; obj?: string; rig?: RigFile; opts: Partial<FaceSimOptions> }
  | { type: 'exportRig' }
  | { type: 'goto'; pose: Pose; duration: number }
  | { type: 'material'; material: Material; skin: Material }
  | { type: 'params'; landmarkK?: number; landmarkSpread?: number; gravityOn?: boolean; collisions?: boolean; teeth?: boolean; rimK?: number; mode?: 'dynamic' | 'static'; maxIters?: number }
  | { type: 'reset' }
  /** play a timeline of key poses (times in s from now, simulation time) */
  | { type: 'speak'; /** blended from every sound's pull (decision log 43) */ segments: SpeechSegment[]; /** 1 / speaking rate */ stretch: number }
  | { type: 'play'; keys: TimelineKey[]; /** speech: flow through the keys, smoothed by this standard deviation (s); absent = stop at each */ smooth?: number }
  /** mouth motion from a voice; follows the clock, so it stays with the sound when frames are slow */
  | { type: 'track'; poses: Pose[]; fps: number }
  | { type: 'stop' }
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
  /** playback time (s) while a timeline plays, else -1 */
  play: number;
  /** jaw angle used for this frame (rad) */
  jaw: number;
}

export type FromWorker =
  | { type: 'ready'; rest: Float32Array; tris: Uint32Array; nSurf: number; nNodes: number; nTets: number; jawPivot: number[]; mouthCenter: number[]; controls: NamedLandmark[]; landmarkNode: Int32Array; muscles: string[]; source: 'generic' | 'rig'; muscleTris: Uint32Array[]; boneTris: Uint32Array; lipEdges: Uint32Array; render: { skin: RenderMesh; muscles: RenderMesh[] }; renderBuildMs: number; shapeFit?: { relaxed: number; strength: number } }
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
let collisionsOn = true;
let teethOn = false; // app default: no teeth (john, Dec 13; decision log 37)
let rimK: number | undefined;
let controls: NamedLandmark[] = CONTROL_LANDMARKS;
let timeline: TimelineKey[] | undefined;
let speech: { pose: (t: number) => Pose; end: number; /** performance.now() at the start: play in real time */ clock?: number } | undefined;
let timelinePose: ((t: number) => Pose) | undefined;
let playStart = 0;

const post = (m: FromWorker, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(m, transfer);

function tick() {
  if (!sim || paused) return;
  elapsed += H;
  let u = duration > 0 ? (elapsed - t0) / duration : 1;
  let play = -1;
  const byClock = speech?.clock !== undefined;
  if (speech) {
    play = speech.clock === undefined ? elapsed - playStart : (performance.now() - speech.clock) / 1e3;
    current = speech.pose(play);
    u = 1;
    if (play > speech.end + 0.25) {
      from = to = current;
      speech = undefined;
    }
  } else if (timeline) {
    play = elapsed - playStart;
    current = timelinePose ? timelinePose(play) : poseAt(timeline, play, lerpPose);
    u = 1;
    if (play > timeline[timeline.length - 1].t + 0.25) {
      from = to = current;
      timeline = undefined;
    }
  } else current = lerpPose(from, to, minJerk(u));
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
      stats: { t: elapsed, ms: r.computeMs, iters: r.iters, gradInf: r.gradInf, converged: r.converged, progress: Math.min(1, Math.max(0, u)), lmMean: cnt ? sum / cnt : 0, lmMax: mx, play: byClock ? -1 : play, jaw: current.jaw },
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
        // every muscle is part of the anatomy (as in the lab rig); the UI decides which ones get controls
        sim = new FaceSim(loaded ?? m.obj!, { ...m.opts, muscles: GENERIC_MUSCLES });
        sim.collisionsEnabled = collisionsOn;
        sim.setTeeth(teethOn);
        if (rimK !== undefined) sim.setRimK(rimK);
        timeline = undefined;
        speech = undefined;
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
          shapeFit: sim.shapeFit,
          rest: Float32Array.from(sim.mesh.rest),
          muscleTris: layers.muscles,
          boneTris: layers.bone,
          lipEdges: (() => { const l = lipTets(sim.mesh); return tetEdges(sim.mesh.tets, [...l.upper, ...l.lower]); })(),
          render,
          renderBuildMs,
          tris: sim.mesh.skinTris,
          nSurf: n,
          nNodes: sim.mesh.nNodes,
          nTets: sim.model.nt,
          jawPivot: [...sim.mesh.jawPivot],
          mouthCenter: [...sim.mesh.mouthCenter],
          controls,
          // node each landmark id drives (on the muscle layer under that skin vertex)
          landmarkNode: Int32Array.from({ length: n }, (_, id) => sim!.landmarkNode(id)),
          muscles: sim.muscleNames,
          source: loaded ? 'rig' : 'generic',
        });
        if (timer === undefined) loop();
        break;
      }
      case 'speak':
        timeline = undefined;
        speech = m.segments.length ? { pose: coarticulate(m.segments, m.stretch), end: m.segments[m.segments.length - 1].end } : undefined;
        playStart = elapsed;
        paused = false;
        break;
      case 'track':
        timeline = undefined;
        speech = m.poses.length ? { pose: (t) => poseInTrack(m.poses, m.fps, t, lerpPose), end: m.poses.length / m.fps, clock: performance.now() } : undefined;
        playStart = elapsed;
        paused = false;
        break;
      case 'play':
        speech = undefined;
        timeline = m.keys.length ? m.keys : undefined;
        timelinePose = timeline && m.smooth !== undefined ? smoothTimeline(timeline, m.smooth) : undefined;
        playStart = elapsed;
        paused = false;
        break;
      case 'stop':
        timeline = undefined;
        speech = undefined;
        from = to = current;
        break;
      case 'goto':
        timeline = undefined;
        speech = undefined;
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
        if (sim) post({ type: 'rig', json: JSON.stringify(exportRig(sim.mesh, sim.model.fiber, controls, (id) => sim!.landmarkNode(id))) });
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
        if (m.collisions !== undefined) {
          collisionsOn = m.collisions;
          sim.collisionsEnabled = collisionsOn;
        }
        if (m.teeth !== undefined) {
          teethOn = m.teeth;
          sim.setTeeth(teethOn);
        }
        if (m.rimK !== undefined) {
          rimK = m.rimK;
          sim.setRimK(rimK);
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
        timeline = undefined;
        speech = undefined;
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

