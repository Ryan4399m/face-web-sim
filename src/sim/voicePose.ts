// Mouth motion predicted from a voice (voiceNet.ts) -> muscle-space poses for the solver.
//
// The 44 measured sounds already have fitted muscle activations, jaw angles and lip offsets. Every frame of the
// predicted motion is written as a non-negative mix of those poses (measured from rest) that gives the wanted lip
// and chin positions; the muscles, jaw and landmarks then follow the same mix.

import type { Pose } from './faceSim';
import { getDrive } from './muscleTargets';
import { MEASURED_VISEMES } from './speech';
import { SOUND_SHAPES } from './voiceShapes.data';
import type { VoiceTrack } from './voiceNet';
import { DEFAULT_VISEMES, LIP_LANDMARKS, visemePose } from './visemes';

/**
 * How much further than wanted each channel is aimed, because the simulated tissue follows short.
 * Fitted on training sentences, not on the ones used for the comparison (bench/voice-real.ts, decision log 47).
 */
export const VOICE_GAIN = [1.4, 1.05, 1.9, 2.2, 1.9, 1.15];
/**
 * Same for the muscles-only face, whose poses already say where the skin should go: one over the measured slope
 * simulated / wanted in typed speech (bench/muscle-speech.ts, decision log 51). Not yet fitted to recordings.
 */
export const VOICE_GAIN_MUSCLES = [1.1, 1.1, 1.4, 1, 1.2, 1];
/** importance of each channel in the mix (mm errors): the lips meeting matters most */
const WEIGHT = [1, 1, 0.7, 0.7, 0.5, 0.7];
/** keeps the mix small and unique, so neighbouring frames get neighbouring mixes */
const RIDGE = 0.3;
/** the mouth goes from and back to rest over this long at the ends of the clip (s) */
const FADE = 0.2;

/** One pose per frame of the track. size scales the whole motion. */
export function voicePoses(track: VoiceTrack, fps: number, sideOf: (id: number) => number, size = 1, gain = getDrive() === 'muscles' ? VOICE_GAIN_MUSCLES : VOICE_GAIN): Pose[] {
  const table = MEASURED_VISEMES.filter((v) => SOUND_SHAPES[v.name]);
  const rest = visemePose(DEFAULT_VISEMES[0], sideOf), poses = table.map((v) => visemePose(v, sideOf));
  const n = table.length, M = table.map((v) => SOUND_SHAPES[v.name].map((x, c) => x * WEIGHT[c]));
  const G = M.map((a) => M.map((b) => a.reduce((s, x, c) => s + x * b[c], 0)));
  const names = [...new Set([rest, ...poses].flatMap((p) => Object.keys(p.muscles ?? {})))];
  let w = new Array<number>(n).fill(0);
  return track.map((y, f) => {
    const edge = Math.min(1, (f / fps) / FADE, ((track.length - 1 - f) / fps) / FADE), fade = edge * edge * (3 - 2 * edge);
    const goal = y.map((v, c) => v * gain[c] * size * fade * WEIGHT[c]);
    // coordinate descent for min |M'w - goal|^2 + RIDGE |w|^2, w >= 0; warm start from the frame before
    const b = M.map((m) => m.reduce((s, x, c) => s + x * goal[c], 0));
    w = [...w];
    for (let it = 0; it < 200; it++) {
      let move = 0;
      for (let i = 0; i < n; i++) {
        let r = b[i];
        for (let j = 0; j < n; j++) if (j !== i) r -= G[i][j] * w[j];
        const v = Math.max(0, r / (G[i][i] + RIDGE));
        move = Math.max(move, Math.abs(v - w[i]));
        w[i] = v;
      }
      if (move < 1e-4) break;
    }
    const mix = (g: (p: Pose) => number) => { const r = g(rest); let s = r; for (let i = 0; i < n; i++) if (w[i]) s += w[i] * (g(poses[i]) - r); return s; };
    return {
      jaw: Math.max(0, mix((p) => p.jaw)),
      landmarks: Object.fromEntries(LIP_LANDMARKS.map((id) => [id, [0, 1, 2].map((c) => mix((p) => p.landmarks[id][c])) as [number, number, number]])),
      muscles: Object.fromEntries(names.map((m) => [m, Math.min(1, Math.max(0, mix((p) => p.muscles?.[m] ?? 0)))])),
    };
  });
}

/** pose at a time (s), between the frames */
export function poseInTrack(poses: Pose[], fps: number, t: number, lerp: (a: Pose, b: Pose, u: number) => Pose): Pose {
  const u = Math.min(poses.length - 1, Math.max(0, t * fps)), i = Math.min(poses.length - 1, Math.floor(u));
  return i + 1 < poses.length && u > i ? lerp(poses[i], poses[i + 1], u - i) : poses[i];
}
