// The simulated face driven by a recording through the voice network, compared with the person who spoke (decision log 47).
// SENTENCES=<json: phones, t, ch as for bench/speech-real.ts>, TRACKS=<json: one predicted track per sentence>; GAIN=6 numbers; SIZE.
// Prints the same lines as bench/speech-real.ts, scored by tools/multiface/speech/sentences.py. SHARD=i/n.
import { readFileSync } from 'node:fs';
import { makeSim } from './lib/speechSim';
import { lerpPose } from '../src/sim/faceSim';
import { DEFAULT_VISEMES, visemePose } from '../src/sim/visemes';
import { VOICE_FPS, type VoiceTrack } from '../src/sim/voiceNet';
import { poseInTrack, VOICE_GAIN, voicePoses } from '../src/sim/voicePose';
const all: { phones: [string, number, number, number][] }[] = JSON.parse(readFileSync(process.env.SENTENCES!, 'utf8'));
const tracks: VoiceTrack[] = JSON.parse(readFileSync(process.env.TRACKS!, 'utf8'));
const [i0, n] = (process.env.SHARD ?? '0/1').split('/').map(Number), gain = process.env.GAIN?.split(',').map(Number) ?? VOICE_GAIN;
const { sim, sideOf } = makeSim(), restPose = visemePose(DEFAULT_VISEMES[0], sideOf);
const ch = () => { const c = (id: number, k: number) => sim.x[id * 3 + k] * 1e3; return [c(13, 1), -c(14, 1), c(291, 0) - c(61, 0), c(0, 2), c(17, 2), -c(199, 1)]; };
all.forEach((s, k) => {
  if (k % n !== i0) return;
  const t0 = Math.max(0, s.phones[0][1] - 0.3), t1 = Math.min(tracks[k].length / VOICE_FPS, s.phones.at(-1)![2] + 0.35), poses = voicePoses(tracks[k], VOICE_FPS, sideOf, +(process.env.SIZE ?? 1), gain);
  sim.reset();
  for (let i = 0; i < 40; i++) { sim.setPose(restPose); sim.step(); }
  const r = ch(), out: number[][] = [];
  for (let i = 0; t0 + i / 60 <= t1; i++) { sim.setPose(poseInTrack(poses, VOICE_FPS, t0 + i / 60, lerpPose)); sim.step(); out.push(ch().map((x, c) => Math.round((x - r[c]) * 100) / 100)); }
  console.log(JSON.stringify({ k, t0, out }));
});
