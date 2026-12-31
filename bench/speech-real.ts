// The simulated face speaking the recorded sentences, compared with the people who spoke them (decision log 43).
// SENTENCES=<json from tools/multiface/speech/sentences.py>: [{ text, speaker, scale, phones: [[name, start, end, stress]], t: [..], ch: [[upper, lower, width, upper z, lower z, chin] ..] }]
// METHOD=before (hand-set table, today's motion) | measured; TIMING=real (the recording's own sound times) | app (what the
// app would play from the text alone, stretched to the sentence's length). SHARD=i/n. Prints one JSON line per sentence.
// DRIVE=springs (default) | muscles (the app now: muscles and jaw only) | jaw (every muscle quiet), decision log 53.
// SIZE = articulation size (default SPEECH_SIZE), LIPS = lip strength (default SPEECH_LIPS).
// Run: SENTENCES=/tmp/mf/sentences.json METHOD=measured npx tsx bench/speech-real.ts
import { readFileSync } from 'node:fs';
import { driveSim, type Mode } from './lib/driveSim';
import { makeSim } from './lib/speechSim';
import { DEFAULT_VISEMES, makeTimeline, smoothTimeline, textToVisemes, timelineKeys, visemePose, type TimelineItem } from '../src/sim/visemes';
import { coarticulate, MEASURED_VISEMES, parseDictionary, speechSegments, speechTimeline, SPEECH_LIPS, SPEECH_SIZE, textToSounds } from '../src/sim/speech';
import { pack } from '../tools/pack-cmudict.mjs';
import type { Pose } from '../src/sim/faceSim';
interface Sentence { text: string; speaker: string; scale: number; phones: [string, number, number, number][]; t: number[]; ch: number[][] }
const all: Sentence[] = JSON.parse(readFileSync(process.env.SENTENCES!, 'utf8'));
const [i0, n] = (process.env.SHARD ?? '0/1').split('/').map(Number), measured = process.env.METHOD !== 'before', real = process.env.TIMING !== 'app';
const dict = parseDictionary(pack());
const mode = process.env.DRIVE as Mode | undefined, d = mode && driveSim(mode), old = d ? undefined : makeSim(), sim = d ? d.sim : old!.sim, sideOf = d ? d.sideOf : old!.sideOf, restPose = visemePose(DEFAULT_VISEMES[0], sideOf);
/** ARPAbet -> hand-set table, to give the old shapes the right sounds and times */
const OLD: Record<string, string> = { AA: 'AA', AO: 'O', AE: 'A', AH: 'AH', AW: 'A', AY: 'A', EH: 'E', ER: 'R', EY: 'E', IH: 'I', IY: 'I', OW: 'O', OY: 'O', UH: 'U', UW: 'U', P: 'M', B: 'M', M: 'M', F: 'F', V: 'F', TH: 'TH', DH: 'TH', T: 'T', D: 'T', N: 'T', L: 'L', S: 'S', Z: 'S', SH: 'SH', ZH: 'SH', CH: 'SH', JH: 'SH', R: 'R', W: 'W', K: 'K', G: 'K', NG: 'K', Y: 'Y' };
const frame = (p: Pose) => { if (d) d.frame(p); else { sim.setPose(p); sim.step(); } };
const DI = /^(AY|AW|OY|EY|OW)$/;
const ch = () => { const c = (id: number, k: number) => sim.x[id * 3 + k] * 1e3; return [c(13, 1), -c(14, 1), c(291, 0) - c(61, 0), c(0, 2), c(17, 2), -c(199, 1)]; };
const round = (x: number) => Math.round(x * 100) / 100;
all.forEach((s, k) => {
  if (k % n !== i0) return;
  const start = s.phones[0][1], end = s.phones.at(-1)![2], PRE = 0.3, POST = 0.35;
  let items: TimelineItem[];
  if (real) {
    items = [{ name: 'rest', duration: PRE }];
    let t = start;
    for (const [name, a, b] of s.phones) {
      if (a > t + 0.02) items.push({ name: 'rest', duration: a - t });
      const dur = b - Math.max(a, t); t = b;
      if (measured) items.push(...(DI.test(name) ? [{ name: `${name}a`, duration: dur / 2 }, { name: `${name}b`, duration: dur / 2 }] : [{ name, duration: dur }]));
      else if (OLD[name]) items.push({ name: OLD[name], duration: dur }); else items.at(-1)!.duration += dur;
    }
    items.push({ name: 'rest', duration: POST });
  } else {
    items = measured ? speechTimeline(textToSounds(s.text, MEASURED_VISEMES, false, dict).sounds, MEASURED_VISEMES) : makeTimeline(textToVisemes(s.text, DEFAULT_VISEMES, false), DEFAULT_VISEMES);
    const speech = items.slice(1, -1), f = (end - start) / speech.reduce((a, b) => a + b.duration, 0);
    items = [{ name: 'rest', duration: PRE }, ...speech.map((it) => ({ ...it, duration: it.duration * f })), { name: 'rest', duration: POST }];
  }
  const pose: (t: number) => Pose = measured ? coarticulate(speechSegments(items, MEASURED_VISEMES, sideOf, +(process.env.SIZE ?? SPEECH_SIZE), +(process.env.LIPS ?? SPEECH_LIPS))) : smoothTimeline(timelineKeys(items, DEFAULT_VISEMES, sideOf));
  if (d) d.reset(); else sim.reset();
  for (let i = 0; i < 40; i++) frame(restPose);
  const r = ch(), T = end - start + PRE + POST, out: number[][] = [];
  for (let i = 0; i / 60 <= T; i++) { frame(pose(i / 60)); out.push(ch().map((x, c) => round(x - r[c]))); }
  console.log(JSON.stringify({ k, t0: start - PRE, out }));
});
