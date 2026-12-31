// Speech from real speakers (decision log 43).
//
// Mouth shapes, how strongly each sound holds its shape against its neighbours, how far ahead a
// sound is prepared and how long sounds last were all fitted to 612 recorded sentences of 13 people
// (Multiface, 3-D tracked faces with audio), instead of being set by eye. The motion is the
// coproduction model of Cohen & Massaro (1993): every sound pulls on the lips and jaw all the time,
// most strongly during its own slot, and the pose is the weighted mean of all pulls. Upper lip,
// lower lip, mouth width, the two protrusions and the jaw each have their own weights, so in "papa" the lips
// close while the jaw stays part-way open. The blended pose then goes to the FEM solver as before.

import type { Pose } from './faceSim';
import { getDrive } from './muscleTargets';
import { GAINS } from './muscleTargets.data';
import { DEFAULT_VISEMES, LIP_CORNERS, LIP_LANDMARKS, LIP_LOWER, LIP_UPPER, textToVisemes, visemePose, type TimelineItem, type Viseme } from './visemes';
import { SOUNDS, SOUND_MS, FINAL_LENGTHENING, REACH } from './speechSounds.data';

/** Order of the weights: upper lip height, lower lip height, mouth width, upper lip forward, lower lip forward, jaw. */
export const SPEECH_CHANNELS = ['upper', 'lower', 'width', 'upperForward', 'lowerForward', 'jaw'] as const;

/** Measured phoneme table (ARPAbet names). Diphthongs have a start and an end shape (AYa, AYb). 'rest' is the app's closed neutral. */
export const MEASURED_VISEMES: Viseme[] = [DEFAULT_VISEMES[0], ...SOUNDS.map(({ strength: _s, ...v }) => v)];
const STRENGTH = new Map(SOUNDS.map((s) => [s.name, s.strength]));
/** how strongly a pause holds the closed rest pose (fitted: weakly, so the mouth opens early and closes late around speech) */
const REST_STRENGTH = REACH.restStrength;

const DIPHTHONGS = new Set(SOUNDS.filter((s) => s.name.endsWith('a')).map((s) => s.name.slice(0, -1)));
/** Lip sounds whose closure must not be scaled by the articulation size. */
const CLOSURES = new Set(['P', 'B', 'M', 'F', 'V', 'rest']);
/** Names of the older hand-set table -> ARPAbet, for phoneme mode and for words spelled by rule. */
const ALIAS: Record<string, string> = { A: 'AE', E: 'EH', I: 'IH', O: 'OW', U: 'UW' };

export interface Sound { name: string; stress: boolean }

/** word -> ARPAbet with stress digits, from the packed dictionary (tools/pack-cmudict.mjs) */
export type Dictionary = Map<string, string>;
export function parseDictionary(text: string): Dictionary {
  const [head, ...lines] = text.split('\n');
  const symbols = head.split(' ');
  const dict: Dictionary = new Map();
  for (const l of lines) {
    const i = l.indexOf(' ');
    if (i > 0) dict.set(l.slice(0, i), [...l.slice(i + 1)].map((c) => symbols[c.charCodeAt(0) - 35]).join(' '));
  }
  return dict;
}

/** Function words are spoken without stress in running speech (same list as the fit). */
const UNSTRESSED = new Set("a an the to of and or in on at it is was be been you your he she they we i me my his her their them us our that this for from with as are would could should have has had do does did can will if when than then em i'd it's i'm by".split(' '));

/** Pronunciation of one word, or undefined when the dictionary has neither it nor its stem. */
export function pronounce(word: string, dict: Dictionary): Sound[] | undefined {
  let p = dict.get(word);
  if (!p && /'s$/.test(word)) { const stem = dict.get(word.slice(0, -2)); if (stem) p = `${stem} ${/(S|Z|SH|ZH|CH|JH)$/.test(stem) ? 'IH0 Z' : /[PTKF]$|TH$/.test(stem) ? 'S' : 'Z'}`; }
  if (!p) return undefined;
  return p.split(' ').map((s) => ({ name: s.replace(/\d/, ''), stress: s.endsWith('1') && !UNSTRESSED.has(word) }));
}

/** Text -> sounds. Phoneme mode takes names (ARPAbet, the older table's names, or rows added by the user). Words missing from the dictionary fall back to the spelling rules and are listed in `guessed`. */
export function textToSounds(text: string, table: Viseme[], phonemeMode: boolean, dict: Dictionary): { sounds: Sound[]; guessed: string[] } {
  const names = new Map(table.map((v) => [v.name.toLowerCase(), v.name]));
  for (const d of DIPHTHONGS) if (names.has(`${d}a`.toLowerCase())) names.set(d.toLowerCase(), d);
  const resolve = (t: string) => names.get(t.toLowerCase()) ?? names.get(ALIAS[t.toUpperCase()]?.toLowerCase());
  if (phonemeMode) {
    const sounds = text.split(/[\s,;-]+/).filter(Boolean).map((t) => {
      const name = resolve(t.replace(/\d$/, ''));
      if (!name) throw new Error(`unknown phoneme "${t}" (not in the table)`);
      return { name, stress: !t.endsWith('0') };
    });
    return { sounds, guessed: [] };
  }
  const guessed: string[] = [];
  const sounds = text.toLowerCase().replace(/[‘’]/g, "'").split(/[^a-z']+/).map((w) => w.replace(/^'+(?!em$)|'+$/g, '')).filter(Boolean).flatMap((w) => {
    const p = pronounce(w, dict);
    if (p) return p;
    guessed.push(w);
    return textToVisemes(w, DEFAULT_VISEMES, false).map((n) => ({ name: resolve(n) ?? 'AH', stress: true }));
  });
  return { sounds, guessed };
}

/**
 * Lip closures side by side (M then P or B) are made once: lips shut 90 ms (median of 25 recorded M-P pairs), a single
 * M, P or B 75-80 ms. Length of [the first, the last] against its length alone; tuned on the simulated face (decision log 48).
 */
const JOINED_CLOSURE = [0.6, 0.8];

/** a T, D, S or Z between a P, B or M and the pause lasts this long (s; median of 14 recorded ones) */
const AFTER_LIPS = 0.16;

/** Durations measured on the same recordings: per sound and stress, the last two sounds of the phrase longer. even = every sound the mean length. */
export function speechTimeline(sounds: Sound[], table: Viseme[], rate = 1, even = false): TimelineItem[] {
  const kind = new Map(table.map((v) => [v.name, v.kind]));
  const vowel = (n: string) => DIPHTHONGS.has(n) || kind.get(n) === 'v';
  const items = sounds.flatMap(({ name, stress }, i) => {
    const ms = SOUND_MS[name] ?? (vowel(name) ? [70, 100] : [80]);
    let d = (even ? 85 : (stress ? ms[1] : undefined) ?? ms[0]) / 1e3 / rate;
    // "trampoline": M and P are one closure, not two in a row
    const lip = (k: number) => /^[PBM]$/.test(sounds[k]?.name), first = lip(i) && lip(i + 1), joined = lip(i) && lip(i - 1);
    if (!even && (first || (joined && i < sounds.length - 1))) d *= JOINED_CLOSURE[first ? 0 : 1];
    else if (!even && i >= sounds.length - 2) d *= FINAL_LENGTHENING[vowel(name) ? 1 : 0];
    // the vowel before the joined closure keeps the time that closure gives up, else it is pulled shut early
    if (!even && vowel(name) && lip(i + 1) && lip(i + 2)) d += ((SOUND_MS[sounds[i + 1].name][0] / 1e3) * (1 - JOINED_CLOSURE[0])) / rate;
    // a P or B that ends the phrase lets go of the lips again (measured: they part by 2-3 mm); elsewhere the next sound opens them
    if (/^[PB]$/.test(name) && i === sounds.length - 1 && kind.has('PR')) return [{ name, duration: d / 2 }, { name: 'PR', duration: d / 2 }];
    // the lips let go within the P, whatever comes next
    if (!even && joined && !first && i < sounds.length - 1 && sounds.slice(i + 1).some((x) => vowel(x.name)) && kind.has('PR')) return [{ name, duration: d / 2 }, { name: 'PR', duration: d / 2 }];
    // "jumped", "stops", "seemed": no vowel follows to open the lips, yet people part them by 3.3 mm during the T, D, S or Z (decision log 48)
    if (/^[PBM]$/.test(sounds[i - 1]?.name) && /^(T|D|S|Z|TH)$/.test(name) && !sounds.slice(i + 1).some((x) => vowel(x.name)) && kind.has('PR')) {
      if (!even) d = Math.max(d, AFTER_LIPS / rate);
      return [{ name: 'PR', duration: d / 2 }, { name, duration: d / 2 }];
    }
    return DIPHTHONGS.has(name) ? [{ name: `${name}a`, duration: d / 2 }, { name: `${name}b`, duration: d / 2 }] : [{ name, duration: d }];
  });
  return [{ name: 'rest', duration: 0.3 }, ...items, { name: 'rest', duration: 0.35 }];
}

/** What the timeline shows for an item. PR is not a sound: it is the lips parting again after a P, B or M. */
export function timelineLabel(items: TimelineItem[], i: number): string {
  if (items[i].name !== 'PR') return items[i].name;
  const lip = items.slice(0, i).reverse().find((it) => /^[PBM]$/.test(it.name))?.name;
  return lip ? `${lip} opens` : 'lips open';
}

/** One sound of a phrase as the worker needs it: muscle-space pose, time slot and weights; quick = short lip reach towards the sound before / after. */
export interface SpeechSegment { start: number; end: number; pose: Pose; strength: number[]; quick?: [boolean, boolean] }

/**
 * Default articulation size. The simulated tissue follows its targets a little short, so at 1 the mouth opens
 * 0.82 times as far as the recorded speakers' (31 sentences, decision log 43).
 */
export const SPEECH_SIZE = 1.1;

/**
 * "pup", "bob", "mum": P, B and M hold the lips far more strongly than a vowel does, and with one on each side their
 * reaches meet in the middle, so the lips stayed almost shut through the vowel. Recorded speakers open as far there as in
 * other words. Reach of the lip heights inside such a syllable, as a share of the usual (decision log 52).
 */
const QUICK = 0.5;

/** [reach towards the sound before, towards the sound after] is shortened, for the P/B/M - vowel - P/B/M (- release) items */
function betweenClosures(items: TimelineItem[], byName: Map<string, Viseme>): ([boolean, boolean] | undefined)[] {
  const out: ([boolean, boolean] | undefined)[] = items.map(() => undefined);
  const vowel = (k: number) => items[k]?.name !== 'rest' && byName.get(items[k]?.name)?.kind === 'v', closure = (k: number) => /^[PBM]$/.test(items[k]?.name);
  const mark = (k: number, before: boolean, after: boolean) => { out[k] = [before || !!out[k]?.[0], after || !!out[k]?.[1]]; };
  for (let a = 0; a < items.length; a++) {
    if (!closure(a) && !(items[a].name === 'PR' && closure(a - 1))) continue;
    let b = a + 1;
    while (vowel(b)) b++; // both halves of a diphthong
    if (b === a + 1 || !closure(b)) continue;
    mark(a, false, true);
    for (let k = a + 1; k < b; k++) mark(k, true, true);
    mark(b, true, false);
    if (items[b + 1]?.name === 'PR') { mark(b, true, true); mark(b + 1, true, false); }
  }
  return out;
}

/** size scales every pose's distance from rest, except where the lips must meet; lips = lip strength (SPEECH_LIPS). */
export function speechSegments(items: TimelineItem[], table: Viseme[], sideOf: (id: number) => number, size = SPEECH_SIZE, lips = SPEECH_LIPS): SpeechSegment[] {
  const byName = new Map(table.map((v) => [v.name, v]));
  const restPose = visemePose(byName.get('rest') ?? DEFAULT_VISEMES[0], sideOf);
  const cache = new Map<string, Pose>();
  const middle = averagePose(SOUNDS.filter((x) => byName.has(x.name)).map((x) => visemePose(byName.get(x.name)!, sideOf)));
  const quick = betweenClosures(items, byName);
  let t = 0;
  return items.map((it, k) => {
    const v = byName.get(it.name);
    if (!cache.has(it.name)) {
      const p = v && v.name !== 'rest' ? visemePose(v, sideOf) : restPose;
      let q = lips && v && v.name !== 'rest' ? standOut(middle, p, lips, CLOSURES.has(it.name) || it.name === 'PR') : p;
      if (ROUNDING[it.name]) q = pucker(q, visemePose(PUCKER, sideOf), restPose, ROUNDING[it.name]);
      if (getDrive() === 'muscles' && /^[PBM]$/.test(it.name)) q = press(q);
      cache.set(it.name, size === 1 || CLOSURES.has(it.name) ? q : scaleFrom(restPose, q, size));
    }
    const seg: SpeechSegment = { start: t, end: t + it.duration, pose: cache.get(it.name)!, strength: it.name === 'rest' ? REST_STRENGTH : STRENGTH.get(it.name) ?? [0, 0, 0, 0, 0, 0] };
    if (quick[k]) seg.quick = quick[k];
    t += it.duration;
    return seg;
  });
}

/**
 * Muscles-only face: P, B and M aim this much (m, each lip) past lips that touch. Blended with their neighbours the measured
 * shapes leave 1-1.5 mm open; the spring-driven poses had the same margin in their fitted targets (decision log 51).
 */
const PRESS = 1.5e-3;
function press(p: Pose): Pose {
  const by = (id: number) => (LIP_UPPER.includes(id) ? -PRESS : LIP_LOWER.includes(id) ? PRESS : 0);
  return { ...p, landmarks: Object.fromEntries(LIP_LANDMARKS.map((id) => { const d = p.landmarks[id]; return [id, [d[0], d[1] + by(id), d[2]] as [number, number, number]]; })) };
}

/**
 * Lip shapes are averages over 13 people, blended with their neighbours and followed a little short by the
 * tissue; each step pulls every sound towards the same middling mouth. These factors on the distance from the
 * average sound give the simulated lips the recorded speakers' range again (decision log 48):
 * sideways, forward, upper lip up/down, lower lip up/down, muscle activation. The jaw is not touched.
 */
const LIP_GAIN = { width: 4, forward: 3, upper: 1.8, lower: 1.5, muscles: 2 };
/** lip strength: 0 = the averaged shapes as they are, 1 = LIP_GAIN; optional, off by default */
export const SPEECH_LIPS = 0;

/**
 * Lip rounding added to the averaged shapes: share of the hand-set U's way from rest, sideways and forward only.
 * The recorded readers barely round (UW: corners 1 mm in at the median, 4 mm in one of ten), which reads as no
 * rounding at all; ASSUMPTION: aim past the clearest tenth of them (decision log 48).
 */
const ROUNDING: Record<string, number> = { UW: 0.75, UH: 0.45, OWa: 0.3, OWb: 0.6, OYa: 0.35, AO: 0.3, AWb: 0.35, W: 0.5 };
const PUCKER = DEFAULT_VISEMES.find((v) => v.name === 'U')!;

function pucker(p: Pose, u: Pose, rest: Pose, k: number): Pose {
  const landmarks = Object.fromEntries(LIP_LANDMARKS.map((id) => {
    const a = p.landmarks[id], b = u.landmarks[id], r = rest.landmarks[id];
    return [id, [a[0] + k * (b[0] - r[0]), a[1], a[2] + k * (b[2] - r[2])] as [number, number, number]];
  }));
  const muscles = Object.fromEntries(Object.keys({ ...p.muscles, ...u.muscles }).map((n) => [n, Math.min(1, Math.max(0, (p.muscles?.[n] ?? 0) + k * ((u.muscles?.[n] ?? 0) - (rest.muscles?.[n] ?? 0))))]));
  return { jaw: p.jaw, landmarks, muscles };
}

function averagePose(ps: Pose[]): Pose {
  const avg = (f: (p: Pose) => number) => ps.reduce((a, p) => a + f(p), 0) / ps.length;
  const names = new Set(ps.flatMap((p) => Object.keys(p.muscles ?? {})));
  return {
    jaw: avg((p) => p.jaw),
    landmarks: Object.fromEntries(LIP_LANDMARKS.map((id) => [id, [0, 1, 2].map((c) => avg((p) => p.landmarks[id][c])) as [number, number, number]])),
    muscles: Object.fromEntries([...names].map((m) => [m, avg((p) => p.muscles?.[m] ?? 0)])),
  };
}

/** move a sound's lips away from the average sound; closed: keep the height of lips that must meet (P, B, M, F, V) */
function standOut(mid: Pose, p: Pose, e: number, closed: boolean): Pose {
  const out = (a: number, b: number, k: number) => a + (1 + (k - 1) * e) * (b - a), G = LIP_GAIN;
  const landmarks = Object.fromEntries(LIP_LANDMARKS.map((id) => {
    const a = mid.landmarks[id], b = p.landmarks[id];
    return [id, [out(a[0], b[0], G.width), !closed && LIP_UPPER.includes(id) ? out(a[1], b[1], G.upper) : !closed && LIP_LOWER.includes(id) ? out(a[1], b[1], G.lower) : b[1], out(a[2], b[2], G.forward)] as [number, number, number]];
  }));
  const muscles = Object.fromEntries(Object.keys({ ...mid.muscles, ...p.muscles }).map((n) => [n, Math.min(1, Math.max(0, out(mid.muscles?.[n] ?? 0, p.muscles?.[n] ?? 0, G.muscles)))]));
  return { jaw: p.jaw, landmarks, muscles };
}

function scaleFrom(a: Pose, b: Pose, k: number): Pose {
  const muscles: Record<string, number> = {};
  for (const m of new Set([...Object.keys(a.muscles ?? {}), ...Object.keys(b.muscles ?? {})])) muscles[m] = Math.min(1, Math.max(0, (a.muscles?.[m] ?? 0) + k * ((b.muscles?.[m] ?? 0) - (a.muscles?.[m] ?? 0))));
  const landmarks = Object.fromEntries(LIP_LANDMARKS.map((id) => [id, [0, 1, 2].map((c) => a.landmarks[id][c] + k * (b.landmarks[id][c] - a.landmarks[id][c])) as [number, number, number]]));
  return { jaw: a.jaw + k * (b.jaw - a.jaw), landmarks, muscles };
}

/**
 * How the lower-lip landmarks ride on the jaw (m per rad, y and z): the hinge carries them, and
 * their pose offsets are relative to that. Used when lips and jaw are blended with different
 * weights, so the lip still arrives where its own blend wants it. Checked against FaceSim.carrier in test/speech.test.ts.
 */
export const JAW_CARRY: Record<number, [number, number]> = {
  14: [-0.0923, -0.0498], 17: [-0.0932, -0.0581], 91: [-0.0863, -0.0524], 321: [-0.0863, -0.0524], 178: [-0.0895, -0.0489], 402: [-0.0895, -0.0489],
};

/** Pose over time: weighted mean of all sounds, per channel. Weight = exp(strength - (time outside the slot's core / reach)^1.5). stretch scales the reach with the speaking rate. */
export function coarticulate(segs: SpeechSegment[], stretch = 1): (t: number) => Pose {
  const n = segs.length, names = [...new Set(segs.flatMap((s) => Object.keys(s.pose.muscles ?? {})))];
  const w = SPEECH_CHANNELS.map(() => new Float64Array(n));
  return (t) => {
    for (let c = 0; c < 6; c++) {
      let max = -Infinity, sum = 0;
      segs.forEach((s, i) => {
        const dt = t - (s.start + s.end) / 2 - REACH.shift[c] * stretch, h = ((s.end - s.start) / 2) * REACH.flat;
        // the pauses at both ends go on for ever
        const early = i === 0 ? 0 : Math.max(0, -dt - h) / (REACH.before[c] * stretch * (c < 2 && s.quick?.[0] ? QUICK : 1)), late = i === n - 1 ? 0 : Math.max(0, dt - h) / (REACH.after[c] * stretch * (c < 2 && s.quick?.[1] ? QUICK : 1));
        w[c][i] = s.strength[c] - early ** 1.5 - late ** 1.5;
        max = Math.max(max, w[c][i]);
      });
      for (let i = 0; i < n; i++) sum += w[c][i] = Math.exp(w[c][i] - max);
      for (let i = 0; i < n; i++) w[c][i] /= sum;
    }
    const mean = (f: (p: Pose) => number, ...ch: number[]) => {
      let a = 0;
      for (let i = 0; i < n; i++) { let q = 0; for (const c of ch) q += w[c][i]; a += (q / ch.length) * f(segs[i].pose); }
      return a;
    };
    const jaw = mean((p) => p.jaw, 5), landmarks: Pose['landmarks'] = {};
    for (const id of LIP_CORNERS) landmarks[id] = [mean((p) => p.landmarks[id][0], 2), mean((p) => p.landmarks[id][1], 0, 1), mean((p) => p.landmarks[id][2], 3, 4)];
    for (const id of LIP_UPPER) landmarks[id] = [mean((p) => p.landmarks[id][0], 2), mean((p) => p.landmarks[id][1], 0), mean((p) => p.landmarks[id][2], 3)];
    // jaw angle the lip's own blend assumed, minus the jaw's actual angle: the lip makes up the difference
    const dy = mean((p) => p.jaw, 1) - jaw, dz = mean((p) => p.jaw, 4) - jaw;
    for (const id of LIP_LOWER) {
      const g = (getDrive() === 'springs' && GAINS[id]) || [1, 1, 1];
      landmarks[id] = [mean((p) => p.landmarks[id][0], 2), mean((p) => p.landmarks[id][1], 1) + g[1] * JAW_CARRY[id][0] * dy, mean((p) => p.landmarks[id][2], 4) + g[2] * JAW_CARRY[id][1] * dz];
    }
    return { jaw, landmarks, muscles: Object.fromEntries(names.map((m) => [m, mean((p) => p.muscles?.[m] ?? 0, 0, 1, 2, 3, 4)])) };
  };
}
