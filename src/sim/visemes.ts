// Phoneme (viseme) table, word -> phoneme sequence, and timeline evaluation.
//
// A viseme is the visible mouth shape of a phoneme. Each one is described by five
// numbers that map onto the lip landmarks and the jaw, i.e. the controls the lab
// rig uses to set a target pose (landmarks around the lips + jaw angle):
//   jaw      jaw opening (degrees)
//   spread   mouth corners outward (+) or inward (-), mm per side
//   protrude lips forward (+z), mm
//   close    upper and lower lip moved toward each other, mm in total
//   tuck     lower lip raised and pulled back under the upper teeth (F, V), mm
// The default values are ASSUMPTIONS (rough visual estimates in the spirit of the
// Preston Blair / MPEG-4 viseme groups), meant to be edited and calibrated against
// the lab's recordings, not measured data. The DIRECTION of each landmark's motion
// for jaw, spread and protrude comes from the Face Cap ARKit shapes (section 26).

import { minJerk, type Pose } from './faceSim';
import { applyGains, muscleTargets } from './muscleTargets';
import { arkitPose, shapeAt, JAW_OPEN_DEG, type Weights } from './arkit';

export interface Viseme {
  name: string;
  jaw: number;
  spread: number;
  protrude: number;
  close: number;
  tuck: number;
  /** upper lip raised (mm), as in SH and S; absent = 0 (decision log 43) */
  lift?: number;
  /** 'v' vowel (longer), 'c' consonant */
  kind: 'v' | 'c';
}

export const VISEME_PARAMS = ['jaw', 'spread', 'protrude', 'close', 'tuck'] as const;

/**
 * Lip closing (mm, upper + lower together) that shuts the mouth at rest. The MediaPipe
 * canonical face has its lips 5.5 mm apart (ids 13/14); john wants the neutral face
 * closed (Dec 10), so rest, AU 0 and every lab AU that does not part the lips carry this
 * closing (decision log 27). Same as M, which closes to 0.4 mm (lips meet; contact keeps them apart).
 */
export const REST_CLOSE_MM = 6;

export const DEFAULT_VISEMES: Viseme[] = [
  { name: 'rest', jaw: 0, spread: 0, protrude: 0, close: REST_CLOSE_MM, tuck: 0, kind: 'c' }, // Dec 10: lips closed at rest (john)
  { name: 'A', jaw: 12, spread: 1, protrude: 0, close: 0, tuck: 0, kind: 'v' },
  { name: 'E', jaw: 6, spread: 4, protrude: 0, close: 0, tuck: 0, kind: 'v' },
  { name: 'I', jaw: 4, spread: 5, protrude: 0, close: 0, tuck: 0, kind: 'v' },
  { name: 'O', jaw: 3, spread: -7, protrude: 5, close: 3, tuck: 0, kind: 'v' }, // Dec 9: much more closed (john)
  { name: 'U', jaw: 2, spread: -7, protrude: 6, close: 2, tuck: 0, kind: 'v' },
  { name: 'M', jaw: 0, spread: 0, protrude: 0, close: 6, tuck: 0, kind: 'c' }, // also B, P
  { name: 'F', jaw: 2, spread: 1, protrude: 0, close: 0, tuck: 4, kind: 'c' }, // also V
  { name: 'TH', jaw: 4, spread: 1, protrude: 0, close: 0, tuck: 0, kind: 'c' },
  { name: 'T', jaw: 4, spread: 1, protrude: 0, close: 1, tuck: 0, kind: 'c' }, // also D, N
  { name: 'L', jaw: 6, spread: 1, protrude: 0, close: 0, tuck: 0, kind: 'c' },
  { name: 'S', jaw: 2, spread: 3, protrude: 0, close: 2, tuck: 0, kind: 'c' }, // also Z
  { name: 'SH', jaw: 3, spread: -3, protrude: 4, close: 1, tuck: 0, kind: 'c' }, // also CH, J
  { name: 'R', jaw: 4, spread: -3, protrude: 2, close: 0, tuck: 0, kind: 'c' },
  { name: 'W', jaw: 0, spread: -8, protrude: 6, close: 5, tuck: 0, kind: 'c' }, // Dec 9: nearly closed (john)
  { name: 'K', jaw: 3, spread: 1, protrude: 0, close: 1, tuck: 0, kind: 'c' }, // also G, NG; Dec 28: closes more (john, decision log 41)
  { name: 'Y', jaw: 3, spread: 4, protrude: 0, close: 0, tuck: 0, kind: 'c' },
  // The lab's phoneme poses (ARPAbet names, lab paper Table 1); start as copies of
  // the matching rows above so they can be tuned separately.
  { name: 'N', jaw: 4, spread: 1, protrude: 0, close: 1, tuck: 0, kind: 'c' },
  { name: 'AA', jaw: 12, spread: 1, protrude: 0, close: 0, tuck: 0, kind: 'v' },
  { name: 'AH', jaw: 9, spread: 1, protrude: 0, close: 0, tuck: 0, kind: 'v' }, // short u of "jump": open, lips not rounded (john, Dec 28; decision log 42)
  { name: 'EH', jaw: 6, spread: 4, protrude: 0, close: 0, tuck: 0, kind: 'v' },
  { name: 'IY', jaw: 4, spread: 5, protrude: 0, close: 0, tuck: 0, kind: 'v' },
  { name: 'UW', jaw: 2, spread: -7, protrude: 6, close: 2, tuck: 0, kind: 'v' },
  { name: 'V', jaw: 2, spread: 1, protrude: 0, close: 0, tuck: 4, kind: 'c' },
];

/** Letters and digraphs -> viseme names (English spelling; a rough grapheme rule set). */
export const GRAPHEMES: Record<string, string[]> = {
  th: ['TH'], sh: ['SH'], ch: ['SH'], ph: ['F'], wh: ['W'], ng: ['K'], qu: ['K', 'W'], ck: ['K'],
  oo: ['U'], ee: ['E'], ea: ['E'], ou: ['O', 'U'], ow: ['O', 'U'], oa: ['O'], ai: ['E'], ay: ['E'],
  a: ['A'], e: ['E'], i: ['I'], o: ['O'], u: ['U'],
  b: ['M'], p: ['M'], m: ['M'], f: ['F'], v: ['F'],
  t: ['T'], d: ['T'], n: ['T'], l: ['L'], s: ['S'], z: ['S'], c: ['K'], k: ['K'], g: ['K'], q: ['K'], x: ['K', 'S'],
  ɑ: ['AA'], // short o, see SHORT_O
  ʌ: ['AH'], // short u, see SHORT_U
  j: ['SH'], r: ['R'], w: ['W'], y: ['Y'],
  // H is breath, not a mouth shape: the lips already take the next sound's shape while it
  // is voiced, so it adds no pose of its own ("have a vote" -> A V A V O T; john, Dec 10)
  h: [],
};

/**
 * Spelled 'o' in a closed syllable is the open vowel of "frog", "hot", "bottle" (AA), not the rounded O of
 * "vote" or "go": o + consonant + (another consonant or the word's end), except -old/-olt/-olk, -oll, -ost,
 * -oth and before r, w, h. Against CMUdict: right for 74% of stressed single-letter o's, 38% without (section 40).
 */
const SHORT_O = /o(?!l[dtk]|lls?$|sts?$|th$)(?=[^aeiouywrh](?:[^aeiouy]|$))/g;

/**
 * Spelled 'u' in a closed syllable is the open, unrounded vowel of "jump", "but", "butter" (AH), not the rounded U
 * of "blue" or "tune". Exceptions that keep U: pull/full/bull, push/bush, put, truth. Counts in section 42.
 */
const SHORT_U = /(?<![pbf])u(?!th$)(?=[^aeiouywrh](?:[^aeiouy]|$))|(?<=[pbf])u(?!ll|sh)(?<!^pu(?=t(?:s|ting)?$))(?=[^aeiouywrh](?:[^aeiouy]|$))/g;

/** Lip landmarks driven by visemes (MediaPipe ids). Always all present, so the attachment set never changes during playback. */
// 81/311 and 178/402 (inner lip, ~11 mm from the midline) were added in decision log 30:
// without them the springs held the lip there only half as firmly as at the midline
// (137 vs 270 N/m on the lower lip), the weak spots where a lip caught on the teeth stayed.
export const LIP_UPPER = [0, 13, 40, 270, 81, 311];
export const LIP_LOWER = [14, 17, 91, 321, 178, 402];
export const LIP_CORNERS = [61, 291];
export const LIP_LANDMARKS = [...LIP_CORNERS, ...LIP_UPPER, ...LIP_LOWER];

/**
 * Skin pose of a viseme (where the skin at each lip landmark should go).
 * sideOf(id) = sign of the landmark's rest x (-1 for the subject's right corner 61, +1 for 291).
 */
export function visemeSkinPose(v: Viseme, sideOf: (id: number) => number): Pose {
  const mm = 1e-3;
  // Jaw, spread and protrusion move the lips along Face Cap ARKit shapes (section 26):
  // jaw -> jawOpen (lip motion relative to the jaw), spread -> half mouthStretch + half
  // mouthSmile, protrude -> mouthPucker, each scaled so the parameter keeps its meaning
  // in mm (spread = corner motion per side, protrude = lip midline forward).
  const k = spreadScale(sideOf), w: Weights = {};
  if (v.jaw) w.jawOpen = v.jaw / JAW_OPEN_DEG;
  if (v.spread > 0) { const s = v.spread / k.spread; w.mouthStretch_L = s; w.mouthStretch_R = s; w.mouthSmile_L = s; w.mouthSmile_R = s; }
  if (v.protrude > 0) w.mouthPucker = v.protrude / k.protrude;
  const p = arkitPose(w, LIP_LANDMARKS);
  const lm = p.landmarks;
  // corner narrowing beyond what the pucker gives, and lip closing / tucking: geometric
  const narrow = Math.max(0, -v.spread - (w.mouthPucker ?? 0) * k.narrow);
  for (const id of LIP_CORNERS) lm[id][0] -= sideOf(id) * narrow * mm;
  for (const id of LIP_UPPER) lm[id][1] += ((v.lift ?? 0) - 0.5 * v.close) * mm;
  for (const id of LIP_LOWER) { lm[id][1] += (0.5 * v.close + 0.5 * v.tuck) * mm; lm[id][2] -= v.tuck * mm; }
  return { jaw: (v.jaw * Math.PI) / 180, landmarks: lm, muscles: {} };
}

/** mm per unit weight: corner lateral motion of (stretch + smile), midline forward and corner inward motion of mouthPucker. */
function spreadScale(sideOf: (id: number) => number) {
  const lat = (n: string, id: number) => sideOf(id) * shapeAt(n, id, 0);
  const side = (id: number, s: 'L' | 'R') => lat(`mouthStretch_${s}`, id) + lat(`mouthSmile_${s}`, id);
  const L = LIP_CORNERS.map((id) => side(id, sideOf(id) > 0 ? 'L' : 'R'));
  return {
    spread: (L[0] + L[1]) / 2,
    protrude: (shapeAt('mouthPucker', 13, 2) + shapeAt('mouthPucker', 14, 2)) / 2,
    narrow: -(lat('mouthPucker', LIP_CORNERS[0]) + lat('mouthPucker', LIP_CORNERS[1])) / 2,
  };
}

/**
 * Target pose of a viseme for the muscle landmarks (fitted so the skin reaches visemeSkinPose; section 20).
 * jaw (deg) replaces the table's jaw opening. The fits exist only at the table's opening, so the fitted
 * offsets and activations are kept and only the change in skin offsets goes through the gains (section 40).
 */
export function visemePose(v: Viseme, sideOf: (id: number) => number, jaw = v.jaw): Pose {
  const p = muscleTargets(visemeSkinPose(v, sideOf));
  if (jaw === v.jaw) return p;
  const from = applyGains(visemeSkinPose(v, sideOf)), to = applyGains(visemeSkinPose({ ...v, jaw }, sideOf));
  const landmarks: Pose['landmarks'] = {};
  for (const id of LIP_LANDMARKS) landmarks[id] = [0, 1, 2].map((c) => p.landmarks[id][c] + to.landmarks[id][c] - from.landmarks[id][c]) as [number, number, number];
  return { ...p, jaw: to.jaw, landmarks };
}

/** Consonants made with the tongue while the jaw is free: it stays part-way toward the neighbouring vowels. */
const JAW_FOLLOWERS = new Set(['L', 'R', 'N', 'TH']);
/** The other tabled consonants need their own nearly closed jaw or lips (S, SH, T, K/G, F/V, M/B/P, W, Y). */
const JAW_CLOSERS = new Set(['S', 'SH', 'T', 'K', 'F', 'V', 'M', 'W', 'Y']);
/** Close vowels glide into a following vowel as a new syllable ("piano", "dual"), so they do not bound it. */
const CLOSE_VOWELS = new Set(['I', 'IY', 'U', 'UW']);
/** How far a follower's jaw moves from its own opening toward the vowels' (ASSUMPTION: 0 = none, 1 = all the way). */
export const JAW_FOLLOW = 0.5;

/**
 * Jaw opening (deg) of every sound in a sequence: one opening per syllable, set by its vowel (section 40).
 * 1. A vowel directly after another vowel opens no further than it (E A = one held opening), unless the
 *    first is a close vowel. After a consonant a vowel always takes its own opening ("frog": R -> O opens).
 * 2. A consonant opens no further than the vowels around it (mean of the nearest vowel on each side).
 * 3. L, R, N and TH also stay part-way open next to a more open vowel.
 * Rest and phonemes added by the user keep their own value as consonants.
 */
export function syllableJaw(names: string[], table: Viseme[]): number[] {
  const byName = new Map(table.map((v) => [v.name, v]));
  const vs = names.map((n) => byName.get(n));
  const jaw = vs.map((v) => v?.jaw ?? 0);
  const isVowel = (i: number) => vs[i]?.kind === 'v';
  for (let i = 1; i < vs.length; i++)
    if (isVowel(i) && isVowel(i - 1) && !CLOSE_VOWELS.has(names[i - 1])) jaw[i] = Math.min(jaw[i], jaw[i - 1]);
  const nearestVowel = (i: number, step: number) => {
    for (let j = i + step; j >= 0 && j < vs.length && names[j] !== 'rest'; j += step) if (isVowel(j)) return [jaw[j]];
    return [];
  };
  return jaw.map((own, i) => {
    const follows = JAW_FOLLOWERS.has(names[i]);
    if (isVowel(i) || !(follows || JAW_CLOSERS.has(names[i]))) return own;
    const near = [...nearestVowel(i, -1), ...nearestVowel(i, 1)];
    if (!near.length) return own;
    const vowels = near.reduce((a, b) => a + b, 0) / near.length;
    return vowels > own ? own + (follows ? JAW_FOLLOW : 0) * (vowels - own) : vowels;
  });
}

/**
 * Text -> viseme names. Phoneme mode: space/comma/dash separated names from the
 * table (case-insensitive). Word mode: greedy longest grapheme match per word,
 * repeated letters merged, words run together (no rest between them); h is silent.
 */
export function textToVisemes(text: string, table: Viseme[], phonemeMode: boolean): string[] {
  const names = new Map(table.map((v) => [v.name.toLowerCase(), v.name]));
  if (phonemeMode) {
    return text.split(/[\s,;-]+/).filter(Boolean).map((t) => {
      const n = names.get(t.toLowerCase());
      if (!n) throw new Error(`unknown phoneme "${t}" (not in the table)`);
      return n;
    });
  }
  const out: string[] = [];
  const words = text.toLowerCase().split(/[^a-z']+/).filter(Boolean);
  // words run together as they are spoken in one breath: no pause or rest pose between them
  words.forEach((w) => {
    w = w.replace(/'/g, '').replace(/ue$/, 'u'); // the e of "blue", "true" is silent
    // marked before doubled letters are merged; the o of a digraph (oo, ou, ao, eo...) is not a short o
    if (names.has('aa')) w = w.replace(SHORT_O, (o, at: number) => ('aeiou'.includes(w[at - 1] ?? '-') ? o : 'ɑ'));
    if (names.has('ah')) w = w.replace(SHORT_U, (u, at: number) => ('aeiou'.includes(w[at - 1] ?? '-') ? u : 'ʌ'));
    w = w.replace(/(.)\1+/g, '$1');
    let i = 0;
    while (i < w.length) {
      const g = GRAPHEMES[w.slice(i, i + 2)] ? w.slice(i, i + 2) : w[i];
      for (const v of GRAPHEMES[g] ?? []) if (names.has(v.toLowerCase()) && out[out.length - 1] !== v) out.push(names.get(v.toLowerCase())!);
      i += g.length;
    }
    // a silent final 'e' after a consonant is not pronounced
    if (w.length > 3 && w.endsWith('e') && !'aeiouɑʌ'.includes(w[w.length - 2]) && out[out.length - 1] === names.get('e')) out.pop();
  });
  return out;
}

export interface TimelineItem {
  name: string;
  /** seconds */
  duration: number;
}

export interface TimelineKey {
  /** time (s) at which the pose is reached */
  t: number;
  pose: Pose;
  /** consonants except M/B/P: the smoothed motion still reaches this pose (the closure is what makes the sound visible) */
  reach?: boolean;
}

export const VOWEL_S = 0.16;
export const CONSONANT_S = 0.09;

/** even spacing: every phoneme gets the mean of the two (same total for a word with as many vowels as consonants) */
export const EVEN_S = (VOWEL_S + CONSONANT_S) / 2;

/**
 * Default durations; rate > 1 speaks faster. Rest pads at both ends. Vowels are held longer
 * than consonants by default, as in speech (ASSUMPTION: typical English values; consonant
 * closures are brief, vowels carry the syllable); even = every phoneme EVEN_S.
 */
export function makeTimeline(names: string[], table: Viseme[], rate = 1, even = false): TimelineItem[] {
  const byName = new Map(table.map((v) => [v.name, v]));
  const items = names.map((n) => ({ name: n, duration: (even ? EVEN_S : byName.get(n)?.kind === 'v' ? VOWEL_S : CONSONANT_S) / rate }));
  return [{ name: 'rest', duration: 0.2 }, ...items, { name: 'rest', duration: 0.3 }];
}

/** M/B/P press the lips together with margin: smoothed they still meet, forced they would be pushed through each other. */
const UNFORCED = new Set(['M', 'rest']);

/** Each item's pose is reached at the middle of its slot; neighbours blend with minimum jerk (coarticulation). jawRule: jaw opening from syllableJaw, else straight from the table. */
export function timelineKeys(items: TimelineItem[], table: Viseme[], sideOf: (id: number) => number, jawRule = true): TimelineKey[] {
  const byName = new Map(table.map((v) => [v.name, v]));
  const jaw = jawRule ? syllableJaw(items.map((it) => it.name), table) : undefined;
  let t = 0;
  return items.map((it, i) => {
    const v = byName.get(it.name) ?? byName.get('rest') ?? DEFAULT_VISEMES[0];
    const key = { t: t + it.duration / 2, pose: visemePose(v, sideOf, byName.has(it.name) ? jaw?.[i] : undefined), reach: v.kind === 'c' && !UNFORCED.has(v.name) };
    t += it.duration;
    return key;
  });
}

export function timelineLength(items: TimelineItem[]): number {
  return items.reduce((a, b) => a + b.duration, 0);
}

/** Default smoothing of the motion between phonemes: standard deviation (s) of the Gaussian (section 41). */
export const SPEECH_SMOOTH_S = 0.025;

/**
 * Pose over time through the keys without stopping at each one (section 41). Every channel (jaw, landmark axes,
 * activations) is a monotone cubic through its key values (Fritsch & Carlson 1980: it only turns where the keys
 * turn, no overshoot), smoothed with a Gaussian. Smoothing cuts the peaks a little: vowels are left so (undershoot
 * in running speech), keys marked `reach` are moved outward until the smoothed curve passes through them.
 */
export function smoothTimeline(keys: TimelineKey[], sigma = SPEECH_SMOOTH_S): (t: number) => Pose {
  const T = keys.map((k) => k.t), n = T.length;
  const ids = [...new Set(keys.flatMap((k) => Object.keys(k.pose.landmarks).map(Number)))];
  const mus = [...new Set(keys.flatMap((k) => Object.keys(k.pose.muscles ?? {})))];
  const values = keys.map(({ pose: p }) => [p.jaw, ...ids.flatMap((id) => p.landmarks[id] ?? [0, 0, 0]), ...mus.map((m) => p.muscles?.[m] ?? 0)]);
  const channels = values[0].map((_, c) => values.map((v) => v[c]));
  const slopes = (y: number[]) => y.map((_, i) => {
    if (i === 0 || i === n - 1) return 0;
    const h0 = T[i] - T[i - 1], h1 = T[i + 1] - T[i], d0 = (y[i] - y[i - 1]) / h0, d1 = (y[i + 1] - y[i]) / h1;
    return d0 * d1 > 0 ? (3 * (h0 + h1)) / ((2 * h1 + h0) / d0 + (h1 + 2 * h0) / d1) : 0;
  });
  const cubic = (y: number[], m: number[], t: number) => {
    if (t <= T[0]) return y[0];
    if (t >= T[n - 1]) return y[n - 1];
    let i = 1;
    while (t > T[i]) i++;
    const h = T[i] - T[i - 1], u = (t - T[i - 1]) / h, w = 1 - u;
    return w * w * (y[i - 1] * (1 + 2 * u) + h * m[i - 1] * u) + u * u * (y[i] * (3 - 2 * u) - h * m[i] * w);
  };
  // Gaussian, sampled every sigma / 2 out to 3 sigma
  const taps = sigma > 0 ? Array.from({ length: 13 }, (_, k) => (k - 6) / 2) : [0];
  const weights = taps.map((z) => Math.exp(-0.5 * z * z)), total = weights.reduce((a, b) => a + b, 0);
  const smooth = (y: number[], m: number[], t: number) => taps.reduce((a, z, k) => a + weights[k] * cubic(y, m, t + z * sigma), 0) / total;
  const curves = channels.map((y) => {
    const q = [...y];
    for (let it = 0; it < 6; it++) {
      const m = slopes(q), miss = keys.map((k, i) => (k.reach ? y[i] - smooth(q, m, T[i]) : 0));
      miss.forEach((d, i) => (q[i] += d));
    }
    const m = slopes(q);
    return (t: number) => smooth(q, m, t);
  });
  return (t) => {
    const v = curves.map((f) => f(t));
    return {
      jaw: v[0],
      landmarks: Object.fromEntries(ids.map((id, i) => [id, [v[1 + 3 * i], v[2 + 3 * i], v[3 + 3 * i]] as [number, number, number]])),
      muscles: Object.fromEntries(mus.map((m, i) => [m, Math.min(1, Math.max(0, v[1 + 3 * ids.length + i]))])),
    };
  };
}

/** Pose at time t with a stop at every key (min-jerk between keys): the motion before section 41, kept for comparison. */
export function poseAt(keys: TimelineKey[], t: number, lerp: (a: Pose, b: Pose, s: number) => Pose): Pose {
  if (t <= keys[0].t) return keys[0].pose;
  for (let i = 1; i < keys.length; i++)
    if (t <= keys[i].t) return lerp(keys[i - 1].pose, keys[i].pose, minJerk((t - keys[i - 1].t) / (keys[i].t - keys[i - 1].t)));
  return keys[keys.length - 1].pose;
}
