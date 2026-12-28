import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { FaceSim, lerpPose, type Pose } from '../src/sim/faceSim';
import { DEFAULT_VISEMES, LIP_LANDMARKS, makeTimeline, poseAt, smoothTimeline, syllableJaw, textToVisemes, timelineKeys, timelineLength, visemePose } from '../src/sim/visemes';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const sideOf = (id: number) => (id === 61 ? -1 : id === 291 ? 1 : 0);
const V = (n: string) => DEFAULT_VISEMES.find((v) => v.name === n)!;

describe('phonemes and timeline', () => {
  it('spells words into visemes', () => {
    expect(textToVisemes('vote', DEFAULT_VISEMES, false)).toEqual(['F', 'O', 'T']);
    expect(textToVisemes('the ship', DEFAULT_VISEMES, false)).toEqual(['TH', 'E', 'SH', 'I', 'M']);
    // H takes the next sound's shape; words run together (john, Dec 10)
    expect(textToVisemes('have a vote', DEFAULT_VISEMES, false)).toEqual(['A', 'F', 'A', 'F', 'O', 'T']);
    expect(textToVisemes('hi', DEFAULT_VISEMES, false)).toEqual(['I']);
    expect(textToVisemes('t a f', DEFAULT_VISEMES, true)).toEqual(['T', 'A', 'F']);
    expect(() => textToVisemes('T Q9', DEFAULT_VISEMES, true)).toThrow(/unknown phoneme/);
  });

  it('every viseme pose uses the same lip landmark set (no refactorisation during playback)', () => {
    for (const v of DEFAULT_VISEMES) expect(Object.keys(visemePose(v, sideOf).landmarks).map(Number).sort((a, b) => a - b)).toEqual([...LIP_LANDMARKS].sort((a, b) => a - b));
  });

  it('timeline keys sit at slot centres and poses blend continuously', () => {
    const items = makeTimeline(['M', 'A'], DEFAULT_VISEMES);
    expect(items.map((i) => i.name)).toEqual(['rest', 'M', 'A', 'rest']);
    const keys = timelineKeys(items, DEFAULT_VISEMES, sideOf);
    expect(keys[1].t).toBeCloseTo(0.2 + 0.045, 12);
    expect(poseAt(keys, keys[2].t, lerpPose).jaw).toBeCloseTo((12 * Math.PI) / 180, 12);
    const a = poseAt(keys, keys[2].t - 1e-4, lerpPose).jaw, b = poseAt(keys, keys[2].t + 1e-4, lerpPose).jaw;
    expect(Math.abs(a - b)).toBeLessThan(1e-4);
    expect(timelineLength(items)).toBeCloseTo(0.2 + 0.09 + 0.16 + 0.3, 12);
  });

  it('M closes the lips and A opens them on the simulated face (quasi-static)', () => {
    const sim = new FaceSim(obj, { h: Infinity, maxIters: 1500, gradTol: 1e-7 });
    const gap = () => (sim.x[13 * 3 + 1] - sim.x[14 * 3 + 1]) * 1e3; // upper minus lower inner lip, mm
    sim.step();
    const g0 = gap();
    sim.setPose(visemePose(V('M'), sideOf));
    sim.step();
    const gM = gap();
    sim.setPose(visemePose(V('A'), sideOf));
    sim.step();
    const gA = gap();
    expect(gM).toBeLessThan(g0 - 2);
    expect(gA).toBeGreaterThan(g0 + 5);
  }, 30000); // the fitted muscle targets (decision log 20) are larger, so the static solves take longer
});

describe('timeline spacing', () => {
  it('even spacing gives every phoneme the same length (john, Dec 13); default holds vowels longer', () => {
    const names = textToVisemes('ilofetik', DEFAULT_VISEMES, false);
    const even = makeTimeline(names, DEFAULT_VISEMES, 1, true).slice(1, -1).map((i) => i.duration);
    expect(new Set(even).size).toBe(1);
    const dflt = makeTimeline(names, DEFAULT_VISEMES).slice(1, -1).map((i) => i.duration);
    expect(new Set(dflt).size).toBe(2);
  });
});

describe('jaw opening per syllable (decision log 40)', () => {
  const jaw = (text: string, phonemes = false) => {
    const names = textToVisemes(text, DEFAULT_VISEMES, phonemes);
    return Object.fromEntries(syllableJaw(names, DEFAULT_VISEMES).map((j, i) => [`${i}${names[i]}`, j]));
  };
  it('health: one held opening, also when E and A are entered separately', () => {
    expect(jaw('health')).toEqual({ '0E': 6, '1L': 6, '2TH': 5 });
    expect(jaw('E A L TH', true)).toEqual({ '0E': 6, '1A': 6, '2L': 6, '3TH': 5 });
  });
  it('frog: the vowel opens further than the R before it', () => {
    expect(jaw('frog')).toEqual({ '0F': 2, '1R': 8, '2AA': 12, '3K': 3 });
  });
  it('a new syllable opens on its own; a close vowel does not bound the next one', () => {
    expect(jaw('I T A', true)['2A']).toBe(12);
    expect(jaw('piano')['2A']).toBe(12);
  });
  it('consonants never open further than the vowels around them; user phonemes keep their value', () => {
    expect(jaw('kick')).toEqual({ '0K': 3, '1I': 4, '2K': 3 });
    const table = [...DEFAULT_VISEMES, { ...V('K'), name: 'Q', jaw: 9 }];
    expect(syllableJaw(['I', 'Q', 'I'], table)).toEqual([4, 9, 4]);
    expect(syllableJaw(['A', 'rest', 'K', 'rest'], DEFAULT_VISEMES)).toEqual([12, 0, 3, 0]);
  });
  it('short o is the open vowel, long o stays rounded', () => {
    for (const w of ['frog', 'hot', 'stop', 'bottle', 'hopping']) expect(textToVisemes(w, DEFAULT_VISEMES, false), w).toContain('AA');
    for (const w of ['vote', 'go', 'cold', 'most', 'both', 'roll', 'boat', 'for', 'open', 'boot', 'out']) expect(textToVisemes(w, DEFAULT_VISEMES, false), w).not.toContain('AA');
  });
  it('short u is open and unrounded, long u stays rounded (decision log 42)', () => {
    expect(textToVisemes('jump', DEFAULT_VISEMES, false)).toEqual(['SH', 'AH', 'M']);
    for (const w of ['jump', 'but', 'butter', 'up', 'sun', 'judge', 'summer', 'puppy', 'fun', 'much']) expect(textToVisemes(w, DEFAULT_VISEMES, false), w).toContain('AH');
    for (const w of ['blue', 'tune', 'put', 'putting', 'push', 'full', 'pull', 'truth', 'music', 'boot', 'out', 'quick']) expect(textToVisemes(w, DEFAULT_VISEMES, false), w).not.toContain('AH');
    expect(textToVisemes('blue', DEFAULT_VISEMES, false)).toEqual(['M', 'L', 'U']);
    expect(V('AH').jaw).toBeGreaterThan(V('EH').jaw);
    expect(V('AH').jaw).toBeLessThan(V('AA').jaw);
  });
  it('timeline keys carry the rule; it can be switched off', () => {
    const items = makeTimeline(['E', 'A'], DEFAULT_VISEMES);
    const deg = (on: boolean) => timelineKeys(items, DEFAULT_VISEMES, sideOf, on).map((k) => Math.round((k.pose.jaw * 180) / Math.PI));
    expect(deg(true)).toEqual([0, 6, 6, 0]);
    expect(deg(false)).toEqual([0, 6, 12, 0]);
  });
});

describe('smooth motion through the phonemes (decision log 41)', () => {
  const words = ['frog', 'health', 'have a vote', 'papa', 'piano'];
  const keysOf = (w: string) => timelineKeys(makeTimeline(textToVisemes(w, DEFAULT_VISEMES, false), DEFAULT_VISEMES), DEFAULT_VISEMES, sideOf);
  const deg = (p: Pose) => (p.jaw * 180) / Math.PI;
  const peakSpeed = (f: (t: number) => Pose, T: number) => {
    let v = 0;
    for (let t = 0; t < T; t += 0.002) v = Math.max(v, Math.abs(deg(f(t + 0.002)) - deg(f(t))) / 0.002);
    return v;
  };
  it('consonants are reached, vowels and M/B/P undershoot by at most 1.6 deg, nothing opens past the keys', () => {
    for (const w of words) {
      const keys = keysOf(w), f = smoothTimeline(keys), top = Math.max(...keys.map((k) => deg(k.pose)));
      for (const k of keys) {
        expect(Math.abs(deg(f(k.t)) - deg(k.pose)), w).toBeLessThan(k.reach ? 0.05 : 1.6);
        if (k.reach) expect(Math.abs(f(k.t).landmarks[14][1] - k.pose.landmarks[14][1]) * 1e3, w).toBeLessThan(0.05);
      }
      for (let t = 0; t < keys[keys.length - 1].t; t += 0.005) {
        expect(deg(f(t))).toBeLessThan(top + 0.05);
        expect(deg(f(t))).toBeGreaterThan(-0.5);
      }
    }
  });
  it('the jaw moves at least 20% slower at its fastest than with a stop at every phoneme', () => {
    for (const w of words) {
      const keys = keysOf(w), T = keys[keys.length - 1].t;
      expect(peakSpeed(smoothTimeline(keys), T), w).toBeLessThan(0.8 * peakSpeed((t) => poseAt(keys, t, lerpPose), T));
    }
  });
  it('starts and ends exactly at rest', () => {
    const keys = keysOf('frog'), f = smoothTimeline(keys);
    expect(deg(f(0))).toBeCloseTo(0, 2);
    expect(f(keys[keys.length - 1].t + 0.2)).toEqual(expect.objectContaining({ jaw: expect.closeTo(0, 6) }));
  });
});
