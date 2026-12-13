import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { FaceSim, lerpPose } from '../src/sim/faceSim';
import { DEFAULT_VISEMES, LIP_LANDMARKS, makeTimeline, poseAt, textToVisemes, timelineKeys, timelineLength, visemePose } from '../src/sim/visemes';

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
