import { describe, expect, it } from 'vitest';
import { makeSim } from '../bench/lib/speechSim';
import { setDrive } from '../src/sim/muscleTargets';
import { DEFAULT_VISEMES, LIP_LANDMARKS, LIP_LOWER, visemePose } from '../src/sim/visemes';
import { coarticulate, JAW_CARRY, MEASURED_VISEMES, parseDictionary, pronounce, speechSegments, speechTimeline, textToSounds, timelineLabel } from '../src/sim/speech';
import { driveSim } from '../bench/lib/driveSim';
import { pack } from '../tools/pack-cmudict.mjs';

const sideOf = (id: number) => ([61, 40, 81, 91, 178].includes(id) ? -1 : 1);
const dict = parseDictionary(pack());
const sounds = (text: string) => textToSounds(text, MEASURED_VISEMES, false, dict).sounds.map((s) => s.name).join(' ');
const play = (text: string, size = 1) => {
  const items = speechTimeline(textToSounds(text, MEASURED_VISEMES, false, dict).sounds, MEASURED_VISEMES), segs = speechSegments(items, MEASURED_VISEMES, sideOf, size);
  const at = (name: string) => { const s = segs[items.findIndex((it) => it.name === name)]; return (s.start + s.end) / 2; };
  return { items, segs, pose: coarticulate(segs), at, end: segs[segs.length - 1].end };
};
const deg = (r: number) => (r * 180) / Math.PI;

describe('speech from recorded speakers (decision log 43)', () => {
  it('words are pronounced from the dictionary, not the spelling', () => {
    expect(sounds('love')).toBe('L AH V');
    expect(sounds('make')).toBe('M EY K');
    expect(sounds('like')).toBe('L AY K');
    expect(sounds('frog jump health')).toBe('F R AA G JH AH M P HH EH L TH');
    expect(sounds("Don't you know?")).toBe('D OW N T Y UW N OW');
    expect(pronounce("frog's", dict)!.at(-1)!.name).toBe('Z');
  });
  it('unknown words fall back to the spelling rules and are reported; phoneme mode takes both sets of names', () => {
    const r = textToSounds('blorf the', MEASURED_VISEMES, false, dict);
    expect(r.guessed).toEqual(['blorf']);
    expect(r.sounds.every((s) => ['AY', 'OW', 'EY', 'AW', 'OY'].includes(s.name) || MEASURED_VISEMES.some((v) => v.name === s.name))).toBe(true);
    expect(textToSounds('T A V ay', MEASURED_VISEMES, true, dict).sounds.map((s) => s.name)).toEqual(['T', 'AE', 'V', 'AY']);
    expect(() => textToSounds('T Q9', MEASURED_VISEMES, true, dict)).toThrow(/unknown phoneme/);
  });
  it('every measured shape uses the lip landmark set and has a fitted muscle pose', () => {
    for (const v of MEASURED_VISEMES) {
      const p = visemePose(v, sideOf);
      expect(Object.keys(p.landmarks).map(Number).sort((a, b) => a - b), v.name).toEqual([...LIP_LANDMARKS].sort((a, b) => a - b));
      expect(Object.keys(p.muscles ?? {}).length, v.name).toBeGreaterThan(0);
    }
  });
  it('starts and ends at rest, moves without jumps', () => {
    const { pose, end } = play('have a vote'), rest = visemePose(DEFAULT_VISEMES[0], sideOf);
    for (const t of [0, end + 0.25]) {
      expect(Math.abs(deg(pose(t).jaw - rest.jaw))).toBeLessThan(0.1);
      expect(Math.abs(pose(t).landmarks[14][1] - rest.landmarks[14][1]) * 1e3).toBeLessThan(0.3);
    }
    for (let t = 0; t < end; t += 0.002) expect(Math.abs(deg(pose(t + 0.002).jaw - pose(t).jaw)) / 0.002).toBeLessThan(120);
  });
  it('in "papa" the lips reach the P while the jaw stays part-way open', () => {
    const { pose, items, segs } = play('papa');
    const i = items.map((it) => it.name).lastIndexOf('P'), t = (segs[i].start + segs[i].end) / 2, q = pose(t);
    const own = visemePose(MEASURED_VISEMES.find((v) => v.name === 'P')!, sideOf);
    expect(deg(q.jaw)).toBeGreaterThan(deg(own.jaw) + 0.3);
    const y = (p: typeof q) => p.landmarks[14][1] + JAW_CARRY[14][0] * p.jaw;
    expect(Math.abs(y(q) - y(own)) * 1e3).toBeLessThan(3);
  });
  it('a sound changes with its neighbours: the S of "soon" is narrower than the S of "see"', () => {
    const width = (w: string) => { const { pose, at } = play(w), p = pose(at('S')); return (p.landmarks[291][0] - p.landmarks[61][0]) * 1e3; };
    expect(width('soon')).toBeLessThan(width('see') - 0.5);
  });
  it('size scales the opening but not the lip closures', () => {
    const jaw = (size: number) => deg(play('father', size).segs[2].pose.jaw), m = (size: number) => play('mama', size).segs[1].pose;
    expect(jaw(1.5)).toBeCloseTo(1.5 * jaw(1), 6);
    expect(m(1.5)).toEqual(m(1));
  });
  it('JAW_CARRY is the slope of the simulator\'s own landmark carrier', () => {
    const { sim } = makeSim(), a = new Float64Array(3), b = new Float64Array(3), j = 5 * Math.PI / 180;
    for (const id of LIP_LOWER) {
      sim.carrier(id, 0, a, 0); sim.carrier(id, j, b, 0);
      expect((b[1] - a[1]) / j).toBeCloseTo(JAW_CARRY[id][0], 3);
      expect((b[2] - a[2]) / j).toBeCloseTo(JAW_CARRY[id][1], 3);
    }
  });
  it('"jump": the lips part for the vowel, meet for M, and the final P lets go again (decision log 44)', () => {
    const { items, segs, pose, end } = play('jump', 1.1), { sim } = makeSim();
    expect(items.map((it) => it.name).slice(-3)).toEqual(['P', 'PR', 'rest']);
    expect(play('happy').items.some((it) => it.name === 'PR')).toBe(false);
    for (let i = 0; i < 30; i++) { sim.setPose(pose(0)); sim.step(); }
    const gap = () => (sim.x[13 * 3 + 1] - sim.x[14 * 3 + 1]) * 1e3, g0 = gap(), by: Record<string, number[]> = {};
    for (let t = 0; t < end; t += 1 / 60) { sim.setPose(pose(t)); sim.step(); (by[items[segs.findIndex((s) => t < s.end)].name] ??= []).push(gap() - g0); }
    expect(Math.max(...by.AH)).toBeGreaterThan(4);
    expect(Math.min(...by.M)).toBeLessThan(0.5);
    expect(Math.min(...by.P)).toBeLessThan(0.5);
    expect(Math.max(...by.PR)).toBeGreaterThan(1.5);
    expect(Math.abs(by.rest.at(-1)!)).toBeLessThan(0.5);
  });
  it('after an M the lips part as soon as in a converged solve (decision log 44)', () => {
    const at = (iters: number) => {
      const { sim } = makeSim(), items = speechTimeline(['T', 'UW', 'M', 'AH', 'CH'].map((name) => ({ name, stress: true })), MEASURED_VISEMES), f = coarticulate(speechSegments(items, MEASURED_VISEMES, sideOf));
      sim.opts.maxIters = iters;
      for (let i = 0; i < 38; i++) { sim.setPose(f(i / 60)); sim.step(); }
      return (sim.x[13 * 3 + 1] - sim.x[14 * 3 + 1]) * 1e3;
    };
    const full = at(80);
    expect(full).toBeGreaterThan(3);
    expect(Math.abs(at(6) - full)).toBeLessThan(1);
  });
  it('"jumped": the P lets go during the T, and only there (decision log 48)', () => {
    const names = (w: string) => play(w).items.map((it) => it.name).join(' ');
    expect(names('jumped')).toBe('rest JH AH M P PR T rest');
    expect(names('stops')).toBe('rest S T AA P PR S rest');
    for (const w of ['captain', 'someday', 'happy', 'seat']) expect(names(w)).not.toContain('PR');
    const { items, segs, pose, end } = play('jumped', 1.1), { sim } = makeSim();
    for (let i = 0; i < 30; i++) { sim.setPose(pose(0)); sim.step(); }
    const gap = () => (sim.x[13 * 3 + 1] - sim.x[14 * 3 + 1]) * 1e3, g0 = gap(), by: Record<string, number[]> = {};
    for (let t = 0; t < end; t += 1 / 60) { sim.setPose(pose(t)); sim.step(); (by[items[segs.findIndex((s) => t < s.end)].name] ??= []).push(gap() - g0); }
    expect(Math.min(...by.P)).toBeLessThan(0.5);
    expect(Math.max(...by.PR, ...by.T)).toBeGreaterThan(2.5);
  });
  it('lip strength widens the difference between sounds, leaves the jaw and the lip closures (decision log 48)', () => {
    const seg = (name: string, lips: number) => speechSegments([{ name, duration: 0.1 }], MEASURED_VISEMES, sideOf, 1, lips)[0].pose;
    const width = (n: string, lips: number) => { const l = seg(n, lips).landmarks; return (l[291][0] - l[61][0]) * 1e3; };
    expect(width('IY', 1) - width('AH', 1)).toBeCloseTo(4 * (width('IY', 0) - width('AH', 0)), 6);
    expect(seg('W', 1).jaw).toBe(seg('W', 0).jaw);
    expect(seg('M', 1).landmarks[13][1]).toBe(seg('M', 0).landmarks[13][1]);
  });
  it('"mushroom": the lip corners come together for the oo (decision log 48)', () => {
    const { items, segs, pose } = play('mushroom', 1.1), { sim } = makeSim();
    const i = items.findIndex((it) => it.name === 'UW'), end = (segs[i].start + segs[i].end) / 2;
    const width = () => (sim.x[291 * 3] - sim.x[61 * 3]) * 1e3;
    for (let k = 0; k < 30; k++) { sim.setPose(pose(0)); sim.step(); }
    const w0 = width();
    for (let t = 0; t < end; t += 1 / 60) { sim.setPose(pose(t)); sim.step(); }
    expect(width() - w0).toBeLessThan(-5);
    expect(sim.x[13 * 3 + 1] - sim.x[14 * 3 + 1]).toBeGreaterThan(0);
  });
  it('"trampoline": M and P are one short closure, not a pause (decision log 48)', () => {
    const { items, segs, pose, at } = play('trampoline', 1.1), { sim } = makeSim();
    for (let i = 0; i < 30; i++) { sim.setPose(pose(0)); sim.step(); }
    const gap = () => (sim.x[13 * 3 + 1] - sim.x[14 * 3 + 1]) * 1e3, g0 = gap();
    let shut = 0, closed = false;
    for (let t = 0; t < at('IY'); t += 1 / 60) { sim.setPose(pose(t)); sim.step(); if (t < segs[items.findIndex((it) => it.name === 'AE')].start) continue; const g = gap() - g0; if (g < 1.5) shut += 1000 / 60; if (g < 0.5) closed = true; }
    expect(closed).toBe(true);
    expect(shut).toBeLessThan(135); // was 200; recorded speakers 90 (middle half 75-115)
  });
  it('"pup", "pop", "bub", "mum": the lips open for the vowel and still meet for both closures (decision log 52)', () => {
    const s = driveSim('muscles'), { sim } = s;
    try {
      for (const [w, least] of [['pup', 4], ['pop', 6.5], ['bub', 3.5], ['mum', 4.5]] as const) {
        const { items, segs, pose, end } = play(w, 1.1), by: number[][] = items.map(() => []);
        s.reset();
        for (let i = 0; i < 40; i++) s.frame(pose(0));
        const gap = () => (sim.x[13 * 3 + 1] - sim.x[14 * 3 + 1]) * 1e3, g0 = gap();
        for (let t = 0; t < end; t += 1 / 60) { s.frame(pose(t)); by[segs.findIndex((x) => t < x.end)].push(gap() - g0); }
        expect(Math.max(...by[2]), w).toBeGreaterThan(least);
        expect(Math.min(...by[1]), w).toBeLessThan(1);
        expect(Math.min(...by[3]), w).toBeLessThan(1);
      }
    } finally { setDrive('springs'); }
  });
  it('only a vowel between two of P, B and M is quickened, and PR is shown as the P opening', () => {
    const quick = (w: string) => play(w).segs.map((s) => (s.quick ? 1 : 0)).join('');
    expect(quick('pup')).toBe('011110');
    expect(quick('boom')).toBe('01110');
    for (const w of ['tut', 'cup', 'jump', 'happy', 'move']) expect(quick(w), w).not.toContain('1');
    const { items } = play('pup');
    expect(items.map((_, i) => timelineLabel(items, i))).toEqual(['rest', 'P', 'AH', 'P', 'P opens', 'rest']);
  });
});
