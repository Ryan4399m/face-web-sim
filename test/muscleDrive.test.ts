import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { driveSim } from '../bench/lib/driveSim';
import { NEUTRAL, type Pose } from '../src/sim/faceSim';
import { measureAction, MUSCLE_ACTIONS } from '../src/sim/muscleActions';
import { setDrive, setPucker } from '../src/sim/muscleTargets';
import { DEFAULT_VISEMES, visemeSkinPose } from '../src/sim/visemes';
import { coarticulate, MEASURED_VISEMES, parseDictionary, speechSegments, speechTimeline, textToSounds } from '../src/sim/speech';
import { DRIVE } from '../src/sim/muscleDrive';
import { pack } from '../tools/pack-cmudict.mjs';

describe('face moved by muscles and jaw only (decision log 51)', () => {
  let s: ReturnType<typeof driveSim>;
  beforeAll(() => { s = driveSim('muscles'); }, 60_000);
  afterAll(() => setDrive('springs'));
  const hold = (p: Pose, frames = 60) => { s.reset(); let act = {}; for (let i = 0; i < frames; i++) act = s.frame(p); return act as Record<string, number>; };
  const gap = () => (s.sim.x[13 * 3 + 1] - s.sim.x[14 * 3 + 1]) * 1e3;
  const pose = (name: string) => visemeSkinPose([...MEASURED_VISEMES, ...DEFAULT_VISEMES].find((v) => v.name === name)!, s.sideOf);

  it('the table knows exactly the muscles of the simulator, and nothing pulls on landmarks', () => {
    expect(s.drive!.map.muscles).toEqual(s.sim.muscleNames);
    expect(s.drive!.pose(pose('UW')).landmarks).toEqual({});
  });
  it('a relaxed face has its lips together, and P closes them', () => {
    hold(NEUTRAL);
    expect(gap()).toBeLessThan(0.8);
    hold(pose('P'));
    expect(gap()).toBeLessThan(0.8);
  });
  it('a hand-set U brings the lip corners in, an open vowel opens the mouth', () => {
    hold(NEUTRAL);
    const w0 = s.sim.x[291 * 3] - s.sim.x[61 * 3];
    const act = hold(pose('U'));
    expect((w0 - (s.sim.x[291 * 3] - s.sim.x[61 * 3])) * 1e3).toBeGreaterThan(9);
    for (const a of Object.values(act)) { expect(a).toBeGreaterThanOrEqual(0); expect(a).toBeLessThanOrEqual(1); }
    hold(pose('AE'));
    expect(gap()).toBeGreaterThan(5);
  });
  it('keeps activations the user set, and a pose of muscles only is passed on as it is', () => {
    expect(s.drive!.solve({ ...pose('U'), muscles: { 'mentalis R': 0.33 } })['mentalis R']).toBe(0.33);
    expect(s.drive!.solve({ jaw: 0, landmarks: {}, muscles: { 'frontalis L': 0.5 } })).toEqual({ 'frontalis L': 0.5 });
  });
  it('lips open and close in "pup" and "blue" without twitching, teeth in place (decision log 56)', () => {
    const dict = parseDictionary(pack());
    for (const [word, vowel, opens] of [['pup', 'AH', 2.5], ['blue', 'UW', 2]] as const) {
      const items = speechTimeline(textToSounds(word, MEASURED_VISEMES, false, dict).sounds, MEASURED_VISEMES), segs = speechSegments(items, MEASURED_VISEMES, s.sideOf), f = coarticulate(segs), g: number[] = [];
      expect(s.sim.teethOn).toBe(true);
      s.reset();
      for (let i = 0; i < 20; i++) s.frame(f(0));
      const g0 = gap();
      for (let i = 0; i / 60 < segs.at(-1)!.end; i++) { s.frame(f(i / 60 + DRIVE.lead)); g.push(gap() - g0); }
      const during = (k: number) => g.slice(Math.floor(segs[k].start * 60), Math.ceil(segs[k].end * 60) + 1);
      items.forEach((it, k) => {
        if (it.name === vowel) expect(Math.max(...during(k))).toBeGreaterThan(opens);
        if (/^[PB]$/.test(it.name)) expect(Math.min(...during(k))).toBeLessThan(0.7);
      });
      // twitch: the opening turns back twice in a row
      const twitch = g.map((v, i) => (i > 1 && i < g.length - 1 && (g[i] - g[i - 1]) * (g[i + 1] - g[i]) < 0 && (g[i - 1] - g[i - 2]) * (g[i] - g[i - 1]) < 0 ? Math.abs(v - g[i - 1]) : 0));
      expect(Math.max(...twitch)).toBeLessThan(0.2);
    }
  }, 60_000);
  // one test per muscle: a single long one blocks the worker past vitest's 60 s message limit on slow machines
  it.each(MUSCLE_ACTIONS)('$muscle pulls the skin the right way (every part of the mouth ring too)', async (a) => {
    const names = s.sim.muscleNames.filter((q) => q === `${a.muscle} R` || (a.muscle === 'orbicularis oris' && q.startsWith(a.muscle)));
    expect(names.length).toBeGreaterThan(0);
    const failed: string[] = [];
    for (const n of names) {
      const r = measureAction(s.sim, a, n, 1);
      if (!r.pass) failed.push(`${n}: cos ${r.cos.toFixed(2)}, ${r.frontalMm.toFixed(2)} mm`);
      await new Promise((f) => setTimeout(f, 0));
    }
    expect(failed).toEqual([]);
  }, 60_000);
});

describe('lips that pout, the switch "Pucker the lips" (decision log 57)', () => {
  let s: ReturnType<typeof driveSim>;
  beforeAll(() => { s = driveSim('muscles', {}, true); }, 60_000);
  afterAll(() => { setDrive('springs'); setPucker(false); });
  const gap = () => (s.sim.x[13 * 3 + 1] - s.sim.x[14 * 3 + 1]) * 1e3;
  it('lips come forward in "oo", do not slide past each other and go back to rest (decision log 57)', () => {
    const dict = parseDictionary(pack()), z = (id: number) => s.sim.x[id * 3 + 2] * 1e3;
    for (const word of ['blue', 'spoon', 'boom']) {
      const items = speechTimeline(textToSounds(word, MEASURED_VISEMES, false, dict).sounds, MEASURED_VISEMES), segs = speechSegments(items, MEASURED_VISEMES, s.sideOf), f = coarticulate(segs), end = segs.at(-1)!.end;
      s.reset();
      for (let i = 0; i < 20; i++) s.frame(f(0));
      const g0 = gap(), up = z(0), low = z(17), rest = Float64Array.from(s.sim.x);
      let u = 0, l = 0, least = 0;
      for (let i = 0; i / 60 < end; i++) { s.frame(f(i / 60 + DRIVE.lead)); u = Math.max(u, z(0) - up); l = Math.max(l, z(17) - low); least = Math.min(least, gap() - g0); }
      expect(u, `${word}: upper lip`).toBeGreaterThan(3);
      expect(l, `${word}: lower lip`).toBeGreaterThan(1.3);
      expect(least, `${word}: overlap`).toBeGreaterThan(-1);
      for (let i = 0; i < 60; i++) s.frame(f(end + i / 60));
      let off = 0;
      for (let i = 0; i < s.sim.mesh.nSurf * 3; i++) off = Math.max(off, Math.abs(s.sim.x[i] - rest[i]) * 1e3);
      expect(off, `${word}: back to rest`).toBeLessThan(2);
    }
  }, 60_000);
});
