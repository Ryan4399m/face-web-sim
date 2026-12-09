import { describe, expect, it } from 'vitest';
import { applyGains, muscleTargets, poseSignature, FITTED_COUNT } from '../src/sim/muscleTargets';
import { FITTED, GAINS } from '../src/sim/muscleTargets.data';
import { DEFAULT_VISEMES, visemePose, visemeSkinPose } from '../src/sim/visemes';
import { LAB_POSES, labPose, labSkinPose } from '../src/sim/labPoses';
import { readFileSync } from 'node:fs';
import { FaceSim } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';

// the app's side rule (main.ts side()) on the app's default mesh, as the fitter used
const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const rest = new FaceSim(obj, { mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull } }).mesh.rest;
const sideOf = (id: number) => Math.sign(rest[id * 3]) || 1;

describe('muscle targets fitted to skin poses (decision log 20)', () => {
  it('has a fitted entry for every non-neutral default viseme and lab pose', () => {
    expect(FITTED_COUNT).toBeGreaterThan(30);
    let hit = 0, total = 0;
    for (const v of DEFAULT_VISEMES) {
      const p = visemeSkinPose(v, sideOf);
      if (Object.values(p.landmarks).every((d) => d.every((c) => c === 0))) continue;
      total++;
      if (FITTED[poseSignature(p)]) hit++;
    }
    for (const lp of LAB_POSES) {
      const p = labSkinPose(lp, DEFAULT_VISEMES, sideOf);
      if (Object.values(p.landmarks).every((d) => d.every((c) => c === 0))) continue;
      total++;
      if (FITTED[poseSignature(p)]) hit++;
    }
    expect(hit).toBe(total);
  });
  it('returns fitted offsets and activations for a fitted pose', () => {
    const v = DEFAULT_VISEMES.find((q) => q.name === 'E')!;
    const skin = visemeSkinPose(v, sideOf), m = visemePose(v, sideOf);
    expect(Object.keys(m.landmarks).sort()).toEqual(Object.keys(skin.landmarks).sort());
    expect(Object.keys(m.muscles ?? {}).length).toBeGreaterThan(0);
    for (const a of Object.values(m.muscles ?? {})) expect(a).toBeGreaterThanOrEqual(0), expect(a).toBeLessThanOrEqual(1);
    // the jaw is never changed
    expect(m.jaw).toBe(skin.jaw);
    // lab poses go through the same table
    expect(labPose(LAB_POSES[2], DEFAULT_VISEMES, sideOf).muscles).toBeDefined();
  });
  it('falls back to per-landmark gains (>= 1) for an unknown pose', () => {
    const p = { jaw: 0, landmarks: { 61: [0.001, 0.002, 0] as [number, number, number] }, muscles: {} };
    const q = muscleTargets(p);
    expect(q).toEqual(applyGains(p));
    const g = GAINS[61] ?? [1, 1, 1];
    expect(q.landmarks[61][0]).toBeCloseTo(0.001 * g[0]);
    for (const gg of Object.values(GAINS)) for (const c of gg) expect(c).toBeGreaterThanOrEqual(1);
  });
});
