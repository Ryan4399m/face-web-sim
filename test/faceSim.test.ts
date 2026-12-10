import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { FaceSim, minJerk } from '../src/sim/faceSim';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');

describe('FaceSim', () => {
  it('minimum-jerk profile has the textbook values', () => {
    expect(minJerk(0)).toBe(0);
    expect(minJerk(1)).toBe(1);
    expect(minJerk(0.5)).toBeCloseTo(0.5, 12);
    expect(minJerk(0.25)).toBeCloseTo(0.103515625, 12); // 10u^3 - 15u^4 + 6u^5
  });

  it('L-BFGS and Newton reach the same quasi-static equilibrium for a target pose', () => {
    const pose = { jaw: 0.15, landmarks: { 61: [-0.006, 0.006, -0.003], 291: [0.006, 0.006, -0.003] } as Record<number, [number, number, number]> };
    // solver agreement without contact (with contact: test/contact.test.ts)
    const a = new FaceSim(obj, { h: Infinity, solver: 'lbfgs', maxIters: 2000, gradTol: 1e-7, collision: false });
    const b = new FaceSim(obj, { h: Infinity, solver: 'newton', maxIters: 60, gradTol: 1e-7, collision: false });
    a.setPose(pose); b.setPose(pose);
    expect(a.step().converged).toBe(true);
    expect(b.step().converged).toBe(true);
    let maxDiff = 0;
    for (let i = 0; i < a.x.length; i++) maxDiff = Math.max(maxDiff, Math.abs(a.x[i] - b.x[i]));
    expect(maxDiff).toBeLessThan(1e-5); // 0.01 mm
    // jaw opened: chin (152) moved down by several mm
    expect(a.mesh.rest[152 * 3 + 1] - a.x[152 * 3 + 1]).toBeGreaterThan(0.005);
  });

  it('gravity-only sag of the face is small and downward (sub-millimetre at E = 15 kPa)', () => {
    const s = new FaceSim(obj, { h: Infinity, maxIters: 2000, gradTol: 1e-7 });
    expect(s.step().converged).toBe(true);
    let maxSag = 0, meanDy = 0;
    for (let i = 0; i < s.mesh.nSurf; i++) {
      maxSag = Math.max(maxSag, Math.hypot(s.x[i * 3] - s.mesh.rest[i * 3], s.x[i * 3 + 1] - s.mesh.rest[i * 3 + 1], s.x[i * 3 + 2] - s.mesh.rest[i * 3 + 2]));
      meanDy += (s.x[i * 3 + 1] - s.mesh.rest[i * 3 + 1]) / s.mesh.nSurf;
    }
    expect(meanDy).toBeLessThan(0);
    expect(maxSag).toBeLessThan(0.002);
  });
});

describe('bones as hard constraints (default)', () => {
  it('keeps bone nodes exactly on the (rotated) bone and matches stiff penalty springs', () => {
    const pose = { jaw: 0.12, landmarks: {}, muscles: { 'orbicularis oris': 0.8, 'frontalis R': 0.7, 'frontalis L': 0.7 } };
    // bone handling only: collisions off (the lips press together under orbicularis oris)
    // jaw warm start off (section 27): with active muscles and no collisions this pose has
    // more than one equilibrium, and a different start can land 0.2 mm away
    const hard = new FaceSim(obj, { h: Infinity, maxIters: 2000, gradTol: 1e-8, collision: false, jawWarmStart: false });
    hard.setPose(pose);
    expect(hard.step().converged).toBe(true);
    const stiff = new FaceSim(obj, { h: Infinity, maxIters: 4000, gradTol: 1e-8, boneMode: 'penalty', boneK: 2e6, collision: false, jawWarmStart: false });
    stiff.setPose(pose);
    stiff.step();
    const tmp = new Float64Array(3);
    let slip = 0, diff = 0;
    for (let i = 0; i < hard.mesh.nNodes; i++) {
      if (hard.mesh.bone[i] !== 0) {
        hard.boneTarget(i, pose.jaw, tmp, 0);
        slip = Math.max(slip, Math.hypot(hard.x[i * 3] - tmp[0], hard.x[i * 3 + 1] - tmp[1], hard.x[i * 3 + 2] - tmp[2]));
      }
      if (i < hard.mesh.nSurf) diff = Math.max(diff, Math.hypot(hard.x[i * 3] - stiff.x[i * 3], hard.x[i * 3 + 1] - stiff.x[i * 3 + 1], hard.x[i * 3 + 2] - stiff.x[i * 3 + 2]));
    }
    expect(slip).toBe(0);
    expect(diff).toBeLessThan(1e-4); // < 0.1 mm on every skin node
  });
});
