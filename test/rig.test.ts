import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { FaceSim } from '../src/sim/faceSim';
import { exportRig, loadRig } from '../src/sim/rig';
import { CONTROL_LANDMARKS } from '../src/sim/landmarks';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');

describe('rig file', () => {
  it('round-trips the generic rig and reproduces the same equilibrium', () => {
    // the rig file carries no collision surfaces yet, so compare without collisions; nor the
    // MediaPipe lip lines of the lip-rim wire (decision log 35), so compare without it
    const a = new FaceSim(obj, { h: Infinity, maxIters: 2000, gradTol: 1e-7, collision: false, rimK: 0 });
    const file = JSON.parse(JSON.stringify(exportRig(a.mesh, a.model.fiber, CONTROL_LANDMARKS, (id) => a.landmarkNode(id))));
    const b = new FaceSim(loadRig(file), { h: Infinity, maxIters: 2000, gradTol: 1e-7 });
    expect(b.mesh.nSurf).toBe(468);
    expect(b.muscleNames).toEqual(a.muscleNames);
    const pose = { jaw: 0.1, landmarks: { 61: [0.003, 0.003, 0] as [number, number, number] }, muscles: { 'frontalis R': 1, 'orbicularis oris': 0.5 } };
    a.setPose(pose); b.setPose(pose);
    expect(a.step().converged).toBe(true);
    expect(b.step().converged).toBe(true);
    let d = 0;
    for (let i = 0; i < a.x.length; i++) d = Math.max(d, Math.abs(a.x[i] - b.x[i]));
    expect(d).toBeLessThan(2e-6); // 2 micrometres (rig file rounds to 0.1 um)
  });

  it('rejects malformed rigs with a clear message', () => {
    const a = new FaceSim(obj);
    const file = exportRig(a.mesh, a.model.fiber, CONTROL_LANDMARKS);
    expect(() => loadRig({ ...file, bone: file.bone.slice(1) })).toThrow(/bone has/);
    const bad = { ...file, tets: file.tets.slice() };
    [bad.tets[2], bad.tets[3]] = [bad.tets[3], bad.tets[2]];
    expect(() => loadRig(bad)).toThrow(/inverted/);
  });
});
