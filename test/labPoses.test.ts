import { describe, expect, it } from 'vitest';
import { LAB_LANDMARKS, LAB_POSES, MATRIX_GROUPS, labPose, labSkinPose, route, transition } from '../src/sim/labPoses';
import { DEFAULT_VISEMES } from '../src/sim/visemes';

const sideOf = (id: number) => ([61, 107, 105, 70, 159, 145, 205, 40, 91].includes(id) ? -1 : 1);

describe('lab pose set (paper Tables 1 and 2)', () => {
  it('has the 25 poses in order', () => {
    expect(LAB_POSES.map((p) => p.index)).toEqual([...Array(25)].map((_, i) => i + 1));
    expect(LAB_POSES[24].name).toBe('Phoneme EH');
  });
  it('encodes the transition matrix', () => {
    expect(transition('AU0', 'UW')).toBe('verified');
    expect(transition('AU6', 'AU12')).toBe('verified');
    expect(transition('AU7', 'AU2')).toBe('missing');
    expect(transition('AU12', 'AA')).toBe('restricted');
    expect(transition('T', 'AU4')).toBe('restricted');
    expect(transition('IY', 'UW')).toBe('verified');
    expect(transition('Cmb', 'N')).toBe('restricted');
    expect(transition('AU2L', 'AU2R')).toBe('missing');
    for (const g of MATRIX_GROUPS) expect(transition(g, g)).toBe('same');
  });
  it('routes restricted and missing transitions through neutral', () => {
    expect(route('AU12', 'AU6')).toEqual(['AU12', 'AU6']);
    expect(route('AU12', 'AA')).toEqual(['AU12', 'AU0', 'AA']);
    expect(route('AU2L', 'AU2R')).toEqual(['AU2L', 'AU0', 'AU2R']);
    expect(route('AU12L', 'AU0')).toEqual(['AU12L', 'AU0']);
  });
  it('every lab pose uses the same landmark set; AU 12L only moves the left side', () => {
    const ids = [...LAB_LANDMARKS].sort((a, b) => a - b);
    for (const p of LAB_POSES) expect(Object.keys(labPose(p, DEFAULT_VISEMES, sideOf).landmarks).map(Number).sort((a, b) => a - b)).toEqual(ids);
    // the skin pose moves only the left corner; the fitted muscle targets (decision log 20)
    // may hold the right corner with a small offset
    const l = labSkinPose(LAB_POSES[3], DEFAULT_VISEMES, sideOf).landmarks;
    expect(l[291][1]).toBeGreaterThan(0.004);
    expect(l[61]).toEqual([0, 0, 0]);
    const m = labPose(LAB_POSES[3], DEFAULT_VISEMES, sideOf).landmarks;
    expect(m[291][1]).toBeGreaterThan(0.004);
    expect(Math.hypot(...m[61])).toBeLessThan(0.00101); // fitter cap for a zero skin offset: 1 mm
    expect(labPose(LAB_POSES[0], DEFAULT_VISEMES, sideOf).jaw).toBe(0);
  });
});
