import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { FaceSim } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { GENERIC_MUSCLES } from '../src/sim/anatomy';
import { measureAction, MUSCLE_ACTIONS } from '../src/sim/muscleActions';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));

describe('anatomical muscles (decision log 39)', () => {
  it('every muscle instance moves its skin point the way anatomy / FACS says', () => {
    const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull }, muscles: GENERIC_MUSCLES, teethSetback: 0.006 });
    sim.setTeeth(false);
    const failed: string[] = [];
    let n = 0;
    for (const a of MUSCLE_ACTIONS)
      for (const side of [1, -1] as const) {
        const mid = sim.muscleNames.includes(a.muscle);
        if (mid && side === -1) continue;
        const name = mid ? a.muscle : `${a.muscle} ${side === 1 ? 'R' : 'L'}`;
        expect(sim.muscleNames).toContain(name);
        n++;
        const r = measureAction(sim, a, name, side);
        if (!r.pass) failed.push(`${name}: cos ${r.cos.toFixed(2)}, ${r.frontalMm.toFixed(2)} mm`);
      }
    expect(n).toBe(sim.muscleNames.length);
    expect(failed).toEqual([]);
  }, 300_000);
});
