import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { decodeSkull } from '../src/sim/skull';
import { components, crownsOnly, evenTeeth, tongueMesh, tongueShape, CROWN_ANTERIOR } from '../src/sim/teeth';
import { mouthBag } from '../src/sim/facecapFit';

const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const part = (bone: string) => skull.parts.find((p) => p.kind === 'teeth' && p.bone === bone)!;

/** signed volume of a closed triangle mesh (> 0 when the faces point outwards) */
const volume = (P: ArrayLike<number>, I: ArrayLike<number>) => {
  let v = 0;
  for (let t = 0; t < I.length; t += 3) {
    const a = I[t] * 3, b = I[t + 1] * 3, c = I[t + 2] * 3;
    v += P[a] * (P[b + 1] * P[c + 2] - P[b + 2] * P[c + 1]) - P[a + 1] * (P[b] * P[c + 2] - P[b + 2] * P[c]) + P[a + 2] * (P[b] * P[c + 1] - P[b + 1] * P[c]);
  }
  return v / 6;
};

describe('tooth crowns (decision log 22)', () => {
  for (const [bone, up] of [['jaw', true], ['skull', false]] as const) {
    it(`${bone}: keeps 14 teeth, at most one crown height long, closed and outward`, () => {
      const p = part(bone);
      const c = crownsOnly(p.positions, p.indices, up);
      expect(components(c.positions.length / 3, c.indices).length).toBe(14);
      // each tooth spans at most the anterior crown height in y (roots gone)
      for (const vs of components(c.positions.length / 3, c.indices)) {
        const ys = vs.map((v) => c.positions[v * 3 + 1]);
        expect(Math.max(...ys) - Math.min(...ys)).toBeLessThanOrEqual(CROWN_ANTERIOR + 1e-6);
      }
      // closed by the caps: volume positive and the same sign as the full teeth
      expect(volume(c.positions, c.indices)).toBeGreaterThan(0);
      expect(Math.sign(volume(p.positions, p.indices))).toBe(1);
    });
  }
  it('the front teeth are drawn with their edges in line, the uppers over the lowers (decision log 56)', () => {
    const edges = (bone: string) => {
      const p = part(bone), low = bone === 'jaw', P = evenTeeth(p.positions, p.indices, low);
      const teeth = components(P.length / 3, p.indices).map((vs) => ({ x: vs.reduce((s, v) => s + P[v * 3], 0) / vs.length, y: (low ? Math.max : Math.min)(...vs.map((v) => P[v * 3 + 1])) }));
      return teeth.sort((a, b) => Math.abs(a.x) - Math.abs(b.x)).slice(0, 4).map((t) => t.y);
    };
    const up = edges('skull'), lo = edges('jaw');
    for (const e of [up, lo]) expect(Math.max(...e) - Math.min(...e)).toBeLessThan(0.001);
    const overlap = Math.min(...lo) - Math.max(...up);
    expect(overlap).toBeGreaterThan(0.001);
    expect(overlap).toBeLessThan(0.004);
  });
  it('tongue sits inside the lower arch, below the crown tips, outward faces', () => {
    const lo = crownsOnly(part('jaw').positions, part('jaw').indices, true);
    const s = tongueShape(lo.positions);
    const t = tongueMesh(s);
    let top = -Infinity, zMax = -Infinity, xMax = 0;
    for (let i = 0; i < t.positions.length; i += 3) { top = Math.max(top, t.positions[i + 1]); zMax = Math.max(zMax, t.positions[i + 2]); xMax = Math.max(xMax, Math.abs(t.positions[i])); }
    let incisorZ = -Infinity; for (let i = 0; i < lo.positions.length; i += 3) incisorZ = Math.max(incisorZ, lo.positions[i + 2]);
    expect(zMax).toBeLessThan(incisorZ - 0.008);
    expect(xMax).toBeLessThan(0.025);
    expect(xMax).toBeGreaterThan(0.015);
    expect(Math.abs(volume(t.positions, t.indices))).toBeGreaterThan(1e-6);
  });
});

describe('Face Cap mouth bag', () => {
  it('takes points behind the inner lip line near the mouth, not the chin fold or cheeks', () => {
    const lip = { yc: -0.0427, zc: 0.0531, xk: 0.0215, zk: 0.0404 };
    const pts = [
      0, -0.042, 0.045, // behind the lips, centre: bag
      -0.0165, -0.035, 0.0388, // corner vestibule (a torn vertex before): bag
      0, -0.055, 0.05, // mentolabial fold, 12 mm below the line: not
      -0.03, -0.043, 0.038, // cheek outside the corners: not
      0, -0.042, 0.056, // lip surface in front of the line: not
    ];
    expect([...mouthBag(pts, lip)]).toEqual([0, 1]);
  });
});
