import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { buildFaceMesh, DEFAULT_FACE_OPTIONS } from '../src/sim/faceMesh';
import { arkitPose, JAW_OPEN_DEG } from '../src/sim/arkit';
import { DEFAULT_VISEMES, LIP_CORNERS, visemeSkinPose } from '../src/sim/visemes';
import { lipColourWeight, lipTets, tetEdges } from '../src/sim/lipRegion';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const mesh = buildFaceMesh(obj, DEFAULT_FACE_OPTIONS);
const sideOf = (id: number) => Math.sign(mesh.rest[id * 3]) || 1;

describe('Face Cap ARKit shapes (decision log 26)', () => {
  it('sides and directions match the shape names', () => {
    const s = arkitPose({ mouthSmile_L: 1 }, [61, 291]).landmarks;
    expect(sideOf(291) * s[291][0]).toBeGreaterThan(0.004); // left corner out
    expect(s[291][1]).toBeGreaterThan(0.004); // and up
    expect(Math.hypot(...s[61])).toBeLessThan(0.0005); // right corner still
    const b = arkitPose({ browInnerUp: 1 }, [107, 336]).landmarks;
    expect(b[107][1]).toBeGreaterThan(0.005);
    const p = arkitPose({ mouthPucker: 1 }, [13]).landmarks;
    expect(p[13][2]).toBeGreaterThan(0.005); // lips forward
  });
  it('jawOpen is a hinge of 15-30 degrees plus lip motion relative to the jaw', () => {
    expect(JAW_OPEN_DEG).toBeGreaterThan(15);
    expect(JAW_OPEN_DEG).toBeLessThan(30);
    expect(arkitPose({ jawOpen: 0.5 }, []).jaw).toBeCloseTo((0.5 * JAW_OPEN_DEG * Math.PI) / 180, 6);
  });
  it('viseme parameters keep their meaning in mm', () => {
    const base = { name: 'x', jaw: 0, spread: 0, protrude: 0, close: 0, tuck: 0, kind: 'v' as const };
    const sp = visemeSkinPose({ ...base, spread: 4 }, sideOf).landmarks;
    const lat = LIP_CORNERS.map((id) => sideOf(id) * sp[id][0]);
    expect((lat[0] + lat[1]) / 2).toBeCloseTo(0.004, 4);
    const pr = visemeSkinPose({ ...base, protrude: 6 }, sideOf).landmarks;
    expect((pr[13][2] + pr[14][2]) / 2).toBeCloseTo(0.006, 4);
    const u = visemeSkinPose(DEFAULT_VISEMES.find((v) => v.name === 'U')!, sideOf);
    expect(u.jaw).toBeCloseTo((2 * Math.PI) / 180, 6);
  });
});

describe('lip region', () => {
  it('lip tets, wireframe edges and vermilion colour', () => {
    const l = lipTets(mesh);
    expect(l.upper.length).toBeGreaterThan(100);
    expect(l.lower.length).toBeGreaterThan(100);
    const e = tetEdges(mesh.tets, [...l.upper, ...l.lower]);
    const keys = new Set<string>();
    for (let i = 0; i < e.length; i += 2) keys.add(`${e[i]},${e[i + 1]}`);
    expect(keys.size).toBe(e.length / 2);
    const w = lipColourWeight(mesh.rest, mesh.rest);
    expect(w[17]).toBeGreaterThan(0.5); // lower lip
    expect(w[1]).toBe(0); // nose tip
    expect(w[152]).toBe(0); // chin
  });
});
