import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { BONE_JAW, BONE_SKULL, buildFaceMesh, DEFAULT_FACE_OPTIONS, DEFAULT_HEAD, signedVolume } from '../src/sim/faceMesh';
import { FaceSim } from '../src/sim/faceSim';
import { decodeSkull, encodeSkull, PointGrid } from '../src/sim/skull';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const head = { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' as const }, skull };

describe('skull, jaw and teeth asset', () => {
  it('encodes and decodes within the 16-bit quantisation step', () => {
    const positions = Float32Array.from([0, 0, 0, 0.1, -0.05, 0.2, 0.03, 0.04, -0.01]);
    const bin = encodeSkull({ units: 'm', frame: 'test', jawPivot: [0, 0, 0], condyles: [[0, 0, 0], [0, 0, 0]], registration: {}, source: {} }, [{ name: 'a', bone: 'jaw', kind: 'bone', positions, indices: Uint32Array.from([0, 1, 2]) }]);
    const g = decodeSkull(bin);
    expect([...g.parts[0].indices]).toEqual([0, 1, 2]);
    for (let i = 0; i < 9; i++) expect(Math.abs(g.parts[0].positions[i] - positions[i])).toBeLessThan(g.meta.quant.step);
  });

  it('has cranium, mandible and both tooth rows, registered to the face', () => {
    expect(skull.parts.map((p) => `${p.name}:${p.bone}:${p.kind}`)).toEqual(['cranium:skull:bone', 'mandible:jaw:bone', 'upper teeth:skull:teeth', 'lower teeth:jaw:teeth']);
    const reg = skull.meta.registration as { weightedRmsMm: number; localWarp: { rmsMm: number } };
    expect(reg.weightedRmsMm).toBeLessThan(5);
    expect(reg.localWarp.rmsMm).toBeLessThan(1);
    // condyles left/right symmetric, hinge on the midline between them
    const [cR, cL] = skull.meta.condyles;
    expect(cR[0]).toBeLessThan(-0.035);
    expect(Math.abs(cR[0] + cL[0])).toBeLessThan(0.002);
    expect(skull.meta.jawPivot[1]).toBeCloseTo((cR[1] + cL[1]) / 2, 9);
  });
});

describe('face mesh on the skull', () => {
  const m = buildFaceMesh(obj, head);

  it('uses the condyle hinge and attaches chin to jaw, forehead to skull', () => {
    expect(m.jawPivot).toEqual(skull.meta.jawPivot);
    const deep = (v: number) => m.layers * m.nSurf + v;
    expect(m.bone[deep(152)]).toBe(BONE_JAW); // chin
    expect(m.bone[deep(10)]).toBe(BONE_SKULL); // forehead
    expect(m.bone[deep(168)]).toBe(BONE_SKULL); // nasion
  });

  it('shapes the head from the cranium with no inverted tets and a plausible size', () => {
    let inverted = 0;
    for (let e = 0; e < m.tets.length / 4; e++) if (signedVolume(m.rest, m.tets.subarray(e * 4, e * 4 + 4)) <= 0) inverted++;
    expect(inverted).toBe(0);
    let zmin = Infinity, zmax = -Infinity, xmax = 0;
    for (let v = 0; v < m.nSurf; v++) { zmin = Math.min(zmin, m.rest[v * 3 + 2]); zmax = Math.max(zmax, m.rest[v * 3 + 2]); xmax = Math.max(xmax, Math.abs(m.rest[v * 3])); }
    // nose tip to back of head and head breadth (adult male norms ~ 0.20-0.23 m and 0.15-0.16 m)
    expect(zmax - zmin).toBeGreaterThan(0.2);
    expect(zmax - zmin).toBeLessThan(0.23);
    expect(2 * xmax).toBeGreaterThan(0.145);
    expect(2 * xmax).toBeLessThan(0.165);
    // the cap deep layer (6 mm under the scalp) sits on the cranium: median distance to the
    // nearest cranium vertex (vertex spacing ~3 mm) < 5 mm; measured 3.8 mm
    const grid = new PointGrid(skull.parts[0].positions, 0.008);
    const d: number[] = [];
    for (let v = 468; v < m.nSurf; v++) {
      const o = (m.layers * m.nSurf + v) * 3;
      if (m.rest[o + 1] > 0) d.push(grid.nearest(m.rest[o], m.rest[o + 1], m.rest[o + 2]).d);
    }
    d.sort((a, b) => a - b);
    expect(d[Math.floor(d.length / 2)]).toBeLessThan(0.005);
  });

  it('keeps the teeth inside the face at rest (closed lips), within 1 %', () => {
    const grid = new PointGrid(m.rest.slice(0, m.nSurf * 3), 0.006);
    let out = 0, n = 0;
    for (const p of skull.parts.filter((q) => q.kind === 'teeth'))
      for (let i = 0; i < p.positions.length; i += 3, n++) {
        const s = grid.nearest(p.positions[i], p.positions[i + 1], p.positions[i + 2]).i;
        const dp = (m.layers * m.nSurf + s) * 3;
        const nrm = [0, 1, 2].map((k) => m.rest[s * 3 + k] - m.rest[dp + k]);
        if ((p.positions[i] - m.rest[s * 3]) * nrm[0] + (p.positions[i + 1] - m.rest[s * 3 + 1]) * nrm[1] + (p.positions[i + 2] - m.rest[s * 3 + 2]) * nrm[2] > 0) out++;
      }
    expect(out / n).toBeLessThan(0.01);
  });

  it('jaw nodes rotate about the condyle hinge, as the mandible is drawn', () => {
    const sim = new FaceSim(obj, { h: Infinity, maxIters: 1, mesh: head });
    const i = m.layers * m.nSurf + 152;
    const out = new Float64Array(3);
    const a = 0.2;
    sim.boneTarget(i, a, out, 0);
    // three.js rotation.x = a about the pivot: y' = c y - s z, z' = s y + c z
    const [, py, pz] = m.jawPivot, y = m.rest[i * 3 + 1] - py, z = m.rest[i * 3 + 2] - pz;
    expect(out[1]).toBeCloseTo(py + Math.cos(a) * y - Math.sin(a) * z, 12);
    expect(out[2]).toBeCloseTo(pz + Math.sin(a) * y + Math.cos(a) * z, 12);
    expect(out[1]).toBeLessThan(m.rest[i * 3 + 1] - 0.01); // chin drops > 1 cm
  });
});
