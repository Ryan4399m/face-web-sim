import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { FaceSim } from '../src/sim/faceSim';
import { boundaryFaces, layerSurfaces } from '../src/sim/layers';
import { boxMesh } from '../src/sim/boxMesh';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');

describe('layer surfaces', () => {
  it('boundary of a cube of tets is its 6 faces x 2 triangles per cell face', () => {
    const b = boxMesh([1, 1, 1], [2, 2, 2]);
    expect(boundaryFaces(b.tets, () => true).length / 3).toBe(6 * 4 * 2);
  });
  it('every muscle has a closed, non-empty surface and the bone surface uses only bone nodes', () => {
    const sim = new FaceSim(obj);
    const L = layerSurfaces(sim.mesh, sim.model.fiber);
    expect(L.muscles.length).toBe(sim.muscleNames.length);
    for (const tris of L.muscles) {
      expect(tris.length).toBeGreaterThan(0);
      const count = new Map<string, number>();
      for (let i = 0; i < tris.length; i += 3)
        for (let e = 0; e < 3; e++) {
          const a = tris[i + e], c = tris[i + ((e + 1) % 3)];
          const k = a < c ? `${a},${c}` : `${c},${a}`;
          count.set(k, (count.get(k) ?? 0) + 1);
        }
      for (const c of count.values()) expect(c % 2).toBe(0); // closed: each edge used an even number of times
    }
    expect(L.bone.length).toBeGreaterThan(0);
    for (const v of L.bone) expect(sim.mesh.bone[v]).toBeGreaterThan(0);
  });
});
