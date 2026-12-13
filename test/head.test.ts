import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { boundaryLoops, buildFaceMesh, DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { FaceSim } from '../src/sim/faceSim';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');

describe('full head', () => {
  it('closes the face into a head: only the mouth and eye openings remain, MediaPipe ids kept', () => {
    const face = buildFaceMesh(obj);
    const head = buildFaceMesh(obj, { ...DEFAULT_FACE_OPTIONS, head: DEFAULT_HEAD });
    expect(boundaryLoops(head.skinTris).map((l) => l.length).sort((a, b) => b - a)).toEqual([20, 16, 16]);
    for (let i = 0; i < 468 * 3; i++) expect(head.rest[i]).toBe(face.rest[i]);
    expect(head.nSurf).toBeGreaterThan(face.nSurf);
  });

  it('rigid back of head: same number of evaluated tets as the face mask and the jaw still opens', () => {
    const face = new FaceSim(obj, { h: Infinity, maxIters: 2000, gradTol: 1e-7 });
    const head = new FaceSim(obj, { h: Infinity, maxIters: 2000, gradTol: 1e-7, mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' } } });
    expect(head.model.active!.length).toBe(face.model.active?.length ?? face.model.nt);
    for (const s of [face, head]) { s.setPose({ jaw: 0.2, landmarks: {} }); expect(s.step().converged).toBe(true); }
    let d = 0;
    for (let i = 0; i < 468; i++) d = Math.max(d, Math.hypot(head.x[i * 3] - face.x[i * 3], head.x[i * 3 + 1] - face.x[i * 3 + 1], head.x[i * 3 + 2] - face.x[i * 3 + 2]));
    expect(d).toBeLessThan(0.002); // < 2 mm (only the rim normals change)
    // lower lip drops > 8 mm at 11.5 deg (13.5 mm without the lip-rim wire, which resists the
    // lip line's change of shape when the jaw alone opens it: 9.9 mm, decision log 35)
    expect(head.x[17 * 3 + 1] - head.mesh.rest[17 * 3 + 1]).toBeLessThan(-0.008);
  });
});
