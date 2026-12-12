// Webcam / photo fitting (decision log 31): head shape warp, expression scores,
// shape weights fitted to landmarks, One-Euro filter, skin tone, ears.
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { FaceSim } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { fitShapeWarp, landmarkNeighbours, mirrorMap, shapeOffsets, warpPoints } from '../src/sim/headShape';
import { arkitName, scoresToWeights } from '../src/sim/blendshapePose';
import { fitWeights, fittedPose, shapeBasis } from '../src/sim/blendshapeFit';
import { OneEuro } from '../src/sim/oneEuro';
import { skinTone } from '../src/sim/skinTone';
import { canalPoint, earMesh, placeEar } from '../src/sim/ear';
import { LAB_LANDMARKS } from '../src/sim/labPoses';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const base = new FaceSim(obj, { muscles: [], collision: false });
const rest = base.mesh.rest.slice(0, 468 * 3);

describe('head shape warp', () => {
  it('interpolates the landmark offsets (lambda -> 0) and is the identity for zero offsets', () => {
    const off = new Float64Array(468 * 3);
    for (let i = 0; i < 468; i++) off[i * 3] = 0.1 * rest[i * 3]; // 10 % wider face
    const W = fitShapeWarp(rest, off, 1e-9);
    const p = warpPoints(W, Float64Array.from(rest));
    let e = 0;
    for (let i = 0; i < p.length; i++) e = Math.max(e, Math.abs(p[i] - rest[i] - off[i]));
    expect(e).toBeLessThan(1e-6);
    const I = fitShapeWarp(rest, new Float64Array(468 * 3));
    const q = warpPoints(I, Float64Array.from(base.mesh.rest));
    for (let i = 0; i < q.length; i++) expect(Math.abs(q[i] - base.mesh.rest[i])).toBeLessThan(1e-12);
  });

  it('mirror averaging keeps a symmetric change and removes an antisymmetric one', () => {
    const nb = landmarkNeighbours(base.mesh.skinTris), mm = mirrorMap(rest);
    const sym = Float64Array.from(rest), anti = Float64Array.from(rest);
    for (let i = 0; i < 468; i++) { sym[i * 3] *= 1.05; anti[i * 3 + 1] += 0.002 * Math.sign(rest[i * 3]); }
    const a = shapeOffsets(sym, rest, nb, { smooth: 0 }, mm), b = shapeOffsets(anti, rest, nb, { smooth: 0 }, mm);
    let sa = 0, sb = 0;
    for (let i = 0; i < 468; i++) { sa += Math.abs(a[i * 3] - 0.05 * rest[i * 3]); sb += Math.abs(b[i * 3 + 1]); }
    expect(sa / 468).toBeLessThan(2e-4); // mirror partners are nearest points, not exact twins
    expect(sb / 468).toBeLessThan(2e-4);
  });

  it('a fitted FaceSim moves skull, jaw hinge and every node with the warp and still solves', () => {
    const off = new Float64Array(468 * 3);
    for (let i = 0; i < 468; i++) off[i * 3] = 0.08 * rest[i * 3];
    const W = fitShapeWarp(rest, off);
    const mesh = { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' as const }, skull };
    const g = new FaceSim(obj, { mesh, maxIters: 6, h: 1 / 60 });
    const f = new FaceSim(obj, { mesh, maxIters: 6, h: 1 / 60, shape: W });
    expect(f.mesh.nNodes).toBe(g.mesh.nNodes);
    expect(f.muscleNames).toEqual(g.muscleNames);
    // face 8 % wider at the landmarks
    expect(f.mesh.rest[61 * 3] / g.mesh.rest[61 * 3]).toBeCloseTo(1.08, 1);
    // the condyles moved outward with the face
    const c0 = g.opts.mesh.skull!.meta.condyles[0], c1 = f.opts.mesh.skull!.meta.condyles[0];
    expect(Math.abs(c1[0])).toBeGreaterThan(Math.abs(c0[0]) + 0.002);
    f.setPose({ jaw: 0.15, landmarks: {} });
    for (let k = 0; k < 10; k++) f.step();
    for (const v of f.x) expect(Number.isFinite(v)).toBe(true);
  });
});

describe('expression scores and fitted shape weights', () => {
  it('maps MediaPipe names to the ARKit table, subject-left = _L', () => {
    expect(arkitName('mouthSmileLeft')).toBe('mouthSmile_L');
    expect(arkitName('browInnerUp')).toBe('browInnerUp');
    expect(arkitName('eyeLookInLeft')).toBeUndefined();
    expect(arkitName('mouthSmileLeft', true)).toBe('mouthSmile_R');
  });

  it('measures scores from the neutral and rescales to reach 1', () => {
    const w = scoresToWeights({ eyeBlinkLeft: 0.6, jawOpen: 0.1 }, { eyeBlinkLeft: 0.2, jawOpen: 0.2 });
    expect(w.eyeBlink_L).toBeCloseTo(0.5, 6);
    expect(w.jawOpen).toBe(0);
  });

  it('recovers known shape weights from noise-free landmark motion', () => {
    const B = shapeBasis(rest, base.mesh.jawPivot, base.mesh.mouthCenter[1]);
    const truth = { mouthSmile_L: 0.7, browInnerUp: 0.4, jawOpen: 0.2 };
    const p = fittedPose(truth, B.ids);
    // motion = linearised jaw carry + offsets (the model the fit assumes)
    const u = new Float64Array(468 * 3);
    B.ids.forEach((id, r) => {
      for (let c = 0; c < 3; c++) {
        let v = 0;
        B.names.forEach((n, k) => (v += ((truth as Record<string, number>)[n] ?? 0) * B.M[(r * B.names.length + k) * 3 + c]));
        u[id * 3 + c] = v;
      }
    });
    expect(p.jaw).toBeGreaterThan(0);
    const w = fitWeights(B, u, {}, { alpha: 0, depthWeight: 1, sweeps: 2000 });
    expect(w.mouthSmile_L).toBeCloseTo(0.7, 1);
    expect(w.browInnerUp).toBeCloseTo(0.4, 1);
    expect(w.jawOpen).toBeCloseTo(0.2, 1);
    const pose = fittedPose(w, LAB_LANDMARKS);
    expect(Object.keys(pose.landmarks).length).toBe(LAB_LANDMARKS.length);
  });
});

describe('One-Euro filter', () => {
  it('passes a constant, smooths noise, follows a step', () => {
    const f = new OneEuro(1, 0.05);
    for (let i = 0; i < 30; i++) expect(f.filter(5, i / 30)).toBeCloseTo(5, 9);
    const g = new OneEuro(1, 0.05);
    let dev = 0;
    for (let i = 0; i < 300; i++) { const y = g.filter((i % 2 ? 1 : -1) * 0.5, i / 30); if (i > 30) dev = Math.max(dev, Math.abs(y)); }
    expect(dev).toBeLessThan(0.15);
    const h = new OneEuro(1, 0.05);
    let y = 0;
    for (let i = 0; i < 60; i++) y = h.filter(i < 10 ? 0 : 10, i / 30);
    expect(y).toBeGreaterThan(9);
  });
});

describe('skin tone', () => {
  it('removes a colour cast and exposure using the whites of the eyes', () => {
    // synthetic photo: skin albedo (0.45, 0.30, 0.22), sclera 0.7 grey, both under a green cast x exposure 0.3
    const W = 200, H = 200, cast = [0.8, 1.2, 0.5], exp = 0.3;
    const data = new Uint8ClampedArray(W * H * 4);
    const enc = (c: number) => Math.round(255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055));
    const lms = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.8 }));
    // eyes: square contours around (0.3, 0.3) and (0.7, 0.3), iris tiny
    const eye = (ids: number[], cx: number, ring: number[], ic: number) => {
      ids.forEach((id, k) => { const a = (2 * Math.PI * k) / ids.length; lms[id] = { x: cx + 0.08 * Math.cos(a), y: 0.3 + 0.04 * Math.sin(a) }; });
      lms[ic] = { x: cx, y: 0.3 };
      ring.forEach((id, k) => { const a = (Math.PI * k) / 2; lms[id] = { x: cx + 0.005 * Math.cos(a), y: 0.3 + 0.005 * Math.sin(a) }; });
    };
    eye([33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246], 0.3, [469, 470, 471, 472], 468);
    eye([263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466], 0.7, [474, 475, 476, 477], 473);
    for (const id of [50, 280, 205, 425, 123, 352, 151, 108, 337]) lms[id] = { x: 0.5, y: 0.7 };
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const inEye = Math.abs(y / H - 0.3) < 0.05 && (Math.abs(x / W - 0.3) < 0.09 || Math.abs(x / W - 0.7) < 0.09);
      const alb = inEye ? [0.7, 0.7, 0.7] : [0.45, 0.3, 0.22];
      for (let c = 0; c < 3; c++) data[(y * W + x) * 4 + c] = enc(alb[c] * cast[c] * exp);
      data[(y * W + x) * 4 + 3] = 255;
    }
    const t = skinTone({ width: W, height: H, data }, lms);
    expect(t.sclera).toBeDefined();
    // WB at 70 % strength: within ~25 % per channel, ordering r > g > b restored
    expect(t.albedo[0]).toBeGreaterThan(t.albedo[1]);
    expect(t.albedo[1]).toBeGreaterThan(t.albedo[2]);
    const L = 0.2126 * t.albedo[0] + 0.7152 * t.albedo[1] + 0.0722 * t.albedo[2], L0 = 0.2126 * 0.45 + 0.7152 * 0.3 + 0.0722 * 0.22;
    expect(Math.abs(L / L0 - 1)).toBeLessThan(0.25);
  });
});

describe('ears', () => {
  it('builds a finite ear of about the right size, placed on the head surface', () => {
    const e = earMesh();
    let lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < e.positions.length; i += 3) for (let c = 0; c < 3; c++) { lo[c] = Math.min(lo[c], e.positions[i + c]); hi[c] = Math.max(hi[c], e.positions[i + c]); }
    expect(hi[1] - lo[1]).toBeGreaterThan(0.05); // length (tilted) ~ 55-65 mm
    expect(hi[1] - lo[1]).toBeLessThan(0.07);
    expect(hi[0] - lo[0]).toBeLessThan(0.03); // protrusion
    for (const i of e.indices) expect(i).toBeLessThan(e.positions.length / 3);
    const m = new FaceSim(obj, { mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull }, muscles: [], collision: false });
    const c = canalPoint(skull.meta.condyles[1], m.mesh.rest, m.mesh.nNodes);
    const placed = placeEar(e, c, Math.sign(skull.meta.condyles[1][0]) as 1 | -1);
    expect(placed.positions.length).toBe(e.positions.length);
    expect(Math.abs(c[0])).toBeGreaterThan(0.06); // on the side of the head
  });
});
