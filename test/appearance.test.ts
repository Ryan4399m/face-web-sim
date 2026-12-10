import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { FaceSim } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { layerSurfaces, renderMeshes } from '../src/sim/layers';
import { bindSplats, chartMask, delight, demoAlbedo, fitSplats, makeImg, mediapipeUV, psnr, renderSplats, skinRenderUV, splatFrames, unwrapPhoto, type Img } from '../src/sim/appearance';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const { uv, tris } = mediapipeUV(obj);

describe('skin appearance (decision log 29)', () => {
  it('reads one UV per MediaPipe landmark from the canonical model', () => {
    expect(uv.length).toBe(468 * 2);
    for (const v of uv) { expect(Number.isFinite(v)).toBe(true); expect(v).toBeGreaterThanOrEqual(0); expect(v).toBeLessThanOrEqual(1); }
    expect(tris.length / 3).toBe(898);
  });

  it('gives every render-skin vertex a UV, for the face mask and the full head', () => {
    for (const mesh of [DEFAULT_FACE_OPTIONS, { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' as const } }]) {
      const sim = new FaceSim(obj, { mesh });
      const r = renderMeshes(sim.mesh, sim.model, layerSurfaces(sim.mesh, sim.model.fiber)).skin;
      const ruv = skinRenderUV(sim.mesh.rest, sim.mesh.skinTris, uv);
      expect(ruv.length).toBe(r.rest.length);
      // landmark vertices keep their own UV and full face weight
      for (const id of [1, 13, 61, 291]) { expect(ruv[id * 3]).toBeCloseTo(uv[id * 2], 6); expect(ruv[id * 3 + 2]).toBe(1); }
    }
  });

  it('renders a constant colour exactly with normalised splats', () => {
    const img = makeImg(64, 64, [0.3, 0.5, 0.7]);
    const s = fitSplats(img, 40);
    const r = renderSplats(s, 64, 128);
    for (let i = 0; i < 128 * 128; i++) for (let k = 0; k < 3; k++) expect(r.data[i * 3 + k]).toBeCloseTo([0.3, 0.5, 0.7][k], 5);
  });

  it('adaptive splats beat a uniform grid of the same count; colour sweeps help', () => {
    const A = demoAlbedo(256, uv, tris);
    const err = (o: Parameters<typeof fitSplats>[2]) => { const s = fitSplats(A, 1024, o); return psnr(renderSplats(s, 256, 256).data, A.data, 256 * 256, A.mask); };
    const adaptive = err({ overlap: 0.4, maxAspect: 4 }), uniform = err({ layout: 'uniform', overlap: 0.4 }), noSweep = err({ overlap: 0.4, maxAspect: 4, sweeps: 0 });
    expect(adaptive).toBeGreaterThan(uniform + 1.5);
    expect(adaptive).toBeGreaterThan(noSweep);
  });

  it('carries bound splats exactly under an affine motion of the skin', () => {
    const sim = new FaceSim(obj, {});
    const r = renderMeshes(sim.mesh, sim.model, layerSurfaces(sim.mesh, sim.model.fiber)).skin;
    const ruv = skinRenderUV(sim.mesh.rest, sim.mesh.skinTris, uv);
    const A = demoAlbedo(128, uv, tris);
    const b = bindSplats(fitSplats(A, 300), 128, ruv, r.tris);
    expect(b.n).toBeGreaterThan(200);
    const M = [1.05, 0.04, 0, -0.02, 0.97, 0.03, 0.01, 0, 1.02], t = [0.002, -0.001, 0.004];
    const moved = new Float32Array(r.rest.length);
    for (let i = 0; i < r.rest.length / 3; i++) for (let k = 0; k < 3; k++) moved[i * 3 + k] = M[k * 3] * r.rest[i * 3] + M[k * 3 + 1] * r.rest[i * 3 + 1] + M[k * 3 + 2] * r.rest[i * 3 + 2] + t[k];
    const f0 = new Float32Array(b.n * 12), f1 = new Float32Array(b.n * 12);
    splatFrames(b, r.rest, f0); splatFrames(b, moved, f1);
    for (let s = 0; s < b.n; s++) for (let k = 0; k < 3; k++) {
      const o = s * 12, lin = (q: number) => M[k * 3] * f0[o + q] + M[k * 3 + 1] * f0[o + q + 1] + M[k * 3 + 2] * f0[o + q + 2];
      expect(Math.abs(f1[o + k] - lin(0) - t[k])).toBeLessThan(1e-5); // centre (float32 positions: 10 µm)
      expect(Math.abs(f1[o + 3 + k] - lin(3))).toBeLessThan(1e-5); // axis 1
      expect(Math.abs(f1[o + 6 + k] - lin(6))).toBeLessThan(1e-5); // axis 2
    }
  });

  it('unwraps a frontal "photo" of the chart back into the chart', () => {
    // the photo is the albedo itself, landmarks at their UV (image y down = 1 - v)
    const A = demoAlbedo(256, uv, tris);
    const W = 256, px = new Uint8ClampedArray(W * W * 4);
    for (let y = 0; y < W; y++) for (let x = 0; x < W; x++) { const i = ((W - 1 - y) * W + x) * 3, o = (y * W + x) * 4; for (let k = 0; k < 3; k++) px[o + k] = Math.round(A.data[i + k] * 255); px[o + 3] = 255; }
    const lms = Array.from({ length: 468 }, (_, i) => ({ x: uv[i * 2], y: 1 - uv[i * 2 + 1] }));
    const un = unwrapPhoto({ width: W, height: W, data: px }, lms, uv, tris, W);
    expect(psnr(un.data, A.data, W * W, chartMask(W, uv, tris))).toBeGreaterThan(35);
  });

  it('removes a smooth shading ramp from an unwrapped photo', () => {
    const W = 128, img: Img = makeImg(W, W), seen = new Uint8Array(W * W).fill(1);
    for (let y = 0; y < W; y++) for (let x = 0; x < W; x++) { const s = 0.5 + 0.5 * (x / W); for (let k = 0; k < 3; k++) img.data[(y * W + x) * 3 + k] = [0.8, 0.6, 0.5][k] * s; }
    const d = delight(img, seen, 8);
    const left = d.data[(64 * W + 20) * 3], right = d.data[(64 * W + 108) * 3];
    expect(Math.abs(left - right) / right).toBeLessThan(0.05); // was 0.55 / 0.92
  });
});
