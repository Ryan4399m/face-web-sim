import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { buildFaceMesh, DEFAULT_FACE_OPTIONS } from '../src/sim/faceMesh';
import { alignDetection, carrierOf, fitJaw, headAngles, photoToPose, PHOTO_TARGET_IDS, type NormLandmark } from '../src/sim/photoPose';

const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const mesh = buildFaceMesh(obj, DEFAULT_FACE_OPTIONS);
const rest = mesh.rest;
const pivot = mesh.jawPivot;
const mouthY = mesh.mouthCenter[1];
const deg = Math.PI / 180;

/** Ground-truth expressive face: jaw rotation (lower face) + per-landmark offsets (m). */
function expressive(jaw: number, offsets: Record<number, number[]>): Float64Array {
  const x = new Float64Array(468 * 3);
  for (let i = 0; i < 468; i++) {
    const c = carrierOf(rest, i, jaw, pivot, mouthY);
    const d = offsets[i] ?? [0, 0, 0];
    for (let k = 0; k < 3; k++) x[i * 3 + k] = c[k] + d[k];
  }
  return x;
}

function rot(yaw: number, pitch: number, roll: number): number[] {
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch), cr = Math.cos(roll), sr = Math.sin(roll);
  const Rz = [cr, -sr, 0, sr, cr, 0, 0, 0, 1], Ry = [cy, 0, sy, 0, 1, 0, -sy, 0, cy], Rx = [1, 0, 0, 0, cp, -sp, 0, sp, cp];
  const mul = (a: number[], b: number[]) => a.map((_, k) => { const r = Math.floor(k / 3), c = k % 3; return a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c]; });
  return mul(Rz, mul(Ry, Rx));
}

/** Orthographic "camera": mesh (m) -> MediaPipe normalised landmarks for a W x H image. */
function photograph(x: Float64Array, W: number, H: number, R: number[], pxPerM: number, noisePx = 0, seed = 1): NormLandmark[] {
  let s = seed;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647 - 0.5) * 2;
  const out: NormLandmark[] = [];
  for (let i = 0; i < x.length / 3; i++) {
    const p = [x[i * 3], x[i * 3 + 1], x[i * 3 + 2]];
    const q = [0, 1, 2].map((r) => pxPerM * (R[r * 3] * p[0] + R[r * 3 + 1] * p[1] + R[r * 3 + 2] * p[2]) + noisePx * rnd());
    out.push({ x: (q[0] + W / 2) / W, y: -(q[1] - H * 0.45) / H, z: -q[2] / W });
  }
  return out;
}

const truthOffsets = { 61: [-0.008, 0.006, -0.003], 291: [0.008, 0.006, -0.003], 105: [0, 0.004, 0], 334: [0, 0.004, 0], 159: [0, -0.003, 0.001] };

describe('photo -> target pose', () => {
  it('recovers head pose and a neutral face exactly (zero offsets, zero jaw)', () => {
    const R = rot(25 * deg, -12 * deg, 8 * deg);
    const lm = photograph(expressive(0, {}), 1280, 720, R, 4000);
    const fit = alignDetection(lm, 1280, 720, rest);
    expect(fit.sim.rms).toBeLessThan(1e-9);
    const pose = photoToPose(fit, rest, pivot, mouthY);
    expect(pose.jaw).toBeLessThan(1e-9);
    for (const d of Object.values(pose.landmarks)) expect(Math.hypot(...d)).toBeLessThan(1e-9);
    const h = headAngles(fit.sim);
    expect(h.yaw / deg).toBeCloseTo(25, 6);
    expect(h.pitch / deg).toBeCloseTo(-12, 6);
    expect(h.roll / deg).toBeCloseTo(8, 6);
  });

  it('recovers jaw angle and landmark offsets under head rotation (< 0.01 mm, < 0.01 deg)', () => {
    const jaw = 10 * deg;
    const x = expressive(jaw, truthOffsets);
    const lm = photograph(x, 1920, 1080, rot(-20 * deg, 10 * deg, -5 * deg), 6000);
    const fit = alignDetection(lm, 1920, 1080, rest);
    const pose = photoToPose(fit, rest, pivot, mouthY);
    expect(Math.abs(pose.jaw - jaw) / deg).toBeLessThan(0.01);
    for (const id of PHOTO_TARGET_IDS) {
      const want = (truthOffsets as Record<number, number[]>)[id] ?? [0, 0, 0];
      const err = Math.hypot(...pose.landmarks[id].map((v, k) => v - want[k]));
      expect(err).toBeLessThan(1e-5);
    }
  });

  it('a neutral reference of the same person removes face-shape differences', () => {
    // "person" = rest mesh with a different face shape (wider by 8 %, longer nose)
    const person = (x: Float64Array) => x.map((v, k) => (k % 3 === 0 ? v * 1.08 : k % 3 === 2 && x[k - 1] > -0.01 ? v + 0.004 : v));
    const W = 1280, H = 960, R = rot(10 * deg, 0, 0);
    const neutral = alignDetection(photograph(person(expressive(0, {})), W, H, R, 5000), W, H, rest);
    const expr = alignDetection(photograph(person(expressive(0, truthOffsets)), W, H, rot(-5 * deg, 4 * deg, 0), 5200), W, H, rest);
    const without = photoToPose(expr, rest, pivot, mouthY);
    const withRef = photoToPose(expr, rest, pivot, mouthY, { neutral: neutral.aligned });
    const errOf = (p: typeof without) => Math.max(...PHOTO_TARGET_IDS.map((id) => {
      const want = (truthOffsets as Record<number, number[]>)[id] ?? [0, 0, 0];
      return Math.hypot(...p.landmarks[id].map((v, k) => v - want[k]));
    }));
    // with a neutral photo the error is ~ the 8 % shape difference times the offset (< 1 mm);
    // without it the generic mesh's shape mismatch shows up directly (several mm)
    expect(errOf(withRef)).toBeLessThan(0.001);
    expect(errOf(without)).toBeGreaterThan(errOf(withRef) * 3);
  });

  it('pixel noise of 1 px on a 300 px-wide face gives sub-millimetre target error', () => {
    const x = expressive(6 * deg, truthOffsets);
    const lm = photograph(x, 640, 480, rot(0, 0, 0), 2000, 1, 7); // face ~ 0.15 m * 2000 px/m = 300 px
    const pose = photoToPose(alignDetection(lm, 640, 480, rest), rest, pivot, mouthY);
    expect(Math.abs(pose.jaw - 6 * deg) / deg).toBeLessThan(1);
    const errs = PHOTO_TARGET_IDS.map((id) => {
      const want = (truthOffsets as Record<number, number[]>)[id] ?? [0, 0, 0];
      return Math.hypot(...pose.landmarks[id].map((v, k) => v - want[k]));
    });
    expect(Math.max(...errs)).toBeLessThan(0.001);
  });

  it('jaw fit is the inverse of the carrier rotation', () => {
    const a = expressive(0, {}), b = expressive(13 * deg, {});
    expect(fitJaw(a, b, pivot) / deg).toBeCloseTo(13, 9);
  });
});
