import { existsSync, readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { lerpPose } from '../src/sim/faceSim';
import { DEFAULT_VISEMES, visemePose } from '../src/sim/visemes';
import { normalizeAudio, parseVoiceNet, runVoiceNet } from '../src/sim/voiceNet';
import { poseInTrack, voicePoses } from '../src/sim/voicePose';
import { SOUND_SHAPES } from '../src/sim/voiceShapes.data';
import { MEASURED_VISEMES } from '../src/sim/speech';

const sideOf = (id: number) => ([61, 40, 81, 91, 178].includes(id) ? -1 : 1);
const b = readFileSync(new URL('../public/data/voice-net.bin', import.meta.url));
const net = parseVoiceNet(b.buffer.slice(b.byteOffset, b.byteOffset + b.length) as ArrayBuffer);
const ONE = [1, 1, 1, 1, 1, 1], held = (y: number[], n = 31) => Array.from({ length: n }, () => y);

describe('speaking from a voice (decision log 47)', () => {
  it('the network file loads and gives 30 frames a second, 6 finite channels', () => {
    expect(net.nets.length).toBe(3);
    expect(net.nPca).toBe(64);
    const hidden = new Float32Array(49 * 768).map((_, i) => Math.sin(i * 0.37)), t = runVoiceNet(net, hidden, 1);
    expect(t.length).toBe(31);
    expect(t.every((f) => f.length === 6 && f.every(Number.isFinite))).toBe(true);
  });
  it('gives the numbers of an independent Python version', () => {
    // an independent numpy version of the network (same weights) on hidden[f][d] = sin(0.1 f + 0.01 d), 1 s
    const f = new URL('./voice-expected.json', import.meta.url);
    expect(existsSync(f)).toBe(true);
    const want: number[][] = JSON.parse(readFileSync(f, 'utf8'));
    const hidden = new Float32Array(49 * 768).map((_, i) => Math.sin(0.1 * Math.floor(i / 768) + 0.01 * (i % 768))), got = runVoiceNet(net, hidden, 1);
    const worst = Math.max(...want.flatMap((r, i) => r.map((v, c) => Math.abs(v - got[i][c]))));
    expect(worst).toBeLessThan(0.02); // mm
  });
  it('audio is scaled to zero mean and unit variance', () => {
    const y = normalizeAudio(new Float32Array(1000).map((_, i) => 0.2 + 0.01 * Math.sin(i)));
    expect(y.reduce((a, v) => a + v, 0) / 1000).toBeCloseTo(0, 4);
    expect(y.reduce((a, v) => a + v * v, 0) / 1000).toBeCloseTo(1, 2);
  });
  it('starts and ends at rest', () => {
    const p = voicePoses(held(SOUND_SHAPES.AA), 30, sideOf, 1, ONE), rest = visemePose(DEFAULT_VISEMES[0], sideOf);
    for (const q of [p[0], p[p.length - 1]]) expect(q.jaw).toBeCloseTo(rest.jaw, 6);
    expect(p[15].jaw).toBeGreaterThan(rest.jaw + 0.03);
  });
  it('the measured shape of a sound gives nearly the pose of that sound', () => {
    for (const n of ['AA', 'IY', 'UW', 'M']) {
      const p = voicePoses(held(SOUND_SHAPES[n]), 30, sideOf, 1, ONE)[15], q = visemePose(MEASURED_VISEMES.find((v) => v.name === n)!, sideOf);
      expect(Math.abs(p.jaw - q.jaw) * 57.3).toBeLessThan(1); // deg
      for (const id of [13, 14, 61, 291]) for (let c = 0; c < 3; c++) expect(Math.abs(p.landmarks[id][c] - q.landmarks[id][c]) * 1e3).toBeLessThan(2.5); // mm; a mix of several sounds, not that sound alone
    }
  });
  it('moves smoothly when the wanted motion does, and activations stay in 0..1', () => {
    const y = Array.from({ length: 61 }, (_, i) => SOUND_SHAPES.AA.map((v, c) => v + (SOUND_SHAPES.UW[c] - v) * (i / 60)));
    const p = voicePoses(y, 30, sideOf, 1.5);
    for (let i = 8; i < 53; i++) for (const id of [13, 14, 61]) for (let c = 0; c < 3; c++) expect(Math.abs(p[i + 1].landmarks[id][c] - p[i].landmarks[id][c]) * 1e3).toBeLessThan(1);
    expect(p.every((q) => Object.values(q.muscles!).every((a) => a >= 0 && a <= 1))).toBe(true);
  });
  it('reads poses between frames and holds the ends', () => {
    const p = voicePoses(held(SOUND_SHAPES.AA), 30, sideOf);
    expect(poseInTrack(p, 30, 2.5 / 30, lerpPose).jaw).toBeCloseTo((p[2].jaw + p[3].jaw) / 2, 6);
    expect(poseInTrack(p, 30, 99, lerpPose)).toBe(p[p.length - 1]);
    expect(poseInTrack(p, 30, -1, lerpPose)).toBe(p[0]);
  });
});
