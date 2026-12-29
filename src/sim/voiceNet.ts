// Voice -> mouth motion (decision log 47). A pretrained speech model (first 7 layers of WavLM base+, frozen) turns the
// audio into 768 numbers every 20 ms; this small network, trained on 13 recorded speakers, turns those into the
// positions of the lips and chin. Pure code, so the browser worker, the tests and the benches run the same thing.

/** mm from rest on the app's face, 30 per second. Order as SPEECH_CHANNELS: upper lip up, lower lip down, mouth width, upper lip forward, lower lip forward, chin down. */
export type VoiceTrack = number[][];
export const VOICE_FPS = 30;
export const VOICE_RATE = 16000;
/** the speech model's frames: one every 320 samples, centred on sample 200 */
const HOP = 320, CENTRE = 200, CHANNELS = 6, KERNEL = 5, OUT_SCALE = 3;
/** mouth width of the app's face (mm); the recorded speakers' is in the file */
const APP_WIDTH = 49.3;

interface Conv { w: Float32Array; b: Float32Array }
interface Net { mu: Float32Array; sd: Float32Array; w0: Float32Array; b0: Float32Array; conv: Conv[]; wo: Float32Array; bo: Float32Array }
export interface VoiceNet { scale: number; dilations: number[]; pcaMean: Float32Array; pca: Float32Array; nPca: number; nets: Net[] }

const half = (h: number) => {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
  return e === 0 ? s * f * 2 ** -24 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * 2 ** (e - 15);
};

/** File: uint32 header length, JSON header, then little-endian float16 arrays in header order (tools/multiface/speech/net.py EXPORT). */
export function parseVoiceNet(buf: ArrayBuffer): VoiceNet {
  const n = new DataView(buf).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))) as { seeds: number; width: number; dilations: number[]; arrays: [string, number[]][] };
  const u = new Uint16Array(buf, 4 + n), a: Record<string, Float32Array> = {};
  let o = 0;
  for (const [name, shape] of head.arrays) {
    const len = shape.reduce((x, y) => x * y, 1);
    a[name] = Float32Array.from(u.subarray(o, o + len), half);
    o += len;
  }
  if (o !== u.length) throw new Error('voice network file is damaged');
  return {
    scale: APP_WIDTH / head.width, dilations: head.dilations, pcaMean: a.pcaMean, pca: a.pca, nPca: a.pca.length / a.pcaMean.length,
    nets: Array.from({ length: head.seeds }, (_, i) => ({
      mu: a[`${i}.mu`], sd: a[`${i}.sd`], w0: a[`${i}.w0`], b0: a[`${i}.b0`], wo: a[`${i}.wo`], bo: a[`${i}.bo`],
      conv: head.dilations.map((_, j) => ({ w: a[`${i}.w${j + 1}`], b: a[`${i}.b${j + 1}`] })),
    })),
  };
}

/** zero mean, unit variance: what the speech model expects */
export function normalizeAudio(x: Float32Array): Float32Array {
  let m = 0, v = 0;
  for (const s of x) m += s;
  m /= x.length || 1;
  for (const s of x) v += (s - m) ** 2;
  const k = 1 / Math.sqrt(v / (x.length || 1) + 1e-7);
  return x.map((s) => (s - m) * k);
}

/** tanh form of GELU, as in training */
const gelu = (x: number) => 0.5 * x * (1 + Math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)));

/** hidden = the speech model's output, frames x 768; seconds = length of the clip */
export function runVoiceNet(net: VoiceNet, hidden: Float32Array, seconds: number): VoiceTrack {
  const D = net.pcaMean.length, nh = hidden.length / D, T = Math.max(1, Math.floor(seconds * VOICE_FPS) + 1), P = net.nPca;
  if (nh < 1) return Array.from({ length: T }, () => new Array(CHANNELS).fill(0));
  const x = new Float32Array(T * P);
  for (let t = 0; t < T; t++) {
    const u = Math.min(nh - 1, Math.max(0, ((t / VOICE_FPS) * VOICE_RATE - CENTRE) / HOP)), i = Math.min(nh - 1, Math.floor(u)), j = Math.min(nh - 1, i + 1), f = u - i;
    for (let d = 0; d < D; d++) {
      const v = hidden[i * D + d] * (1 - f) + hidden[j * D + d] * f - net.pcaMean[d];
      for (let p = 0; p < P; p++) x[t * P + p] += v * net.pca[d * P + p];
    }
  }
  const out: VoiceTrack = Array.from({ length: T }, () => new Array(CHANNELS).fill(0));
  for (const q of net.nets) {
    const H = q.b0.length;
    let h = new Float32Array(T * H);
    for (let t = 0; t < T; t++) for (let c = 0; c < H; c++) {
      let s = q.b0[c];
      for (let p = 0; p < P; p++) s += ((x[t * P + p] - q.mu[p]) / q.sd[p]) * q.w0[p * H + c];
      h[t * H + c] = gelu(s);
    }
    q.conv.forEach(({ w, b }, l) => {
      const g = h.slice(), row = new Float32Array(H);
      for (let t = 0; t < T; t++) {
        row.set(b);
        for (let k = 0; k < KERNEL; k++) {
          const s = t + (k - 2) * net.dilations[l];
          if (s < 0 || s >= T) continue;
          for (let a = 0; a < H; a++) {
            const v = h[s * H + a], o = (k * H + a) * H;
            for (let c = 0; c < H; c++) row[c] += v * w[o + c];
          }
        }
        for (let c = 0; c < H; c++) g[t * H + c] += gelu(row[c]);
      }
      h = g;
    });
    for (let t = 0; t < T; t++) for (let c = 0; c < CHANNELS; c++) {
      let s = q.bo[c];
      for (let a = 0; a < H; a++) s += h[t * H + a] * q.wo[a * CHANNELS + c];
      out[t][c] += (s * OUT_SCALE * net.scale) / net.nets.length;
    }
  }
  return out;
}
