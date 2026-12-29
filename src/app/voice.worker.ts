/// <reference lib="webworker" />
// Audio -> mouth motion, off the main thread. The speech model is downloaded the first time and kept in the browser's cache.
import * as ort from 'onnxruntime-web/wasm';
import { normalizeAudio, parseVoiceNet, runVoiceNet, type VoiceNet, type VoiceTrack } from '../sim/voiceNet';

export type ToVoice = { id: number; base: string; audio: Float32Array };
export type FromVoice =
  | { type: 'progress'; id: number; text: string }
  | { type: 'track'; id: number; track: VoiceTrack }
  | { type: 'error'; id: number; message: string };

const CACHE = 'face-web-sim-voice-v1';
const post = (m: FromVoice) => (self as unknown as Worker).postMessage(m);

async function download(url: string, onPart: (mb: number, total: number) => void): Promise<Uint8Array> {
  const cache = await caches?.open(CACHE).catch(() => undefined);
  const hit = await cache?.match(url);
  if (hit) return new Uint8Array(await hit.arrayBuffer());
  const res = await fetch(url);
  // a site built without the model may answer with its index page
  if (!res.ok || /html/.test(res.headers.get('content-type') ?? '')) throw new Error('This copy of the site was built without the speech model (see README, "Speak from a voice").');
  const total = +(res.headers.get('content-length') ?? 0), parts: Uint8Array[] = [], reader = res.body!.getReader();
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    n += value.length;
    onPart(n / 1e6, total / 1e6);
  }
  const all = new Uint8Array(n);
  let o = 0;
  for (const p of parts) { all.set(p, o); o += p.length; }
  await cache?.put(url, new Response(all)).catch(() => undefined); // private windows may refuse
  return all;
}

let ready: Promise<{ session: ort.InferenceSession; net: VoiceNet }> | undefined;
async function load(base: string, id: number) {
  ort.env.wasm.numThreads = 1; // threads need headers that GitHub Pages does not send
  const net = await fetch(new URL('data/voice-net.bin', base)).then((r) => { if (!r.ok) throw new Error(`voice network: ${r.status}`); return r.arrayBuffer(); }).then(parseVoiceNet);
  let last = -1;
  const model = await download(new URL('models/voice-model.onnx', base).href, (mb, total) => {
    if (Math.floor(mb) !== last) { last = Math.floor(mb); post({ type: 'progress', id, text: `Downloading the speech model (first time only): ${last}${total ? ` of ${Math.round(total)}` : ''} MB` }); }
  });
  post({ type: 'progress', id, text: 'Starting the speech model…' });
  return { session: await ort.InferenceSession.create(model, { executionProviders: ['wasm'] }), net };
}

self.onmessage = async (ev: MessageEvent<ToVoice>) => {
  const { id, base, audio } = ev.data;
  try {
    ready ??= load(base, id).catch((e) => { ready = undefined; throw e; });
    const { session, net } = await ready;
    post({ type: 'progress', id, text: 'Listening to the voice…' });
    const x = normalizeAudio(audio);
    const { h } = await session.run({ input_values: new ort.Tensor('float32', x, [1, x.length]) });
    post({ type: 'track', id, track: runVoiceNet(net, h.data as Float32Array, x.length / 16000) });
    h.dispose();
  } catch (e) {
    post({ type: 'error', id, message: e instanceof Error ? e.message : String(e) });
  }
};
