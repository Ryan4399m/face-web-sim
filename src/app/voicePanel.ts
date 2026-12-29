// "Speak from a voice": load or record a clip, turn it into mouth motion on this computer, play both together.
import type { Pose } from '../sim/faceSim';
import { VOICE_FPS, VOICE_RATE, type VoiceTrack } from '../sim/voiceNet';
import { voicePoses } from '../sim/voicePose';
import type { FromVoice, ToVoice } from './voice.worker';

/** longest clip (s): the speech model's memory and time grow quickly beyond this */
const MAX_S = 30, MIN_S = 0.3;
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

export function initVoicePanel(o: { sideOf: (id: number) => number; ready: () => boolean; play: (poses: Pose[], fps: number) => void; stop: () => void }) {
  const record = $<HTMLButtonElement>('voiceRecord'), file = $<HTMLInputElement>('voiceFile'), play = $<HTMLButtonElement>('voicePlay'), size = $<HTMLInputElement>('voiceSize');
  const info = (t: string) => ($('voiceInfo').textContent = t);
  let worker: Worker | undefined, ctx: AudioContext | undefined, source: AudioBufferSourceNode | undefined;
  let clip: AudioBuffer | undefined, track: VoiceTrack | undefined, recorder: MediaRecorder | undefined, timer = 0, id = 0;

  const silence = () => { const s = source; source = undefined; if (s) { s.onended = null; s.stop(); } };
  const stop = () => { silence(); o.stop(); };

  async function start() {
    if (!clip || !track || !o.ready()) return;
    silence();
    ctx ??= new AudioContext();
    await ctx.resume();
    source = ctx.createBufferSource();
    source.buffer = clip;
    source.connect(ctx.destination);
    source.onended = () => { source = undefined; };
    o.play(voicePoses(track, VOICE_FPS, o.sideOf, +size.value), VOICE_FPS);
    source.start();
  }

  async function use(data: ArrayBuffer) {
    const mine = ++id;
    stop();
    track = undefined;
    play.disabled = true;
    try {
      info('Reading the audio…');
      ctx ??= new AudioContext();
      const buf = await ctx.decodeAudioData(data).catch(() => { throw new Error('This file has no audio that the browser can read.'); });
      if (buf.duration < MIN_S) throw new Error('The clip is too short.');
      if (buf.duration > MAX_S) throw new Error(`The clip is ${buf.duration.toFixed(0)} s long. Please use one of up to ${MAX_S} s.`);
      const off = new OfflineAudioContext(1, Math.ceil(buf.duration * VOICE_RATE), VOICE_RATE), s = off.createBufferSource();
      s.buffer = buf;
      s.connect(off.destination);
      s.start();
      const audio = (await off.startRendering()).getChannelData(0).slice();
      if (!audio.some((v) => Math.abs(v) > 1e-3)) throw new Error('The clip is silent. Check the microphone.');
      if (mine !== id) return;
      clip = buf;
      if (!worker) {
        worker = new Worker(new URL('./voice.worker.ts', import.meta.url), { type: 'module' });
        worker.onerror = (e) => info(`The speech model stopped: ${e.message || 'unknown error'}`);
        worker.onmessage = (ev: MessageEvent<FromVoice>) => {
          const m = ev.data;
          if (m.id !== id) return;
          if (m.type === 'progress') info(m.text);
          else if (m.type === 'error') info(m.message);
          else {
            track = m.track;
            play.disabled = false;
            info(`Ready: ${clip!.duration.toFixed(1)} s of speech.`);
            void start();
          }
        };
      }
      worker.postMessage({ id: mine, base: document.baseURI, audio } satisfies ToVoice, [audio.buffer]);
    } catch (e) {
      if (mine === id) info(e instanceof Error ? e.message : String(e));
    }
  }

  file.onchange = async () => {
    const f = file.files?.[0];
    file.value = '';
    if (f) await use(await f.arrayBuffer());
  };
  record.onclick = async () => {
    if (recorder) { recorder.stop(); return; }
    let mic: MediaStream;
    try {
      stop();
      mic = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch { info('The microphone is not available. Allow it in the browser, or load a file instead.'); return; }
    const parts: Blob[] = [], r = (recorder = new MediaRecorder(mic));
    r.ondataavailable = (e) => parts.push(e.data);
    r.onstop = async () => {
      clearTimeout(timer);
      recorder = undefined;
      record.textContent = '● Record';
      for (const t of mic.getTracks()) t.stop();
      await use(await new Blob(parts, { type: r.mimeType }).arrayBuffer());
    };
    r.start();
    timer = window.setTimeout(() => r.state === 'recording' && r.stop(), (MAX_S - 1) * 1e3);
    record.textContent = '■ Stop recording';
    info(`Recording, up to ${MAX_S - 1} s…`);
  };
  play.onclick = () => void start();
  $('voiceStop').onclick = stop;
  size.oninput = () => ($('voiceSizeVal').textContent = `${(+size.value).toFixed(2)}×`);
  return { silence };
}
