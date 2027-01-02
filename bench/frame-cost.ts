// Time per frame while speaking, split by what the lips may touch (decision log 59). One variant at a time in one process.
// VARIANTS=app,no-teeth,... WORDS="a|b"   Run: npx tsx bench/frame-cost.ts
import { driveSim } from './lib/driveSim';
import * as drive from '../src/sim/muscleDrive';
import { nearestStats, type ContactOptions } from '../src/sim/contact';
import { coarticulate, MEASURED_VISEMES as M, parseDictionary, speechSegments, speechTimeline, textToSounds } from '../src/sim/speech';
import { pack } from '../tools/pack-cmudict.mjs';

const dict = parseDictionary(pack()), lead = (drive as { DRIVE?: { lead: number } }).DRIVE?.lead ?? 0;
const words = (process.env.WORDS ?? 'blue spoon|the mushroom is under the blue trampoline|my papa wants to move the boat').split('|');
const MO = drive.MUSCLE_ONLY.collision as ContactOptions;
const variants: Record<string, () => ReturnType<typeof driveSim>> = {
  app: () => { const s = driveSim('muscles'); s.sim.setTeeth(true); return s; },
  'no teeth': () => { const s = driveSim('muscles'); s.sim.setTeeth(false); return s; },
  'teeth, lips pass through each other': () => driveSim('muscles', { collision: { ...MO, lips: false } }),
  'smooth wall only, no crowns': () => driveSim('muscles', { collision: { ...MO, crownsForWallNodes: false } }),
  'no collisions': () => { const s = driveSim('muscles'); s.sim.collisionsEnabled = false; return s; },
};
const pick = process.env.VARIANTS?.split(',') ?? Object.keys(variants);
for (const name of pick) {
  const s = variants[name](), ms: number[] = [];
  nearestStats.calls = nearestStats.rigid = nearestStats.cand = nearestStats.brute = 0;
  for (const w of words) {
    const seg = speechSegments(speechTimeline(textToSounds(w, M, false, dict).sounds, M), M, s.sideOf), f = coarticulate(seg);
    s.reset();
    for (let i = 0; i < 20; i++) s.frame(f(0));
    for (let i = 0; i / 60 < seg.at(-1)!.end; i++) { const t = performance.now(); s.frame(f(i / 60 + lead)); ms.push(performance.now() - t); }
  }
  ms.sort((a, b) => a - b);
  const q = (p: number) => ms[Math.floor(ms.length * p)].toFixed(1);
  console.log(`${name}: mean ${(ms.reduce((a, b) => a + b) / ms.length).toFixed(1)} median ${q(0.5)} p95 ${q(0.95)} ms, ${ms.length} frames, ${Math.round(nearestStats.calls / ms.length)} distance queries a frame (${Math.round(nearestStats.rigid / ms.length)} against bone and teeth)`);
}
