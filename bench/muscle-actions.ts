// Does each muscle pull the way anatomy says? (decision log 39)
// Run: npx tsx bench/muscle-actions.ts   (MUSCLES=v1 for the first set)
// Each muscle (both sides) at activation 0.6, 20-frame minimum-jerk ramp + 40-frame hold from
// neutral, app simulator (rigid scalp, skull, collisions, no teeth). At the skin node nearest
// the muscle's measuring point (src/sim/muscleActions.ts) the frontal-plane (x, y) displacement
// is compared with the expected direction: cos >= 0.5 and >= 0.3 mm counts as correct.
import { readFileSync, writeFileSync } from 'node:fs';
import { FaceSim } from '../src/sim/faceSim';
import { DEFAULT_FACE_OPTIONS, DEFAULT_HEAD } from '../src/sim/faceMesh';
import { decodeSkull } from '../src/sim/skull';
import { GENERIC_MUSCLES, GENERIC_MUSCLES_V1 } from '../src/sim/anatomy';
import { measureAction, MUSCLE_ACTIONS } from '../src/sim/muscleActions';

const which = process.env.MUSCLES ?? 'v2';
const obj = readFileSync(new URL('../public/data/canonical_face_model.obj', import.meta.url), 'utf8');
const skull = decodeSkull(readFileSync(new URL('../public/anatomy/skull.bin', import.meta.url)));
const sim = new FaceSim(obj, { h: 1 / 60, maxIters: 6, mesh: { ...DEFAULT_FACE_OPTIONS, head: { ...DEFAULT_HEAD, scalp: 'rigid' }, skull }, muscles: which === 'v1' ? GENERIC_MUSCLES_V1 : GENERIC_MUSCLES, teethSetback: 0.006 });
sim.setTeeth(false);
const rows: Record<string, unknown>[] = [];
let ok = 0, n = 0;
for (const a of MUSCLE_ACTIONS) {
  for (const side of ['R', 'L'] as const) {
    const name = sim.muscleNames.includes(a.muscle) ? a.muscle : `${a.muscle} ${side}`;
    if (!sim.muscleNames.includes(name)) { if (side === 'R') rows.push({ muscle: a.muscle, au: a.au, result: 'not in this muscle set' }); continue; }
    if (name === a.muscle && side === 'L') continue; // midline muscle: once, measured on the right
    const r = measureAction(sim, a, name, side === 'R' ? 1 : -1);
    const pass = r.pass;
    n++; if (pass) ok++;
    rows.push({ muscle: name, au: a.au, node: r.node, moveMm: r.moveMm.map((v) => +v.toFixed(2)), frontalMm: +r.frontalMm.toFixed(2), cos: +r.cos.toFixed(2), pass });
    console.log(JSON.stringify(rows[rows.length - 1]));
  }
}
console.log(`${which}: ${ok} of ${n} muscle instances pull the expected way`);
writeFileSync(new URL(`./results/muscle-actions-${which}.json`, import.meta.url), JSON.stringify({ which, ok, n, rows }, null, 1));
