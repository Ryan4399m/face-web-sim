// The lab's pose set and transition rules (lab paper: Table 1 = 25 poses,
// Table 2 = transition matrix between action units (AUs) and phonemes).
//
// Poses are built from landmark offsets (brows, eyelids, cheeks, lips) and the jaw,
// i.e. the same controls the lab moves to set a target pose. Since section 26 the
// landmark motion comes from blends of Face Cap ARKit shapes; the blend weights are
// ASSUMPTIONS to be calibrated against the lab's recordings; the transition rules
// are copied from Table 2.

import type { Pose } from './faceSim';
import { muscleTargets } from './muscleTargets';
import { arkitPose, type Weights } from './arkit';
import { visemeSkinPose, LIP_LANDMARKS, LIP_UPPER, LIP_LOWER, REST_CLOSE_MM, type Viseme } from './visemes';

type V3 = [number, number, number];

export const BROW_INNER = { R: 107, L: 336 };
export const BROW_MID = { R: 105, L: 334 };
// on the frontalis (70/300, the brow tail, lies outside every muscle of the generic anatomy)
export const BROW_OUTER = { R: 63, L: 293 };
export const LID_UPPER = { R: 159, L: 386 };
export const LID_LOWER = { R: 145, L: 374 };
// orbital part of orbicularis oculi below the eye (cheek raiser, AU6); was 205/425 on
// the zygomaticus, but landmarks stay on the lip, eye and forehead muscles (section 19)
export const CHEEK = { R: 230, L: 450 };
export const CORNER = { R: 61, L: 291 };

/** Every landmark any lab pose uses (kept constant so transitions never refactor the solver matrix). */
export const LAB_LANDMARKS = [
  ...LIP_LANDMARKS,
  ...[BROW_INNER, BROW_MID, BROW_OUTER, LID_UPPER, LID_LOWER, CHEEK].flatMap((p) => [p.R, p.L]),
];


/**
 * Single action units as blends of Face Cap ARKit shapes (section 26). The shapes
 * give each landmark's direction of motion (artist-made, not my estimate); the
 * weights, i.e. how strong each lab pose is, are ASSUMPTIONS to calibrate.
 */
const AUS: Record<string, Weights> = {
  AU6: { cheekSquint_L: 1, cheekSquint_R: 1, eyeSquint_L: 0.3, eyeSquint_R: 0.3 }, // cheek raiser
  AU12: { mouthSmile_L: 0.7, mouthSmile_R: 0.7 }, // lip corner puller (smile)
  AU12L: { mouthSmile_L: 0.7 }, // left smile
  AU22: { mouthFunnel: 0.7 }, // lip funneler ("WUU", pucker)
  AU7: { eyeSquint_L: 0.8, eyeSquint_R: 0.8 }, // lid tightener
  AU25: { jawOpen: 0.15, mouthLowerDown_L: 0.3, mouthLowerDown_R: 0.3 }, // lips part
  AU4: { browDown_L: 0.7, browDown_R: 0.7 }, // brow lowerer
  AU1: { browInnerUp: 0.5 }, // inner brow raiser
  AU2: { browOuterUp_L: 0.5, browOuterUp_R: 0.5 }, // outer brow raiser
  AU2L: { browOuterUp_L: 0.5 },
  AU2R: { browOuterUp_R: 0.5 },
  AU25ii: { jawOpen: 0.3, mouthLowerDown_L: 0.4, mouthLowerDown_R: 0.4, mouthUpperUp_L: 0.2, mouthUpperUp_R: 0.2 }, // lips part, stronger
  AU12max: { mouthSmile_L: 1, mouthSmile_R: 1 },
};

export interface LabPose {
  index: number;
  name: string;
  description: string;
  /** AUs combined (summed offsets) or a phoneme name from the viseme table */
  aus?: string[];
  phoneme?: string;
  /** group used by the transition matrix */
  group: string;
}

/** Lab paper Table 1. */
export const LAB_POSES: LabPose[] = [
  { index: 1, name: 'AU 0', description: 'Neutral pose', aus: [], group: 'AU0' },
  { index: 2, name: 'AU 6', description: 'Cheek raiser / Cheese', aus: ['AU6'], group: 'AU6' },
  { index: 3, name: 'AU 12', description: 'Smile', aus: ['AU12'], group: 'AU12' },
  { index: 4, name: 'AU 12L', description: 'Left asymmetric smile', aus: ['AU12L'], group: 'AU12L' },
  { index: 5, name: 'AU 22', description: 'WUU sound / Pucker', aus: ['AU22'], group: 'AU22' },
  { index: 6, name: 'AU 7', description: 'Lid tightener / Squint', aus: ['AU7'], group: 'AU7' },
  { index: 7, name: 'AU 25', description: 'Lips part / Open mouth', aus: ['AU25'], group: 'AU25' },
  { index: 8, name: 'AU 4', description: 'Brow lowerer / Frown / Sad', aus: ['AU4'], group: 'AU4' },
  { index: 9, name: 'AU 1', description: 'Inner brow raiser', aus: ['AU1'], group: 'AU1' },
  { index: 10, name: 'AU 2', description: 'Outer brow raiser', aus: ['AU2'], group: 'AU2' },
  { index: 11, name: 'AU 2L', description: 'Left outer brow raiser', aus: ['AU2L'], group: 'AU2L' },
  { index: 12, name: 'AU 2R', description: 'Right outer brow raiser', aus: ['AU2R'], group: 'AU2R' },
  { index: 13, name: 'AU 1+2', description: 'Raise eyebrows', aus: ['AU1', 'AU2'], group: 'AU1+2' },
  { index: 14, name: 'AU 12+25', description: 'Smile and open mouth', aus: ['AU12', 'AU25'], group: 'AU12+25' },
  { index: 15, name: 'AU 1+2+25', description: 'Surprise', aus: ['AU1', 'AU2', 'AU25'], group: 'AU1+2+25' },
  { index: 16, name: 'AU 12L+2L', description: 'Left asymmetric smile and brow', aus: ['AU12L', 'AU2L'], group: 'AU12L+2L' },
  { index: 17, name: 'AU 6+12+25ii', description: 'Cheese (maximum) / Happy', aus: ['AU6', 'AU12max', 'AU25ii'], group: 'Cmb' },
  { index: 18, name: 'Phoneme N', description: 'net', phoneme: 'N', group: 'N' },
  { index: 19, name: 'Phoneme AA', description: 'pot', phoneme: 'AA', group: 'AA' },
  { index: 20, name: 'Phoneme T', description: 'test', phoneme: 'T', group: 'T' },
  { index: 21, name: 'Phoneme IY', description: 'beat', phoneme: 'IY', group: 'IY' },
  { index: 22, name: 'Phoneme V', description: 'vet', phoneme: 'V', group: 'V' },
  { index: 23, name: 'Phoneme Y', description: 'yet', phoneme: 'Y', group: 'Y' },
  { index: 24, name: 'Phoneme UW', description: 'lute', phoneme: 'UW', group: 'UW' },
  { index: 25, name: 'Phoneme EH', description: 'bet', phoneme: 'EH', group: 'EH' },
];

/** Columns/rows of lab paper Table 2, in its order. */
export const MATRIX_GROUPS = ['AU0', 'AU6', 'AU12', 'AU22', 'AU12L', 'AU7', 'AU25', 'AU4', 'AU1', 'AU2', 'AU2L', 'AU2R', 'Cmb', 'N', 'AA', 'EH', 'T', 'IY', 'V', 'Y', 'UW'] as const;

// One string per source row, one character per target column:
//   o = verified transition (•), x = explicitly restricted (×), . = no path (blank), - = same pose
const ROWS: Record<string, string> = {
  //      AU0 6 12 22 12L 7 25 4 1 2 2L 2R Cmb N AA EH T IY V Y UW
  AU0:   '-oooooooooooooooooooo',
  AU6:   'o-oo.ooooo...xxxxxxxx',
  AU12:  'oo-o.ooooo...xxxxxxxx',
  AU22:  'ooo-.ooooo...xxxxxxxx',
  AU12L: '....-........xxxxxxxx',
  AU7:   'oooo.-ooo....xxxxxxxx',
  AU25:  'oooo.o-ooo...xxxxxxxx',
  AU4:   'oooo.oo-oo...xxxxxxxx',
  AU1:   'oooo.ooo-o...xxxxxxxx',
  AU2:   'oooo.oooo-...xxxxxxxx',
  AU2L:  'o.........-..........',
  AU2R:  'o..........-.........',
  Cmb:   'o...........-xxxxxxxx',
  N:     'oxxxxxxxxx..x-ooooooo',
  AA:    'oxxxxxxxxx..xo-oooooo',
  EH:    'oxxxxxxxxx..xoo-ooooo',
  T:     'oxxxxxxxxx..xooo-oooo',
  IY:    'oxxxxxxxxx..xoooo-ooo',
  V:     'oxxxxxxxxx..xooooo-oo',
  Y:     'oxxxxxxxxx..xoooooo-o',
  UW:    'oxxxxxxxxx..xooooooo-',
};

export type TransitionKind = 'same' | 'verified' | 'restricted' | 'missing';

/**
 * Transition status from one lab pose group to another (Table 2). Combination
 * poses other than AU 6+12+25ii are not in the table; they are treated as having
 * no verified path except to and from neutral (ASSUMPTION, conservative).
 */
export function transition(from: string, to: string): TransitionKind {
  if (from === to) return 'same';
  if (from === 'AU0' || to === 'AU0') {
    // neutral row is all verified; a column entry for AU0 is verified wherever the table has a row
    const row = ROWS[from];
    if (from === 'AU0') return 'verified';
    if (!row) return 'verified'; // combos not in the table: allowed to return to neutral
    return row[0] === 'o' ? 'verified' : row[0] === 'x' ? 'restricted' : 'missing';
  }
  const row = ROWS[from];
  const col = (MATRIX_GROUPS as readonly string[]).indexOf(to);
  if (!row || col < 0) return 'missing';
  const c = row[col];
  return c === 'o' ? 'verified' : c === 'x' ? 'restricted' : c === '-' ? 'same' : 'missing';
}

/** Route that respects the table: direct if verified, otherwise through neutral (AU 0). */
export function route(from: string, to: string): string[] {
  const k = transition(from, to);
  if (k === 'verified' || k === 'same') return [from, to];
  // neutral is the hub of the table; a move to or from neutral without a verified
  // path (e.g. AU 12L) has no better alternative, so it goes direct
  if (from === 'AU0' || to === 'AU0') return [from, to];
  return [from, 'AU0', to];
}

/** Target pose of a lab pose for the muscle landmarks (fitted so the skin reaches labSkinPose; section 20). */
export function labPose(p: LabPose, table: Viseme[], sideOf: (id: number) => number): Pose {
  return muscleTargets(labSkinPose(p, table, sideOf));
}

/** Skin pose of a lab pose (where the skin at each landmark should go). sideOf(id) = sign of the landmark's rest x. */
export function labSkinPose(p: LabPose, table: Viseme[], sideOf: (id: number) => number): Pose {
  const lm: Pose['landmarks'] = {};
  for (const id of LAB_LANDMARKS) lm[id] = [0, 0, 0];
  if (p.phoneme) {
    const v = table.find((r) => r.name === p.phoneme);
    const vp = v ? visemeSkinPose(v, sideOf) : { jaw: 0, landmarks: {} };
    for (const [id, d] of Object.entries(vp.landmarks)) lm[Number(id)] = [...d] as V3;
    return { jaw: vp.jaw, landmarks: lm, muscles: {} };
  }
  const w: Weights = {};
  for (const name of p.aus ?? []) for (const [k, v] of Object.entries(AUS[name])) w[k] = (w[k] ?? 0) + v;
  const pose = arkitPose(w, LAB_LANDMARKS);
  // lips closed unless the pose parts them (AU 25): the neutral face has its mouth shut (section 27)
  if (!(p.aus ?? []).some((a) => a.startsWith('AU25'))) {
    for (const id of LIP_UPPER) pose.landmarks[id][1] -= 0.5 * REST_CLOSE_MM * 1e-3;
    for (const id of LIP_LOWER) pose.landmarks[id][1] += 0.5 * REST_CLOSE_MM * 1e-3;
  }
  return pose;
}
