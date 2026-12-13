// MediaPipe lip lines (decision log 35), corner to corner, right of face to left. The lips
// have four rings each side of the mouth: inner (mouth opening), two between, outer
// (vermilion border). Consecutive ids are mesh neighbours (checked in test/bending.test.ts).
import { INNER_LIP_LOWER, INNER_LIP_UPPER } from './landmarks';

/** default lip-rim wire stiffness (N/m), decision log 35 */
export const RIM_K = 2000;

export const LIP_LINES: Record<string, number[]> = {
  innerLow: INNER_LIP_LOWER,
  lo1: [62, 96, 89, 179, 86, 15, 316, 403, 319, 325, 292],
  lo2: [76, 77, 90, 180, 85, 16, 315, 404, 320, 307, 306],
  outerLow: [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291],
  innerUp: INNER_LIP_UPPER,
  up1: [62, 183, 42, 41, 38, 12, 268, 271, 272, 407, 292],
  up2: [76, 184, 74, 73, 72, 11, 302, 303, 304, 408, 306],
  outerUp: [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291],
};

export function lipChains(which: 'inner' | 'innerLow' | 'all'): number[][] {
  if (which === 'innerLow') return [LIP_LINES.innerLow];
  if (which === 'inner') return [LIP_LINES.innerLow, LIP_LINES.innerUp];
  return Object.values(LIP_LINES);
}

export function lipLineIds(which: 'inner' | 'innerLow' | 'all'): number[] {
  return [...new Set(lipChains(which).flat())];
}
