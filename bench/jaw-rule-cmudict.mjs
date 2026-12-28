// Spelling and vowel-sequence counts behind the jaw rule (decision logs 40 and 42), against the CMU Pronouncing Dictionary.
// The dictionary is not a dependency: npm pack cmu-pronouncing-dictionary@3.0.0, unpack it, then
//   node bench/jaw-rule-cmudict.mjs <path to package/index.js>
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
const { dictionary } = await import(pathToFileURL(resolve(process.argv[2])));
const SHORT_O = /o(?!l[dtk]|lls?$|sts?$|th$)(?=[^aeiouywrh](?:[^aeiouy]|$))/g; // same as src/sim/visemes.ts
const SHORT_U = /(?<![pbf])u(?!th$)(?=[^aeiouywrh](?:[^aeiouy]|$))|(?<=[pbf])u(?!ll|sh)(?<!^pu(?=t(?:s|ting)?$))(?=[^aeiouywrh](?:[^aeiouy]|$))/g; // same as src/sim/visemes.ts
const HEIGHT = { IY: 0, IH: 0, UW: 0, UH: 0, EY: 1, EH: 1, ER: 1, OW: 1, AH: 1, OY: 1, AO: 2, AE: 2, AA: 2, AY: 2, AW: 2 };
const letterRuns = (w) => [...(w.length > 3 && /[^aeiou]e$/.test(w) ? w.slice(0, -1) : w).matchAll(/[aeiouy]+/g)];
let pairs = 0, moreOpen = 0, adjacent = 0, afterClose = 0, o = 0, right = 0, rightBefore = 0, u = 0, uRight = 0, uBefore = 0;
const ea = { one: 0, two: 0, fewer: 0 };
for (const [w, p] of Object.entries(dictionary)) {
  const ph = p.split(' '), bare = ph.map((x) => x.replace(/\d/, '')), vowels = bare.filter((x) => x in HEIGHT), stressed = ph.filter((x) => x.replace(/\d/, '') in HEIGHT);
  for (let i = 1; i < vowels.length; i++) { pairs++; if (HEIGHT[vowels[i]] > HEIGHT[vowels[i - 1]]) moreOpen++; }
  for (let i = 1; i < bare.length; i++) if (bare[i] in HEIGHT && bare[i - 1] in HEIGHT) { adjacent++; if (/^(IY|IH|UW|UH|EY|AY|OW|AW|OY)$/.test(bare[i - 1])) afterClose++; }
  if (!/^[a-z]+$/.test(w)) continue;
  const runs = letterRuns(w);
  if ((w.match(/ea/g) ?? []).length === 1) ea[vowels.length === runs.length ? 'one' : vowels.length > runs.length ? 'two' : 'fewer']++;
  if (runs.length !== vowels.length) continue; // letters and sounds cannot be lined up
  const short = new Set([...w.matchAll(SHORT_O)].map((m) => m.index));
  const shortU = new Set([...w.matchAll(SHORT_U)].map((m) => m.index));
  runs.forEach((r, k) => {
    if (r[0] !== 'u' || 'rw'.includes(w[r.index + 1] ?? '-') || !/1/.test(stressed[k])) return;
    const round = /^U[WH]/.test(stressed[k]);
    u++; if (shortU.has(r.index) ? /^AH/.test(stressed[k]) : round) uRight++; if (round) uBefore++;
  });
  runs.forEach((r, k) => {
    if (r[0] !== 'o' || 'rw'.includes(w[r.index + 1] ?? '-') || !/1/.test(stressed[k])) return;
    const open = /^A[AO]/.test(stressed[k]), long = /^OW/.test(stressed[k]);
    o++; if (short.has(r.index) ? open : long) right++; if (long) rightBefore++;
  });
}
const pct = (a, b) => `${((100 * a) / b).toFixed(1)}%`;
console.log(`next syllable's vowel more open than the previous one (3 height classes): ${moreOpen} of ${pairs} (${pct(moreOpen, pairs)})`);
console.log(`two vowels in a row where the first is close or ends in a glide: ${afterClose} of ${adjacent} (${pct(afterClose, adjacent)})`);
console.log(`words with one "ea": one vowel ${ea.one}, two vowels ${ea.two}, unclear ${ea.fewer}`);
console.log(`stressed single-letter o: right with the short-o rule ${right} of ${o} (${pct(right, o)}), before ${rightBefore} (${pct(rightBefore, o)})`);
console.log(`stressed single-letter u: right with the short-u rule ${uRight} of ${u} (${pct(uRight, u)}), before ${uBefore} (${pct(uBefore, u)})`);
