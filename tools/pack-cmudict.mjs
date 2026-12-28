// Packs the CMU Pronouncing Dictionary (npm cmu-pronouncing-dictionary) into public/data/cmudict.txt, which the
// app loads the first time a word is spoken. Runs before `npm run dev` / `npm run build`; not committed to git.
// Format: line 1 = the phoneme symbols; then "word codes", one character per phoneme (index + 35 in ASCII).
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dictionary } from 'cmu-pronouncing-dictionary';

export function pack() {
  const words = Object.entries(dictionary).filter(([w]) => /^[a-z']+$/.test(w)); // first pronunciation only
  const symbols = [...new Set(words.flatMap(([, p]) => p.split(' ')))].sort();
  const code = new Map(symbols.map((s, i) => [s, String.fromCharCode(35 + i)]));
  return [symbols.join(' '), ...words.map(([w, p]) => `${w} ${p.split(' ').map((s) => code.get(s)).join('')}`)].join('\n');
}
if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const text = pack();
  writeFileSync(new URL('../public/data/cmudict.txt', import.meta.url), text);
  console.log(`pronunciation dictionary: ${text.split('\n').length - 1} words, ${(text.length / 1e6).toFixed(1)} MB`);
}
