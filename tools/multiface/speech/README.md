# Speech measured on real speakers (decision log 43)

Multiface (Wuu et al. 2022, CC BY-NC 4.0). **No recording is committed**, only averages fitted to them (bench/results/speech-fit.json).
Work in `/tmp/mf/sp` with these scripts copied there (about 7 GB). Needs `pip install numpy scipy jax optax pocketsphinx`, ffmpeg and the
CMU dictionary (`npm pack cmu-pronouncing-dictionary@3.0.0`, unpacked in `/tmp/cmu`).

1. `download.py <speaker>` for each of the 13; first `one.obj`/`d/6795937` as the reference mesh for the vertex choice.
2. `align.py <speaker>`: forced alignment of the known text to the audio (PocketSphinx), lip and chin positions relative to the neutral face.
3. `MODE=split python3 fit.py glob` (chosen), other variants `dom15`, `dom1`, `mlp`, `MODE=stress|merge|split`; `baselines.py` = today's table, still face, another speaker.
4. `ALL=1 MODE=split python3 fit.py glob`, `export.py`, then `npx tsx tools/speech-table.ts` and `ONLY=speech` with `tools/fit-muscle-targets.ts`
   (4 shards with CHECKPOINT files, ~15 min; the new rows were then added to `FITTED` in src/sim/muscleTargets.data.ts, the rest left as it was).
5. `sentences.py write`, `bench/speech-real.ts`, `sentences.py score`: the simulated face against the recordings.
