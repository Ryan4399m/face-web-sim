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
6. Held-out test (decision log 53): `MODE=split python3 fit.py glob`, `HELDOUT=1 python3 export.py`, add the `PR` entry of bench/results/speech-fit.json to
   `sounds`, then `FIT=<that file> OUT=<copy of the repo>/src/sim/speechSounds.data.ts npx tsx tools/speech-table.ts`; `FULL=1 sentences.py write` = all 122
   kept-out sentences; `DRIVE=muscles bench/speech-real.ts` in the copy; `SPK=new|known sentences.py score`.

## Vowels between two lip closures (decision log 52)
After steps 1-2: `closures.py` prints the recorded openings; `between.py > /tmp/mf/between.json`, then `IN=/tmp/mf/between.json npx tsx bench/between-closures.ts`.

## Better network (decision log 45)
Needs steps 1-2 above, plus `pip install onnxruntime` and the two small models inside the `openwakeword==0.4.0` wheel, unpacked in `/tmp/oww/x`.
Run in `/tmp/exp` with `net.py` and `audio_feats.py` copied there (`fit.py`, `data.py` stay in `/tmp/mf/sp`).

1. `audio_feats.py <speaker>` for each speaker: log-mel and speech embedding at the video frame times.
2. `TEXT=1 SEEDS=4 STEPS=800 DROP=.5 H=192 COR=15 python3 net.py blend,ph` and
   `SEEDS=4 STEPS=800 DROP=.4 H=128 COR=15 AUG=1 python3 net.py ph+mel` (or `mel`): the held-out table.
3. `VAL=1` = tuning split, `FOLD=0..3` = speaker folds, `FRAC=.25` = share of the sentences, `NSPK=5` = number of speakers.

## Pretrained speech models (decision log 46)
Also needs `pip install onnx` and `onnx/model.onnx` of Xenova/wavlm-base-plus (and/or Xenova/hubert-base-ls960) from Hugging Face as `/tmp/hf/wavlm.onnx` / `/tmp/hf/hubert.onnx`.

1. `ssl_feats.py wavlm prep`, then `ssl_feats.py wavlm <speaker>` for each speaker.
2. `SEEDS=4 STEPS=600 DROP=.5 H=128 COR=15 NPC=64 TAG=F python3 net.py wavlm6`; `avg.py ph+melF wavlm6F` averages two saved runs.

## The network in the app (decision log 47)
1. `tools/voice-model.mjs`, copy `public/models/voice-model.onnx` to `/tmp/hf/wavlm_q.onnx`, then `ssl_feats_8bit.py wavlm <speaker>`.
2. `ALLDATA=1 FULL=1 NOCOPY=1 SEEDS=3 STEPS=600 DROP=.5 H=128 COR=15 NPC=64 EXPORT=public/data/voice-net.bin python3 net.py wavlmq6`
   (without `ALLDATA` for the network of the held-out test).

## Lip opening around P, B and M (decision log 56)
`near_closures.py` writes the recorded lip opening around every closure to `/tmp/mf/near.json` (needs the aligned `f_*.pkl` files of the steps above);
`IN=/tmp/mf/near.json npx tsx bench/closure-reach.ts` compares it with the blended goals.
