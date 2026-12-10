# Muscle targets and activations fitted to the skin poses

2026-12-10T05:24:28.954Z, Node v22.23.5. tools/fit-muscle-targets.ts: 3 outer iterations, FD step 0.3, cap 2|D| + 1 mm, ridge 1, ramp 20 + hold 40 frames at 60 Hz. Errors: |skin displacement - skin pose offset| at the landmark ids; "before" = landmark targets equal to the skin offsets and no activations.

| pose | mean err before (mm) | mean err after | max err before | max err after | follow before | follow after | largest target / skin offset (mm) | activations |
|---|---|---|---|---|---|---|---|---|
| viseme AA | 2.18 | 1.47 | 5.40 | 4.85 | -0.30 | -0.34 | 10.2 / 1.0 | zygomaticus major R 0.48, zygomaticus major L 0.48, levator labii R 0.22, levator labii L 0.22, risorius R 0.03, risorius L 0.03, depressor labii inf. R 0.24, depressor labii inf. L 0.24, orbicularis oris 0.33 |
| viseme EH | 1.58 | 1.23 | 5.41 | 4.27 | 0.31 | 0.36 | 9.0 / 4.0 | zygomaticus major R 0.70, zygomaticus major L 0.70, depressor labii inf. R 0.04, depressor labii inf. L 0.04 |
| viseme IY | 1.43 | 1.16 | 4.83 | 3.71 | 0.31 | 0.45 | 11.0 / 5.0 | zygomaticus major R 0.54, zygomaticus major L 0.54, depressor labii inf. R 0.02, depressor labii inf. L 0.02, orbicularis oris 0.01 |
| viseme O | 2.62 | 1.88 | 5.32 | 3.84 | 0.60 | 0.82 | 15.9 / 7.4 | orbicularis oris 0.25 |
| viseme UW | 2.76 | 1.99 | 5.04 | 3.62 | 0.62 | 0.84 | 16.2 / 7.6 | orbicularis oris 0.28 |
| viseme M | 1.20 | 0.91 | 2.14 | 1.77 | 0.52 | 0.67 | 7.0 / 3.0 | zygomaticus major R 0.31, zygomaticus major L 0.31, depressor anguli oris R 0.12, depressor anguli oris L 0.12, orbicularis oris 0.07 |
| viseme V | 1.39 | 1.00 | 3.80 | 3.20 | 0.45 | 0.69 | 11.3 / 4.5 | zygomaticus major R 0.33, zygomaticus major L 0.33, risorius R 0.11, risorius L 0.11, depressor labii inf. R 0.13, depressor labii inf. L 0.13, orbicularis oris 0.03 |
| viseme TH | 0.98 | 0.69 | 3.22 | 2.72 | 0.31 | 0.38 | 3.3 / 1.0 | zygomaticus major R 0.39, zygomaticus major L 0.39, levator labii R 0.06, levator labii L 0.06, depressor labii inf. R 0.07, depressor labii inf. L 0.07, orbicularis oris 0.04 |
| viseme N | 0.93 | 0.66 | 3.20 | 2.65 | 0.33 | 0.38 | 3.0 / 1.0 | zygomaticus major R 0.40, zygomaticus major L 0.40, depressor labii inf. R 0.04, depressor labii inf. L 0.04, orbicularis oris 0.03 |
| viseme K | 1.35 | 0.98 | 4.54 | 3.88 | 0.34 | 0.51 | 4.1 / 1.0 | zygomaticus major R 0.63, zygomaticus major L 0.63, levator labii R 0.08, levator labii L 0.08, depressor labii inf. R 0.08, depressor labii inf. L 0.08 |
| viseme S | 0.92 | 0.69 | 2.71 | 2.03 | 0.60 | 0.87 | 7.0 / 3.0 | zygomaticus major R 0.34, zygomaticus major L 0.34, risorius R 0.08, risorius L 0.08 |
| viseme SH | 1.76 | 1.02 | 3.15 | 1.66 | 0.60 | 0.91 | 8.3 / 4.0 | orbicularis oris 0.15 |
| viseme R | 1.40 | 0.95 | 3.72 | 2.50 | 0.59 | 0.86 | 7.3 / 3.2 | levator labii R 0.04, levator labii L 0.04, depressor labii inf. R 0.06, depressor labii inf. L 0.06, orbicularis oris 0.16 |
| viseme W | 3.28 | 2.61 | 5.81 | 4.84 | 0.59 | 0.76 | 18.1 / 8.5 | orbicularis oris 0.41 |
| viseme Y | 1.15 | 0.94 | 3.80 | 2.96 | 0.31 | 0.44 | 9.0 / 4.0 | zygomaticus major R 0.35, zygomaticus major L 0.35, risorius R 0.01, risorius L 0.01, depressor labii inf. R 0.01, depressor labii inf. L 0.01, orbicularis oris 0.01 |
| lab AU 6 | 0.43 | 0.43 | 3.14 | 2.42 | 0.45 | 0.81 | 9.2 / 4.1 | zygomaticus major R 0.05, zygomaticus major L 0.05, risorius R 0.03, risorius L 0.03, orbicularis oculi R 0.06, orbicularis oculi L 0.06, frontalis R 0.02, frontalis L 0.02 |
| lab AU 12 | 0.99 | 0.93 | 6.90 | 4.35 | 0.24 | 0.53 | 19.0 / 9.0 | zygomaticus major R 0.70, zygomaticus major L 0.70, risorius R 0.51, risorius L 0.51, depressor labii inf. R 0.07, depressor labii inf. L 0.07, orbicularis oris 0.10 |
| lab AU 12L | 0.58 | 0.53 | 6.84 | 4.17 | 0.25 | 0.54 | 19.0 / 9.0 | zygomaticus major R 0.04, zygomaticus major L 0.71, levator labii R 0.02, risorius L 0.49, depressor labii inf. R 0.02, depressor labii inf. L 0.07, orbicularis oris 0.08 |
| lab AU 22 | 1.18 | 0.79 | 4.38 | 2.91 | 0.64 | 0.89 | 14.4 / 6.7 | orbicularis oris 0.23 |
| lab AU 7 | 0.32 | 0.24 | 1.87 | 1.35 | 0.27 | 0.76 | 6.0 / 2.5 | orbicularis oculi R 0.09, orbicularis oculi L 0.09, frontalis R 0.01, frontalis L 0.01 |
| lab AU 25 | 0.68 | 0.48 | 3.18 | 3.18 | 0.36 | 0.81 | 5.7 / 1.5 | zygomaticus major R 0.19, zygomaticus major L 0.19, levator labii R 0.13, levator labii L 0.13, depressor labii inf. R 0.09, depressor labii inf. L 0.09, orbicularis oris 0.06 |
| lab AU 4 | 0.46 | 0.29 | 2.58 | 1.48 | 0.33 | 0.69 | 8.2 / 3.6 | corrugator R 0.01, corrugator L 0.01 |
| lab AU 1 | 0.52 | 0.26 | 3.42 | 0.89 | 0.32 | 0.90 | 10.5 / 5.0 | orbicularis oculi R 0.05, orbicularis oculi L 0.05, frontalis R 0.21, frontalis L 0.21 |
| lab AU 2 | 0.46 | 0.25 | 3.16 | 1.11 | 0.47 | 0.95 | 11.0 / 5.0 | orbicularis oculi R 0.03, orbicularis oculi L 0.03, frontalis R 0.10, frontalis L 0.10 |
| lab AU 2L | 0.25 | 0.13 | 3.14 | 1.05 | 0.47 | 0.95 | 11.0 / 5.0 | orbicularis oculi L 0.03, frontalis L 0.10 |
| lab AU 2R | 0.25 | 0.13 | 3.16 | 1.09 | 0.46 | 0.95 | 11.0 / 5.0 | orbicularis oculi R 0.03, frontalis R 0.11 |
| lab AU 1+2 | 0.91 | 0.34 | 3.37 | 1.57 | 0.40 | 0.93 | 9.3 / 5.0 | orbicularis oculi R 0.10, orbicularis oculi L 0.10, frontalis R 0.35, frontalis L 0.35 |
| lab AU 12+25 | 1.26 | 0.88 | 8.06 | 6.01 | 0.28 | 0.72 | 19.0 / 9.0 | zygomaticus major R 0.76, zygomaticus major L 0.76, depressor labii inf. R 0.05, depressor labii inf. L 0.05, orbicularis oris 0.14 |
| lab AU 1+2+25 | 1.55 | 0.77 | 3.37 | 3.24 | 0.38 | 0.89 | 9.1 / 5.0 | zygomaticus major R 0.10, zygomaticus major L 0.10, levator labii R 0.18, levator labii L 0.18, depressor labii inf. R 0.04, depressor labii inf. L 0.04, orbicularis oris 0.04, orbicularis oculi R 0.14, orbicularis oculi L 0.14, frontalis R 0.44, frontalis L 0.44 |
| lab AU 12L+2L | 0.79 | 0.65 | 6.83 | 4.54 | 0.39 | 0.80 | 19.0 / 9.0 | zygomaticus major R 0.01, zygomaticus major L 0.38, levator labii R 0.01, risorius L 0.24, depressor labii inf. L 0.03, orbicularis oris 0.04, orbicularis oculi L 0.04, frontalis L 0.12 |
| lab AU 6+12+25ii | 2.34 | 1.89 | 12.17 | 10.62 | 0.32 | 0.78 | 27.0 / 13.0 | zygomaticus major R 0.97, zygomaticus major L 0.97, risorius R 0.26, risorius L 0.26, depressor labii inf. R 0.29, depressor labii inf. L 0.29, orbicularis oris 0.14, orbicularis oculi R 0.11, orbicularis oculi L 0.11, frontalis R 0.07, frontalis L 0.07 |
| lab Phoneme N | 0.46 | 0.32 | 3.19 | 2.69 | 0.31 | 0.35 | 3.0 / 1.0 | zygomaticus major R 0.32, zygomaticus major L 0.32, depressor labii inf. R 0.03, depressor labii inf. L 0.03, orbicularis oris 0.02 |
| lab Phoneme AA | 1.06 | 0.75 | 5.45 | 4.50 | -0.29 | -0.43 | 9.4 / 1.0 | zygomaticus major R 0.54, zygomaticus major L 0.54, levator labii R 0.07, levator labii L 0.07, risorius R 0.09, risorius L 0.09, depressor labii inf. R 0.24, depressor labii inf. L 0.24, orbicularis oris 0.46 |
| lab Phoneme IY | 0.69 | 0.55 | 4.82 | 3.75 | 0.31 | 0.44 | 11.0 / 5.0 | zygomaticus major R 0.45, zygomaticus major L 0.45, depressor labii inf. R 0.02, depressor labii inf. L 0.02 |
| lab Phoneme V | 0.67 | 0.47 | 3.80 | 3.06 | 0.46 | 0.71 | 12.7 / 4.5 | zygomaticus major R 0.33, zygomaticus major L 0.33, risorius R 0.10, risorius L 0.10, depressor labii inf. R 0.14, depressor labii inf. L 0.14 |
| lab Phoneme Y | 0.56 | 0.44 | 3.80 | 2.97 | 0.31 | 0.44 | 9.0 / 4.0 | zygomaticus major R 0.31, zygomaticus major L 0.31, risorius R 0.01, risorius L 0.01, depressor labii inf. R 0.01, depressor labii inf. L 0.01 |
| lab Phoneme UW | 1.29 | 0.91 | 5.05 | 3.64 | 0.62 | 0.84 | 16.2 / 7.6 | orbicularis oris 0.27 |
| lab Phoneme EH | 0.76 | 0.59 | 5.40 | 4.35 | 0.32 | 0.33 | 9.0 / 4.0 | zygomaticus major R 0.56, zygomaticus major L 0.56 |

**38 poses: mean skin error 1.14 -> 0.82 mm, mean max error 4.45 -> 3.25 mm, skin follow 0.38 -> 0.64; 866 simulation runs, 20.8 min**
