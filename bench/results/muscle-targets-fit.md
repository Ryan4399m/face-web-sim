# Muscle targets and activations fitted to the skin poses

2026-12-09T20:11:07.745Z, Node v22.23.5. tools/fit-muscle-targets.ts: 3 outer iterations, FD step 0.3, cap 2|D| + 1 mm, ridge 1, ramp 20 + hold 40 frames at 60 Hz. Errors: |skin displacement - skin pose offset| at the landmark ids; "before" = landmark targets equal to the skin offsets and no activations.

| pose | mean err before (mm) | mean err after | max err before | max err after | follow before | follow after | largest target / skin offset (mm) | activations |
|---|---|---|---|---|---|---|---|---|
| viseme AA | 2.86 | 1.88 | 8.82 | 6.81 | -0.18 | -0.50 | 13.7 / 1.0 | zygomaticus major R 1.00, zygomaticus major L 1.00, levator labii R 0.21, levator labii L 0.21, depressor labii inf. R 0.61, depressor labii inf. L 0.61, orbicularis oris 0.27 |
| viseme EH | 1.77 | 1.30 | 5.83 | 4.54 | 0.19 | 0.39 | 9.0 / 4.0 | zygomaticus major R 0.54, zygomaticus major L 0.54, levator labii R 0.13, levator labii L 0.13 |
| viseme IY | 1.43 | 1.05 | 5.23 | 3.51 | 0.20 | 0.47 | 11.0 / 5.0 | zygomaticus major R 0.52, zygomaticus major L 0.52, levator labii R 0.08, levator labii L 0.08 |
| viseme O | 3.86 | 2.12 | 7.45 | 4.37 | 0.36 | 0.68 | 15.9 / 7.4 | orbicularis oris 0.46 |
| viseme UW | 4.11 | 2.27 | 7.15 | 4.37 | 0.38 | 0.68 | 16.2 / 7.6 | orbicularis oris 0.43 |
| viseme M | 1.71 | 1.16 | 2.41 | 1.82 | 0.30 | 0.58 | 7.0 / 3.0 | zygomaticus major R 0.25, zygomaticus major L 0.25, depressor anguli oris R 0.13, depressor anguli oris L 0.13, orbicularis oris 0.03 |
| viseme V | 1.48 | 0.57 | 3.18 | 1.40 | 0.37 | 0.90 | 10.7 / 4.5 | zygomaticus major R 0.32, zygomaticus major L 0.32, levator labii R 0.06, levator labii L 0.06, risorius R 0.08, risorius L 0.08, depressor labii inf. R 0.07, depressor labii inf. L 0.07 |
| viseme TH | 1.08 | 0.80 | 3.51 | 2.84 | 0.21 | 0.41 | 3.7 / 1.0 | zygomaticus major R 0.42, zygomaticus major L 0.42, levator labii R 0.12, levator labii L 0.12, depressor labii inf. R 0.02, depressor labii inf. L 0.02, orbicularis oris 0.10 |
| viseme N | 1.05 | 0.73 | 3.50 | 2.77 | 0.21 | 0.43 | 3.0 / 1.0 | zygomaticus major R 0.46, zygomaticus major L 0.46, levator labii R 0.03, levator labii L 0.03, orbicularis oris 0.12 |
| viseme K | 1.60 | 1.19 | 4.95 | 4.44 | 0.23 | 0.38 | 5.0 / 1.0 | zygomaticus major R 0.46, zygomaticus major L 0.46, levator labii R 0.15, levator labii L 0.15, depressor labii inf. R 0.06, depressor labii inf. L 0.06, orbicularis oris 0.10 |
| viseme S | 1.02 | 0.55 | 2.98 | 1.55 | 0.44 | 0.82 | 7.0 / 3.0 | zygomaticus major R 0.39, zygomaticus major L 0.39, risorius R 0.06, risorius L 0.06 |
| viseme SH | 2.73 | 1.11 | 4.49 | 2.67 | 0.34 | 0.78 | 10.1 / 4.0 | orbicularis oris 0.30 |
| viseme R | 2.03 | 1.12 | 4.82 | 3.57 | 0.29 | 0.74 | 7.3 / 3.2 | orbicularis oris 0.28 |
| viseme W | 4.60 | 2.82 | 7.57 | 5.14 | 0.36 | 0.62 | 18.1 / 8.5 | orbicularis oris 0.36 |
| viseme Y | 1.12 | 0.78 | 4.13 | 2.59 | 0.19 | 0.51 | 9.0 / 4.0 | zygomaticus major R 0.43, zygomaticus major L 0.43, levator labii R 0.06, levator labii L 0.06 |
| lab AU 6 | 0.52 | 0.39 | 3.52 | 2.69 | 0.22 | 0.64 | 9.2 / 4.1 | zygomaticus major R 0.09, zygomaticus major L 0.09, risorius R 0.04, risorius L 0.04, orbicularis oculi R 0.04, orbicularis oculi L 0.04, frontalis R 0.03, frontalis L 0.03 |
| lab AU 12 | 0.90 | 0.74 | 8.48 | 5.02 | 0.06 | 0.47 | 19.0 / 9.0 | zygomaticus major R 1.00, zygomaticus major L 1.00, levator labii R 0.04, levator labii L 0.04, risorius R 0.59, risorius L 0.59 |
| lab AU 12L | 0.53 | 0.42 | 8.46 | 4.92 | 0.07 | 0.48 | 19.0 / 9.0 | zygomaticus major R 0.06, zygomaticus major L 1.00, levator labii R 0.01, levator labii L 0.04, risorius L 0.58 |
| lab AU 22 | 1.79 | 0.86 | 6.32 | 3.66 | 0.39 | 0.72 | 14.4 / 6.7 | orbicularis oris 0.37 |
| lab AU 7 | 0.32 | 0.24 | 2.15 | 1.43 | 0.17 | 0.65 | 6.0 / 2.5 | orbicularis oculi R 0.10, orbicularis oculi L 0.10, frontalis R 0.02, frontalis L 0.02 |
| lab AU 25 | 0.89 | 0.61 | 3.43 | 3.26 | 0.03 | 0.58 | 7.0 / 1.5 | zygomaticus major R 0.16, zygomaticus major L 0.16, levator labii R 0.16, levator labii L 0.16, depressor labii inf. R 0.17, depressor labii inf. L 0.17, orbicularis oris 0.09 |
| lab AU 4 | 0.46 | 0.30 | 2.77 | 1.84 | 0.29 | 0.65 | 8.2 / 3.6 | corrugator R 0.03, corrugator L 0.03, orbicularis oculi R 0.01, orbicularis oculi L 0.01 |
| lab AU 1 | 0.53 | 0.28 | 3.69 | 1.25 | 0.27 | 0.88 | 11.0 / 5.0 | orbicularis oculi R 0.03, orbicularis oculi L 0.03, frontalis R 0.23, frontalis L 0.23 |
| lab AU 2 | 0.52 | 0.30 | 3.45 | 1.36 | 0.35 | 0.85 | 11.0 / 5.0 | orbicularis oculi R 0.02, orbicularis oculi L 0.02, frontalis R 0.14, frontalis L 0.14 |
| lab AU 2L | 0.28 | 0.15 | 3.43 | 1.29 | 0.35 | 0.86 | 11.0 / 5.0 | orbicularis oculi L 0.02, frontalis L 0.14 |
| lab AU 2R | 0.28 | 0.16 | 3.45 | 1.33 | 0.35 | 0.86 | 11.0 / 5.0 | orbicularis oculi R 0.02, frontalis R 0.16 |
| lab AU 1+2 | 0.99 | 0.39 | 3.68 | 1.72 | 0.31 | 0.90 | 10.1 / 5.0 | orbicularis oculi R 0.05, orbicularis oculi L 0.05, frontalis R 0.42, frontalis L 0.42 |
| lab AU 12+25 | 1.54 | 1.00 | 9.88 | 6.75 | -0.04 | 0.54 | 19.0 / 9.0 | zygomaticus major R 1.00, zygomaticus major L 1.00, levator labii R 0.18, levator labii L 0.18, risorius R 0.24, risorius L 0.24, depressor labii inf. R 0.03, depressor labii inf. L 0.03 |
| lab AU 1+2+25 | 1.84 | 0.93 | 3.68 | 3.29 | 0.15 | 0.73 | 9.8 / 5.0 | zygomaticus major R 0.10, zygomaticus major L 0.10, levator labii R 0.18, levator labii L 0.18, depressor labii inf. R 0.10, depressor labii inf. L 0.10, orbicularis oris 0.07, orbicularis oculi R 0.09, orbicularis oculi L 0.09, frontalis R 0.51, frontalis L 0.51 |
| lab AU 12L+2L | 0.77 | 0.56 | 8.46 | 5.23 | 0.26 | 0.71 | 19.0 / 9.0 | zygomaticus major R 0.04, zygomaticus major L 0.83, levator labii R 0.01, levator labii L 0.06, risorius L 0.44, orbicularis oculi L 0.04, frontalis L 0.17 |
| lab AU 6+12+25ii | 2.83 | 2.01 | 14.33 | 11.22 | 0.08 | 0.54 | 27.0 / 13.0 | zygomaticus major R 1.00, zygomaticus major L 1.00, levator labii R 0.03, levator labii L 0.03, risorius R 0.37, risorius L 0.37, depressor labii inf. R 0.25, depressor labii inf. L 0.25, orbicularis oculi R 0.14, orbicularis oculi L 0.14, frontalis R 0.10, frontalis L 0.10 |
| lab Phoneme N | 0.52 | 0.36 | 3.50 | 2.80 | 0.21 | 0.39 | 3.0 / 1.0 | zygomaticus major R 0.41, zygomaticus major L 0.41, orbicularis oris 0.11 |
| lab Phoneme AA | 1.39 | 0.96 | 8.99 | 6.89 | -0.11 | -0.67 | 13.2 / 1.0 | zygomaticus major R 0.77, zygomaticus major L 0.77, levator labii R 0.04, levator labii L 0.04, depressor labii inf. R 0.49, depressor labii inf. L 0.49, orbicularis oris 0.30 |
| lab Phoneme IY | 0.70 | 0.51 | 5.24 | 3.56 | 0.19 | 0.46 | 11.0 / 5.0 | zygomaticus major R 0.47, zygomaticus major L 0.47, levator labii R 0.02, levator labii L 0.02, risorius R 0.02, risorius L 0.02 |
| lab Phoneme V | 0.71 | 0.28 | 3.18 | 1.41 | 0.37 | 0.90 | 10.8 / 4.5 | zygomaticus major R 0.30, zygomaticus major L 0.30, levator labii R 0.01, levator labii L 0.01, risorius R 0.09, risorius L 0.09, depressor labii inf. R 0.07, depressor labii inf. L 0.07 |
| lab Phoneme Y | 0.55 | 0.39 | 4.13 | 2.64 | 0.20 | 0.50 | 9.0 / 4.0 | zygomaticus major R 0.39, zygomaticus major L 0.39, levator labii R 0.01, levator labii L 0.01, risorius R 0.02, risorius L 0.02 |
| lab Phoneme UW | 1.91 | 1.05 | 7.15 | 4.37 | 0.38 | 0.68 | 16.2 / 7.6 | orbicularis oris 0.42 |
| lab Phoneme EH | 0.86 | 0.63 | 5.83 | 4.59 | 0.19 | 0.37 | 9.0 / 4.0 | zygomaticus major R 0.50, zygomaticus major L 0.50, levator labii R 0.04, levator labii L 0.04 |

**38 poses: mean skin error 1.42 -> 0.87 mm, mean max error 5.35 -> 3.55 mm, skin follow 0.23 -> 0.57; 866 simulation runs, 19.5 min**
