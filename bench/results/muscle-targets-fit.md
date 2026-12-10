# Muscle targets and activations fitted to the skin poses

2026-12-10T07:22:04.930Z, Node v22.23.5. tools/fit-muscle-targets.ts: 3 outer iterations, FD step 0.3, cap 2|D| + 1 mm, ridge 1, ramp 20 + hold 40 frames at 60 Hz. Errors: |skin displacement - skin pose offset| at the landmark ids; "before" = landmark targets equal to the skin offsets and no activations.

| pose | mean err before (mm) | mean err after | max err before | max err after | follow before | follow after | largest target / skin offset (mm) | activations |
|---|---|---|---|---|---|---|---|---|
| viseme AA | 2.49 | 1.58 | 5.39 | 3.36 | 0.62 | 0.70 | 15.7 / 8.0 | levator labii R 0.07, levator labii L 0.07, risorius R 0.03, risorius L 0.03, depressor anguli oris R 0.10, depressor anguli oris L 0.10, depressor labii inf. R 0.31, depressor labii inf. L 0.31 |
| viseme EH | 1.56 | 1.07 | 3.00 | 2.01 | 0.74 | 0.94 | 11.6 / 6.2 | zygomaticus major R 0.23, zygomaticus major L 0.23, risorius R 0.22, risorius L 0.22, depressor labii inf. R 0.34, depressor labii inf. L 0.34 |
| viseme IY | 1.88 | 1.03 | 3.56 | 2.12 | 0.72 | 0.94 | 13.2 / 7.0 | zygomaticus major R 0.36, zygomaticus major L 0.36, levator labii R 0.03, levator labii L 0.03, risorius R 0.39, risorius L 0.39, depressor anguli oris R 0.07, depressor anguli oris L 0.07, depressor labii inf. R 0.21, depressor labii inf. L 0.21 |
| viseme O | 2.18 | 1.08 | 6.28 | 2.10 | 0.73 | 1.03 | 19.2 / 9.1 | depressor labii inf. R 0.07, depressor labii inf. L 0.07, orbicularis oris 0.59 |
| viseme UW | 2.28 | 0.99 | 5.81 | 1.86 | 0.73 | 1.02 | 18.8 / 9.6 | depressor labii inf. R 0.07, depressor labii inf. L 0.07, orbicularis oris 0.71 |
| viseme M | 1.33 | 1.04 | 2.34 | 1.93 | 0.47 | 0.61 | 7.0 / 3.0 | zygomaticus major R 0.32, zygomaticus major L 0.32, depressor anguli oris R 0.17, depressor anguli oris L 0.17 |
| viseme V | 1.56 | 1.19 | 4.72 | 4.06 | 0.69 | 0.88 | 14.2 / 5.4 | zygomaticus major R 0.33, zygomaticus major L 0.33, levator labii R 0.02, levator labii L 0.02, risorius R 0.19, risorius L 0.19, depressor anguli oris R 0.14, depressor anguli oris L 0.14, depressor labii inf. R 0.39, depressor labii inf. L 0.39 |
| viseme TH | 0.88 | 0.59 | 1.74 | 1.16 | 0.76 | 0.88 | 4.4 / 2.8 | levator labii R 0.04, levator labii L 0.04, depressor labii inf. R 0.18, depressor labii inf. L 0.18 |
| viseme N | 0.86 | 0.59 | 1.67 | 1.06 | 0.77 | 0.89 | 4.8 / 2.8 | depressor labii inf. R 0.18, depressor labii inf. L 0.18 |
| viseme K | 1.28 | 0.84 | 2.92 | 1.80 | 0.73 | 0.82 | 6.5 / 4.0 | levator labii R 0.01, levator labii L 0.01, depressor labii inf. R 0.22, depressor labii inf. L 0.22 |
| viseme S | 1.30 | 0.65 | 2.28 | 1.12 | 0.71 | 0.99 | 8.6 / 4.2 | zygomaticus major R 0.42, zygomaticus major L 0.42, risorius R 0.39, risorius L 0.39, depressor anguli oris R 0.21, depressor anguli oris L 0.21, depressor labii inf. R 0.10, depressor labii inf. L 0.10 |
| viseme SH | 1.70 | 0.73 | 4.32 | 1.86 | 0.69 | 1.01 | 12.0 / 5.5 | depressor labii inf. R 0.08, depressor labii inf. L 0.08, orbicularis oris 0.37 |
| viseme R | 1.47 | 0.70 | 4.22 | 2.49 | 0.67 | 1.01 | 10.3 / 4.6 | levator labii R 0.01, levator labii L 0.01, depressor labii inf. R 0.23, depressor labii inf. L 0.23, orbicularis oris 0.20 |
| viseme W | 2.58 | 1.40 | 5.56 | 2.27 | 0.68 | 0.96 | 19.2 / 10.3 | orbicularis oris 0.86 |
| viseme Y | 1.51 | 0.84 | 2.69 | 1.47 | 0.72 | 0.96 | 10.7 / 5.6 | zygomaticus major R 0.35, zygomaticus major L 0.35, risorius R 0.26, risorius L 0.26, depressor anguli oris R 0.10, depressor anguli oris L 0.10, depressor labii inf. R 0.06, depressor labii inf. L 0.06 |
| viseme H | 1.54 | 0.90 | 4.22 | 2.33 | 0.81 | 1.15 | 10.5 / 4.8 | levator labii R 0.01, levator labii L 0.01, depressor labii inf. R 0.23, depressor labii inf. L 0.23 |
| lab AU 6 | 0.55 | 0.37 | 2.68 | 1.87 | 0.37 | 0.83 | 8.0 / 3.5 | risorius R 0.01, risorius L 0.01, orbicularis oculi R 0.09, orbicularis oculi L 0.09 |
| lab AU 12 | 1.85 | 1.12 | 7.86 | 4.41 | 0.54 | 0.76 | 23.9 / 11.5 | zygomaticus major R 0.82, zygomaticus major L 0.82, levator labii R 0.27, levator labii L 0.27, risorius R 0.64, risorius L 0.64, depressor labii inf. R 0.08, depressor labii inf. L 0.08, orbicularis oculi R 0.06, orbicularis oculi L 0.06, frontalis R 0.07, frontalis L 0.07 |
| lab AU 12L | 0.99 | 0.61 | 7.57 | 4.19 | 0.59 | 0.75 | 23.6 / 11.3 | zygomaticus major L 0.87, levator labii R 0.03, levator labii L 0.22, risorius R 0.01, risorius L 0.65, depressor labii inf. R 0.02, depressor labii inf. L 0.04, orbicularis oculi L 0.06, frontalis L 0.06 |
| lab AU 22 | 1.12 | 0.40 | 4.10 | 1.17 | 0.75 | 1.00 | 14.4 / 8.6 | depressor labii inf. R 0.06, depressor labii inf. L 0.06, orbicularis oris 0.33, frontalis R 0.01, frontalis L 0.01 |
| lab AU 7 | 0.45 | 0.23 | 2.40 | 1.01 | 0.36 | 0.84 | 7.9 / 3.8 | orbicularis oculi R 0.14, orbicularis oculi L 0.14, frontalis R 0.08, frontalis L 0.08 |
| lab AU 25 | 0.56 | 0.30 | 2.13 | 1.34 | 0.83 | 0.97 | 8.2 / 5.1 | levator labii R 0.02, levator labii L 0.02, depressor labii inf. R 0.15, depressor labii inf. L 0.15, orbicularis oris 0.07, frontalis R 0.01, frontalis L 0.01 |
| lab AU 4 | 1.34 | 0.78 | 5.30 | 3.54 | 0.45 | 0.92 | 14.5 / 6.8 | corrugator R 0.34, corrugator L 0.34, orbicularis oculi R 0.05, orbicularis oculi L 0.05 |
| lab AU 1 | 0.77 | 0.67 | 7.22 | 4.55 | 0.32 | 1.17 | 18.4 / 8.7 | orbicularis oculi R 0.10, orbicularis oculi L 0.10, frontalis R 0.46, frontalis L 0.46 |
| lab AU 2 | 1.61 | 1.28 | 8.06 | 5.50 | 0.37 | 1.21 | 22.4 / 10.7 | orbicularis oculi R 0.10, orbicularis oculi L 0.10, frontalis R 0.58, frontalis L 0.58 |
| lab AU 2L | 0.82 | 0.64 | 7.85 | 5.18 | 0.35 | 1.15 | 22.0 / 10.5 | orbicularis oculi L 0.11, frontalis L 0.61 |
| lab AU 2R | 0.84 | 0.66 | 8.06 | 5.48 | 0.39 | 1.17 | 22.4 / 10.7 | corrugator L 0.01, orbicularis oculi R 0.10, frontalis R 0.59 |
| lab AU 1+2 | 2.31 | 1.58 | 8.11 | 5.06 | 0.25 | 0.59 | 22.9 / 11.0 | orbicularis oculi R 0.10, orbicularis oculi L 0.10, frontalis R 0.95, frontalis L 0.95 |
| lab AU 12+25 | 1.65 | 1.18 | 6.33 | 3.65 | 0.54 | 0.76 | 19.1 / 9.4 | zygomaticus major R 0.55, zygomaticus major L 0.55, levator labii R 0.21, levator labii L 0.21, risorius R 0.28, risorius L 0.28, depressor labii inf. R 0.13, depressor labii inf. L 0.13, orbicularis oculi R 0.06, orbicularis oculi L 0.06, frontalis R 0.03, frontalis L 0.03 |
| lab AU 1+2+25 | 2.84 | 1.83 | 8.10 | 5.13 | 0.58 | 0.79 | 22.9 / 11.0 | levator labii R 0.13, levator labii L 0.13, depressor labii inf. R 0.16, depressor labii inf. L 0.16, orbicularis oris 0.07, orbicularis oculi R 0.21, orbicularis oculi L 0.21, frontalis R 1.00, frontalis L 1.00 |
| lab AU 12L+2L | 1.77 | 1.20 | 7.85 | 5.11 | 0.54 | 0.93 | 23.6 / 11.3 | zygomaticus major L 0.92, levator labii L 0.27, risorius L 0.57, depressor labii inf. L 0.03, orbicularis oculi L 0.19, frontalis L 0.81 |
| lab AU 6+12+25ii | 3.11 | 2.29 | 8.93 | 6.24 | 0.49 | 0.76 | 26.8 / 12.9 | zygomaticus major R 0.48, zygomaticus major L 0.48, levator labii R 0.12, levator labii L 0.12, risorius R 0.46, risorius L 0.46, orbicularis oculi R 0.09, orbicularis oculi L 0.09 |
| lab Phoneme N | 0.42 | 0.28 | 1.68 | 1.06 | 0.77 | 0.89 | 4.8 / 2.8 | depressor labii inf. R 0.17, depressor labii inf. L 0.17 |
| lab Phoneme AA | 1.19 | 0.73 | 5.46 | 3.34 | 0.61 | 0.72 | 15.7 / 8.0 | levator labii R 0.06, levator labii L 0.06, depressor labii inf. R 0.32, depressor labii inf. L 0.32 |
| lab Phoneme IY | 0.88 | 0.49 | 3.36 | 2.12 | 0.73 | 0.94 | 13.2 / 7.0 | zygomaticus major R 0.20, zygomaticus major L 0.20, risorius R 0.41, risorius L 0.41, depressor labii inf. R 0.14, depressor labii inf. L 0.14 |
| lab Phoneme V | 0.74 | 0.57 | 4.73 | 4.21 | 0.70 | 0.87 | 14.2 / 5.4 | zygomaticus major R 0.23, zygomaticus major L 0.23, levator labii R 0.01, levator labii L 0.01, risorius R 0.15, risorius L 0.15, depressor anguli oris R 0.11, depressor anguli oris L 0.11, depressor labii inf. R 0.31, depressor labii inf. L 0.31 |
| lab Phoneme Y | 0.72 | 0.41 | 2.90 | 1.52 | 0.71 | 0.96 | 10.7 / 5.6 | zygomaticus major R 0.32, zygomaticus major L 0.32, levator labii R 0.02, levator labii L 0.02, risorius R 0.31, risorius L 0.31, depressor anguli oris R 0.15, depressor anguli oris L 0.15, depressor labii inf. R 0.14, depressor labii inf. L 0.14 |
| lab Phoneme UW | 1.06 | 0.46 | 5.82 | 1.83 | 0.73 | 1.03 | 18.8 / 9.6 | depressor labii inf. R 0.08, depressor labii inf. L 0.08, orbicularis oris 0.70 |
| lab Phoneme EH | 0.75 | 0.50 | 3.01 | 1.94 | 0.74 | 0.93 | 11.6 / 6.2 | zygomaticus major R 0.13, zygomaticus major L 0.13, risorius R 0.08, risorius L 0.08, depressor labii inf. R 0.17, depressor labii inf. L 0.17 |

**39 poses: mean skin error 1.40 -> 0.87 mm, mean max error 4.88 -> 2.88 mm, skin follow 0.61 -> 0.92; 942 simulation runs, 30.3 min**
