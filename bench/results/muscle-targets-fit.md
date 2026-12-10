# Muscle targets and activations fitted to the skin poses

2026-12-10T01:21:44.381Z, Node v22.23.5. tools/fit-muscle-targets.ts: 3 outer iterations, FD step 0.3, cap 2|D| + 1 mm, ridge 1, ramp 20 + hold 40 frames at 60 Hz. Errors: |skin displacement - skin pose offset| at the landmark ids; "before" = landmark targets equal to the skin offsets and no activations.

| pose | mean err before (mm) | mean err after | max err before | max err after | follow before | follow after | largest target / skin offset (mm) | activations |
|---|---|---|---|---|---|---|---|---|
| viseme AA | 2.17 | 1.64 | 7.71 | 6.13 | 0.19 | -0.60 | 8.5 / 1.0 | zygomaticus major R 0.72, zygomaticus major L 0.72, levator labii R 0.22, levator labii L 0.22, risorius R 0.03, risorius L 0.03, depressor anguli oris R 0.13, depressor anguli oris L 0.13, depressor labii inf. R 0.49, depressor labii inf. L 0.49, orbicularis oris 0.31 |
| viseme EH | 1.44 | 1.06 | 5.53 | 4.10 | 0.27 | 0.48 | 9.0 / 4.0 | zygomaticus major R 0.73, zygomaticus major L 0.73, levator labii R 0.10, levator labii L 0.10, depressor labii inf. R 0.02, depressor labii inf. L 0.02 |
| viseme IY | 1.27 | 0.96 | 4.91 | 3.30 | 0.25 | 0.51 | 11.0 / 5.0 | zygomaticus major R 0.65, zygomaticus major L 0.65, levator labii R 0.08, levator labii L 0.08, risorius R 0.01, risorius L 0.01 |
| viseme O | 3.50 | 1.97 | 6.46 | 3.98 | 0.42 | 0.72 | 15.9 / 7.4 | orbicularis oris 0.27 |
| viseme UW | 3.72 | 1.98 | 6.09 | 3.75 | 0.44 | 0.74 | 16.2 / 7.6 | orbicularis oris 0.17 |
| viseme M | 1.54 | 1.00 | 2.31 | 1.71 | 0.38 | 0.64 | 7.0 / 3.0 | zygomaticus major R 0.36, zygomaticus major L 0.36, depressor anguli oris R 0.12, depressor anguli oris L 0.12, orbicularis oris 0.03 |
| viseme V | 1.36 | 0.52 | 3.35 | 1.31 | 0.43 | 0.89 | 11.4 / 4.5 | zygomaticus major R 0.39, zygomaticus major L 0.39, levator labii R 0.05, levator labii L 0.05, depressor labii inf. R 0.11, depressor labii inf. L 0.11 |
| viseme TH | 0.87 | 0.63 | 3.26 | 2.66 | 0.33 | 0.66 | 3.0 / 1.0 | zygomaticus major R 0.35, zygomaticus major L 0.35, levator labii R 0.10, levator labii L 0.10, orbicularis oris 0.01 |
| viseme N | 0.86 | 0.61 | 3.26 | 2.59 | 0.33 | 0.69 | 3.0 / 1.0 | zygomaticus major R 0.42, zygomaticus major L 0.42, levator labii R 0.02, levator labii L 0.02, orbicularis oris 0.04 |
| viseme K | 1.25 | 0.94 | 4.68 | 4.15 | 0.43 | 0.75 | 3.3 / 1.0 | zygomaticus major R 0.42, zygomaticus major L 0.42, levator labii R 0.16, levator labii L 0.16, depressor labii inf. R 0.02, depressor labii inf. L 0.02, orbicularis oris 0.01 |
| viseme S | 0.98 | 0.55 | 2.77 | 1.46 | 0.45 | 0.88 | 7.0 / 3.0 | zygomaticus major R 0.47, zygomaticus major L 0.47, risorius R 0.09, risorius L 0.09 |
| viseme SH | 2.42 | 1.00 | 3.92 | 2.22 | 0.41 | 0.83 | 9.5 / 4.0 | orbicularis oris 0.16 |
| viseme R | 1.71 | 0.93 | 4.29 | 3.10 | 0.38 | 0.81 | 7.3 / 3.2 | orbicularis oris 0.19 |
| viseme W | 4.13 | 2.27 | 6.46 | 4.45 | 0.43 | 0.73 | 18.1 / 8.5 | orbicularis oris 0.07 |
| viseme Y | 1.00 | 0.74 | 3.85 | 2.43 | 0.25 | 0.55 | 9.0 / 4.0 | zygomaticus major R 0.51, zygomaticus major L 0.51, levator labii R 0.06, levator labii L 0.06, risorius R 0.05, risorius L 0.05 |
| lab AU 6 | 0.51 | 0.44 | 3.52 | 2.71 | 0.26 | 0.66 | 9.2 / 4.1 | zygomaticus major R 0.05, zygomaticus major L 0.05, risorius R 0.04, risorius L 0.04, orbicularis oculi R 0.08, orbicularis oculi L 0.08, frontalis R 0.04, frontalis L 0.04 |
| lab AU 12 | 0.91 | 0.80 | 7.90 | 5.36 | 0.13 | 0.42 | 19.0 / 9.0 | zygomaticus major R 0.91, zygomaticus major L 0.91, risorius R 0.76, risorius L 0.76 |
| lab AU 12L | 0.53 | 0.44 | 7.90 | 5.25 | 0.13 | 0.43 | 19.0 / 9.0 | zygomaticus major R 0.04, zygomaticus major L 0.92, risorius L 0.70, depressor labii inf. R 0.01, orbicularis oris 0.01 |
| lab AU 22 | 1.61 | 0.74 | 5.39 | 3.14 | 0.46 | 0.79 | 14.4 / 6.7 | orbicularis oris 0.13 |
| lab AU 7 | 0.32 | 0.24 | 2.14 | 1.32 | 0.19 | 0.69 | 6.0 / 2.5 | orbicularis oculi R 0.10, orbicularis oculi L 0.10, frontalis R 0.02, frontalis L 0.02 |
| lab AU 25 | 0.76 | 0.50 | 3.21 | 3.19 | 0.21 | 0.74 | 5.8 / 1.5 | zygomaticus major R 0.05, zygomaticus major L 0.05, levator labii R 0.12, levator labii L 0.12, depressor labii inf. R 0.10, depressor labii inf. L 0.10, orbicularis oris 0.02 |
| lab AU 4 | 0.47 | 0.33 | 2.87 | 2.03 | 0.25 | 0.56 | 8.2 / 3.6 | corrugator R 0.03, corrugator L 0.03, orbicularis oculi R 0.01, orbicularis oculi L 0.01 |
| lab AU 1 | 0.54 | 0.29 | 3.85 | 1.30 | 0.23 | 0.87 | 11.0 / 5.0 | orbicularis oculi R 0.04, orbicularis oculi L 0.04, frontalis R 0.25, frontalis L 0.25 |
| lab AU 2 | 0.52 | 0.31 | 3.55 | 1.51 | 0.34 | 0.84 | 11.0 / 5.0 | orbicularis oculi R 0.02, orbicularis oculi L 0.02, frontalis R 0.14, frontalis L 0.14 |
| lab AU 2L | 0.28 | 0.16 | 3.53 | 1.45 | 0.34 | 0.85 | 11.0 / 5.0 | orbicularis oculi L 0.02, frontalis L 0.15 |
| lab AU 2R | 0.28 | 0.16 | 3.55 | 1.47 | 0.34 | 0.85 | 11.0 / 5.0 | orbicularis oculi R 0.02, frontalis R 0.16 |
| lab AU 1+2 | 1.01 | 0.38 | 3.84 | 1.51 | 0.29 | 0.90 | 10.0 / 5.0 | orbicularis oculi R 0.06, orbicularis oculi L 0.06, frontalis R 0.44, frontalis L 0.44 |
| lab AU 12+25 | 1.37 | 0.93 | 9.15 | 6.71 | 0.11 | 0.61 | 19.0 / 9.0 | zygomaticus major R 1.00, zygomaticus major L 1.00, levator labii R 0.12, levator labii L 0.12, risorius R 0.36, risorius L 0.36, depressor labii inf. R 0.06, depressor labii inf. L 0.06 |
| lab AU 1+2+25 | 1.73 | 0.81 | 3.84 | 3.19 | 0.24 | 0.83 | 9.6 / 5.0 | zygomaticus major R 0.03, zygomaticus major L 0.03, levator labii R 0.16, levator labii L 0.16, depressor labii inf. R 0.05, depressor labii inf. L 0.05, orbicularis oris 0.01, orbicularis oculi R 0.10, orbicularis oculi L 0.10, frontalis R 0.53, frontalis L 0.53 |
| lab AU 12L+2L | 0.77 | 0.60 | 7.89 | 5.73 | 0.27 | 0.68 | 19.0 / 9.0 | zygomaticus major R 0.02, zygomaticus major L 0.54, levator labii L 0.02, risorius L 0.42, orbicularis oculi L 0.04, frontalis L 0.16 |
| lab AU 6+12+25ii | 2.54 | 1.79 | 13.33 | 10.56 | 0.20 | 0.63 | 27.0 / 13.0 | zygomaticus major R 1.00, zygomaticus major L 1.00, risorius R 0.23, risorius L 0.23, depressor labii inf. R 0.23, depressor labii inf. L 0.23, corrugator R 0.03, corrugator L 0.03, orbicularis oris 0.02, orbicularis oculi R 0.12, orbicularis oculi L 0.12, frontalis R 0.06, frontalis L 0.06 |
| lab Phoneme N | 0.43 | 0.30 | 3.26 | 2.63 | 0.33 | 0.63 | 3.0 / 1.0 | zygomaticus major R 0.33, zygomaticus major L 0.33, orbicularis oris 0.03 |
| lab Phoneme AA | 1.05 | 0.81 | 7.53 | 6.13 | -0.02 | -0.35 | 8.3 / 1.0 | zygomaticus major R 0.52, zygomaticus major L 0.52, levator labii R 0.05, levator labii L 0.05, risorius R 0.47, risorius L 0.47, depressor labii inf. R 0.36, depressor labii inf. L 0.36, orbicularis oris 0.28 |
| lab Phoneme IY | 0.62 | 0.47 | 4.91 | 3.38 | 0.25 | 0.50 | 11.0 / 5.0 | zygomaticus major R 0.53, zygomaticus major L 0.53, levator labii R 0.01, levator labii L 0.01, risorius R 0.02, risorius L 0.02 |
| lab Phoneme V | 0.65 | 0.27 | 3.35 | 1.32 | 0.43 | 0.88 | 11.5 / 4.5 | zygomaticus major R 0.33, zygomaticus major L 0.33, risorius R 0.02, risorius L 0.02, depressor labii inf. R 0.09, depressor labii inf. L 0.09 |
| lab Phoneme Y | 0.49 | 0.36 | 3.84 | 2.51 | 0.26 | 0.53 | 9.0 / 4.0 | zygomaticus major R 0.42, zygomaticus major L 0.42, levator labii R 0.01, levator labii L 0.01, risorius R 0.06, risorius L 0.06 |
| lab Phoneme UW | 1.72 | 0.91 | 6.09 | 3.75 | 0.44 | 0.74 | 16.2 / 7.6 | orbicularis oris 0.16 |
| lab Phoneme EH | 0.70 | 0.53 | 5.53 | 4.19 | 0.27 | 0.46 | 9.0 / 4.0 | zygomaticus major R 0.59, zygomaticus major L 0.59, levator labii R 0.02, levator labii L 0.02, depressor labii inf. R 0.01, depressor labii inf. L 0.01 |

**38 poses: mean skin error 1.26 -> 0.77 mm, mean max error 4.97 -> 3.36 mm, skin follow 0.30 -> 0.63; 866 simulation runs, 17.1 min**
