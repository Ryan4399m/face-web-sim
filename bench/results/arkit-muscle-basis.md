# Muscle basis of the ARKit expression shapes (webcam, decision log 31)

2026-12-11T18:15:42.389Z. Each shape at weight 0.6 fitted with tools/fit-muscle-targets.ts (3 outer iterations); skin error at the lab landmarks before (muscle targets = skin offsets, no activations) and after.

| shape | mean err before (mm) | after | max before | max after | activations |
|---|---|---|---|---|---|
| shape browInnerUp | 0.78 | 0.70 | 8.64 | 5.56 | orbicularis oculi R 0.12, orbicularis oculi L 0.12, frontalis R 0.54, frontalis L 0.54 |
| shape browOuterUp_L | 0.83 | 0.67 | 9.49 | 6.65 | orbicularis oculi L 0.11, frontalis L 0.70 |
| shape eyeBlink_R | 0.20 | 0.12 | 2.59 | 0.99 | corrugator R 0.01, orbicularis oculi R 0.19, frontalis L 0.01 |
| shape eyeWide_L | 0.08 | 0.06 | 1.03 | 0.73 | frontalis L 0.04 |
| shape cheekSquint_R | 0.11 | 0.08 | 1.12 | 0.83 | zygomaticus major R 0.01, risorius R 0.01, orbicularis oculi R 0.03, frontalis L 0.01 |
| shape mouthPucker | 0.97 | 0.54 | 3.83 | 5.58 | depressor labii inf. R 0.02, depressor labii inf. L 0.02, corrugator R 0.01, corrugator L 0.01, orbicularis oris 0.38, frontalis R 0.01, frontalis L 0.01 |
| shape mouthShrugUpper | 0.42 | 0.37 | 2.25 | 2.61 | risorius R 0.01, risorius L 0.01, depressor labii inf. R 0.01, depressor labii inf. L 0.01, orbicularis oris 0.03, frontalis R 0.01, frontalis L 0.01 |
| shape mouthSmile_L | 0.86 | 0.52 | 6.29 | 3.49 | zygomaticus major L 0.74, levator labii L 0.15, risorius R 0.01, risorius L 0.52, depressor labii inf. R 0.04, depressor labii inf. L 0.04, orbicularis oculi L 0.05, frontalis R 0.01, frontalis L 0.05 |
| shape mouthUpperUp_R | 0.48 | 0.43 | 3.70 | 3.28 | risorius R 0.04, risorius L 0.02, depressor anguli oris L 0.02, orbicularis oris 0.01, orbicularis oculi R 0.01, frontalis R 0.02, frontalis L 0.01 |
| shape mouthPress_L | 0.58 | 0.35 | 3.15 | 1.82 | zygomaticus major L 0.24, levator labii L 0.14, risorius L 0.02, depressor labii inf. R 0.03, depressor labii inf. L 0.01, orbicularis oculi L 0.03, frontalis R 0.01, frontalis L 0.03 |
| shape mouthStretch_R | 0.66 | 0.45 | 4.04 | 2.58 | zygomaticus major R 0.03, levator labii R 0.04, levator labii L 0.02, risorius R 0.15, risorius L 0.02, depressor anguli oris R 0.49, depressor labii inf. R 0.01, corrugator R 0.01, orbicularis oculi R 0.01, frontalis R 0.01, frontalis L 0.01 |
| shape mouthDimple_L | 0.53 | 0.29 | 3.57 | 2.35 | zygomaticus major L 0.29, risorius L 0.25, depressor anguli oris L 0.11, depressor labii inf. R 0.02, orbicularis oculi L 0.01, frontalis R 0.01, frontalis L 0.02 |
| shape noseSneer_R | 0.16 | 0.14 | 1.91 | 1.40 | corrugator L 0.03, orbicularis oculi R 0.01 |
| shape cheekPuff | 0.93 | 0.62 | 3.17 | 3.78 | zygomaticus major R 0.03, zygomaticus major L 0.03, depressor labii inf. R 0.01, depressor labii inf. L 0.01, orbicularis oris 0.37, orbicularis oculi R 0.01, orbicularis oculi L 0.01, frontalis R 0.01, frontalis L 0.01 |
| shape browDown_L | 0.49 | 0.30 | 4.20 | 2.86 | corrugator R 0.09, corrugator L 0.18, orbicularis oculi L 0.04 |
| shape browOuterUp_R | 0.85 | 0.68 | 9.68 | 6.90 | corrugator L 0.02, orbicularis oculi R 0.10, frontalis R 0.68 |
| shape eyeSquint_L | 0.16 | 0.07 | 1.78 | 0.68 | orbicularis oculi L 0.12, frontalis L 0.06 |
| shape eyeWide_R | 0.08 | 0.06 | 1.15 | 0.83 | frontalis R 0.04 |
| shape jawOpen | 2.77 | 2.20 | 17.34 | 11.70 | zygomaticus major R 0.07, zygomaticus major L 0.07, levator labii R 0.01, levator labii L 0.01, depressor labii inf. R 0.50, depressor labii inf. L 0.50 |
| shape mouthRollUpper | 0.89 | 0.83 | 5.53 | 3.99 | zygomaticus major R 0.10, zygomaticus major L 0.10, levator labii R 0.23, levator labii L 0.23, risorius R 0.02, risorius L 0.02, depressor anguli oris R 0.04, depressor anguli oris L 0.04, depressor labii inf. R 0.01, depressor labii inf. L 0.01, orbicularis oculi R 0.03, orbicularis oculi L 0.03, frontalis R 0.03, frontalis L 0.03 |
| shape mouthShrugLower | 0.64 | 0.41 | 3.36 | 2.24 | zygomaticus major R 0.19, zygomaticus major L 0.19, levator labii R 0.07, levator labii L 0.07, risorius R 0.01, risorius L 0.01, depressor anguli oris R 0.10, depressor anguli oris L 0.10, depressor labii inf. R 0.01, depressor labii inf. L 0.01 |
| shape mouthSmile_R | 0.94 | 0.70 | 6.77 | 4.53 | zygomaticus major R 0.41, risorius R 0.30, corrugator R 0.01 |
| shape mouthLowerDown_L | 0.52 | 0.37 | 3.99 | 2.50 | levator labii R 0.03, risorius L 0.04, depressor anguli oris R 0.01, depressor labii inf. L 0.35 |
| shape mouthPress_R | 0.60 | 0.41 | 3.37 | 2.96 | zygomaticus major R 0.16, risorius R 0.07, depressor anguli oris L 0.02, depressor labii inf. R 0.01, depressor labii inf. L 0.03, orbicularis oculi R 0.01, frontalis R 0.02, frontalis L 0.01 |
| shape mouthFrown_L | 0.31 | 0.22 | 2.68 | 1.36 | levator labii R 0.01, risorius L 0.03, depressor anguli oris L 0.50, depressor labii inf. R 0.01, depressor labii inf. L 0.01 |
| shape mouthDimple_R | 0.57 | 0.43 | 3.80 | 2.72 | zygomaticus major R 0.27, zygomaticus major L 0.04, levator labii L 0.03, risorius R 0.15, risorius L 0.07, depressor anguli oris R 0.23, depressor labii inf. R 0.04, depressor labii inf. L 0.06, corrugator R 0.04, corrugator L 0.08, orbicularis oculi R 0.03, orbicularis oculi L 0.02, frontalis R 0.04, frontalis L 0.03 |
| shape mouthLeft | 1.19 | 0.79 | 4.32 | 6.81 | zygomaticus major R 0.15, zygomaticus major L 0.29, levator labii R 0.04, levator labii L 0.07, risorius R 0.10, risorius L 0.21, depressor anguli oris R 0.01, depressor labii inf. R 0.01, corrugator R 0.06, corrugator L 0.06, orbicularis oculi R 0.02, orbicularis oculi L 0.02, frontalis R 0.05, frontalis L 0.03 |
| shape browDown_R | 0.51 | 0.30 | 4.07 | 2.63 | corrugator R 0.23, corrugator L 0.06, orbicularis oculi R 0.05 |
| shape eyeBlink_L | 0.21 | 0.13 | 2.64 | 1.01 | corrugator L 0.01, orbicularis oculi L 0.18, frontalis R 0.01 |
| shape eyeSquint_R | 0.16 | 0.08 | 1.80 | 0.73 | orbicularis oculi R 0.11, frontalis R 0.06 |
| shape cheekSquint_L | 0.13 | 0.09 | 1.21 | 0.89 | zygomaticus major L 0.01, risorius L 0.01, orbicularis oculi L 0.03, frontalis R 0.01 |
| shape mouthFunnel | 1.18 | 0.69 | 3.91 | 5.35 | depressor labii inf. R 0.09, depressor labii inf. L 0.09, orbicularis oris 0.27 |
| shape mouthRollLower | 0.64 | 0.52 | 2.57 | 2.06 | zygomaticus major R 0.19, zygomaticus major L 0.19, levator labii R 0.06, levator labii L 0.06, risorius R 0.01, risorius L 0.01, depressor anguli oris R 0.14, depressor anguli oris L 0.14, depressor labii inf. R 0.06, depressor labii inf. L 0.06, orbicularis oris 0.05 |
| shape mouthClose | 3.14 | 2.19 | 14.67 | 12.52 | zygomaticus major R 0.39, zygomaticus major L 0.39, levator labii R 0.15, levator labii L 0.15, depressor anguli oris R 1.00, depressor anguli oris L 1.00 |
| shape mouthUpperUp_L | 0.46 | 0.41 | 3.58 | 3.11 | risorius R 0.01, risorius L 0.04, depressor anguli oris R 0.01, orbicularis oculi L 0.01, frontalis R 0.01, frontalis L 0.01 |
| shape mouthLowerDown_R | 0.35 | 0.18 | 2.15 | 0.83 | zygomaticus major L 0.02, levator labii R 0.04, risorius L 0.02, depressor anguli oris R 0.04, depressor labii inf. R 0.31, orbicularis oris 0.02 |
| shape mouthStretch_L | 0.66 | 0.39 | 4.43 | 2.21 | zygomaticus major R 0.01, zygomaticus major L 0.09, levator labii R 0.02, levator labii L 0.04, risorius L 0.27, depressor anguli oris L 0.60, depressor labii inf. R 0.02, depressor labii inf. L 0.08, orbicularis oculi L 0.01, frontalis R 0.01, frontalis L 0.01 |
| shape mouthFrown_R | 0.33 | 0.26 | 2.91 | 1.65 | levator labii R 0.06, risorius R 0.06, depressor anguli oris R 0.49, depressor labii inf. R 0.01 |
| shape noseSneer_L | 0.16 | 0.14 | 1.95 | 1.45 | corrugator R 0.04, orbicularis oculi L 0.01 |
| shape mouthRight | 1.17 | 0.82 | 4.39 | 6.92 | zygomaticus major R 0.18, zygomaticus major L 0.03, risorius R 0.20, depressor anguli oris L 0.01, depressor labii inf. L 0.01, orbicularis oris 0.08, orbicularis oculi R 0.02, orbicularis oculi L 0.01, frontalis R 0.02, frontalis L 0.01 |

**40 shapes: mean error 0.67 -> 0.47 mm, mean max 4.33 -> 3.33 mm**
