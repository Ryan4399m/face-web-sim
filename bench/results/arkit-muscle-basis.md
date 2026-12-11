# Muscle basis of the ARKit expression shapes (webcam, decision log 31)

2026-12-11T05:51:36.930Z. Each shape at weight 0.6 fitted with tools/fit-muscle-targets.ts (3 outer iterations); skin error at the lab landmarks before (muscle targets = skin offsets, no activations) and after.

| shape | mean err before (mm) | after | max before | max after | activations |
|---|---|---|---|---|---|
| shape browInnerUp | 0.93 | 0.82 | 8.64 | 5.56 | orbicularis oculi R 0.12, orbicularis oculi L 0.12, frontalis R 0.54, frontalis L 0.54 |
| shape browOuterUp_L | 0.98 | 0.79 | 9.49 | 6.65 | orbicularis oculi L 0.11, frontalis L 0.70 |
| shape eyeBlink_R | 0.24 | 0.14 | 2.59 | 0.99 | corrugator R 0.01, orbicularis oculi R 0.19, frontalis L 0.01 |
| shape eyeWide_L | 0.09 | 0.07 | 1.03 | 0.73 | frontalis L 0.04 |
| shape cheekSquint_R | 0.13 | 0.09 | 1.12 | 0.83 | zygomaticus major R 0.01, risorius R 0.01, orbicularis oculi R 0.03, frontalis L 0.01 |
| shape mouthPucker | 0.86 | 0.29 | 3.67 | 1.06 | depressor labii inf. R 0.01, depressor labii inf. L 0.01, orbicularis oris 0.43, frontalis R 0.01, frontalis L 0.01 |
| shape mouthShrugUpper | 0.33 | 0.17 | 1.76 | 0.57 | levator labii R 0.15, levator labii L 0.15, orbicularis oculi R 0.02, orbicularis oculi L 0.02, frontalis R 0.02, frontalis L 0.02 |
| shape mouthSmile_L | 0.84 | 0.50 | 6.41 | 3.47 | zygomaticus major L 0.71, levator labii R 0.04, levator labii L 0.19, risorius R 0.03, risorius L 0.47, depressor anguli oris R 0.01, depressor labii inf. R 0.03, depressor labii inf. L 0.03, corrugator R 0.01, orbicularis oculi R 0.01, orbicularis oculi L 0.05, frontalis R 0.01, frontalis L 0.05 |
| shape mouthUpperUp_R | 0.41 | 0.26 | 3.52 | 2.27 | zygomaticus major L 0.01, levator labii R 0.25, levator labii L 0.03, depressor anguli oris L 0.02, orbicularis oculi R 0.04, frontalis R 0.03, frontalis L 0.01 |
| shape mouthPress_L | 0.52 | 0.27 | 3.27 | 1.72 | zygomaticus major L 0.23, levator labii R 0.02, levator labii L 0.13, depressor anguli oris R 0.01, orbicularis oculi L 0.02, frontalis R 0.01, frontalis L 0.02 |
| shape mouthStretch_R | 0.56 | 0.30 | 3.91 | 1.70 | zygomaticus major R 0.06, zygomaticus major L 0.06, levator labii R 0.03, levator labii L 0.03, risorius R 0.32, risorius L 0.05, depressor anguli oris R 0.52, depressor anguli oris L 0.04, depressor labii inf. R 0.18, depressor labii inf. L 0.05, corrugator L 0.05, orbicularis oculi R 0.01, orbicularis oculi L 0.01, frontalis R 0.03, frontalis L 0.03 |
| shape mouthDimple_L | 0.51 | 0.26 | 3.37 | 2.07 | zygomaticus major L 0.32, levator labii R 0.03, risorius L 0.26, depressor anguli oris R 0.01, depressor anguli oris L 0.09, depressor labii inf. R 0.04, corrugator L 0.02, orbicularis oculi L 0.01, frontalis R 0.01, frontalis L 0.02 |
| shape noseSneer_R | 0.19 | 0.16 | 1.91 | 1.40 | corrugator L 0.03, orbicularis oculi R 0.01 |
| shape cheekPuff | 0.91 | 0.49 | 3.14 | 1.49 | zygomaticus major R 0.02, zygomaticus major L 0.02, orbicularis oris 0.40, orbicularis oculi R 0.01, orbicularis oculi L 0.01, frontalis R 0.01, frontalis L 0.01 |
| shape browDown_L | 0.58 | 0.35 | 4.20 | 2.86 | corrugator R 0.09, corrugator L 0.18, orbicularis oculi L 0.04 |
| shape browOuterUp_R | 1.00 | 0.81 | 9.68 | 6.90 | corrugator L 0.02, orbicularis oculi R 0.10, frontalis R 0.68 |
| shape eyeSquint_L | 0.19 | 0.09 | 1.78 | 0.68 | orbicularis oculi L 0.12, frontalis L 0.06 |
| shape eyeWide_R | 0.09 | 0.07 | 1.15 | 0.83 | frontalis R 0.04 |
| shape jawOpen | 1.33 | 0.76 | 6.48 | 4.08 | levator labii R 0.03, levator labii L 0.03, depressor anguli oris R 0.11, depressor anguli oris L 0.11, depressor labii inf. R 0.24, depressor labii inf. L 0.24 |
| shape mouthRollUpper | 0.78 | 0.65 | 4.99 | 3.69 | zygomaticus major R 0.08, zygomaticus major L 0.08, risorius R 0.05, risorius L 0.05, depressor anguli oris R 0.02, depressor anguli oris L 0.02, frontalis R 0.01, frontalis L 0.01 |
| shape mouthShrugLower | 0.45 | 0.19 | 2.08 | 0.96 | zygomaticus major R 0.19, zygomaticus major L 0.19 |
| shape mouthSmile_R | 0.84 | 0.55 | 6.67 | 4.50 | zygomaticus major R 0.30, levator labii R 0.04, risorius R 0.14, depressor anguli oris R 0.07 |
| shape mouthLowerDown_L | 0.28 | 0.16 | 2.32 | 0.84 | zygomaticus major R 0.04, levator labii L 0.04, risorius R 0.01, depressor anguli oris R 0.01, depressor anguli oris L 0.09, depressor labii inf. R 0.05, depressor labii inf. L 0.26, orbicularis oris 0.03 |
| shape mouthPress_R | 0.53 | 0.27 | 3.28 | 1.68 | zygomaticus major R 0.19, levator labii R 0.12, levator labii L 0.02, risorius R 0.02, depressor anguli oris L 0.01, orbicularis oculi R 0.02, frontalis R 0.02, frontalis L 0.01 |
| shape mouthFrown_L | 0.32 | 0.20 | 2.62 | 1.15 | risorius L 0.07, depressor anguli oris L 0.44, depressor labii inf. R 0.01 |
| shape mouthDimple_R | 0.53 | 0.30 | 3.62 | 2.25 | zygomaticus major R 0.31, zygomaticus major L 0.11, risorius R 0.27, risorius L 0.04, depressor anguli oris R 0.11, depressor labii inf. R 0.05, corrugator R 0.01, corrugator L 0.01, frontalis R 0.01 |
| shape mouthLeft | 1.05 | 0.53 | 4.28 | 2.57 | zygomaticus major R 0.03, zygomaticus major L 0.17, levator labii L 0.06, risorius L 0.22, depressor labii inf. R 0.04, depressor labii inf. L 0.06, corrugator L 0.04, orbicularis oris 0.04, orbicularis oculi R 0.02, orbicularis oculi L 0.02, frontalis R 0.04, frontalis L 0.02 |
| shape browDown_R | 0.60 | 0.35 | 4.07 | 2.63 | corrugator R 0.23, corrugator L 0.06, orbicularis oculi R 0.05 |
| shape eyeBlink_L | 0.24 | 0.15 | 2.64 | 1.01 | corrugator L 0.01, orbicularis oculi L 0.18, frontalis R 0.01 |
| shape eyeSquint_R | 0.18 | 0.09 | 1.80 | 0.73 | orbicularis oculi R 0.11, frontalis R 0.06 |
| shape cheekSquint_L | 0.15 | 0.10 | 1.21 | 0.89 | zygomaticus major L 0.01, orbicularis oculi L 0.03, frontalis R 0.01 |
| shape mouthFunnel | 0.98 | 0.35 | 3.58 | 1.00 | depressor labii inf. R 0.06, depressor labii inf. L 0.06, orbicularis oris 0.32, frontalis R 0.01, frontalis L 0.01 |
| shape mouthRollLower | 0.48 | 0.35 | 2.33 | 1.56 | zygomaticus major R 0.17, zygomaticus major L 0.17, depressor anguli oris R 0.06, depressor anguli oris L 0.06 |
| shape mouthClose | 2.34 | 1.34 | 7.75 | 6.85 | zygomaticus major R 0.55, zygomaticus major L 0.55, risorius R 0.34, risorius L 0.34, depressor anguli oris R 0.04, depressor anguli oris L 0.04, depressor labii inf. R 0.26, depressor labii inf. L 0.26, orbicularis oris 0.54 |
| shape mouthUpperUp_L | 0.39 | 0.25 | 3.41 | 2.24 | zygomaticus major R 0.01, levator labii R 0.03, levator labii L 0.24, risorius L 0.01, depressor anguli oris R 0.01, orbicularis oculi L 0.04, frontalis R 0.01, frontalis L 0.03 |
| shape mouthLowerDown_R | 0.29 | 0.16 | 2.49 | 0.91 | zygomaticus major L 0.04, levator labii R 0.04, risorius L 0.01, depressor anguli oris R 0.09, depressor labii inf. R 0.26, depressor labii inf. L 0.04, orbicularis oris 0.02 |
| shape mouthStretch_L | 0.56 | 0.31 | 4.46 | 2.04 | zygomaticus major R 0.02, zygomaticus major L 0.12, levator labii L 0.01, risorius R 0.01, risorius L 0.32, depressor anguli oris R 0.01, depressor anguli oris L 0.60, depressor labii inf. L 0.12, frontalis R 0.01, frontalis L 0.01 |
| shape mouthFrown_R | 0.32 | 0.20 | 2.70 | 1.20 | levator labii L 0.01, risorius R 0.08, depressor anguli oris R 0.42, depressor labii inf. L 0.01 |
| shape noseSneer_L | 0.19 | 0.16 | 1.95 | 1.45 | corrugator R 0.04, orbicularis oculi L 0.01 |
| shape mouthRight | 1.04 | 0.56 | 4.34 | 2.66 | zygomaticus major R 0.32, levator labii R 0.12, risorius R 0.26, depressor labii inf. R 0.01, depressor labii inf. L 0.01, corrugator R 0.01, corrugator L 0.01, orbicularis oris 0.02, orbicularis oculi R 0.03, orbicularis oculi L 0.01, frontalis R 0.04, frontalis L 0.01 |

**40 shapes: mean error 0.58 -> 0.35 mm, mean max 3.74 -> 2.22 mm**
