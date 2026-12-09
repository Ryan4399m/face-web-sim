# Collisions (lips vs lips, lip tissue vs teeth and bone)

2026-12-09T08:41:00.841Z, Node v22.23.5, single thread, L-BFGS, hard bone constraints.
Dynamic: h = 1/60 s, 6 iterations per frame, 40 frames, minimum-jerk transition over 0.4 s from neutral to the pose. Each run twice, second kept (JIT warm).
Contact: k = 2e4 N/m per node-triangle pair, margin t = 0.5 mm (or 0.8 x rest distance if smaller). lipMin / boneMin: smallest node-to-surface distance seen over the run (mm); touching: most nodes closer than 0.05 mm in any frame; gap: smallest inner-lip midpoint gap 13-14 (mm, negative = lips crossed). With collisions off the same quantities are measured with a probe contact set.

## full head + skull/teeth (app default)

| pose | collisions | ms/frame mean | max | lipMin | boneMin | touching | gap | nearest queries/frame | line-search evals/frame |
|---|---|---|---|---|---|---|---|---|---|
| pucker (orbicularis oris 0.8) | off | 9.8 | 17 | 0.00 | 0.00 | 14 | -5.50 | - | 0.1 |
| pucker (orbicularis oris 0.8) | on | 27.6 | 37 | 0.44 | 0.08 | 0 | 0.49 | 1312 | 0.1 |
| M | off | 8.5 | 34 | 0.70 | 0.00 | 5 | 1.34 | - | 0.0 |
| M | on | 19.3 | 65 | 0.70 | 0.09 | 0 | 1.37 | 405 | 0.0 |
| W | off | 9.7 | 33 | 0.72 | 0.00 | 3 | 2.06 | - | 0.0 |
| W | on | 18.6 | 64 | 0.67 | 0.09 | 0 | 2.08 | 452 | 0.0 |
| F (= V) | off | 8.8 | 32 | 0.69 | 0.00 | 4 | 5.48 | - | 0.0 |
| F (= V) | on | 20.5 | 62 | 0.69 | 0.09 | 0 | 5.48 | 601 | 0.0 |
| O | off | 9.9 | 32 | 0.72 | 0.01 | 2 | 5.48 | - | 0.0 |
| O | on | 18.7 | 74 | 0.65 | 0.02 | 1 | 5.48 | 634 | 0.0 |
| AA (jaw 12 deg) | off | 11.1 | 24 | 0.43 | 0.00 | 3 | 5.49 | - | 0.1 |
| AA (jaw 12 deg) | on | 30.3 | 83 | 0.50 | 0.08 | 0 | 5.49 | 1593 | 3.8 |

## face mask, no skull (lips only)

| pose | collisions | ms/frame mean | max | lipMin | boneMin | touching | gap | nearest queries/frame | line-search evals/frame |
|---|---|---|---|---|---|---|---|---|---|
| pucker (orbicularis oris 0.8) | off | 12.2 | 22 | 0.00 | - | 8 | -5.51 | - | 0.2 |
| pucker (orbicularis oris 0.8) | on | 19.6 | 27 | 0.37 | - | 0 | 0.18 | 852 | 0.1 |
| M | off | 9.2 | 29 | 0.70 | - | 0 | 1.34 | - | 0.0 |
| M | on | 15.9 | 41 | 0.70 | - | 0 | 1.34 | 268 | 0.0 |
| W | off | 8.8 | 32 | 0.72 | - | 0 | 2.06 | - | 0.0 |
| W | on | 15.1 | 39 | 0.71 | - | 0 | 2.06 | 253 | 0.0 |
| F (= V) | off | 6.8 | 22 | 0.69 | - | 0 | 5.48 | - | 0.0 |
| F (= V) | on | 15.0 | 41 | 0.69 | - | 0 | 5.48 | 202 | 0.0 |
| O | off | 9.1 | 30 | 0.72 | - | 0 | 5.48 | - | 0.0 |
| O | on | 14.9 | 38 | 0.71 | - | 0 | 5.48 | 218 | 0.0 |
| AA (jaw 12 deg) | off | 11.1 | 29 | 0.52 | - | 0 | 5.49 | - | 0.0 |
| AA (jaw 12 deg) | on | 18.4 | 40 | 0.57 | - | 0 | 5.50 | 345 | 0.0 |

## Contact term in the L-BFGS initial Hessian (dynamic pucker, full head)

| contactH0 | ms/frame mean | line-search evals/frame | final-frame max gradient (N) |
|---|---|---|---|
| 0 | 94.8 | 27.4 | 4.7e-1 |
| 1 | 28.6 | 0.1 | 5.4e-1 |

## Quasi-static (face mask, from rest, gradient tolerance 1e-7 N)

| case | solver | converged | iterations | ms | gap 13-14 (mm) |
|---|---|---|---|---|---|
| gravity only, collisions off | lbfgs | true | 55 | 154 | 5.60 |
| gravity only, collisions on | lbfgs | true | 109 | 509 | 5.60 |
| pucker, collisions off | lbfgs | true | 89 | 210 | -5.30 |
| pucker, collisions on | lbfgs | true | 2066 | 11824 | 0.20 |
| pucker, collisions on | newton | true | 131 | 12314 | 0.20 |
