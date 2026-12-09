# Simulation cost vs mesh resolution

2026-12-09T02:24:18.328Z, Node v22.23.5, single thread, L-BFGS (history 8)

| surface subdivisions | skin vertices | nodes | tets | build + factor (ms) | dynamic: ms/frame at 6 iters | quasi-static: iters / ms to converge |
|---|---|---|---|---|---|---|
| 0 | 468 | 1872 | 7668 | 199 | 24.0 | 80 / 243 |
| 1 | 1790 | 7160 | 30672 | 875 | 146.0 | 179 / 4715 |
| 2 | 6990 | 27960 | 122688 | 8636 | 903.8 | 214 / 32224 |
