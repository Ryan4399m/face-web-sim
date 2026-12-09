# Simulation cost vs mesh resolution

2026-12-09T01:34:06.697Z, Node v22.23.5, single thread, L-BFGS (history 8)

| surface subdivisions | skin vertices | nodes | tets | build + factor (ms) | dynamic: ms/frame at 6 iters | quasi-static: iters / ms to converge |
|---|---|---|---|---|---|---|
| 0 | 468 | 1872 | 7668 | 220 | 33.6 | 76 / 474 |
| 1 | 1790 | 7160 | 30672 | 844 | 284.8 | 104 / 4778 |
| 2 | 6990 | 27960 | 122688 | 10013 | 1758.5 | 151 / 46877 |
