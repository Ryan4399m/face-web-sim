# XPBD vs FEM (L-BFGS)

2026-12-10T00:30:39.154Z, Node v22.23.5, 1872 nodes / 7668 tets, collisions off, same stable neo-Hookean energy. Peak skin motion of the reference: 21.3 mm.

## D dynamic 60 Hz (bench S2 transition), error vs converged backward Euler

| method | ms/frame | RMS err vs BE 60 Hz (mm) | max err (mm) | RMS err vs BE 20 substeps (mm) | min J at end |
|---|---|---|---|---|---|
| L-BFGS (app), 5 it | 14.6 | 0.059 | 0.404 | 0.150 | -1.613 |
| L-BFGS (app), 10 it | 26.0 | 0.013 | 0.107 | 0.174 | -1.613 |
| L-BFGS (app), 20 it | 47.3 | 0.001 | 0.007 | 0.178 | -1.613 |
| XPBD 1 substep x 5 it | 11.3 | 7.064 | 30.000 | 7.084 | -168.855 |
| XPBD 1 x 20 it | 38.9 | 4.296 | 27.349 | 4.313 | -148.224 |
| XPBD 1 x 100 it | 193.9 | 1.732 | 20.552 | 1.731 | -80.943 |
| XPBD 5 substeps x 1 it | 10.0 | 3.681 | 14.558 | 3.711 | -88.137 |
| XPBD 10 x 1 it | 19.7 | 1.636 | 6.504 | 1.676 | -102.545 |
| XPBD 20 x 1 it | 39.9 | 0.744 | 4.480 | 0.758 | -55.705 |
| XPBD 20 x 5 it | 195.7 | 0.322 | 1.987 | 0.274 | -17.618 |
| XPBD 100 x 1 it | 204.1 | 1.062 | 6.340 | 0.905 | -21.243 |

## Q time to settle within 0.1 mm RMS of the static pose (60 Hz frames, max 600)

| method | seed | frames | compute ms | final RMS (mm) |
|---|---|---|---|---|
| L-BFGS (app), 10 it | 11 | 2 | 94 | 0.074 |
| XPBD 1 x 20 it | 11 | not reached | - | 4.124 |
| XPBD 10 x 1 it | 11 | not reached | - | 1.450 |
| XPBD 20 x 1 it | 11 | not reached | - | 0.577 |
| L-BFGS (app), 10 it | 23 | 2 | 100 | 0.033 |
| XPBD 1 x 20 it | 23 | not reached | - | 4.498 |
| XPBD 10 x 1 it | 23 | not reached | - | 1.557 |
| XPBD 20 x 1 it | 23 | not reached | - | 0.598 |
| L-BFGS (app), 10 it | 37 | 1 | 64 | 0.044 |
| XPBD 1 x 20 it | 37 | not reached | - | 4.231 |
| XPBD 10 x 1 it | 37 | not reached | - | 1.434 |
| XPBD 20 x 1 it | 37 | not reached | - | 0.522 |
