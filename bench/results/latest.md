# Solver benchmark

2026-12-09T00:31:05.930Z, Node v22.23.5, 1872 nodes / 7668 tets, one-off envelope Cholesky factor 56 ms.

## S1 quasi-static, 5 random target poses (median compute ms to reach skin RMS error)

| method | < 0.1 mm | < 0.01 mm | worst final RMS (mm) |
|---|---|---|---|
| newton-lap | 209 | 296 | 0.0000 |
| newton-jacobi | 558 | 796 | 0.0000 |
| newton-proj-lap | not reached | not reached | 0.3266 |
| lbfgs-8-mu2lam | 70 | 113 | 0.0000 |
| lbfgs-8-mu2 | 93 | 192 | 0.0000 |
| vbd | not reached | not reached | 0.6523 |
| pd (not NH) | not reached | not reached | 1.2289 |

## S2 dynamic 60 Hz, 0.3 s min-jerk transition (24 frames)

| method | iters/frame | ms/frame | RMS err (mm) | max err (mm) |
|---|---|---|---|---|
| newton-lap | 1 | 34.5 | 0.7950 | 12.3486 |
| newton-lap | 2 | 79.1 | 0.1384 | 1.2842 |
| newton-lap | 3 | 135.4 | 0.0838 | 0.7246 |
| newton-lap | 5 | 190.0 | 0.0076 | 0.0957 |
| newton-jacobi | 1 | 25.6 | 2.2974 | 16.0254 |
| newton-jacobi | 2 | 126.7 | 1.2611 | 11.3532 |
| newton-jacobi | 3 | 145.6 | 0.7775 | 7.5746 |
| newton-jacobi | 5 | 203.6 | 0.1441 | 1.7483 |
| newton-proj-lap | 1 | 181.8 | 0.3197 | 3.6100 |
| newton-proj-lap | 2 | 316.1 | 0.1405 | 1.3244 |
| newton-proj-lap | 3 | 527.8 | 0.0812 | 0.6462 |
| lbfgs-8-mu2lam | 3 | 12.7 | 0.1846 | 1.3386 |
| lbfgs-8-mu2lam | 5 | 21.5 | 0.0834 | 0.7741 |
| lbfgs-8-mu2lam | 10 | 43.9 | 0.0152 | 0.1354 |
| lbfgs-8-mu2lam | 20 | 84.6 | 0.0015 | 0.0162 |
| lbfgs-8-mu2 | 3 | 15.3 | 0.4218 | 7.3397 |
| lbfgs-8-mu2 | 5 | 24.6 | 0.0729 | 1.4741 |
| lbfgs-8-mu2 | 10 | 66.2 | 0.0104 | 0.0946 |
| lbfgs-8-mu2 | 20 | 122.4 | 0.0023 | 0.0290 |
| vbd | 5 | 82.4 | 2.0647 | 12.4788 |
| vbd | 10 | 158.7 | 1.4168 | 9.0750 |
| vbd | 20 | 350.0 | 0.8705 | 6.0226 |
| vbd | 40 | 725.8 | 0.4717 | 3.4572 |
| pd (not NH) | 5 | 61.7 | 0.5149 | 4.9411 |
| pd (not NH) | 10 | 130.2 | 0.5255 | 5.6916 |
| pd (not NH) | 20 | 258.9 | 0.5907 | 10.1080 |
| pd (not NH) | 40 | 484.0 | 0.7267 | 17.9490 |
