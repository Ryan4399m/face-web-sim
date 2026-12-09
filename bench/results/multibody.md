# Separate muscles and bones: efficiency experiments

2026-12-09T02:28:37.986Z, Node v22.23.5, single thread. Generic MediaPipe face (1872 nodes, 7668 tets) unless stated.
All errors are over the 468 skin nodes, in mm, against a tightly converged reference (|g|inf < 1e-8 N).

## A. Cost vs number of muscles (muscles as per-tet labels in one shared tet mesh)

Method: same 7668-tet mesh; muscles only add a fibre term to the tets they cover. Dynamic run, h = 1/60 s, 6 L-BFGS iterations per frame, 24-frame minimum-jerk transition to a pose that activates every defined muscle at 0.6 and opens the jaw 0.1 rad. Gradient time = mean of 200 evaluations.

| muscle set | instances | muscle tets | ms/frame | gradient eval (ms) |
|---|---|---|---|---|
| none | 0 | 0 | 17.2 | 0.98 |
| lab only (frontalis, orbicularis oculi, orbicularis oris) | 5 | 2052 | 20.2 | 1.35 |
| all generic | 17 | 2436 | 23.1 | 1.49 |

## B. Separate tissue meshes glued by springs (Ziva-style) vs one conforming mesh

Method: start from the conforming mesh with all 17 generic muscle instances. Every tet belongs to a region (its muscle, or passive tissue). Each node shared by k regions is split into k copies, one per region, so every muscle becomes its own tet mesh (as separate zTissues are in Ziva). Copies are re-joined by zero-length springs of stiffness k_c per copy (the tissue-to-tissue attachment). Bone and landmark springs are divided equally among copies. Quasi-static solve of the lab pose from rest to |g|inf < 1e-7 N (cap 20000 iterations). "H0 includes glue" means the glue springs are folded into the constant L-BFGS initial Hessian (it is still constant, so it is factored once).

| model | nodes | glue k_c (N/m) | glue in H0 | iterations | time (ms) | skin RMS vs conforming (mm) | max gap between copies (mm) |
|---|---|---|---|---|---|---|---|
| conforming (shared nodes) | 1872 | - | - | 87 | 306 | 0 (reference) | 0 |
| separate tissues (874 glue springs) | 2746 | 1e+2 | yes | 111 | 634 | 0.955 | 8.86 |
| separate tissues (874 glue springs) | 2746 | 1e+3 | yes | 89 | 509 | 0.211 | 1.77 |
| separate tissues (874 glue springs) | 2746 | 1e+4 | yes | 88 | 587 | 0.028 | 0.25 |
| separate tissues (874 glue springs) | 2746 | 1e+5 | yes | 89 | 485 | 0.003 | 0.03 |
| separate tissues (874 glue springs) | 2746 | 1e+4 | no | 20000 (cap) | 284121 | 0.028 | 0.25 |

## C. Bones: penalty springs vs hard constraints

Method: bone-attached nodes (deepest layer: skull, or jaw rotated about the TMJ pivot). Penalty: zero-length spring k per node to its bone position (current default k = 2000 N/m). Hard: the node is placed on the bone and removed from the unknowns (gradient rows zeroed; eliminated in the L-BFGS initial Hessian). Lab pose, quasi-static from rest, |g|inf < 1e-7 N. Also the dynamic frame cost (6 iterations, h = 1/60 s, 24-frame transition) and the skin error at the end of that transition vs the hard-constraint quasi-static answer.

| bones as | k (N/m) | QS iterations | QS time (ms) | max bone-node slip (mm) | skin RMS vs hard (mm) | dynamic ms/frame | skin RMS after 24 frames (mm) |
|---|---|---|---|---|---|---|---|
| penalty | 2000 | 88 | 350 | 2.348 | 0.249 | 32.4 | 0.25 |
| penalty | 20000 | 95 | 343 | 0.339 | 0.055 | 22.7 | 0.06 |
| penalty | 200000 | 93 | 320 | 0.037 | 0.007 | 23.1 | 0.01 |
| hard | - | 88 | 317 | 0.000 | 0.000 | 23.2 | 0.00 |

## D. Where one dynamic frame spends its time

Method: lab muscles, mid-transition state, mean of 200 calls each. The L-BFGS iteration now evaluates energy and gradient together at the full step and only backtracks if Armijo fails (before: a separate energy-only trial, then the gradient).

| operation | ms per call | calls per L-BFGS iteration (typical) |
|---|---|---|
| gradient (energy + forces, all tets) | 1.39 | 1 |
| energy only (line search trial) | 0.92 | 1 or more |
| Laplacian solve, 3 right-hand sides, one interleaved sweep (envelope 250476 entries) | 1.33 | 1 |
| same solve as 3 separate sweeps (before this change) | 2.36 | - |
| Laplacian factorisation (once per attachment set) | 38.4 | 0 |
| whole frame, 6 iterations | 21.0 | - |

## E. Reduced and data-driven trials for the lab controls

The lab rig actuates only frontalis, orbicularis oculi and orbicularis oris (5 instances here) plus the jaw, so the control space is 6-dimensional. Method: 48 training poses and 12 test poses with controls drawn uniformly (activations in [0, 1], jaw in [0, 0.2] rad, seeded), each solved quasi-statically to |g|inf < 1e-8 N (the "truth"). Displacement u = x - x_neutral.

Training cost (offline): 48 quasi-static solves, 16.0 s total.

| method | online cost per pose (ms) | skin RMS error (mm) | worst skin node (mm) | note |
|---|---|---|---|---|
| E1a linear map (6 controls) | 0.404 | 0.428 | 2.58 | no physics online |
| E1b quadratic map (27 features) | 0.406 | 0.215 | 1.58 | no physics online |
| E2 POD subspace, r = 6, reduced Newton | 129.8 | 0.265 | 1.35 | 11 full-mesh gradient evals + Hessian per iteration; cubature would cut each to a small fraction of tets |
| E2 POD subspace, r = 12, reduced Newton | 246.8 | 0.078 | 0.61 | 12 full-mesh gradient evals + Hessian per iteration; cubature would cut each to a small fraction of tets |
| E2 POD subspace, r = 24, reduced Newton | 417.8 | 0.015 | 0.17 | 8 full-mesh gradient evals + Hessian per iteration; cubature would cut each to a small fraction of tets |
| E3 full L-BFGS 6 iterations, start from neutral (cold) | 17.9 | 0.583 | 2.94 | full physics |
| E3 full L-BFGS 6 iterations, start from quadratic map (warm) | 18.1 | 0.047 | 0.51 | full physics |
| E3 full L-BFGS 20 iterations, start from neutral (cold) | 59.1 | 0.051 | 0.44 | full physics |
| E3 full L-BFGS 20 iterations, start from quadratic map (warm) | 68.2 | 0.005 | 0.08 | full physics |
