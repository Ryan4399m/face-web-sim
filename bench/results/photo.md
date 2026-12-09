# Photo -> target pose: closed-loop evaluation

2026-12-09T03:04:45.238Z, Node v22.23.5, headless Chromium (SwiftShader), MediaPipe Face Landmarker float16 v1 on CPU (WASM, XNNPACK). Method: bench/photo-eval.ts header. Rendered simulator faces, not photos of people.

## Timing

Detection on a 768 x 768 image, CPU delegate, 4-core Xeon 2.1 GHz container (no GPU): first call 250 ms (warm-up), then median 48 ms (min 45 ms, 10 calls). Pose conversion (Procrustes + jaw fit + targets) is pure TypeScript, timed below.

## Per-pose accuracy (frontal, perspective 0.5 m)

A = 2-D detector error at the 20 target landmarks (image plane, mm). B = 3-D error of recovered target positions vs truth (mm) and jaw error. C = skin error after re-simulating the recovered pose, RMS over all 468 skin nodes and over the 20 targets (mm), with the "do nothing" error (neutral face vs truth) for scale. Neutral reference = the detected neutral render.

| pose | true motion at targets, max (mm) | A detector mean / max | B target error mean / max | B jaw true / recovered (°) | C skin RMS: re-sim / do nothing | C targets RMS: re-sim / do nothing |
|---|---|---|---|---|---|---|
| neutral | 0.00 | 2.74 / 5.38 | 0.00 / 0.00 | 0.0 / 0.0 | 0.06 / 0.00 | 0.10 / 0.00 |
| jaw open 12° | 18.19 | 3.02 / 6.78 | 3.34 / 6.32 | 12.0 / 5.5 | 3.97 / 7.61 | 3.83 / 7.99 |
| smile (lip-corner landmarks) | 4.84 | 2.74 / 5.57 | 0.98 / 2.66 | 2.0 / 0.8 | 0.98 / 1.59 | 1.33 / 2.22 |
| brow raise (frontalis 0.9) | 7.66 | 3.33 / 9.16 | 2.63 / 5.63 | 0.0 / 0.0 | 1.65 / 1.87 | 2.94 / 3.60 |
| eyes closed (orb. oculi 1.0) | 5.65 | 3.40 / 5.65 | 1.86 / 4.52 | 0.0 / 0.1 | 2.24 / 2.34 | 2.44 / 2.78 |
| lip press (orb. oris 0.9) | 8.24 | 3.62 / 6.52 | 2.31 / 6.62 | 0.0 / 0.0 | 2.40 / 3.02 | 3.38 / 4.63 |
| combined (jaw 8°, frontalis 0.6, smile) | 12.00 | 3.13 / 8.40 | 2.24 / 4.55 | 8.0 / 3.7 | 2.74 / 5.13 | 2.86 / 5.75 |

Pose conversion time (TypeScript, Node): median 0.31 ms.

B by region, mean mm (brows / eyelids / lips):

- neutral: 0.00 / 0.00 / 0.00
- jaw open 12°: 1.75 / 1.52 / 5.03
- smile (lip-corner landmarks): 0.46 / 0.62 / 1.43
- brow raise (frontalis 0.9): 3.62 / 2.35 / 2.15
- eyes closed (orb. oculi 1.0): 1.72 / 4.31 / 0.97
- lip press (orb. oris 0.9): 0.36 / 0.49 / 4.21
- combined (jaw 8°, frontalis 0.6, smile): 2.21 / 1.73 / 2.45

## Expression strength (gain) sweep

The detector reports only part of the true motion. Least-squares slope of detected vs true displacement over all non-neutral poses (aligned 3-D, 20 targets): 0.61. Below: re-simulated skin RMS error (mm, 468 nodes) for each gain, mean over the 6 expressions (do nothing: 3.59 mm).

| gain | mean skin RMS (mm) | mean target RMS (mm) | jaw open 12° recovered (°) |
|---|---|---|---|
| 1 | 2.33 | 2.80 | 5.5 |
| 1.25 | 2.06 | 2.56 | 6.9 |
| 1.5 | 1.84 | 2.48 | 8.2 |
| 1.75 | 1.69 | 2.58 | 9.6 |
| 2 | 1.67 | 2.82 | 10.9 |

## Head-pose robustness

Same person, neutral reference taken frontally; the expression photo is taken with the head turned. Metric: B target error mean / max (mm), jaw recovered (true 8°) for the combined pose; for the neutral face any non-zero target is pure error.

| view | neutral: B mean / max | combined: B mean / max | combined: jaw (°) | rigid-fit RMS (mm) |
|---|---|---|---|---|
| frontal | 0.00 / 0.00 | 2.24 / 4.55 | 3.7 | 3.32 |
| yaw 15° | 2.22 / 3.97 | 3.60 / 7.05 | 2.5 | 3.64 |
| yaw 30° | 4.17 / 7.05 | 4.16 / 7.93 | 2.5 | 4.12 |
| yaw 45° | 4.97 / 9.14 | 6.50 / 11.81 | 0.4 | 5.24 |
| pitch +15° (up) | 3.25 / 5.95 | 3.62 / 7.05 | 4.2 | 4.92 |
| pitch -15° (down) | 3.44 / 6.43 | 2.85 / 5.53 | 3.0 | 3.67 |

## Without a neutral photo

Neutral render, generic rest mesh used as the neutral: every target offset is error (detector bias + gravity sag of the rendered neutral). Mean 3.81 mm, max 6.76 mm, jaw 4.3°. For a real person the face-shape difference to the generic mesh adds to this (unit test: an 8 % wider face gives several mm), so the app asks for a neutral photo first.
