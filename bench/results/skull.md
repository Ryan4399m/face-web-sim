# Skull, jaw and teeth (BodyParts3D)

2026-12-09T07:12:48.540Z, Node v22.23.5, single thread, L-BFGS, hard bone constraints.
Dynamic: h = 1/60 s, 6 iterations per frame, 24-frame minimum-jerk transition to jaw 0.2 rad (11.5 deg) + lab muscles; each config run twice, second run kept. Quasi-static (QS): same target, gradient tolerance 1e-7.

Asset: public/anatomy/skull.bin 387592 bytes, decode 1.2 ms; parts: cranium 25332 triangles, mandible 5414 triangles, upper teeth 6684 triangles, lower teeth 5246 triangles (total 42676).
Registration: similarity scale 1.15456, weighted RMS 3.31 mm; vault {"method":"smooth scale of the braincase behind the condyles to GOL 190 mm / XCB 145 mm (assumed adult male means)","before":{"golMm":212.9,"xcbMm":166.8},"after":{"golMm":190,"xcbMm":145},"fz":0.8083,"fx":0.869}; local warp {"method":"biharmonic RBF + affine on face fit points, incisor position (12.5 mm behind upper lip, edge 2.5 mm below lip line), condyle and vault anchors","controls":84,"smoothing":0.0002,"rmsMm":0.06,"maxMm":0.32}.
Per region (after the similarity, before the local warp): {"nasion/glabella":{"points":5,"meanMm":0.87,"maxMm":1.31},"forehead":{"points":25,"meanMm":3.1,"maxMm":6.81},"zygomatic arch":{"points":12,"meanMm":4.42,"maxMm":9.17},"nasal dorsum (bony part)":{"points":5,"meanMm":2.4,"maxMm":3.27},"chin":{"points":9,"meanMm":2,"maxMm":4.63}}

| model | nodes | tets | tets evaluated | jaw nodes | hinge (y, z) mm | build (ms) | ms/frame | QS iters / ms | chin drop at 11.5 deg (mm) | head length x breadth (mm) |
|---|---|---|---|---|---|---|---|---|---|---|
| face mask, assumed hinge (before) | 1872 | 7668 | 7632 | 98 | -17.7, -31.9 | 48 | 12.9 | 93 / 176 | 13.3 | - |
| full head, ellipsoid, back fixed (before, app default) | 3172 | 13824 | 7632 | 206 | -17.7, -31.9 | 48 | 13.3 | 92 / 196 | 13.3 | 201 x 155 |
| face mask + skull | 1872 | 7668 | 7632 | 111 | 0.4, -40.4 | 52 | 13.5 | 113 / 236 | 14.6 | - |
| full head + skull, back fixed (new app default) | 3172 | 13824 | 7632 | 357 | 0.4, -40.4 | 122 | 15.0 | 115 / 259 | 14.6 | 215 x 157 |
| full head + skull, scalp simulated | 3172 | 13824 | 13824 | 120 | 0.4, -40.4 | 151 | 28.7 | 145 / 1243 | 14.0 | 215 x 157 |

Teeth at rest (closed lips): 22 of 6021 teeth vertices outside the skin; closest tooth vertex -0.9 mm behind the skin surface.

Inner-lip gap 13-14 / mouth width 61-291 (mm), quasi-static, viseme poses:

- face mask, assumed hinge (before): rest 5.6 / 49.1, O 7.9 / 42.6, W 2.1 / 41.7, U 7.2 / 42.6, A 22.7 / 49.1, AA 22.7 / 49.1
- full head + skull, back fixed (new app default): rest 5.6 / 49.1, O 8.3 / 42.6, W 2.1 / 41.7, U 7.4 / 42.6, A 24.1 / 48.8, AA 24.1 / 48.8
