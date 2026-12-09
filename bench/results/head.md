# Full head vs face mask

2026-12-09T03:27:23.681Z, Node v22.23.5, single thread, L-BFGS, hard bone constraints, jaw hinge only moving bone.
Dynamic: h = 1/60 s, 6 iterations per frame, 24-frame minimum-jerk transition to jaw 0.2 rad (11.5 deg) + lab muscles. Each config run twice, second run kept (JIT warm-up).

| model | skin vertices | nodes | tets | tets evaluated | factor envelope | build (ms) | ms/frame | gradient (ms) | linear solve (ms) | QS iters / ms |
|---|---|---|---|---|---|---|---|---|---|---|
| face mask only (before) | 468 | 1872 | 7668 | 7632 | 128240 | 47 | 13.9 | 1.23 | 0.60 | 91 / 224 |
| full head, back of head rigid on the skull | 793 | 3172 | 13824 | 7632 | 128240 | 68 | 14.9 | 1.25 | 0.62 | 92 / 275 |
| full head, scalp simulated | 793 | 3172 | 13824 | 13824 | 372755 | 169 | 29.6 | 2.12 | 1.90 | 94 / 516 |

Largest difference of the 468 face skin nodes from the face-mask model (quasi-static, same pose):

- face mask only (before): 0.000 mm
- full head, back of head rigid on the skull: 0.745 mm
- full head, scalp simulated: 5.328 mm
