# Landmarks on the skin (layer 0) vs on the muscle (layer 2)

2026-12-09T19:30:45.640Z, Node v22.23.5. Full head + skull/teeth, collisions on, dynamic h = 1/60 s, 6 iterations per frame, 30 frames (0.4 s minimum-jerk from neutral) then 30 frames hold; values at the last frame. Each lab pose's landmark offsets are applied to the driven node (skin vertex, or the muscle node under it).

- driven error: mean |x - target| over the driven landmark nodes (mm)
- skin follow: mean |skin displacement at the landmark ids| / |target offset| (1 = skin moves as far as the target)
- ms/frame: mean over the 60 frames

| pose | layer | driven error (mm) | skin follow | ms/frame |
|---|---|---|---|---|
| AU 0 | skin | 0.02 | - | 14.2 |
| AU 0 | muscle | 0.02 | - | 16.7 |
| AU 6 | skin | 0.33 | 0.51 | 13.9 |
| AU 6 | muscle | 0.35 | 0.22 | 14.1 |
| AU 12 | skin | 0.71 | 0.32 | 16.1 |
| AU 12 | muscle | 0.67 | 0.06 | 17.0 |
| AU 12L | skin | 0.41 | 0.32 | 16.3 |
| AU 12L | muscle | 0.38 | 0.06 | 19.6 |
| AU 22 | skin | 1.11 | 0.62 | 21.9 |
| AU 22 | muscle | 1.35 | 0.39 | 18.5 |
| AU 7 | skin | 0.17 | 0.60 | 16.1 |
| AU 7 | muscle | 0.17 | 0.17 | 17.2 |
| AU 25 | skin | 0.58 | 0.43 | 15.7 |
| AU 25 | muscle | 0.55 | 0.03 | 16.8 |
| AU 4 | skin | 0.22 | 0.58 | 16.6 |
| AU 4 | muscle | 0.27 | 0.31 | 25.7 |
| AU 1 | skin | 0.29 | 0.57 | 13.5 |
| AU 1 | muscle | 0.37 | 0.28 | 13.6 |
| AU 2 | skin | 0.27 | 0.63 | 16.5 |
| AU 2 | muscle | 0.35 | 0.35 | 18.4 |
| AU 2L | skin | 0.15 | 0.64 | 16.0 |
| AU 2L | muscle | 0.18 | 0.35 | 19.4 |
| AU 2R | skin | 0.15 | 0.63 | 13.8 |
| AU 2R | muscle | 0.18 | 0.35 | 14.4 |
| AU 1+2 | skin | 0.54 | 0.62 | 13.9 |
| AU 1+2 | muscle | 0.69 | 0.32 | 14.2 |
| AU 12+25 | skin | 1.06 | 0.37 | 16.2 |
| AU 12+25 | muscle | 1.04 | -0.05 | 17.2 |
| AU 1+2+25 | skin | 1.09 | 0.51 | 15.8 |
| AU 1+2+25 | muscle | 1.23 | 0.15 | 18.2 |
| AU 12L+2L | skin | 0.54 | 0.53 | 15.6 |
| AU 12L+2L | muscle | 0.54 | 0.26 | 15.1 |
| AU 6+12+25ii | skin | 1.86 | 0.48 | 16.7 |
| AU 6+12+25ii | muscle | 1.86 | 0.08 | 18.1 |
| Phoneme N | skin | 0.36 | 0.40 | 16.0 |
| Phoneme N | muscle | 0.28 | 0.20 | 16.5 |
| Phoneme AA | skin | 0.91 | -0.14 | 34.3 |
| Phoneme AA | muscle | 0.69 | -0.03 | 24.7 |
| Phoneme T | skin | 0.36 | 0.40 | 15.3 |
| Phoneme T | muscle | 0.28 | 0.20 | 18.7 |
| Phoneme IY | skin | 0.49 | 0.43 | 18.2 |
| Phoneme IY | muscle | 0.46 | 0.20 | 20.8 |
| Phoneme V | skin | 0.49 | 0.57 | 16.0 |
| Phoneme V | muscle | 0.52 | 0.36 | 16.2 |
| Phoneme Y | skin | 0.39 | 0.43 | 16.7 |
| Phoneme Y | muscle | 0.37 | 0.19 | 20.3 |
| Phoneme UW | skin | 1.17 | 0.62 | 14.8 |
| Phoneme UW | muscle | 1.40 | 0.38 | 22.4 |
| Phoneme EH | skin | 0.58 | 0.41 | 21.3 |
| Phoneme EH | muscle | 0.50 | 0.18 | 17.8 |

**Mean over poses**: skin landmarks: driven error 0.57 mm, skin follow 0.46, 16.9 ms/frame; muscle landmarks: driven error 0.59 mm, skin follow 0.20, 18.1 ms/frame.
