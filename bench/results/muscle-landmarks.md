# Landmarks on the skin (layer 0) vs on the muscle (layer 2)

2026-12-09T20:13:20.296Z, Node v22.23.5. Full head + skull/teeth, all generic muscles, collisions on, dynamic h = 1/60 s, 6 iterations per frame, 30 frames (0.4 s minimum-jerk from neutral) then 30 frames hold; values at the last frame. "skin": the skin pose drives the skin vertices. "muscle, skin offsets": the same offsets drive the muscle node under each vertex. "muscle, fitted": fitted muscle targets + activations (tools/fit-muscle-targets.ts) drive the muscle nodes. Driven error is against the targets actually applied; skin follow is always against the skin pose.

- driven error: mean |x - target| over the driven landmark nodes (mm)
- skin follow: mean |skin displacement at the landmark ids| / |target offset| (1 = skin moves as far as the target)
- ms/frame: mean over the 60 frames

| pose | landmarks | driven error (mm) | skin follow | ms/frame |
|---|---|---|---|---|
| AU 0 | skin | 0.02 | - | 15.8 |
| AU 0 | muscle, skin offsets | 0.02 | - | 13.9 |
| AU 0 | muscle, fitted | 0.02 | - | 14.8 |
| AU 6 | skin | 0.33 | 0.51 | 14.9 |
| AU 6 | muscle, skin offsets | 0.35 | 0.22 | 14.7 |
| AU 6 | muscle, fitted | 0.95 | 0.64 | 16.9 |
| AU 12 | skin | 0.71 | 0.32 | 16.4 |
| AU 12 | muscle, skin offsets | 0.67 | 0.06 | 19.4 |
| AU 12 | muscle, fitted | 1.68 | 0.47 | 19.8 |
| AU 12L | skin | 0.41 | 0.32 | 19.2 |
| AU 12L | muscle, skin offsets | 0.38 | 0.07 | 21.7 |
| AU 12L | muscle, fitted | 0.92 | 0.48 | 20.0 |
| AU 22 | skin | 1.11 | 0.62 | 16.5 |
| AU 22 | muscle, skin offsets | 1.35 | 0.39 | 17.4 |
| AU 22 | muscle, fitted | 3.24 | 0.72 | 20.0 |
| AU 7 | skin | 0.17 | 0.60 | 16.4 |
| AU 7 | muscle, skin offsets | 0.17 | 0.17 | 14.1 |
| AU 7 | muscle, fitted | 0.49 | 0.65 | 16.6 |
| AU 25 | skin | 0.58 | 0.43 | 18.1 |
| AU 25 | muscle, skin offsets | 0.55 | 0.03 | 18.1 |
| AU 25 | muscle, fitted | 1.22 | 0.58 | 19.4 |
| AU 4 | skin | 0.26 | 0.57 | 13.9 |
| AU 4 | muscle, skin offsets | 0.32 | 0.29 | 18.1 |
| AU 4 | muscle, fitted | 0.85 | 0.65 | 16.3 |
| AU 1 | skin | 0.29 | 0.57 | 14.6 |
| AU 1 | muscle, skin offsets | 0.38 | 0.27 | 16.0 |
| AU 1 | muscle, fitted | 0.82 | 0.88 | 17.9 |
| AU 2 | skin | 0.27 | 0.63 | 16.5 |
| AU 2 | muscle, skin offsets | 0.35 | 0.35 | 16.4 |
| AU 2 | muscle, fitted | 0.79 | 0.85 | 16.6 |
| AU 2L | skin | 0.15 | 0.64 | 16.3 |
| AU 2L | muscle, skin offsets | 0.18 | 0.35 | 18.0 |
| AU 2L | muscle, fitted | 0.43 | 0.86 | 18.5 |
| AU 2R | skin | 0.15 | 0.63 | 15.8 |
| AU 2R | muscle, skin offsets | 0.18 | 0.35 | 16.8 |
| AU 2R | muscle, fitted | 0.43 | 0.86 | 15.9 |
| AU 1+2 | skin | 0.54 | 0.62 | 15.3 |
| AU 1+2 | muscle, skin offsets | 0.70 | 0.31 | 16.7 |
| AU 1+2 | muscle, fitted | 1.01 | 0.90 | 17.1 |
| AU 12+25 | skin | 1.06 | 0.37 | 17.6 |
| AU 12+25 | muscle, skin offsets | 1.04 | -0.05 | 18.5 |
| AU 12+25 | muscle, fitted | 2.28 | 0.54 | 24.7 |
| AU 1+2+25 | skin | 1.09 | 0.51 | 17.8 |
| AU 1+2+25 | muscle, skin offsets | 1.23 | 0.15 | 19.1 |
| AU 1+2+25 | muscle, fitted | 2.01 | 0.73 | 21.5 |
| AU 12L+2L | skin | 0.54 | 0.53 | 18.1 |
| AU 12L+2L | muscle, skin offsets | 0.54 | 0.26 | 15.3 |
| AU 12L+2L | muscle, fitted | 1.27 | 0.71 | 17.6 |
| AU 6+12+25ii | skin | 1.86 | 0.48 | 16.9 |
| AU 6+12+25ii | muscle, skin offsets | 1.87 | 0.08 | 18.9 |
| AU 6+12+25ii | muscle, fitted | 4.32 | 0.54 | 29.7 |
| Phoneme N | skin | 0.36 | 0.40 | 16.4 |
| Phoneme N | muscle, skin offsets | 0.28 | 0.20 | 16.9 |
| Phoneme N | muscle, fitted | 0.69 | 0.39 | 18.9 |
| Phoneme AA | skin | 0.91 | -0.14 | 29.9 |
| Phoneme AA | muscle, skin offsets | 0.69 | -0.09 | 24.5 |
| Phoneme AA | muscle, fitted | 1.64 | -0.85 | 42.5 |
| Phoneme T | skin | 0.36 | 0.40 | 18.3 |
| Phoneme T | muscle, skin offsets | 0.28 | 0.20 | 18.1 |
| Phoneme T | muscle, fitted | 0.69 | 0.39 | 23.5 |
| Phoneme IY | skin | 0.49 | 0.43 | 23.1 |
| Phoneme IY | muscle, skin offsets | 0.46 | 0.19 | 20.9 |
| Phoneme IY | muscle, fitted | 1.18 | 0.46 | 17.9 |
| Phoneme V | skin | 0.49 | 0.57 | 16.8 |
| Phoneme V | muscle, skin offsets | 0.52 | 0.36 | 18.6 |
| Phoneme V | muscle, fitted | 1.22 | 0.88 | 18.2 |
| Phoneme Y | skin | 0.39 | 0.43 | 17.8 |
| Phoneme Y | muscle, skin offsets | 0.37 | 0.19 | 17.9 |
| Phoneme Y | muscle, fitted | 0.97 | 0.49 | 16.4 |
| Phoneme UW | skin | 1.17 | 0.62 | 15.9 |
| Phoneme UW | muscle, skin offsets | 1.40 | 0.38 | 20.2 |
| Phoneme UW | muscle, fitted | 3.28 | 0.68 | 26.0 |
| Phoneme EH | skin | 0.58 | 0.41 | 16.1 |
| Phoneme EH | muscle, skin offsets | 0.51 | 0.18 | 16.5 |
| Phoneme EH | muscle, fitted | 1.26 | 0.37 | 16.7 |

**Mean over poses**: skin: driven error 0.57 mm, skin follow 0.46, 17.4 ms/frame; muscle, skin offsets: driven error 0.59 mm, skin follow 0.20, 17.9 ms/frame; muscle, fitted: driven error 1.35 mm, skin follow 0.55, 20.1 ms/frame.
