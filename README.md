# face-web-sim

Browser-based, physically based facial soft-tissue simulator: a lightweight web
counterpart to the lab's Maya + Ziva FEM pipeline. You set a target pose by
dragging landmarks (and the jaw), and the solver moves the tissue from the
neutral or previous pose to that target along a minimum-jerk transition. By default
only the muscles and the jaw move the face; the target just says where the skin should
go (decision log 50). With that switched off, as in the lab paper, the landmarks sit on the muscles (orbicularis oris, orbicularis
oculi, frontalis), not on the skin: the muscles move and drag the skin with them
(decision log 19). Pose tables are fitted so the skin reaches each pose with
muscle targets plus muscle activations (decision log 20). The visible skin is
the three.js example head "Face Cap", downloaded by the browser at runtime and
wrapped onto the simulated skin (decision log 21).

Everything runs client-side (TypeScript + three.js, solver in a Web Worker), so the
`dist/` folder can be served from GitHub Pages or any static web server.

## What is simulated

| Roadmap step (Richard) | Status |
|---|---|
| 1. Gravity | done: body force ρg on a lumped-mass FEM mesh |
| 2. Strain energy from a material model | done: stable neo-Hookean (Smith et al. 2018) on 7,668 linear tets |
| 3. Collision | lips against lips and lip tissue against the teeth and bone (penalty contact, 0.5 mm margin; 1.6-2.7x per-frame cost while lips touch; toggle in Physics). Decision log section 18 |
| 4. Muscles and bones | full head (generated cranium around the face) on a skull with the jaw hinge (TMJ) as the only moving bone, as hard constraints; Hill-type muscles: the full generic set is simulated (the lab rig also has every muscle and separate bones); controls are shown by default for the muscles the lab drives with landmarks (frontalis, orbicularis oculi, orbicularis oris), the other 12 on request; separate skin layer; smooth skin and muscle meshes embedded in the simulation for rendering |

Each frame minimises the backward-Euler incremental potential (inertia + elastic
energy + gravity + bone/landmark attachment springs) with L-BFGS and a prefactored
Laplacian initial Hessian (Liu et al. 2017). "Quasi-static" mode drops inertia and
solves the static equilibrium per frame, like a Ziva static solve.

Why this solver: see [docs/decision-log.md](docs/decision-log.md), which records the
benchmark of 7 solver variants (Newton, projected Newton, L-BFGS, vertex block
descent, projective dynamics) with setup, raw numbers and references.

## Lab rig

The generic anatomy can be replaced by your own rig (for example the lab's Ziva
model) via **Load rig**. The file stays in the browser; see
[docs/rig-format.md](docs/rig-format.md).

## Units and conventions

SI throughout: metres, kilograms, seconds, pascals, newtons. +y is up and +z points
out of the face (MediaPipe canonical frame). Skin node ids equal MediaPipe Face Mesh
landmark ids, so simulated landmarks can be compared directly with facemotion output.

## Run locally

```bash
npm ci
npm run dev       # http://localhost:5173
npm test          # numeric acceptance tests (vitest)
npm run build     # static site in dist/
npm run bench     # solver benchmark, writes bench/results/latest.{json,md} (~10 min)
```

## Hosting

- **GitHub Pages**: `.github/workflows/pages.yml` runs the tests, builds, and deploys
  on every push to `main`. Enable it once in the repository's Settings → Pages →
  Source: "GitHub Actions".
- **Lab server**: run `npm run build` and copy `dist/` anywhere. All asset paths are
  relative (`base: './'`), so it works from any sub-folder.

## Code map

| path | content |
|---|---|
| `src/sim/faceMesh.ts` | tet mesh from the MediaPipe canonical surface, bone regions |
| `src/sim/model.ts` | material model, incremental potential, gradient |
| `src/sim/hessian.ts` | element Hessians, matrix-free Hessian-vector product |
| `src/sim/linalg.ts` | RCM ordering, envelope LDLᵀ |
| `src/sim/solvers.ts` | Newton-PCG, L-BFGS, VBD, projective dynamics |
| `src/sim/anatomy.ts` | generic muscle map, fibre directions |
| `src/sim/embed.ts`, `src/sim/layers.ts` | embedded render meshes, muscle and bone surfaces |
| `src/sim/rig.ts` | rig file export / load / validation |
| `src/sim/skull.ts`, `tools/build-skull.ts`, `public/anatomy/skull.bin` | skull, mandible and teeth (BodyParts3D) fitted to the face: head shape, condyle hinge, bone attachment, display; decision log 17 |
| `src/sim/photoPose.ts`, `src/app/photoPanel.ts` | photo / webcam → target pose (MediaPipe Face Landmarker in the browser, Procrustes head-pose removal, jaw fit); decision log 14 |
| `src/sim/blendshapeFit.ts`, `blendshapePose.ts`, `arkitMuscle.ts`, `oneEuro.ts` | webcam default: 40 ARKit expression shapes fitted to the landmark motion (MediaPipe scores as prior), fitted muscle basis, One-Euro smoothing; decision log 31 |
| `src/sim/headShape.ts`, `skinTone.ts`, `ear.ts` | head fitted to the user's face (RBF warp of tissue, skull, jaw), skin colour white-balanced on the eyes, procedural ears; decision log 31 |
| `src/sim/appearance.ts`, `src/app/skinLook.ts` | optional skin looks (Layers → Skin look): skin colour in the MediaPipe UV chart from a demo skin or a photo/webcam frame, carried by a texture, adaptive 2D Gaussians bound to the simulated skin (baked or live sort-free), or 3DGS-style / rectangle baselines; decision log 29 |
| `src/sim/faceSim.ts` | poses, jaw kinematics, min-jerk transitions, time stepping |
| `src/app/` | three.js UI and Web Worker |
| `test/` | acceptance tests (finite differences, E/ν recovery, hanging column vs ρgL²/2E) |
| `src/app/voicePanel.ts`, `src/app/voice.worker.ts`, `src/sim/voiceNet.ts`, `src/sim/voicePose.ts` | "Speak from a voice": recording -> speech model -> lip and chin motion -> muscles, all in the browser; decision log 47 |
| `bench/` | solver benchmark; `bench/photo-eval.ts` closed-loop photo accuracy test; `bench/skin-look.ts` skin-look quality, size and frame time; `bench/real-faces.ts` webcam/photo matching and head fit on real faces with measured 3-D motion (Multiface, fetched by `tools/multiface/`, not committed) |

## Known limitations

Material parameters (E = 15 kPa, ν = 0.45, ρ = 1050 kg/m³), tissue thickness, bone
masks are placeholders, not yet calibrated to the lab's Ziva model. The skull is
one adult male (BodyParts3D) warped to the MediaPipe face, not the lab's skull. The canonical neutral has slightly parted lips. See the decision log for the
full list.

## Target from a photo

The "Target from photo" panel detects face landmarks in an image or the webcam
with the MediaPipe Face Landmarker (WebAssembly, in the browser; images are never
uploaded) and sets targets for the brows, eyelids, lips and jaw. Take a neutral
photo first ("Set as neutral"), then the expression, from the same view.
`npm run dev` / `npm run build` copy the runtime and download the model
(sha256-checked) into `public/`; they are not stored in git.

## Speak from a voice

Load or record a clip (up to 30 s) and the face says it. `npm run build` makes the speech model it needs,
`public/models/voice-model.onnx` (86 MB, not in git): it downloads WavLM base+ (378 MB, once) and shrinks it with
`tools/voice-model.py`, which needs Python 3 with `venv`. If that fails, the build goes on and only this option is missing.
Before `npm run dev`, run `node tools/voice-model.mjs` yourself. `VOICE_MODEL=skip` leaves it out.
On your own server, `dist/` is all that is needed.

## Licence

Code: MIT. `public/data/canonical_face_model.obj` is from Google MediaPipe
(Apache-2.0, https://github.com/google-ai-edge/mediapipe).
`public/anatomy/skull.bin` is adapted from BodyParts3D, (c) The Database Center
for Life Science, CC BY-SA 2.1 Japan; see `public/anatomy/NOTICE.txt`.
The MediaPipe Tasks Vision runtime (`@mediapipe/tasks-vision`) is Apache-2.0; the
Face Landmarker model is downloaded at build time under Google's model-card terms.
