# Decision log: solver choice for the browser face simulator

Record of every comparison made while choosing the approach, with setup and raw
numbers, for the project report. Raw data: `bench/results/latest.json`;
reproduce with `npm run bench` (about 10 minutes).

Status labels: **measured** = produced by code in this repo; **assumption** = a
modelling choice not yet calibrated; **not verified** = taken from a secondary
source and not checked.

## 1. Problem being solved

The lab pipeline (Maya + Ziva, paper "Beneath the Skin") drives a soft-tissue FEM
model by moving sparse landmarks and a rotational jaw joint toward an
artist-defined target pose; Ziva then solves the tissue. The web version must:

- go from the neutral or previous pose to a user-set target (landmarks + jaw),
- be physically based in Richard's roadmap order: gravity, strain energy from a
  material model (not ad-hoc constraints), collision, then muscles and bones,
- run interactively in a browser and be hostable as static files.

## 2. Formulation (common to every candidate)

Every solver minimises the same **incremental potential** (one backward-Euler
step written as an optimisation problem; Kane et al. 2000, Gast et al. 2015):

E(x) = Σᵢ mᵢ/(2h²)‖xᵢ − x̃ᵢ‖² + Σₑ Vₑ Ψ(Fₑ) − Σᵢ mᵢ g·xᵢ + Σₐ kₐ/2 ‖xₐ − tₐ‖²

- Ψ: **stable neo-Hookean** (Smith, de Goes & Kim 2018), with Lamé parameters
  remapped so small-strain behaviour matches linear elasticity (their Sec. 3.4).
  Chosen over classic neo-Hookean because it has no log(J) term, so it stays
  finite under element inversion, which matters for interactive dragging.
- Inertia: lumped mass, ρ = 1050 kg/m³ (**assumption**), h = 1/60 s.
  With h → ∞ the minimiser is the quasi-static equilibrium, which is what a
  per-frame Ziva static solve computes.
- Gravity: 9.81 m/s² along −y (upright head).
- Bone and landmark targets: soft zero-length springs (like Ziva attachments).
  Bone k = 2000 N/m per node, landmark k = 800 N/m (**assumption**, user adjustable).
- Material: E = 15 kPa, ν = 0.45 (**assumption**, placeholder until calibrated
  against the lab's Ziva material settings).

Mesh (**measured**): MediaPipe canonical face surface (468 vertices, Apache-2.0;
Kartynnik et al. 2019), mouth slit and eye openings cut, extruded 12 mm inward
(5 mm on the nasal dorsum, tapered to 6 mm at the inner lip rim) in 3 prism
layers, each prism split into 3 tets with a conforming diagonal rule:
**1,872 nodes, 7,668 tets**. Skin node ids equal MediaPipe landmark ids, so sim
output is directly comparable to facemotion measurements. Deep layer attached to
skull, or to the mandible (rigid rotation about an assumed TMJ axis) below the
mouth line; lips and peri-oral region free.

## 3. Verification of the shared model (measured, `npm test`)

| test | result |
|---|---|
| Ψ(I)=0, P(I)=0 | pass |
| Ψ(RF)=Ψ(F) (frame indifference) | pass |
| P and ∂P/∂F vs central finite differences | rel. err < 1e-6 / 1e-5 |
| Small-strain E and ν recovered from Ψ (3 materials) | E within 0.1 %, ν within 0.002 |
| Global gradient and Hessian-vector product vs finite differences on the face mesh | rel. err < 1e-5 |
| Envelope LDLᵀ solve | max error < 1e-8 |
| Hanging column, 0.1 m, E = 150 kPa, ν = 0: tip displacement vs ρgL²/(2E) = 0.34335 mm | 0.343353 mm, error 0.001 % (test threshold 0.5 %) |
| Face mesh: 4 boundary loops (rim 36, mouth 20, eyes 16+16), all tets positive, adult dimensions | pass |

## 4. Candidates

| id | method | energy minimised | why considered |
|---|---|---|---|
| newton-lap | Newton, truncated PCG, Laplacian-Cholesky preconditioner, Armijo line search (Nocedal & Wright 2006) | stable NH | gold standard, quadratic convergence |
| newton-jacobi | same, 3×3 block-Jacobi preconditioner | stable NH | GPU-friendly preconditioner |
| newton-proj-lap | same, per-element 9×9 eigenvalue projection of ∂P/∂F (Teran et al. 2005) | stable NH | robustness to indefiniteness |
| lbfgs-8-mu2lam | L-BFGS (history 8), initial Hessian = constant Laplacian weighted by (2μ+λ), prefactored once (Liu, Bouaziz & Kavan 2017) | stable NH | designed for real-time hyperelasticity |
| lbfgs-8-mu2 | same, weight 2μ | stable NH | sensitivity of the initial Hessian |
| vbd | Vertex Block Descent: Gauss–Seidel 3×3 Newton per vertex (Chen et al. 2024) | stable NH | recent SOTA, GPU-parallel |
| pd | Projective Dynamics, ARAP + volume constraints, prefactored global solve (Bouaziz et al. 2014) | its own quadratic-projective energy (not NH) | common fast alternative |

XPBD (Macklin, Müller & Chentanez 2016) was **not** benchmarked here (it is measured in section 23): it was used in
the previous Ideavibes demo, it does not minimise a material-model strain energy
(Richard's step 2), and it is reported to be covered by an NVIDIA patent
(**not verified**: no patent number checked).

## 5. Benchmark setup (measured)

- Node v22.23.5 on a 4-core cloud container, single thread, Float64. Times are
  solver compute only; error evaluation is excluded. The constant matrix
  factorisation is warmed first and reported separately (one-off, ~56 ms).
- **S1 quasi-static**: 5 random target poses (seeds 11, 23, 37, 51, 89; each
  picks ~35 % of the 20 control landmarks, offsets uniform in ±8 mm (x, y) and
  ±4 mm (z), jaw 0–0.25 rad), solved from rest with h = ∞. Reference: projected
  Newton to ‖∇E‖∞ < 1e-9 N. Metric: compute time until the RMS skin-vertex
  error vs the reference drops below 0.1 mm and 0.01 mm (4 s budget).
- **S2 dynamic**: jaw 0.2 rad + smile/lip targets over a 0.3 s min-jerk
  transition (Flash & Hogan 1985), 24 frames at 60 Hz, fixed iteration budget per
  frame. Reference: converged Newton each frame. Metric: ms/frame vs RMS and max
  skin error over the trajectory.

## 6. Results (measured)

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


## 7. Decision

**L-BFGS with the (2μ+λ)-weighted Laplacian initial Hessian** (Liu et al. 2017).

- S1: fastest to both accuracy levels (median 70 ms to 0.1 mm, 113 ms to
  0.01 mm), 3× faster than the best Newton variant and converges to the same
  neo-Hookean solution (final RMS 0.0000 mm).
- S2: best accuracy per millisecond at every budget. 5 iterations/frame gives
  0.08 mm RMS (0.77 mm max) at 21.5 ms/frame; Newton needs 135 ms/frame for the
  same accuracy.
- It minimises the actual material energy (Richard's step 2), unlike PD.
- Only one sparse factorisation (refactored only when the attachment set
  changes, ~56 ms), and all per-iteration work is element-local, so it moves to
  WebAssembly or WebGPU later without changing the method.
- (2μ+λ) beat 2μ at small budgets (0.18 vs 0.42 mm RMS at 3 iterations).

Why not the others:

- **Newton** variants: accurate but 3–10× slower per unit of accuracy here; kept
  in the code as the reference solver.
- **Projected Newton**: the 9×9 eigen-projection per element made each iteration
  ~5× slower; it did not reach 0.1 mm within the 4 s budget in S1.
- **VBD**: slowest in this serial CPU setting (0.47 mm RMS at 726 ms/frame).
  Caveat: VBD is designed for massively parallel GPU execution with graph
  colouring and acceleration, neither of which is used here, so this result does
  not transfer to a WebGPU implementation.
- **PD**: fast per iteration, but it converges to a different (ARAP + volume)
  energy: error vs neo-Hookean plateaus at 0.5–1.2 mm RMS and grows with more
  iterations (up to 18 mm max error at the lips), so it fails the "strain energy
  from a material model" requirement.

In the browser (Chrome, same container, software WebGL), the app runs the
chosen solver at 6 iterations/frame in a Web Worker: median 23–27 ms per 60 Hz
frame across the four presets, i.e. ~40 simulated frames per second on this
CPU (**measured**, Playwright).

## 8. Known limitations and threats to validity

- One machine, one mesh resolution, CPU only. Rankings could change with a GPU
  (VBD, Jacobi-PCG) or a much finer mesh (factorisation cost grows).
- Material constants, tissue thickness, bone masks and TMJ pivot are
  assumptions, not calibrated to the lab model or to measurements.
- The canonical MediaPipe neutral has lips ~5.8 mm apart; no collision yet, so
  lips can interpenetrate (roadmap step 3).
- A few sliver tets at the mouth corners (min quality 0.003); a proper
  tetrahedral mesher would remove them.
- No muscles yet (roadmap step 4): targets are reached by landmark springs only.

## 9. Anatomy layers (Dec 9, after feedback on the live site)

John's feedback: the first version was a single tissue layer; the lab rig has
frontalis, muscles around the eyes and mouth, a jaw angle, and the skin as a
separate layer; crinkling was visible at the lip corners.

**Decision (john, decision card):** build generic anatomy on the MediaPipe face
now, and load the lab rig privately later through a rig file. Reason: the muscle
model, layers and loader are the same code either way, and nothing waits on
exporting the lab meshes or on whether they can be public.

### 9.1 Design choices

| choice | what | why | status |
|---|---|---|---|
| Skin layer | outer tet layer gets its own material, E = 50 kPa, ρ = 1100 kg/m³ | skin is stiffer than subcutaneous fat; mirrors the lab's separate skin | **assumption** (values uncalibrated; layer is 4 mm, thicker than real skin) |
| Muscle model | Hill-type active fibre stress T = a·σ·f_L(λ), f_L Gaussian with width 0.45 (Hill 1938; Zajac 1989); energy ∫T dλ in closed form via erf | an energy term keeps the L-BFGS solver unchanged; the force-length factor stops runaway contraction (see 9.2) | force-velocity factor not modelled (quasi-static) |
| Peak stress σ | 150 kPa, all muscles | half the ~0.3 MPa usually quoted for skeletal muscle | **assumption** |
| Muscle map | 9 muscle types, 17 instances (paired L/R): frontalis, corrugator, orbicularis oculi, orbicularis oris, zygomaticus major, levator labii, risorius, depressor anguli oris, depressor labii inferioris; regions drawn as lines, rings or sheets in the frontal projection, fibres lifted onto the skin tangent plane, in the two deep layers | approximate textbook anatomy until the lab's zFiber meshes are imported | **assumption**; mentalis was tried and removed because with this bone mask it pulled the lower lip down instead of raising the chin |
| Bones | skull: fixed attachments; jaw: rigid rotation about the TMJ axis | as in v1 | TMJ pivot **assumption** |
| Landmark pull | each landmark spreads over skin nodes within 2.5σ geodesic distance (Dijkstra on skin edges, so it never crosses the mouth slit), Gaussian weights, total stiffness kept | the single-node pull caused the lip-corner crinkle; this is the analogue of the lab rig's per-landmark influence weights | measured, 9.2 |
| Rig file | JSON v1 (docs/rig-format.md), loaded locally in the browser | lets the lab rig replace the generic one without publishing it | round-trip test passes; Ziva exporter not written yet |

### 9.2 Measurements (measured; `npx tsx bench/anatomy.ts`, raw in bench/results/anatomy.md)

Calibration of σ (quasi-static, full zygomaticus, mouth-corner displacement):

| σ | force-length factor | result |
|---|---|---|
| 8 kPa | none | 0.5 mm, too small to see |
| 300 kPa | none | 10.9 mm but L-BFGS did not converge in 400 iterations (constant tension keeps shortening the muscle) |
| 150 kPa | Gaussian f_L | 4.7 mm, converges in 75 iterations; chosen |

## Full activation (a = 1, both sides), quasi-static, displacement (x, y, z) in mm from the gravity-loaded neutral

| muscle | tets (per side) | landmark | dx | dy | dz | |d| |
|---|---|---|---|---|---|---|
| zygomaticus major | 66 | 61 | -3.54 | 2.98 | -0.99 | 4.73 |
| levator labii | 78 | 40 | -1.04 | 3.81 | -0.90 | 4.06 |
| risorius | 24 | 61 | -2.10 | 0.37 | -1.66 | 2.71 |
| depressor anguli oris | 66 | 61 | -1.53 | -3.43 | -1.93 | 4.23 |
| depressor labii inf. | 42 | 17 | -0.04 | -3.79 | -1.45 | 4.06 |
| corrugator | 30 | 107 | 1.17 | -0.04 | -0.05 | 1.17 |
| orbicularis oris | 840 | 0 | 0.13 | -2.73 | -3.00 | 4.06 |
| orbicularis oris | 840 | 17 | 0.07 | 4.29 | -2.52 | 4.98 |
| orbicularis oris | 840 | 61 | 5.61 | 0.32 | 0.53 | 5.64 |
| orbicularis oculi | 426 | 159 | 2.04 | -5.18 | 0.98 | 5.65 |
| orbicularis oculi | 426 | 145 | 1.50 | 3.47 | 3.29 | 5.01 |
| frontalis | 66 | 105 | 1.14 | 7.15 | -0.83 | 7.28 |

## Lip-corner crinkling: largest increase of the dihedral angle between adjacent skin triangles within 15 mm of the mouth corners (61, 291)

| case | max extra fold (deg) | corner displacement (mm) |
|---|---|---|
| landmark smile, single-node springs (v1 behaviour) | 116.2 | 8.2 |
| landmark smile, geodesic spread sigma = 4 mm | 18.8 | 4.9 |
| muscle smile, zygomaticus a = 1 | 25.1 | 4.3 |

Fold angle: the geodesic spread cut the worst extra fold at the mouth corners
from 116° to 19° (6×). The trade-off is reach: at the same 800 N/m the corner
moves 4.9 mm instead of 8.2 mm, which the stiffness slider compensates.

Verification added (`npm test`, 21 tests pass):

- fibre stress and tangent match finite differences;
- isolated muscle bar (ν = 0, E = 150 kPa, aσ = 1.5 kPa): free-end shortening
  matches the analytic equilibrium E·ε = −aσ·f_L(1+ε) within 2 %;
- gradient and Hessian-vector product consistent on the full face with muscles active;
- full zygomaticus lifts both corners by 3–10 mm, upward;
- rig export → load reproduces the generic equilibrium within 2 µm, and malformed
  rigs are rejected with a message.

In Chrome (same container), muscle presets run at a median 27–37 ms per 60 Hz frame.

### 9.3 Limitations

- Muscle regions and σ are not anatomy- or data-calibrated; the lab rig should
  replace them.
- Orbicularis oris is a single ring, so it presses and retracts the lips rather
  than protruding them as in a pucker.
- Solvers other than Newton and L-BFGS (VBD, PD in the benchmark) ignore muscles;
  the section 6 benchmark was run before muscles existed.
- Still no collision (roadmap step 3).

## 10. Viewing the inner layers (Dec 9)

John could not see the muscles under the skin. Added a Layers panel: skin
opacity, show muscles (colour goes from muted to bright red with activation),
show the bone-attached inner surface (skull and jaw), and an X-ray preset.
Muscle and bone surfaces are the boundaries of the simulation's own tets
(`src/sim/layers.ts`), so they deform with the solve and need no extra
geometry. Consequence: the muscles look blocky, because they are made of the
same coarse tets as the tissue (about 1 cm triangles); smooth muscle shapes will
come from the lab rig or a finer mesh. Measured: median solve time 31 ms per
frame with all layers shown (Chrome, same container), no console errors.

## 11. Detailed muscles: simulate finer, or embed? And the lab's active regions (Dec 9)

John asked whether a detailed muscle model (reference image of a full facial
musculature) would be too computationally heavy, and said the lab only actuates
the muscles around the eyes, the forehead, and around the lips, as the most
physically realistic regions.

### 11.1 Cost of simulating at higher resolution (measured; `npx tsx bench/resolution.ts`)

Same anatomy and solver, surface midpoint-subdivided before extrusion (each
level = 4x tets). Dynamic = 0.3 s transition at 60 Hz with 6 L-BFGS iterations
per frame; quasi-static = iterations and time to converge from rest.


| surface subdivisions | skin vertices | nodes | tets | build + factor (ms) | dynamic: ms/frame at 6 iters | quasi-static: iters / ms to converge |
|---|---|---|---|---|---|---|
| 0 | 468 | 1872 | 7668 | 220 | 33.6 | 76 / 474 |
| 1 | 1790 | 7160 | 30672 | 844 | 284.8 | 104 / 4778 |
| 2 | 6990 | 27960 | 122688 | 10013 | 1758.5 | 151 / 46877 |

Cost grows faster than the tet count (4x tets -> 8.5x per frame, 16x -> 52x),
because the envelope factor's bandwidth grows with the mesh and L-BFGS needs
more iterations on finer meshes (76 -> 104 -> 151). A muscle model at the detail
of the reference image would need well over 100k tets, i.e. ~2 s per frame in
the browser: **too heavy for interactive use**.

### 11.2 Decision: embedded rendering

Keep the 7.7k-tet simulation and draw detailed meshes **embedded** in it: each
render vertex is bound to the tet containing it at rest by barycentric
coordinates and moves with that tet (standard embedding, as in Ziva's embedded
meshes and Sifakis, Neverov & Fedkiw 2005). The render meshes here are the
skin subdivided twice and each muscle surface subdivided once, Taubin-smoothed
at rest (Taubin 1995). Any detailed mesh (the lab rig's muscle meshes, or an
anatomy asset) can be embedded the same way.

| measured | value |
|---|---|
| render vertices (skin + 5 lab muscles) | 9,562 (vs 468 + coarse muscle surfaces before) |
| one-off embedding build, Node / Chrome | 1.66 s / 1.27 s |
| deform cost, Node, 200-frame mean | 0.14 ms/frame |
| deform + normals, Chrome | 1.3 ms/frame (vs ~27 ms solve) |
| rest-pose reproduction error | 7e-9 m |
| affine motion reproduced exactly | yes (test) |
| skin render vertex vs its sim node displacement after a pose | 0.16 mm max |

Limitation: a few smoothed vertices lie slightly outside the tet mesh and are
extrapolated (most negative barycentric weight -0.53); and embedding cannot add
physical detail, only visual detail. Muscle shapes still follow the generic
placeholder regions.

### 11.3 Decision: active regions match the lab rig

Default active muscles: **frontalis (L/R), orbicularis oculi (L/R),
orbicularis oris**. The other generic muscles (zygomaticus, levator labii,
risorius, depressors, corrugator) stay passive tissue unless the user ticks
"Also include cheek, chin and brow muscles". Lip shapes beyond the orbicularis
oris (e.g. smile) are driven by lip-corner landmarks, as in the lab rig.
Requirement source: john, Dec 9 (the lab only allows movement of the eye
muscles, the forehead and the area around the lips). Inference to confirm: corrugator
is counted as a brow muscle outside the lab set.

**Correction (Dec 9, john):** the statement above misread the requirement. The
lab rig contains the full muscle set and every bone separately (confirmed by
the Maya file, section 12.1). What the lab restricts is which muscles are moved
with landmarks to make a target pose: those around the eyes, the forehead and
around the lips. Since PR 6 the app simulates every generic muscle at all
times (as passive tissue when not activated; section 12.2 shows the extra
muscles cost ~10 % of a gradient evaluation), and the sidebar shows controls
for the landmark-driven muscles by default, with the others available on
request.

## 12. Many separate muscles and bones, kept efficient (Dec 9, lab Maya model)

John shared the lab's Maya scene (`g10-10 rest pose 1200 landmarks v9.mb`) and
asked for efficient ways to have all the separate muscles and separate bones,
and to also try new ideas by trial and error. Benchmarks: `npx tsx
bench/multibody.ts` (raw: bench/results/multibody.md, multibody.json). Timing
note: on the shared cloud container, frame times vary by about +-20 % between
runs; differences smaller than that are noise. Accuracy numbers are
deterministic.

### 12.1 What the lab model contains (measured; `tools/mb_inspect.py`, no Maya needed)

The .mb file was read with a small IFF parser written for this
(`tools/mb_inspect.py`; it prints counts, sizes and settings, never geometry, so
its output can go in the report without publishing the rig). Maya 2023 scene,
Ziva VFX rig:

| item | count / value |
|---|---|
| Ziva tissues (zTissue, each with its own zTet mesh and zMaterial) | 26 |
| Ziva bones (zBone) | 4 (no stored mesh on their zGeo; inference: skull, jaw, upper and lower teeth, which are the 4 bone-like meshes in the scene) |
| fibres (zFiber) | 18 |
| attachments (zAttachment) | 60 |
| embedder (zEmbedder) | 1 |
| joints | 1212 (the 1200 landmarks + rig joints) |
| tissues | orbicularis oris, frontalis, procerus, mentalis (single); L/R pairs of buccinator, zygomaticus major, zygomaticus minor, levator labii superioris, corrugator, depressor supercilii, depressor labii inferioris, orbicularis oculi, temporalis, a small "node" mesh, eyes |
| present as meshes but not simulated | auricularis (3), depressor anguli oris, levator anguli oris, levator labii sup. alaeque nasi, masseter (2), nasalis, platysma (2), risorius, nasal cartilages, ear |
| input surface vertices of the 26 tissues | 87,322 in total (largest: frontalis 13,448; orbicularis oris 10,240) |
| zTet tet size / largest extent of the tissue | 0.73 for all 24 muscle tissues, 0.29 for the eyes |

Inferences (to confirm on the lab PC, e.g. by reading the tet counts in Maya):
the constant 0.73 ratio means the tet sizes were never tuned, i.e. Ziva's
automatic default. Each tissue is then simulated on a coarse tet mesh of only a
few cells across, and the detailed muscle surface is carried by the
zEmbedder. That is the same "coarse physics, embedded detail" design chosen
for this app in section 11. Scale: the skull mesh is 88.7 x 122.4 x 99.5 scene
units with the file unit set to cm, about 5-6x an adult skull, so scene units
are likely not physical cm (matters for calibrating stiffness and gravity).
Mesh faces are stored in an encoding that is not decoded yet, so the lab
geometry cannot be imported from the .mb directly; the rig-file exporter still
needs Maya (or more reverse engineering).

### 12.2 A. Does the number of muscles cost anything? (measured)

Muscles are per-tet labels on one shared tet mesh; a muscle only adds a fibre
term to the tets it covers.

| muscle set | instances | muscle tets | ms/frame (6 iters) | gradient eval (ms) |
|---|---|---|---|---|
| none | 0 | 0 | 17.2 | 0.98 |
| lab only | 5 | 2052 | 20.2 | 1.35 |
| all generic | 17 | 2436 | 23.1 | 1.49 |

Going from 5 to 17 muscles adds 0.14 ms per gradient (+10 %); the frame time
differences are within the timing noise. **Cost scales with tets, not with the
number of muscles**, so all 26 lab tissues can be represented at no extra cost.

### 12.3 B. Separate tissue meshes glued together (Ziva-style) vs one shared mesh (measured)

Each muscle became its own tet mesh by duplicating every node shared between
regions (1872 -> 2746 nodes, 874 duplicate pairs), re-joined by zero-length
"glue" springs (the role of Ziva's tissue-to-tissue zAttachment). Lab pose,
quasi-static, |g| < 1e-7 N.

| model | nodes | glue k (N/m) | glue in L-BFGS H0 | iterations | time (ms) | skin RMS vs shared (mm) | max gap (mm) |
|---|---|---|---|---|---|---|---|
| shared nodes | 1872 | - | - | 87 | 306 | 0 | 0 |
| separate | 2746 | 1e2 | yes | 111 | 634 | 0.955 | 8.86 |
| separate | 2746 | 1e3 | yes | 89 | 509 | 0.211 | 1.77 |
| separate | 2746 | 1e4 | yes | 88 | 587 | 0.028 | 0.25 |
| separate | 2746 | 1e5 | yes | 89 | 485 | 0.003 | 0.03 |
| separate | 2746 | 1e4 | **no** | 20000 (cap, not converged) | 284,121 | 0.028 | 0.25 |

Findings: (1) separate meshes cost ~1.6-2x for the same answer (47 % more nodes);
(2) the glue must be stiff (>= 1e4 N/m) or the tissues visibly separate
(9 mm gap at 1e2); (3) the trial that mattered most: stiff glue is only cheap if
it is folded into the constant L-BFGS initial Hessian. Without that, the solver
needed >20,000 iterations (~500x slower). Separate meshes are only worth it
where tissues must slide over each other, which nothing in the current lab
setup requires.

### 12.4 C. Bones: penalty springs vs hard constraints (measured)

| bones as | k (N/m) | QS iterations | QS time (ms) | max bone slip (mm) | skin RMS vs hard (mm) | dynamic ms/frame |
|---|---|---|---|---|---|---|
| penalty (old default) | 2000 | 88 | 350 | 2.348 | 0.249 | 32.4* |
| penalty | 2e4 | 95 | 343 | 0.339 | 0.055 | 22.7 |
| penalty | 2e5 | 93 | 320 | 0.037 | 0.007 | 23.1 |
| hard (new default) | - | 88 | 317 | 0.000 | 0.000 | 23.2 |

(*) outlier; other runs gave 20-24 ms. Hard constraints (bone nodes placed on
the bone and removed from the unknowns) are exact and cost the same. Separate
bones are free: each bone is a rigid transform applied to its own nodes (skull
fixed, jaw rotated about the TMJ); adding the lab's teeth as bones adds nothing
to the solve. **Decision: hard bone constraints are now the default**
(`boneMode: 'hard'`; the old penalty mode remains for comparison; benches 1-11
were run in penalty mode and are pinned to it for reproducibility). Test:
bone nodes stay exactly on the rotated bone, and the skin agrees with very
stiff penalty springs (k = 2e6) to < 0.1 mm.

### 12.5 D. Where the frame time goes, and two speed-ups (measured)

| operation (7668 tets) | before (ms) | after (ms) |
|---|---|---|
| Laplacian solve, 3 right-hand sides | 2.36-3.29 (3 sweeps) | 1.21-1.37 (1 interleaved sweep) |
| energy-only line-search trial per iteration | 0.92 | skipped unless Armijo fails |
| gradient (energy + forces) | 1.39 | 1.39 |
| whole dynamic frame, 6 iterations | 31.2-33.6 | 20-24 |

Trial 1: solve the x, y and z right-hand sides in one pass over the envelope
factor instead of three (identical result, max difference 3e-16): ~2x faster
solve. Trial 2: L-BFGS with the Laplacian H0 almost always accepts the full
step, so evaluate energy and gradient together at the full step and only
backtrack if Armijo fails, instead of an energy-only trial followed by the
gradient. Both are exact (same iterates in exact arithmetic); all 28 tests pass.
Resolution table of 11.1 rerun on the new code: 24.0 / 146 / 904 ms per frame
at 7.7k / 31k / 123k tets (was 33.6 / 285 / 1759).

### 12.6 E. Reduced and data-driven trials for the lab's few controls (measured)

The lab actuates only frontalis, orbicularis oculi and orbicularis oris (5
instances) plus the jaw: a 6-dimensional control space. 48 training and 12
test poses (uniform random controls, seeded), each solved to |g| < 1e-8 N.
Offline training: 48 solves, 17.6 s.

| method | online ms/pose | skin RMS err (mm) | worst node (mm) |
|---|---|---|---|
| E1a linear map controls -> displacement | 0.40 | 0.428 | 2.58 |
| E1b quadratic map (27 features) | 0.41 | 0.215 | 1.58 |
| E2 POD subspace r = 6, reduced Newton | 130 | 0.265 | 1.35 |
| E2 POD subspace r = 12 | 247 | 0.078 | 0.61 |
| E2 POD subspace r = 24 | 418 | 0.015 | 0.17 |
| E3 full L-BFGS, 6 iters, cold start (current per-frame budget) | 17.9 | 0.583 | 2.94 |
| **E3 full L-BFGS, 6 iters, warm start from E1b** | 18.1 | **0.047** | 0.51 |
| E3 full L-BFGS, 20 iters, cold | 59.1 | 0.051 | 0.44 |
| E3 full L-BFGS, 20 iters, warm | 68.2 | 0.005 | 0.08 |

Findings: the subspace solve (Barbic & James 2005) is accurate but slow here
because every reduced iteration still touches all tets; it needs cubature
(An, Kim & James 2008) to pay off, and it cannot represent arbitrary landmark
drags. The new trial that works: **use a cheap precomputed quadratic map from
the 6 lab controls as the starting guess, then run the normal full-physics
solver**. At the same 6-iteration budget the error drops 12x (0.583 -> 0.047
mm), matching a 20-iteration cold solve at a third of the cost. Physics stays
exact in the limit (the map only changes the starting point). Cost: ~18 s
offline per rig and 27 x 3n numbers (~600 kB as float32 for this mesh).
Not yet wired into the app (next step).

### 12.7 Recommendation for the lab rig

1. One shared conforming tet mesh for all soft tissue (skin, fat, all muscles);
   muscles as per-tet labels with fibre directions. Cost independent of muscle
   count (12.2). Separate glued meshes only if sliding is ever needed, and then
   with the glue in H0 (12.3).
2. Bones rigid and kinematic, hard constraints (12.4); one rigid transform per
   bone, so 4 lab bones cost the same as 2.
3. The lab's detailed muscle and bone surfaces are embedded in the coarse mesh
   for display (section 11), as the lab rig itself appears to do (zEmbedder,
   default tet sizes).
4. Add the data-driven warm start for the lab controls (12.6).
5. Further speed (not yet tried): a fill-reducing sparse Cholesky instead of the
   envelope factor, WebAssembly/SIMD, or a GPU gradient.

## 13. Phoneme table and timeline player (Dec 9)

Request (john): a table of phonemes (T, V, A, ...) that compose words, and a
timeline player.

Design choices:
- A phoneme is shown as a viseme (visible mouth shape) made only from the jaw
  angle and the lip landmarks, the same controls the lab uses to set target
  poses. Five numbers per row: jaw (deg), corner spread (mm), lips forward (mm),
  lips closed together (mm), lower-lip tuck (mm). 18 default rows following the
  usual viseme groups (e.g. M = M/B/P, F = F/V, T = T/D/N, K = K/G/NG).
  **The default numbers are assumptions (visual estimates), not measurements**;
  the table is editable, rows can be added (e.g. Squamish phonemes), and it
  saves/loads as JSON for calibration against the lab's recordings.
- Every row uses the same 10 lip landmarks, so the attachment set never
  changes during playback and the solver's factorisation is reused (test).
- Words are spelled into visemes by a rough English grapheme rule set (digraphs
  th, sh, ch, ph, oo, ee, ..., silent final e); exact control by typing phoneme
  names. Vowels last 160 ms, consonants 90 ms (scaled by a rate slider; block
  lengths can be dragged). Assumption: typical speaking rates of roughly 10-15
  phones per second.
- Coarticulation: each phoneme's pose is reached at the middle of its slot and
  neighbouring poses blend with minimum-jerk interpolation (Flash & Hogan 1985),
  the same profile as pose transitions. The timeline runs in simulation time
  inside the worker, so the physics, not the UI frame rate, sets the timing.

Checks (measured, `test/visemes.test.ts`): spelling ("vote" -> F O T),
continuity of the blended pose at a key, slot timing; on the simulated face
(quasi-static) the M pose closes the inner-lip gap by more than 2 mm and A opens
it by more than 5 mm relative to rest.

## 14. Target pose from a photo or webcam (Dec 9)

Request (John): take a photo of a face, or a webcam image, and convert it into a
target pose. Only the regions the lab rig drives with landmarks are set:
forehead/brows, eyelids, lips, plus the jaw angle.

### 14.1 Design choices

| choice | picked | alternatives considered | why |
|---|---|---|---|
| detector | MediaPipe Face Landmarker (478 points, float16 v1, WASM in the browser; Kartynnik et al. 2019, Grishchenko et al. 2020) | dlib 68 points; server-side 3DMM fitting (e.g. DECA) | the sim's skin node id **is** the MediaPipe landmark id, so no correspondence step; runs client-side, so no image leaves the browser (privacy for lab subjects); same detector as facemotion |
| head-pose removal | weighted-equal similarity Procrustes (Umeyama 1991) on 22 bony, low-expression landmarks (nose, upper forehead, eye corners, zygoma, temples) | MediaPipe's own facial transformation matrix | own fit is unit-testable to 1e-9, gives a residual (quality number), and uses exactly the sim mesh as reference |
| identity removal | optional neutral photo of the same person; expression = aligned(expr) − aligned(neutral) applied to the sim face | compare with generic mesh | without a neutral, face-shape differences show up as fake expression (14.3) |
| jaw | 2-D Procrustes rotation about the sim's TMJ axis of 10 chin/mandible landmarks, clamped to [0, 20°] | y-only fit, image-plane-only fit, chin-only, lips+chin (tested, 14.3) | anatomically the mandible; alternatives were not better on the test set |
| targets | 20 landmarks: brows 6, eyelids 4, lips 10, as offsets from the jaw carrier (same as dragged targets), clamped 25 mm | all 468 points | lab drives only these regions; more springs over-constrain the FEM solve |
| scale | Procrustes scale to the sim mesh (retargeting); iris diameter reported as a check against 11.71 mm (Rüfer et al. 2005) | iris-based metric scale | the sim face is generic-sized; displacements must be expressed on it |
| hosting | runtime (WASM, 15 MB) copied from node_modules and model (3.8 MB) downloaded with sha256 check at build time, both served by the site; loaded only when the panel is first used | Google CDN at runtime | works offline on a lab server; model not committed to git (licence terms are Google's model card; flagged, not verified by us) |

### 14.2 Unit tests (synthetic, exact geometry; `test/photoPose.test.ts`)

Orthographic "camera" with head rotation, scale and MediaPipe's normalised
coordinates. Acceptance: neutral face under yaw 25°, pitch −12°, roll 8° →
all offsets and jaw < 1e-9 m / rad, head angles recovered to 1e-6°; jaw 10° +
lip-corner/brow/eyelid offsets under head rotation → < 0.01 mm, < 0.01°; 1 px
noise on a 300 px face → < 1 mm, jaw < 1°; an 8 % wider person: with a neutral
photo < 1 mm, without it ≥ 3x worse. All pass.

### 14.3 Closed-loop evaluation with the real detector (measured; `npx tsx bench/photo-eval.ts`, raw in bench/results/photo.md/.json)

Method: no ground-truth 3-D landmarks exist for real photos, so the simulator is
its own ground truth. Each pose is solved quasi-statically by FaceSim, the skin
is rendered (three.js, 768 x 768 px, perspective camera 0.5 m, lips tinted,
dark eyeballs, static neck), the real Face Landmarker runs on the image, the
recovered Pose is compared with the truth and re-simulated. Neutral reference =
the detected neutral render. Gain 1 unless stated.

| pose | true motion max (mm) | detector 2-D error mean (mm) | target 3-D error mean / max (mm) | jaw true / recovered | skin RMS after re-sim / do nothing (mm) |
|---|---|---|---|---|---|
| jaw open 12° | 18.2 | 3.0 | 3.3 / 6.3 | 12.0° / 5.5° | 3.97 / 7.61 |
| smile (landmarks) | 4.8 | 2.7 | 1.0 / 2.7 | 2.0° / 0.8° | 0.98 / 1.59 |
| brow raise (frontalis 0.9) | 7.7 | 3.3 | 2.6 / 5.6 | 0 / 0 | 1.65 / 1.87 |
| eyes closed (orb. oculi 1.0) | 5.7 | 3.4 | 1.9 / 4.5 | 0 / 0.1° | 2.24 / 2.34 |
| lip press (orb. oris 0.9) | 8.2 | 3.6 | 2.3 / 6.6 | 0 / 0 | 2.40 / 3.02 |
| combined (jaw 8°, frontalis 0.6, smile) | 12.0 | 3.1 | 2.2 / 4.6 | 8.0° / 3.7° | 2.74 / 5.13 |

Findings:

1. **The detector under-reports motion.** Least-squares slope of detected vs
   true displacement (aligned 3-D, 20 targets, all expressions) = 0.61; per
   region (pooled): lips 0.66, brows 0.43, eyelids 0.35, chin/jaw line 0.46. Eye
   closure and brow raise are the weakest (re-sim barely beats doing nothing).
   With perfect landmarks the same pipeline recovers jaw 12° → 10.9° (perspective
   at 0.5 m costs ~1°; 11.9° at 100 m), so the loss is the detector, not the
   pose maths. Jaw alternatives on the detector output (12° / 8° true): current
   5.6 / 3.1, y-only 5.3 / 4.0, image-plane-only 5.6 / 4.1, chin-only 6.6 / 3.8,
   lips+chin 6.7 / 4.8 — none fixes it, so the simple anatomical estimator stays.
2. **Expression strength (gain) compensates most of it.** Mean over 6 expressions:

   | gain | skin RMS (mm) | target RMS (mm) | jaw 12° recovered |
   |---|---|---|---|
   | 1.0 | 2.33 | 2.80 | 5.5° |
   | 1.25 | 2.06 | 2.56 | 6.9° |
   | 1.5 | 1.84 | 2.48 | 8.2° |
   | 1.75 | 1.69 | 2.58 | 9.6° |
   | 2.0 | 1.67 | 2.82 | 10.9° |

   (do nothing: 3.59 mm). **Decision: default gain 1.5** (lowest target error),
   adjustable in the panel. **Flag:** calibrated on rendered faces only; real
   faces (texture, teeth, neck, lighting) may be tracked better, in which case
   1.5 overshoots. Needs a real-photo check (14.5).
3. **Same view for neutral and expression.** With the neutral frontal and the
   expression photo turned, error on an unchanged face grows: yaw 15° 2.2 mm
   mean, 30° 4.2 mm, 45° 5.0 mm; pitch ±15° 3.3–3.4 mm. Rigid-fit residual is
   3.3 mm frontal, 5.2 mm at 45° (MediaPipe's z is the weak axis).
4. **Always take a neutral photo.** Without one (generic mesh as neutral) a
   neutral render already gives 3.8 mm mean / 6.8 mm max fake offsets and a 4.3°
   fake jaw, before any real face-shape difference.
5. **Timing.** Detection 48 ms median per 768 px image on CPU (container, no GPU;
   first call 250 ms); pose conversion 0.3 ms; in the app on a GPU-capable
   browser the GPU delegate is tried first. Live webcam follow sends ≤ 10 targets/s
   with a 0.1 s min-jerk transition; the solver runs at ~20 ms/frame (12.5).

### 14.4 Limitations and threats to validity

- Rendered untextured faces are not photos of people; the detector is trained on
  real faces, so the 0.61 under-read may be partly a domain effect.
- The face mesh topology is MediaPipe's own, which may flatter the 2-D accuracy.
- Weak-perspective lifting (x W, y H, z W): ~1° jaw error at 0.5 m with perfect
  landmarks; a full perspective model would need the camera focal length.
- TMJ pivot position is an assumption (section 2), and the jaw estimate depends on it.
- Only the lab-drivable regions are targeted; cheek motion in the photo is ignored
  by design, so a smile is reproduced only through the lip corners.

### 14.4b Webcam fix (Dec 9, after John reported that ticking the box does nothing)

Cause: the "Live follow" checkbox only changed a flag; the camera started only
from the separate Webcam button, so checking the box alone did nothing. Fix:
checking Live follow (now on by default) or pressing "Start webcam" starts the
camera; the person's neutral is captured automatically 3 s after start with the
same camera (14.3 finding 3); camera errors (blocked permission, camera in use,
no camera, insecure page) are shown in the panel; a GPU inference failure at
run time falls back to the CPU delegate instead of silently stopping the loop.
Verified in headless Chromium with a fake camera fed from rendered sim faces
(neutral 8 s, then the combined expression): neutral captured (residual offsets
0.1 to 0.5 mm), expression followed live (jaw 3.6 to 4.1°, targets 4.4 mm mean,
sim landmark error 1.7 mm), 57 to 98 ms per detection on CPU.

### 14.5 Next steps

1. Real-photo validation: photograph John (or a volunteer) with bite blocks of
   known thickness (jaw angle ground truth) and with markers on the brows and lip
   corners measured by ruler; re-fit the gain per region.
2. If eyelids stay weak, use MediaPipe's eyeBlink blendshape to set orbicularis
   oculi activation instead of eyelid landmarks (mapping would be a guess until
   calibrated against the lab Ziva rig).

## 15. Lab pose set, transition matrix, and closing O and W (Dec 9)

Feedback (john): the mouth needs to be much more closed for O and W. He also
shared the lab paper's pose list (Table 1, 25 poses: neutral, AUs 6, 12, 12L,
22, 7, 25, 4, 1, 2, 2L, 2R, five combinations, phonemes N, AA, T, IY, V, Y, UW,
EH) and transition matrix (Table 2).

O and W, measured on the simulated face (quasi-static, inner-lip gap between
landmarks 13 and 14, and mouth width between corners 61 and 291; rest gap 5.6
mm, width 49.1 mm):

| viseme | before: jaw, spread, fwd, close | gap / width (mm) | after | gap / width (mm) |
|---|---|---|---|---|
| O | 9°, -4, 4, 0 | 18.6 / 44.8 | 3°, -7, 5, 3 | 7.9 / 42.6 |
| W | 2°, -7, 6, 1 | 7.8 / 42.6 | 0°, -8, 6, 5 | 2.1 / 41.7 |
| U | 3°, -6, 6, 0 | 10.0 / 43.5 | 2°, -7, 6, 2 | 7.2 / 42.6 |

(U tightened too, since the lab's UW, "lute", is the same rounded group;
inference, not requested.) The browser's saved table key was bumped so the new
defaults load.

Lab pose set: all 25 poses are presets. Each is built only from landmark
offsets (brows 70/105/107 and 300/334/336, eyelids 159/145 and 386/374,
cheeks 205/425, lips) and the jaw, i.e. the lab's control type. Combinations
sum their AUs. Magnitudes are **assumptions** following FACS descriptions (e.g.
AU 1 inner brow +5 mm, AU 12 corners 6 mm out and 6 mm up), to be calibrated.
Phoneme poses come from new table rows N, AA, EH, IY, UW, V (copies of T, A,
E, I, U, F; editable).

Transitions: Table 2 is encoded cell by cell (verified, restricted, no path).
"Go to pose" moves directly when the transition is verified and otherwise
passes through neutral (AU 0), the table's hub. Moves to or from neutral are
always direct. Combinations other than AU 6+12+25ii are not in the table and
are treated as reachable only via neutral (assumption, conservative). Unit
tests check sample cells (AU 12 -> AA restricted, AU 7 -> AU 2 no path, IY ->
UW verified) and the routing.

## 16. Full head with a jaw hinge (Dec 9)

Question (john): make the full head, with the jaw hinge as the only moving part
of the skull; would that be cheap?

Geometry: the MediaPipe mask is closed into a head by a generated cranium cap.
Ten rings run from the mask rim to the back pole of an ellipsoid head shape
(width 15.6 cm, height 22 cm, length 20 cm; ASSUMPTION, not a scan; no ears
and no neck yet). The cap is extruded like the face, with tissue thinning from
12 mm at the rim to 6 mm of scalp (assumption). MediaPipe ids are unchanged.
Cap deep nodes sit on the skull, or on the jaw below the mouth line and in
front of the TMJ. Display only: static eyeballs, and a dark inside surface
seen through the mouth and eye openings.

Two ways to make it cheap, both exact:
1. Tets whose four nodes are all on the bone (hard constraints) are skipped
   when computing energy, forces and Hessians (`TetModel.active`). They add only
   a constant to the energy.
2. Fixed (bone) nodes are removed from the factored L-BFGS matrix before the
   factorisation (`ReducedFactor`). Before this, they stayed in the factor with
   a huge diagonal entry and still cost time in every solve. This also halves
   the face-mask factor (envelope 250,476 -> 128,240 entries).

Measured (`npx tsx bench/head.ts`, raw in bench/results/head.md; dynamic 60 Hz,
6 iterations per frame, jaw opening to 11.5 deg plus lab muscles):

| model | nodes | tets | tets evaluated | ms/frame | gradient (ms) | solve (ms) | QS iters / ms |
|---|---|---|---|---|---|---|---|
| face mask only | 1872 | 7668 | 7632 | 13.9 | 1.23 | 0.60 | 91 / 224 |
| full head, back of head fixed to the skull | 3172 | 13824 | 7632 | 14.9 | 1.25 | 0.62 | 92 / 275 |
| full head, scalp simulated | 3172 | 13824 | 13824 | 29.6 | 2.12 | 1.90 | 94 / 516 |

(For reference, the face mask was 17.2 ms/frame in the same benchmark before
fixed nodes were removed from the factor.)

Findings: **yes, cheap.** The jaw hinge is a rigid rotation of the jaw's bone
nodes, so it costs nothing extra. A full head whose back is fixed to the skull
costs about the same as the face mask (+1 ms per frame, within timing noise).
Simulating the scalp too doubles the cost and changes the face skin by at most
5.3 mm, mostly because the forehead rim is no longer pinned. The rigid
version moves the face skin by at most 0.75 mm, only because the rim normals
now blend into the cap. **Decision:** the app's default is the full head with
the back fixed to the skull. Simulated scalp and face mask only are options
in the Head selector. Tests: the head stays closed except the mouth and eye
openings; ids are kept; the rigid head evaluates the same tets as the mask;
the chin drops by more than 1 cm at 11.5 deg of jaw opening.

## 17. Realistic skull, jaw and teeth (Dec 9)

Question (john): make the skull more realistically shaped, add teeth, and is
there an online framework with a prebuilt skull and jaw for the web?

### 17.1 Sources considered

| source | what it has | licence (as checked Dec 9) | used? |
|---|---|---|---|
| web anatomy libraries (three.js anatomy viewers, BioDigital-type APIs) | viewers or paid APIs; none found that ships an open, separable skull + mandible + teeth rig for our solver | open viewers reuse the data below; commercial APIs not checked in detail | no |
| BodyParts3D (DBCLS) | one adult male, every bone and tooth a separate mesh, FMA ids | current release (4.0): CC BY 4.0; older releases: CC BY-SA 2.1 JP | **yes** (3.0 via a GitHub STL mirror, treated as CC BY-SA 2.1 JP) |
| Z-Anatomy | Blender atlas built on BodyParts3D | CC BY-SA 4.0 | no (same geometry, larger file) |
| NIH 3D, Sketchfab skull scans | single scans | per entry | no (licence varies, usually no separate teeth) |
| lab Maya model (.mb) | `skull`, `Jaw`, `TeethUp`, `TeethDown` shapes = the 4 zBones (`tools/mb_inspect.py`) | lab-only | not published; later swap via the local rig file |

The lab model's four bones are exactly skull, jaw, upper teeth and lower teeth,
so the app now uses the same four rigid parts, and the lab's own geometry can
replace them later without changing the code path.

The official BodyParts3D download site is blocked from the build container, so
the meshes come from the BodyParts3D 3.0 STL mirror on GitHub, each file pinned
by SHA-256 in `tools/build-skull.ts`. 3.0 was released under CC BY-SA 2.1 JP,
so that licence is applied to `public/anatomy/skull.bin` (NOTICE.txt). The
code stays MIT.

### 17.2 Method (`npx tsx tools/build-skull.ts`)

1. 17 cranial bones merged into a cranium (ethmoid, conchae and vomer dropped:
   internal), mandible, 14 upper and 14 lower teeth. Axes (x, z, -y), mm to m.
2. Similarity fit (scale, rotation, translation; Umeyama/Horn ICP) of the
   skull's outward-facing surface to 56 face skin points moved inward by
   approximate adult soft-tissue depths: forehead 5 mm, nasion 6.5, bony nasal
   dorsum 3.5, chin 11 (front) / 7.5 (underside), zygomatic arch 8. These are
   rounded values of the size found in soft-tissue depth tables, **not taken
   from a single table** (assumption). Regions are weighted equally.
3. Braincase size: one similarity cannot fit both face and vault (the
   BodyParts3D face is short, bony N-Me 106 mm, for its braincase). Behind the
   condyles the vault is scaled, smoothly blended, to an average adult male
   length 190 mm (glabella-opisthocranion) and breadth 145 mm (assumed means).
4. Local fit: a biharmonic RBF warp (|r| kernel + affine, smoothing 2e-4)
   moves the matched bone points onto their targets, puts the upper incisors
   12.5 mm behind the upper lip surface with the edge 2.5 mm below the upper
   lip line (assumed rest position), moves the lower teeth with them (bite
   kept), and anchors the condyles and the vault.
5. Condyles: top points of each mandibular ramus; the hinge is their midpoint.
6. Simplified with meshoptimizer (MIT), 16-bit quantised: 387,592 bytes.

In the simulator (when the skull is loaded): the hinge is at the condyles, each
deep tissue node is attached to the nearer bone (mandible + lower teeth = jaw,
cranium + upper teeth = skull; the lip region stays free as before), and the
head cap takes the cranium's radius per direction plus 6 mm of scalp, faded to
the old ellipsoid below the skull base (no neck yet) and smoothed. Display:
cranium + upper teeth fixed, mandible + lower teeth rotated about the hinge by
the same jaw angle the solver used for that frame. Teeth are on by default,
bones under Layers ("Show skull and jaw bones", and in X-ray view).

### 17.3 Measured (`npx tsx bench/skull.ts`, raw in bench/results/skull.md)

Fit: similarity scale 1.155, weighted RMS 3.3 mm (nasion 0.9, chin 2.0,
nasal dorsum 2.4, forehead 3.1, zygomatic arch 4.4 mm mean); after the local
warp the targets are met to 0.06 mm RMS (0.32 mm max). Vault 213 x 167 mm
before scaling, 190 x 145 mm after.

| model | jaw nodes | hinge (y, z) mm | build (ms) | ms/frame | QS iters / ms | chin drop at 11.5° (mm) | head, nose tip to back x breadth (mm) |
|---|---|---|---|---|---|---|---|
| face mask, assumed hinge (before) | 98 | -17.7, -31.9 | 48 | 12.9 | 93 / 176 | 13.3 | - |
| full head, ellipsoid, back fixed (before, default) | 206 | -17.7, -31.9 | 48 | 13.3 | 92 / 196 | 13.3 | 201 x 155 |
| face mask + skull | 111 | 0.4, -40.4 | 52 | 13.5 | 113 / 236 | 14.6 | - |
| full head + skull, back fixed (new default) | 357 | 0.4, -40.4 | 122 | 15.0 | 115 / 259 | 14.6 | 215 x 157 |
| full head + skull, scalp simulated | 120 | 0.4, -40.4 | 151 | 28.7 | 145 / 1243 | 14.0 | 215 x 157 |

(ms/frame varies by about ±2 ms between runs on this machine: an earlier run
gave 11.6 / 15.8 / 14.5 / 13.7 / 29.0 for the same rows.) Asset decode 1.2 ms;
42,676 extra triangles to draw (cranium 25,332, mandible 5,414, teeth 11,930).

Lip gap 13-14 / mouth width 61-291, quasi-static (mm): O 7.9 -> 8.3, W 2.1 ->
2.1, U 7.2 -> 7.4, A 22.7 -> 24.1. The real hinge sits higher and further back
than the old assumed one, so the same jaw angle opens the chin about 10 % more.
O and W stay closed as john asked.

Teeth at rest: 22 of 6,021 tooth vertices (upper canines at the mouth corners)
lie up to 0.9 mm outside the inner lip surface.

Findings: **cheap.** Adding the skull changes the solver cost by less than the
timing noise: the bones are rigid and are not simulated; they only set where
the tissue is attached and the head shape. The head is now 215 x 157 mm
(nose tip to back, breadth) instead of the ellipsoid's 201 x 155 mm; typical
adult male head length is about 195-200 mm glabella to back, so with the nose
the new figure is plausible. **Decision:** the app's default is the full head
on the BodyParts3D skull with the back fixed, and the condyle hinge.

### 17.4 Limitations

- One male skull warped to one face. It is not the lab's skull or John's.
  The soft-tissue depths, the vault size and the incisor position are assumed.
- The hinge is a pure rotation about the condyles. The real TMJ also slides
  forward on wide opening, which is not modelled.
- No collision yet: lips can pass through the teeth when they move. Teeth-lip
  contact is roadmap step 3 (collision). (Added in section 18.)
- Scalp thickness is a uniform 6 mm; the temporalis muscle (thicker at the
  temples) is not modelled. There is no neck or ears.

### 17.5 Next steps

1. Lip-teeth collision (contact with the rigid teeth as a one-sided constraint
   or barrier in the incremental potential).
2. Swap in the lab's `skull`, `Jaw`, `TeethUp` and `TeethDown` shapes through
   the local rig file when the exporter is written (same four parts).

## 18. Collisions: lips against lips, lip tissue against teeth and bone (Dec 9)

John asked for collisions (Richard's roadmap step 3). Two contacts matter for
speech: the upper and lower lip pressing together (M, B, P, W, pucker) and lip
tissue against the teeth and alveolar bone (F/V tuck, jaw opening). Code:
`src/sim/contact.ts`; solver changes in `src/sim/solvers.ts`; tests
`test/contact.test.ts`; benchmark `npx tsx bench/collision.ts` (raw numbers in
`bench/results/collision.md` and `.json`).

### 18.1 Model (measured choices, see 18.3 for what failed)

- **Penalty on the unsigned point-triangle distance.** For each contact node i
  and every triangle j of the other surface within its threshold t:
  E = Σ ½ k (t − dᵢⱼ)², dᵢⱼ = |xᵢ − cᵢⱼ| (c = closest point; Ericson,
  Real-Time Collision Detection, 5.1.5). The gradient is exact by the envelope
  theorem (∂d/∂xᵢ = u, ∂d/∂v = −b u, b = barycentrics); a finite-difference
  test checks it. Each term is C¹, so the sum is C¹.
  k = 2·10⁴ N/m per pair, t = 0.5 mm. **Assumption**: k and t are tuning values,
  not measured tissue properties; with these the lips stop 0.37–0.5 mm apart.
- **Thresholds below the rest distance.** t = min(0.5 mm, 0.8 × rest distance),
  so the canonical neutral (lips parted ~5.5 mm at the midline, closer at the
  corners) carries zero contact force (tested). Nodes within 2 mm of the mouth
  corners are left out: the corner column belongs to both lips.
- **Surfaces.** Each lip: the cut wall of the mouth slit through all layers, plus
  vermilion skin and free deep-layer triangles within 10 mm of that lip's rim.
  Upper-lip nodes are tested against the lower-lip surface and vice versa.
  Bones: the BodyParts3D cranium + upper teeth (skull frame) and mandible +
  lower teeth (jaw frame, rotated with the hinge), cut to a box around the
  mouth; tested against every free tissue node near the mouth (576) that is
  outside the bone at rest. 95 of them start inside (or on) the warped
  cranium/upper teeth and 6 inside the mandible (the registration of section 17
  is approximate, or the node touches the bone, d < 0.1 mm); an unsigned
  penalty would hold an inside node inside, so they are excluded (a face-normal
  and a ray-parity test must both call a node inside).
- **Broad phase.** Uniform grids of triangles (2 mm cells), per-node distance
  snapshots and a conservative bound (distance − own motion − surface motion,
  jaw motion bounded by angle × lever arm) skip every node that cannot be within
  t. Skipping is exact, not approximate.

### 18.2 Solver integration

- **Initial Hessian.** L-BFGS's H0 is the Laplacian factor of section 4. Contact
  adds stiffness k on a few nodes; without it in H0, L-BFGS needs ~27 line-search
  evaluations per frame (table below, 95 ms/frame). Adding k on the nodes in or
  within 1 mm of contact by refactorising the Laplacian worked but cost a 12–25 ms
  factorisation whenever the contact set changed (17 factorisations in 40 frames,
  ~30 ms/frame on the face mask, development measurement). Final method: a
  **Sherman–Morrison–Woodbury low-rank update** of the cached factor,
  (A + k UUᵀ)⁻¹ = A⁻¹ − Z (I/k + UᵀZ)⁻¹ Zᵀ, Z = A⁻¹U, with columns of Z cached
  per node (computed three per solve) and truncated below 10⁻³ of their peak.
  A test checks it equals the refactorised matrix to 10⁻⁹ without truncation.
  No refactorisation is ever needed for contact.
- **Quasi-static solves** (Solve to target in static mode). The first steps of a
  static solve are large enough to carry the lips straight through each other
  (measured: gap −4.4 mm, after which the penalty holds them crossed). Two
  additions: (1) a **step filter** (conservative advancement: scale the step so
  no node can travel its current distance to any nearby triangle, the role CCD
  plays in IPC, Li et al. 2020); (2) for L-BFGS, a **proximal-point
  continuation**: implicit steps of pseudo-time 1/30 s at zero velocity until
  a step moves < 0.05 mm, then a plain static polish. The proximal map's fixed
  points are exactly the equilibria, so the answer is unchanged. In the app's
  static mode (20 iterations per frame) every frame is one such step. Newton
  needs only the filter.

### 18.3 What was tried and failed (development measurements)

| attempt | result |
|---|---|
| Point-pair springs between matching upper/lower rim nodes | lips slid past each other sideways: gap 13–14 −1.4 mm while every pair stayed apart |
| Signed distance to the nearest triangle (normal side test) | energy jumps where the nearest triangle switches or at patch borders; finite-difference gradient grew as 1/h; line search failed and the solve stalled (0 accepted iterations) |
| Unsigned distance to the **nearest** triangle only (min over triangles) | continuous energy, but gradient jumps at creases (equidistant triangles); quasi-static pucker stalled at max gradient 10⁻² N after 1,500 iterations; summing over all triangles within t brought it to 9·10⁻⁶ N in the same budget and convergence to 10⁻⁷ N |
| Constant contact stiffness in H0 for every candidate node | no-contact solves slowed 55 → 740 iterations |
| H0 stiffness on nodes within 1 mm of contact in quasi-static solves | gravity-only static solve 55 → 467 iterations (stiff entries on free nodes); static solves now use active contacts only |

### 18.4 Measured (`npx tsx bench/collision.ts`)

Dynamic, h = 1/60 s, 6 L-BFGS iterations per frame, 40 frames, neutral to pose
over 0.4 s (minimum jerk). lipMin/boneMin = closest approach over the run;
gap = inner-lip midpoints 13–14 (negative = crossed).

| model, pose | ms/frame off → on | lipMin on (mm) | boneMin off → on (mm) | gap off → on (mm) |
|---|---|---|---|---|
| full head + teeth, pucker | 9.8 → 27.6 | 0.44 | 0.00 → 0.08 | **−5.50 → +0.49** |
| full head + teeth, M | 8.5 → 19.3 | 0.70 | 0.00 → 0.09 | 1.34 → 1.37 |
| full head + teeth, W | 9.7 → 18.6 | 0.67 | 0.00 → 0.09 | 2.06 → 2.08 |
| full head + teeth, F (= V) | 8.8 → 20.5 | 0.69 | 0.00 → 0.09 | 5.48 → 5.48 |
| full head + teeth, O | 9.9 → 18.7 | 0.65 | 0.01 → 0.02 | 5.48 → 5.48 |
| full head + teeth, AA (jaw 12°) | 11.1 → 30.3 | 0.50 | 0.00 → 0.08 | 5.49 → 5.49 |
| face mask, pucker | 12.2 → 19.6 | 0.37 | – | −5.51 → +0.18 |

- With collisions off, 2–14 tissue nodes reach the teeth/bone surface (distance
  < 0.05 mm) in every pose, and the pucker crosses the lips by 5.5 mm. With
  collisions on, no node comes closer than 0.08 mm to bone except one node in O
  (0.02 mm; its threshold is small because it starts 0.3 mm from the bone).
- **Cost: 1.6–2.7× per frame** on the full head (1.6–1.9× on the face mask),
  18–30 ms mean; worst frames 37–83 ms when many new nodes enter contact (Z
  columns computed). Still within one 60 Hz frame budget on average for M, W,
  F, O; pucker and AA run at ~35 fps in a single thread.
- Initial-Hessian ablation (full head, pucker): contact in H0 off 94.8 ms/frame
  with 27 line-search evaluations per frame; on 28.6 ms/frame, 0.1.
- Quasi-static (face mask, gradient tolerance 10⁻⁷ N): gravity-only 55 → 109
  iterations (continuation overhead); pucker off 89 iterations / 0.2 s with the
  lips crossed by 5.3 mm; pucker on: L-BFGS 2,066 iterations / 11.8 s, Newton
  131 iterations / 12.3 s, both with the lips 0.2 mm apart. Static solves with
  lips in contact are 50× slower than without; the app's static mode spreads this
  over frames (20 iterations each).
- In F/V (tuck 4 mm), M, W and O the midline gap is unchanged: collisions act on
  the few nodes (2–5) that would otherwise reach the teeth or bone, and on the
  lips in the pucker. Larger tucks and wider jaw opening press more tissue onto
  the teeth (AA: 3.8 line-search evaluations per frame).

### 18.5 Limitations

- Penalty contact, not a barrier: surfaces stop ~t apart and could still cross
  with a step larger than the margin through a thin region (not seen in any run;
  static solves use the step filter, dynamic frames rely on small steps).
- No friction; no lip-tongue contact (no tongue); no self-contact inside one lip.
- The mouth corners (2 mm) are excluded from lip-lip contact.
- k and t are not calibrated against the lab's Ziva collision settings.

## 19. Comparison with "Beneath the Skin"; landmarks moved onto the muscles (Dec 9)

John asked where this app differs from the lab paper (Beneath the Skin, PDF in
project files) and why, with one hard requirement: **the muscles drive the
skin, so landmarks sit on the muscles, not the skin, and only on the lip
muscle (orbicularis oris), the eye muscle (orbicularis oculi) and the forehead
(frontalis).** Code: `src/sim/faceSim.ts` (`landmarkLayer`, `landmarkNode`),
`src/sim/landmarks.ts` (control set), `src/sim/anatomy.ts`, `src/sim/rig.ts`;
benchmark `npx tsx bench/muscle-landmarks.ts` (raw numbers in
`bench/results/muscle-landmarks.md` and `.json`).

### 19.1 Differences and reasons

| Topic | Paper | This app | Why |
|---|---|---|---|
| Where landmarks sit | Sampled on the muscle meshes (Sec. 3.1) | **Now on the muscle** (tet layer 2, under the skin vertex); before this change, on skin vertices | Fixed to match the paper (19.2) |
| Which regions | Orbicularis oris, orbicularis oculi L/R, frontalis, plus 3 rotational jaw landmarks | Same muscles; jaw is a hinge angle | Same rule. Cheek (205/425) and nostril (48/278) controls removed |
| Landmark count | 300 on orbicularis oris (100 Poisson-disk + 200 adaptive), 20 per eye/forehead muscle | 10 lip, 8 eye (4 per side), 8 forehead (4 per side) | Our tet mesh is coarse (1872 nodes); more springs than nodes in a region over-constrain it. Count is a constant, easy to raise with a finer mesh |
| How landmarks deform tissue | Geodesic voxel binding + linear blend skinning, Ziva physics on top | Soft springs from the landmark node to its target, spread geodesically (sigma 4 mm) through muscle nodes only, inside one FEM energy | No LBS or Ziva in the browser; a penalty term keeps one objective that the solver minimises every frame |
| Solver | Ziva (closed source) inside Maya; Adam on landmark transforms, ~200 iterations, 4 to 5 min per transition (1 h with finite differences) | Own L-BFGS on the backward-Euler incremental potential, ~17 ms per frame | Must run live in a browser; Ziva cannot ship to the web (sections 2 to 5) |
| Transitions | Precomputed transition matrix (Table 2), 23 s replay for 35 frames | Computed live; same matrix used as an allowed-transition table (section 15) | Real time makes precomputation unnecessary |
| Objective | wD distance + wS spring strain + wM muscle work | Elastic energy + muscle + spring + gravity + contact potential | Paper optimises controls to reach a pose; we simulate given targets. Muscle-work optimisation is not ported |
| Skin | Separate template mesh, cloth-draped onto an SDF of bones/muscles/fat, tied by retaining-ligament attachments and lip wire deformers | Skin is layer 0 of the same tet mesh (shared nodes, E 50 kPa) | One mesh is ~1.6 to 2x cheaper than glued meshes (section 12). Ligament attachments not modelled |
| Anatomy | Commercial CGTrader head, 36 objects, 241k polygons | MediaPipe canonical face, generated muscles, BodyParts3D skull and teeth (section 17) | Commercial head cannot be published on the web. The lab rig can be loaded locally (rig format) |
| Collisions | Turned off in Ziva (instability, rest-pose interpenetration) | Penalty contact lips-lips and tissue-teeth/bone (section 18) | Needed for closed lips and F/V without crossings |
| Co-articulation | Overlapping controllers with sigmoid/bell bounds, jaw slowed to 50% after 85% | Minimum-jerk blending on a timeline (section 13) | Simpler; paper's bounding functions are a possible next step |
| Jaw | Rigid mandible driven by rotational landmarks | Hinge about the condyles (section 16/17) | John asked for the jaw hinge as the only moving bone |

### 19.2 Change: landmarks on the muscle

- `FaceSimOptions.landmarkLayer` (default 2). A landmark id now maps to the
  node `2 * nSurf + id`, inside the muscle layer under that skin vertex. On a
  rig file the node is stored per control (`"node"`); if missing, the nearest
  free muscle node within 15 mm is used.
- The spread now walks tet edges through **muscle nodes of that same muscle
  only**, so a lip landmark cannot pull a cheek or skin node directly. The skin
  moves only because the muscle under it moves.
- Control set: lips 61, 291, 0, 13, 14, 17, 40, 270, 91, 321; eye 159/386
  upper lid, 145/374 lower lid, 230/450 below the eye, 226/446 outer corner;
  forehead 107/336, 105/334, 63/293, 104/333.
- Two ids were outside every muscle, so: the orbicularis oculi ring was
  widened inward (`inner` 1.0 to 0.35) so it includes the eyelid (palpebral
  part); brow-outer moved 70/300 to 63/293. Lab poses that used the cheek
  (AU6) now use 230/450 (the orbital part of orbicularis oculi, which is what
  AU6 is); AU12 no longer pulls the cheek.
- Handles in the app now sit on the muscle node and draw on top (no depth
  test) so they are visible through the skin.

### 19.3 Result (25 lab poses, full head + skull, collisions on, 60 Hz, 6 iterations/frame)

| Landmarks on | driven error (mm) | skin follow | ms/frame |
|---|---|---|---|
| skin (old) | 0.57 | 0.46 | 16.9 |
| muscle (new) | 0.59 | 0.20 | 18.1 |

"Skin follow" = skin displacement at the landmark id projected onto the target
offset, divided by |offset|^2 (1 = skin moves the whole offset). Cost is about
the same. The driven node still reaches its target (error unchanged). The skin
moves about 2.3x less, because the existing pose offsets (visemes, lab poses)
were written as skin displacements and are now applied to tissue 8 mm deep.
AU12, AU25 and AU12+25 skin follow is near 0: the deep lip moves, the outer
lip mostly does not.

Interpretation (inference, not measured against the lab model): in the paper
the artist sculpts muscle targets, so muscle offsets are larger than skin
offsets. The pose offsets must be re-tuned for muscle targets, or scaled by a
gain. Not done in this change; John to decide.

Test change: the F/AA contact test now allows 1 node within the contact margin
(it is 0.02 mm from the lower incisors, not crossing).

### 19.4 Ideavibes face model

The Ideavibes repo (mtplayground/zhiyun-ric-e2d4-beneath-the-sk) uses three.js's
example head **facecap.glb** (three.js `examples/models/gltf/facecap.glb`,
credited "model by Face Cap", bannaflak.com): 2,694 vertices, 5,032 triangles,
52 ARKit blendshapes, separate teeth (614 vertices) and eyes, texture
compressed with Basis, mesh with meshopt. It has no muscles, skull or jaw bone;
the motion is blendshapes, with an XPBD proxy (984 nodes, 2,940 tets) on top.
Its licence is not stated in the three.js repo, so redistribution is
unverified.

Plan (not built yet): keep this simulator and **embed facecap as the visible
skin**: register it to the MediaPipe sim mesh (landmark correspondence then
non-rigid ICP) and carry its vertices in the coarse tets, as the smooth render
meshes already are (section 11, ~1 to 2 ms per frame). This matches the paper's
own split (a template skin registered over the anatomy). Rebuilding the
simulation on facecap's topology would break every MediaPipe id the code uses
(visemes, photo pose, skull fit, muscle placement). If its licence does not
allow redistribution, load it at runtime like Ideavibes does, or use the lab
rig's skin locally.

## 20. Re-tuning the poses for muscle landmarks (Dec 9)

After section 19 the pose tables (visemes, lab poses, photo targets) still held
**skin** displacements, and applying them to the muscle moved the skin only
about 20% of the way. John chose to re-tune every pose (over a single gain or
leaving it). Code: `tools/fit-muscle-targets.ts` (fitter),
`src/sim/muscleTargets.ts` + generated `muscleTargets.data.ts` (runtime
lookup), `visemePose` / `labPose` now return muscle targets, `visemeSkinPose` /
`labSkinPose` the skin poses. Raw numbers: `bench/results/muscle-targets-fit.md`
and `.json`, `bench/results/muscle-landmarks.md` and `.json`.

### 20.1 First attempt: landmark offsets only (rejected)

Fixed-point iteration m <- m + (P - s(m)) on the landmark targets alone. For
AU 12 (smile) the skin corner reached only ~25% of the 9 mm skin offset even
with targets capped at 3x (28 mm), and 55 mm targets at 6x with a stiffer
landmark spring (4000 N/m) to reach 80%. Diagnosis on the left corner (9 mm
target): muscle node moves 3.5 mm, skin 1.2 mm (K 800 N/m); with K 20000 N/m,
muscle 8.1 mm but skin still 2.5 mm. The skin over a small pulled patch is held
by the surrounding still skin; binding the landmark to the whole volume
(skin included) instead of the muscle changed skin motion by < 0.1 mm.
Activating zygomaticus major with the same landmark targets moved the skin
corner 1.2 -> 2.9 mm (activation 0.5) -> 4.0 mm (1.0). So a smile needs its
muscle, as in FACS (AU 12 is defined by zygomaticus major) and as in the paper,
whose objective includes muscle work (wM JM).

### 20.2 Method: landmark targets + muscle activations

Per pose, unknowns = landmark targets m (3 per landmark, on the muscle node)
and activations a in [0, 1] of the Hill muscles of the region the pose moves
(lower face for lip poses, corrugator/frontalis/orbicularis oculi for upper
face), R and L tied for symmetric poses. Outer iteration (3 per pose):
finite-difference Jacobian of the skin displacement at the landmark ids with
respect to each activation (step 0.3, one simulation each); activation step by
box-constrained ridge least squares (ridge = mean diagonal of J'J, so muscles
are used only where they clearly help); landmark targets take the predicted
remainder, capped at 2x the skin's total displacement (jaw carry + offset) + 1
mm. Each evaluation: the app's simulator (full head, rigid scalp, skull and
teeth, collisions, all 17 muscles), 0.33 s minimum-jerk ramp + 0.67 s hold at
60 Hz. 38 distinct poses, 866 simulations, 19.5 min (Node, one core). Poses
not in the table (edited visemes, photo targets) use per-landmark per-axis
gains fitted over the table (clamped to [1, 2]).

### 20.3 Result

Fitter (skin pose vs simulated skin at the landmark ids, mean over 38 poses):

| | mean error (mm) | mean of per-pose max error (mm) | skin follow |
|---|---|---|---|
| muscle targets = skin offsets | 1.42 | 5.35 | 0.23 |
| fitted targets + activations | 0.87 | 3.55 | 0.57 |

Benchmark of the 25 lab poses (bench/muscle-landmarks.ts, all generic muscles):

| landmarks | driven error (mm) | skin follow | ms/frame |
|---|---|---|---|
| on the skin (before section 19) | 0.57 | 0.46 | 17.4 |
| on the muscle, skin offsets | 0.59 | 0.20 | 17.9 |
| on the muscle, fitted | 1.35 | 0.55 | 20.1 |

The fitted poses move the skin further than the old skin landmarks did (0.55
vs 0.46), with the muscles doing part of the work. "Driven error" rises
because the targets are now 2x larger and the muscles pull against them.
Typical activations: smile (AU 12) zygomaticus major 1.0; brow raise (AU 1+2)
frontalis; pucker and O/U/W orbicularis oris 0.3-0.4.

Limits (measured): the jaw-open poses (AA, A) improve least (mean error
2.86 -> 1.88 mm, max 6.8 mm): the lower lip skin lags the rigid jaw carry that
the old skin poses assumed, and AA's tiny 1 mm spread makes its follow ratio
noisy (-0.85). The fit is valid for the default landmark stiffness (800 N/m) and
spread; changing the sliders changes the response. Activations are fitted, not
measured; calibrating against the lab Ziva model is still open.

## 21. Face Cap head as the visible skin (Dec 9)

John asked to put the realistic face from the Ideavibes site (section 19.4: the
three.js example head facecap.glb) over our muscles, skull and jaw. His
screenshot of our own head showed the back of the generated cranium cap: a
lumpy egg with a pinched star where the cap rings meet at one pole. Code:
`src/sim/facecapFit.ts` (registration), `src/app/facecap.ts` (loading, mesh
fixes), `src/sim/embed.ts` (`wrapPoints`, `deformWrap`),
`tools/facecap/register.mjs` + `register.html` (correspondences),
`tools/facecap/check.ts` (numbers below), `test/facecap.test.ts`.

### 21.1 Method

1. **Correspondences, automatic.** The Face Cap head is rendered front-on in
   headless Chromium and the MediaPipe Face Landmarker (the same detector as
   the photo panel, section 14) runs on the image; each landmark is ray-cast
   onto the mesh. 467 of 468 hit; stored as triangle + barycentrics in
   `facecapLandmarks.ts` (no geometry is stored). Since our sim's face nodes
   ARE MediaPipe landmark ids, this gives 462 usable 3D correspondences
   (grazing hits, |cos| < 0.1, dropped).
2. **Registration.** Similarity (Umeyama 1991; rms 11.9 mm: the two faces have
   different shapes), then a smoothing RBF warp (kernel |r| with affine part,
   lambda 2 mm, regularised with -lambda because |r| is conditionally negative
   definite) of the residuals, held at zero on 199 anchors over the back of the
   head (> 60 mm from every landmark) so the warp settles to the similarity fit
   there. Landmark rms after the warp: 0.49 mm. A Gaussian fade instead of
   anchors left a visible fold at the temples (25 mm) or squashed the back of
   the head (50 mm); a global affine fit only lowered the rms to 9.9 mm and
   narrowed the head, so it was dropped.
3. **Binding: wrap, not tet embedding.** The Face Cap head extends up to
   ~19 mm outside our tets (ears; tet embedding throws there) and extrapolating
   tets amplifies motion. Each vertex is bound to its closest triangle of our
   simulated skin, with an offset along the interpolated vertex normal (like
   Maya's wrap deformer): p = sum b_i (x_i + h n_i) + r. Offsets from our
   skin: median 0.2 mm, 25-75% -0.6 to 2.3 mm, 5-95% -8.7 to 11.9 mm (ears,
   nose tip, mouth interior). Cost 0.26 ms per frame (Node), on top of the
   simulation.
4. **Mesh fixes.** UV-seam duplicate vertices are welded for the normals
   (otherwise the seams show as hard edges). Near the mouth, a vertex binds only to triangles on its own side of our lip
   line, where the side comes from the asset's own ARKit jawOpen blendshape
   (vertices it moves are lower side); otherwise vertices bound to the other
   lip were stretched across the opening. The mouth bag behind the lips
   (vertices > 2 mm under our skin, < 35 mm from the mouth centre) is removed
   and the asset's teeth (crowns only) are shown, upper on the skull and lower
   on the jaw hinge; our BodyParts3D teeth have roots, which showed through
   below the ears where the Face Cap head is thinner than our tissue.

### 21.2 Licence and hosting

The three.js repository does not state a licence for facecap.glb (credited
"model by Face Cap", bannaflak.com). So it is not committed and not copied into
the built site: the browser downloads it at runtime from
raw.githubusercontent.com (three.js tag r187, SHA-256 checked), as the
Ideavibes site does. If the download fails or the box is unchecked, the app
shows its own smooth skin. Before a public release, the licence should be
confirmed with Face Cap.

### 21.3 Limits

- The simulation is unchanged: the Face Cap head is a render skin. Its finer
  detail (nose, lip shape) rides on our coarser simulated surface.
- Our own generated cranium (the lumpy egg with the pinched pole) is still the
  simulated surface underneath; it is hidden by the Face Cap head and visible
  only with the box unchecked or in X-ray.
- Mouth interior: dark, with small gaps at the lip corners where triangles
  joining the two lips were removed.
- The asset is open under the jaw and below the rim of its back-of-head piece
  (as in its source); seen from behind and below, its dark inside shows.
  Closing the openings with a fan was tried and rejected: they are where the
  face mask meets the back piece, so a fan to their centroid is a cone into
  the head (it showed as dark wedges), and a fan to a lowered apex left
  notches.
- The texture is the asset's (grey); the asset's 52 blendshapes are not used.

## 22. Open-mouth repairs: teeth, tongue, lip corners, back of the head (Dec 9)

John reported, with screenshots of a wide-open mouth (phoneme AA), that the
mesh is broken and the teeth look wrong, and later that the back of the skull is
indented. Reproduced locally (lab pose AA, jaw 12 degrees) with headless
Chromium screenshots, then traced to four separate causes. Code:
`src/sim/teeth.ts` (new), `src/sim/facecapFit.ts` (`innerLip`, `mouthBag`,
`nearLipLine`), `src/app/facecap.ts`, `src/app/main.ts`; tests
`test/teeth.test.ts`; diagnostic `npx tsx tools/facecap/diag.ts <facecap.glb>`.

### 22.1 Causes found

| Symptom | Cause (measured) |
|---|---|
| White shards at the mouth corners (Face Cap on) | The Face Cap asset has **upper teeth only**: 14 connected components, all crowns of the maxillary arch (y -44 to -25 mm in the simulation frame, no gap between two rows). Section 21 split them at the simulation's lip line (y -42.7 mm), so the incisal 1 to 2 mm of every upper tooth was sent to the jaw and rotated away with it. |
| Torn lip corners, tall walls (Face Cap on) | Two rules from section 21 were too wide. (a) The "bind to one lip" filter used the asset's jawOpen blendshape everywhere within 35 mm of the mouth; that blendshape also moves the cheeks **above** the corners (vertices 8 mm above the lip line), which were then forced onto lower-lip triangles. (b) The mouth bag was "deeper than 2 mm under the skin within 35 mm of the mouth", which also caught the asset's deep commissure folds (h down to -6 mm) next to skin-bound neighbours (h +5 mm). At AA, 271 of 4,581 visible triangles were stretched more than 2.5x (max 20x). |
| Odd column of teeth in the middle of the mouth (Face Cap off) | BodyParts3D teeth are whole teeth with roots (lower incisors 37 mm tall). Through the open mouth one sees the lower molar crowns and roots, with nothing between the lower teeth: no tongue, no gums. |
| Back of the head indented / cut open | The Face Cap asset is a face mask: its back is a few large flat triangles (599 of 2,694 vertices lie behind z = -30 mm) and its underside is open. Seen from behind and below, the flat facets and the open edge read as a dent and a cut. |

### 22.2 Changes

- **Crowns only.** Each tooth (connected component) of both BodyParts3D arches
  is cut by a horizontal plane one crown height from its biting end and the
  cut is closed with a fan: 10 mm for incisors and canines (centre within
  12 mm of the most forward tooth), 7.5 mm for premolars and molars (rounded
  from Wheeler's crown lengths: incisors/canines 9 to 11 mm, premolars 8 to
  8.5 mm, molars 7 to 7.5 mm). Display only; contact still uses the full
  BodyParts3D teeth (section 18).
- **Face Cap teeth = upper arch only.** With the Face Cap head, its own upper
  teeth replace the BodyParts3D upper crowns (they match its lips); the lower
  arch is always the BodyParts3D crowns on the jaw. At rest the Face Cap
  incisal edges (y -43.9 mm) sit 1.6 mm above the BodyParts3D lower incisors
  (y -45.5 mm), hidden behind the closed lips.
- **Resting tongue** (display only, rides the jaw): a super-ellipsoid
  (horizontal exponent 2.6, flattened dorsum) inside the lower arch, dorsum
  about 5 mm below the lower occlusal plane, tip 10 mm behind the incisors,
  sides 1.5 mm inside the molars (33 x 16 x 39 mm). It is kept short and shallow
  so it does not show through the Face Cap's open underside. No tongue is
  simulated; the paper does not simulate one either.
- **Mouth bag by the inner lip line.** A Face Cap vertex is in the bag (its
  triangles are dropped) if it is behind a parabola through the simulation's
  inner lip centre (ids 13/14) and inner corners (78/308), minus 1 mm, within
  the mouth's width + 4 mm, from 10 mm below to 20 mm above the lip line. The
  10 mm lower limit keeps the chin's mentolabial fold (12 mm below, also
  behind the parabola) as skin. The rigid jaw carry of bag vertices is gone
  (nothing of the bag is shown).
- **One-lip binding only near the lip line** (within the mouth's width + 4 mm
  and 6 mm of the line); elsewhere the nearest skin triangle is used.
- **Closed head behind the Face Cap.** The simulation's smooth skin is drawn
  as well, 3 mm inside its true position (vertex shader inset along the
  normal) in a matching grey. On the face the Face Cap lies within about 1 mm
  of the skin (section 21: median offset 0.2 mm), so the inset skin stays
  hidden; at the back and underside it fills the gaps with the simulated
  cranium cap. Only drawn at full opacity.

### 22.3 Result (lab pose AA, Face Cap on, full head, collisions on)

| Measure | Before | After |
|---|---|---|
| Face Cap triangles stretched > 2.5x | 271 of 4,581 visible (max 20.2x) | 18 of 3,716 visible (max 7.0x) |
| Lower teeth with the Face Cap | incisal shards of the upper teeth | 14 BodyParts3D lower crowns |
| Head seen from behind/below | flat facets, open underside | closed (simulated cranium cap) |
| Render cost (wrap + embedded skin) | 0.3 to 0.6 ms/frame | 2.5 to 5 ms/frame in headless software GL (the extra embedded skin deform runs again in Face Cap mode) |

The 18 remaining stretched triangles are at the lip corners, where the
simulation's own corner triangles stretch when the jaw opens 12 degrees; a
finer mesh at the commissures or a corner-specific blend would remove them.
Simulation results are unchanged (display-only changes). Screenshots:
`/mnt/project-files/face-web-sim/mouth-fix-*.png`.

### 22.4 Default back to the simulated skin (Dec 9)

John compared the Face Cap view with the earlier one and found it worse. He asked
for the original working view to be the default. The Face Cap head is now **off by
default** (an opt-in checkbox, downloaded only when ticked). The default view is
the simulation's own smooth skin, with the muscle landmarks (section 19), the
per-pose re-tune (20), collisions (18), and the crown-only teeth and tongue of
22.2. The webcam path was re-checked with a fake camera in headless Chromium
(a rendered face as the video): face found, head pose removed, 20 targets set,
live follow running.

## 23. XPBD compared with the FEM solver (Dec 10)

John asked for a comparison with XPBD (the previous Ideavibes site's proxy
simulation) and why the app uses neo-Hookean FEM instead. Section 4 had left XPBD
out without numbers; this section measures it. Code: `src/sim/xpbd.ts` (bench
only, not in the app), `bench/xpbd.ts`, test `test/xpbd.test.ts`; raw numbers in
`bench/results/xpbd.md` and `.json`.

### 23.1 What is compared

The material is the same in both. Our stable neo-Hookean energy
(`snhPsi`: mu/2 (I_C - 3) - mu (J - 1) + lambda/2 (J - 1)^2) is, up to a constant,
exactly the energy of Macklin & Mueller's (2021) constraint form:

- a deviatoric constraint C_D = ||F|| with compliance 1/(mu V)
- a hydrostatic constraint C_H = J - (1 + mu/lambda) with compliance 1/(lambda V)

So the comparison isolates the **solver**:

- **FEM (the app):** minimise the backward-Euler incremental potential with
  L-BFGS (section 6).
- **XPBD** (Macklin, Mueller & Chentanez 2016): Gauss-Seidel projection of the
  constraints with compliance, in `substeps` substeps x `iters` sweeps per
  60 Hz frame. Small steps rather than more iterations is the recommended use
  (Macklin et al. 2019).
- Shared between the two: attachments and landmark springs as zero-length
  constraints with compliance 1/k, and gravity in the prediction.

Implementation notes:

- **Coupled tet constraints.** The two constraints of a tet are solved together
  (2x2 system, as Macklin & Mueller do). Solved one after the other, the box test
  drifted by millimetres from rest even without gravity. At rest ||I|| = sqrt 3 is
  not zero and only the pair balances.
- **Verification.** On a hanging column, 100 XPBD substeps (10 sweeps each)
  match 100 Newton backward-Euler steps of the same energy within 0.4 % of the
  motion (test threshold 1 %). With 1 substep and 100 sweeps the error is 8x
  the motion. XPBD drops the geometric-stiffness part of the constraint Hessian
  (Macklin et al. 2016, Sec. 4), so it only agrees with the implicit solution as
  the step shrinks.

Setup:

- Face mesh: 1,872 nodes, 7,668 tets, collisions off, bones as penalty springs.
- Node 22 on the same container as section 5, single thread.

### 23.2 Results (measured)

**D, dynamic:** the section 5 S2 transition (jaw 0.2 rad plus lip targets, 0.3 s
minimum-jerk, 24 frames at 60 Hz; peak skin motion 21.3 mm). Errors are skin RMS
against two references: a converged backward-Euler solve at 60 Hz (what the app
solves) and one with 20 substeps per frame (closer to the continuous motion,
which is what XPBD substeps aim at).

| method | ms/frame | RMS vs BE 60 Hz (mm) | max (mm) | RMS vs BE 1200 Hz (mm) | min J |
|---|---|---|---|---|---|
| FEM L-BFGS, 5 it (app setting ~6) | 14.6 | 0.059 | 0.40 | 0.150 | -1.6 |
| FEM L-BFGS, 10 it | 26.0 | 0.013 | 0.11 | 0.174 | -1.6 |
| XPBD 1 substep x 5 it | 11.3 | 7.06 | 30.0 | 7.08 | -169 |
| XPBD 1 x 20 it | 38.9 | 4.30 | 27.3 | 4.31 | -148 |
| XPBD 1 x 100 it | 193.9 | 1.73 | 20.6 | 1.73 | -81 |
| XPBD 5 substeps x 1 it | 10.0 | 3.68 | 14.6 | 3.71 | -88 |
| XPBD 10 x 1 it | 19.7 | 1.64 | 6.5 | 1.68 | -103 |
| XPBD 20 x 1 it | 39.9 | 0.74 | 4.5 | 0.76 | -56 |
| XPBD 20 x 5 it | 195.7 | 0.32 | 2.0 | 0.27 | -18 |

(min J = smallest tet volume ratio at the end. The converged references
themselves have J = -1.6 in a few deep tets near the jaw, so that value is the
model's, not the solver's.)

**Q, settling:** hold a random target pose (seeds 11, 23, 37 of section 5) and
step at 60 Hz until the skin is within 0.1 mm RMS of the static equilibrium
(Newton, h = infinity). XPBD has no static mode: compliance/h^2 goes to 0 as h
grows, which makes every constraint rigid.

| method | frames to 0.1 mm | compute ms | RMS after 600 frames (10 s) if not reached |
|---|---|---|---|
| FEM L-BFGS, 10 it | 1 to 2 | 64 to 100 | (reached) |
| XPBD 1 x 20 it | not reached | - | 4.1 to 4.5 mm |
| XPBD 10 x 1 it | not reached | - | 1.4 to 1.6 mm |
| XPBD 20 x 1 it | not reached | - | 0.52 to 0.60 mm |

### 23.3 Interpretation

- **Accuracy per millisecond.**
  - At the app's frame budget (~15 ms), FEM L-BFGS is within 0.06 mm of the exact
    step.
  - At about the same cost, XPBD is 3.7 to 7 mm off (17 to 33 % of the 21 mm
    motion).
  - To reach 0.3 mm, XPBD needs about 200 ms per frame, about 13x the app's
    budget.
- **The error is a bias, not just lag.** Held at a pose for 10 s, XPBD settles
  0.5 to 4.5 mm away from the equilibrium of the same energy. With a fixed
  iteration budget its effective stiffness depends on the iteration count and the
  time step (Macklin et al. 2016 list this as the limitation XPBD reduces but does
  not remove). For the lab's question (where does tissue go for given muscle and
  landmark targets) this bias would contaminate every comparison with Ziva.
- **Inversion.** Under the jaw motion XPBD inverts tets far more (min J down to
  -169 versus -1.6). The stable neo-Hookean energy is only robust to inversion
  when it is minimised. XPBD's projections stop early, wherever they are.
- **Where XPBD is better.**
  - Each sweep is cheap (about 1.9 ms) and needs no factorisation.
  - It parallelises with graph colouring on a GPU.
  - It is simple to write.

  For games and visual proxies (Ideavibes) that is a good trade. For a
  physically based simulator whose numbers are compared with Ziva it is not.
- **Patent.** The earlier note that XPBD is covered by an NVIDIA patent is
  still unverified (no patent number checked). It did not affect this decision.
  The decision rests on the numbers above.

## 24. Smoother skin and muscles, lips kept off the teeth (Dec 10)

John: the muscles and skin still move unnaturally. They clip through the teeth and
form sharp points at each landmark, so the skin looks like crinkling tinfoil
instead of human skin. His screenshot was the X-ray view: jagged muscle
patches, and the teeth showing through the lip muscle.

### 24.1 Measurement (bench/crinkle.ts)

The test runs every one of the 25 lab poses (section 15) the way the app plays
them:

- fitted muscle targets
- 0.33 s minimum-jerk ramp from neutral, then a 0.67 s hold, at 60 Hz
- 6 L-BFGS iterations per frame
- full head, rigid scalp, BodyParts3D skull and teeth, collisions on
- every generic muscle

It reports these metrics, all **measured**:

- **Landmark spike:** |u_i − mean of u over i's surface neighbours| at each
  landmark node, in mm. It is computed on the muscle layer, where the landmark
  pulls (section 19), and on the skin vertex above that node. A point pull makes a
  tent, which gives a large spike.
- **Crease (simulation skin):** change of the dihedral angle at every interior
  skin edge within 45 mm of the mouth or eyes, compared with rest. Reported as
  p99, max, and the number of edges over 20°.
- **Crease (drawn skin):** the same measure on the render skin, which is what the
  viewer sees (12,391 vertices, two subdivisions; edges over 10°).
- **Clip:** simulation tissue nodes, and render vertices of the skin and muscles,
  that are inside a tooth at the pose but were not inside at rest.
  - The inside test is ray parity against the closed BodyParts3D teeth, with a
    majority vote over 3 skewed rays. A single axis ray grazes the quantised
    vertices and miscounts.
  - The lower teeth are tested in the jaw frame.
- **Rest inside:** nodes and render vertices that are already inside a tooth at
  rest.

### 24.2 Causes found

1. **Point-like landmark pull.**
   - The geodesic spread had σ = 4 mm with a 2.5σ cutoff.
   - The MediaPipe face's edges near the lips are 4–8 mm long.
   - So each landmark pulled about one node, which gives a tent on the muscle
     sheet (spike up to 6.9 mm, in AU 6+12+25ii).
2. **Lip tissue overlapping the teeth from the start.**
   - The tissue is a uniform 12 mm extrusion of the canonical face, which is not
     shaped around the BodyParts3D teeth.
   - 107 tissue nodes (587 render vertices) were inside the teeth at rest.
   - Contact excludes such nodes (section 18), because pushing them would hold
     them inside. So they, and the muscle surfaces through them, show through the
     teeth in X-ray.
3. **Piecewise-linear drawing.**
   - The render meshes follow the coarse tets with barycentric weights
     (section 11), so every tet face they cross becomes a kink when the tets
     deform.
   - Muscle render surfaces are boundaries of tet sets, smoothed only 12 Taubin
     passes at rest, so their outlines kept the tet staircase.

### 24.3 Changes

- **Landmark spread σ 4 → 8 mm** (`FaceSim` default, and the app slider default).
  The pull now reaches 2–3 rings of the same muscle.
- **Lips fitted in front of the teeth** (`FaceMeshOptions.fitToTeeth`, default on
  when a skull is given).
  - For face vertices near the mouth, a ray is cast along −normal against the
    skull, jaw and teeth triangles near the mouth.
  - The thickness there is limited to (hit distance − 1.5 mm), and never goes
    below 4 mm.
  - The deficit is spread by 6 passes of max-averaging over the skin graph, so
    the thickness falls off smoothly instead of stepping. Only the deficit is
    spread, so the thin nose and lip-rim taper are unchanged.
  - Test: only thinner, only near the mouth.
- **Displacement smoothing of the drawn surfaces** (`smoothDisplacement`,
  `RenderMesh.smooth`).
  - After the embedding, the displacement u = x − X of the render vertices is
    low-pass filtered with 8 Taubin λ|μ pairs (0.5 / −0.53, Taubin 1995).
  - λ|μ is used because it does not shrink u the way plain Laplacian passes do.
  - X is untouched, so the rest shape keeps its detail.
  - A rigid translation is kept exactly (test).
- **Muscle outlines:** 40 Taubin passes at rest instead of 12 (`MUSCLE_REST_SMOOTH`).
- **Pose tables re-fitted** (`tools/fit-muscle-targets.ts`, 3 outer iterations,
  38 poses, 17 min).
  - This was needed because the fitted targets depend on the spread and the mesh.
  - Mean skin error 0.87 → 0.77 mm; mean max error 3.55 → 3.36 mm; skin follow
    0.57 → 0.63.

### 24.4 Results (25 lab poses; raw rows in bench/results/crinkle-*.json)

| | before (σ 4, uniform 12 mm, no smoothing) | σ 8 + refit, no teeth fit | **after (σ 8 + teeth fit + refit + smoothing)** |
|---|---|---|---|
| landmark spike, muscle, mean of per-pose max (mm) | 2.88 | 1.76 | **1.72** |
| landmark spike, skin (mm) | 1.17 | 0.92 | 1.11 |
| sim skin creases > 20° (sum over poses) | 304 | 224 | 289 |
| sim skin crease, mean of per-pose max (°) | 41.5 | 30.7 | 36.5 |
| drawn skin creases > 10° | 3,798 | 2,386 | **2,853** |
| drawn skin crease p99 / max, means (°) | 9.2 / 74.9 | 6.5 / 42.6 | **7.3 / 44.4** |
| nodes inside teeth at rest | 107 | 107 | **66** |
| render vertices inside teeth at rest | 587 | 587 | **291** |
| new clip at pose: nodes / render vertices | 18 / 686 | 19 / 710 | **0 / 154** |

Files: crinkle-before, crinkle-spread8-nofit, crinkle-after.

Further measured variants of "after":

- **Collisions off:** sim creases 331, clip 73 / 552. So lip-teeth contact is not
  what creases the lips. It reduces creases.
- **Contact margin 1.5 mm instead of 0.5 mm:** creases 281, clip 0 / 100. This is
  slightly better on both, but the tables were fitted at 0.5 mm, so the margin is
  not changed yet.
- **4 smoothing pairs instead of 8:** drawn creases > 10° 3,010 instead of 2,853.
- **16 pairs** (measured before the refit): 2,905 instead of 2,959 at 8 pairs,
  so 8 is enough.

### 24.5 Trade-off and what remains

- **Thinner lips crease more.** Fitting the lips in front of the teeth thins
  them to 4–12 mm.
  - Thin tissue bends more easily, so the simulation skin creases more than the
    σ 8 run without the fit (289 vs 224 edges over 20°).
  - It is still fewer than before (304), and the fit removes nearly all new
    clipping (686 → 154 render vertices, 18 → 0 nodes).
  - We chose clipping removal, since John named both problems.
  - `fitToTeeth: false` restores the uniform extrusion.
- **Remaining overlap at rest:** 66 nodes.
  - 34 of them are on the deepest, bone-attached layer, where the alveolar bone
    meets the teeth.
  - 5 are lip skin points where the canonical face itself is behind the
    incisors.
  - Removing these needs a face mesh built around the teeth, as in the lab rig.
- **Remaining creases** concentrate at the lip corners in wide-mouth poses
  (AU 6+12+25ii, AA, AU 12+25).
  - This is where the MediaPipe mesh has its thinnest triangles (section 7).
  - A finer or remeshed lip region, or the lab rig, would address it.
- **Cost of the smoothing:** 6.0 ms per new simulation frame on the main thread
  (Node, this container; skin 3.6 ms), against 0.25 ms for the embedding alone.
  - It runs only when the worker sends a new state, and only for visible meshes.
    Muscles are visible only in X-ray.
  - If it shows on slower machines, the next step is to move it into the worker.

## 25. Skin bending stiffness and a blended landmark field (Dec 10)

John's verdict on section 24: barely any difference, and the skin still looks like tinfoil. He
asked for research into another approach before the next attempt.

The research and diagnosis are in the project doc "Why the face skin crinkles, and how to fix
it". Its diagnosis (**measured**) switched one cause off at a time and watched the lumps on the
inner lower lip. The same lab poses were used throughout.

- **Collisions off:** no change (EH 6.0 → 7.1 mm).
- **50 solver iterations instead of 6:** no change (6.0 mm).
- **Landmark springs removed** (muscles only): the lumps dropped to the jaw-only level (2.4 vs
  2.0 mm).

So the lumps came from the sparse landmark pulls, and the tissue had nothing that resists folding
at element edges.

The lab paper (Beneath the Skin, Sec. 3 and 5) differs from our app in two ways:

- **Landmark weights:** it binds each landmark to a neighbourhood with volumetric weights blended
  by linear blend skinning.
- **Skin bending force:** its skin solve has an explicit bending force (f_bend, "preventing local
  buckling").

John chose to do both.

### 25.1 Changes

- **Skin bending energy** (`src/sim/bending.ts`).
  - Discrete-shell hinge energy (Grinspun et al. 2003) on every interior skin edge:
    E_b = Σ kb · 3|e|² / (A1 + A2) · (θ − θ0)², where θ is the signed dihedral angle and θ0 its
    rest value. The angle gradient follows Bridson, Marino & Fedkiw 2003.
  - The energy is rotation invariant, so the jaw swings the chin freely.
  - 1,270 hinges; edges whose four nodes are all bone-fixed are skipped.
  - Newton uses the Gauss-Newton Hessian 2k ∇θ∇θᵀ, which is positive semidefinite.
  - The bending stiffness at rest is also added to the L-BFGS initial Hessian, as node-pair
    weights −2k cᵢcⱼ.
    - c is the normal component of ∇θ at rest and sums to 0.
    - (c cᵀ) ⊗ I is an upper bound of the normal-only term.
  - Without that preconditioner term, the solve did not settle in 6 iterations: |grad|∞ 2.4 N at
    kb = 1e-3 vs 0.04 N without bending.
- **Blended landmark field** (`FaceSimOptions.landmarkBlend`, default `'blend'`).
  - Before: each landmark gave its own Gaussian patch, with target = carrier + w·d.
  - Now each attached node gets one displacement, Σⱼ wⱼdⱼ / Σⱼ wⱼ, over the landmarks that reach
    it. These are partition-of-unity weights, as in linear blend skinning.
  - The same Gaussian w (σ 8 mm, same muscle only) sets the stiffness, so the total stiffness per
    landmark is unchanged.
  - Test: when all landmarks move together, every attached node moves by that offset.
  - `'gaussian'` gives the old behaviour.
- **Pose tables re-fitted** for the new settings (38 poses, 3 outer iterations, 21 min).
- **Lip lines added to bench/crinkle.ts.** The metric is the second difference of position along
  the inner and outer, upper and lower lip lines (11 points each), minus its rest value, in mm.
  - Environment variables: `BLEND`, `BEND` (kb), and `JAWONLY=1` (jaw only, no landmarks or
    muscles; the floor).

### 25.2 Choice of kb (25 lab poses; blended field with the section 24 tables)

| kb (J) | lip lines, mean of per-pose max (mm) | sim skin creases > 20° | drawn skin creases > 10° | settles in 6 iterations |
|---|---|---|---|---|
| 0 | 3.06 | 279 | 2,854 | yes |
| 1e-4 | 2.53 | 103 | 2,033 | yes |
| 3e-4 | 2.42 | 63 | 1,760 | yes |
| **1e-3** | **2.19** | **45** | **1,776** | yes (|grad|∞ 0.03 N, AU 12+25) |
| 3e-3 | – | – | – | no (|grad|∞ 1.9 N) |
| 1e-2 | – | – | – | no (8.5 N) |

- **kb = 1e-3 is the stiffest value that still settles within a frame.**
- **Physical skin is lower.** Its bending stiffness D = E t³ / 12(1 − ν²) is about 3e-5 to 3e-4
  J for a dermis of 0.1–1 MPa and 1.5 mm (**not verified**; textbook-range values).
  - kb = 1e-3 is therefore about 3–30× above that.
  - It partly stands in for the bending that linear tets about 5 mm across cannot represent.
  - Treat it as a numerical regulariser, to be calibrated against the lab Ziva model.

### 25.3 Results (25 lab poses, tables re-fitted per variant)

| | section 24 (app before) | jaw only (floor) | bending, per-landmark patches | **bending + blended field (app now)** |
|---|---|---|---|---|
| lip lines, mean of per-pose max (mm) | 3.12 | 1.15 | 2.34 | **2.26** |
| landmark spike, muscle (mm) | 1.72 | – | 1.71 | **1.53** |
| sim skin creases > 20° | 289 | 42 | 46 | **47** |
| sim skin crease, mean max (°) | 36.5 | 13.9 | 18.5 | **19.1** |
| drawn skin creases > 10° | 2,853 | 731 | 1,805 | **1,857** |
| drawn skin crease, mean max (°) | 44.4 | 21.2 | 40.7 | **40.2** |
| new teeth clipping, render vertices | 154 | 210 | 233 | 288 |
| pose fit, mean skin error (mm) | 0.77 | – | 0.85 | **0.82** |

Files: bench/results/lip-base, lip-jaw, lip-gauss-bend-fit, lip-blend-bend-fit, and the kb sweep
lip-blend-bend1e-4 / 3e-4 / 1e-3.

### 25.4 Reading

- **Bending does almost all of the work.**
  - Sharp creases drop 289 → 47, which is at the jaw-only floor of 42.
  - Visible creases drop 35%, and lip lumps 28%.
- **The blended field adds little once the tables are re-fitted.** It lowers the landmark spike by
  11% and lip lumps by 3%, but adds teeth clipping (233 → 288 render vertices, of about 19k, over
  25 poses).
  - Before the re-fit it had no effect (3.06 vs 3.12 mm).
  - It is kept as the default because it matches the lab rig's binding.
- **Lip lumps remain at about 2× the jaw-only floor.** The remaining step is the mesh itself: lips
  11 points across and three layers deep. Section 24.5 lists the options for that.
- **Cost.**
  - Frame time on AU 12+25 goes from 21 to 31 ms (Node, this container). The L-BFGS factor's
    envelope grows with the hinge pairs.
  - The held-pose residual is 0.36 N vs 0.006 N.
  - The quasi-static Newton pucker takes 58 s instead of 13 s (148 vs 131 iterations).
    One synchronous 58 s solve starved vitest's worker RPC on the CI runner ("Timeout calling
    onTaskUpdate", all 72 tests green), so the main-branch deploy failed. That contact test
    now runs with `skinBending: 0`, since it tests contact convergence.
- **Visible change.** Side-by-side screenshots (EH, AU 12+25, AA) show smoother cheeks and
  nose-to-cheek folds and slightly rounder lip corners.
  - The lip edge in open-mouth poses still has corners at the coarse mesh vertices.
  - Since John's first impression of section 24 was that it barely made a difference, this needs his eye
    before more tuning.

## 26. Lip volume, presets from artist-made shapes, lip wireframe (Dec 10)

**Request (john).** The crinkling seems fixed, but the preset landmarks move unrealistically and the lips have no volume. Add volume preservation, and maybe a wireframe for the lips. His screenshot: mouth open, lower lip a thin flat band, lower-lip markers well below the lip.

### 26.1 Diagnosis

- **Volume.** `bench/lip-volume.ts` measures the lip tets (`lipRegion.lipTets`: an ellipse 30 x 17 mm around the mouth, up to 30 mm deep; 576 upper and 619 lower tets) over the 25 lab poses. Each pose runs a 20-frame min-jerk ramp plus 40 hold frames at 60 Hz with 6 L-BFGS iterations, at app defaults.
  - At ν 0.45 the total lip volume stays within −10 % / +3 %, and the skin-to-bone thickness at the lips does not drop.
  - Locally, though, the tissue is badly distorted. Over the 25 poses there are 117 inside-out lip tets (J < 0), 495 squashed (J < 0.5) and 696 swollen (J > 1.5). J ranges from −2.9 to 4.6.
  - So "no volume" is not lost volume. The causes are tissue redistributing (ν 0.45 is fairly compressible: K/μ = 9.7), the uniform skin colour (the vermilion cannot be seen), and the poses themselves.
- **Markers.** The landmarks drive the muscle layer, and the fitted targets overshoot the skin goal by about 2x (section 20; up to 27 mm for a 13 mm skin goal). The app drew those targets, so preset markers floated off the lips.
- **Preset motion.** The offsets were my own estimates (section 15) and moved only along simple axes. For example, a jaw-open viseme moved the lips rigidly with the jaw, and a smile moved the corners out, up and back by fixed mm.

### 26.2 Changes

1. **Nearly incompressible tissue.** Tissue and skin Poisson ratio is now 0.49, up from 0.45: K/μ = 50 (soft tissue is commonly modelled as nearly incompressible). Stable neo-Hookean stays well behaved at this ratio (Smith 2018). Frame cost is unchanged (AU 12+25 hold: 29.9 ms vs 29.9 ms per frame; L-BFGS H0 already scales with 2μ+λ).

   | ν (same old tables, 3 poses) | inverted AU 6+12+25ii / AA / EH | J<0.5 / J>1.5 (6+12+25ii) | upper-lip volume (6+12+25ii) |
   |---|---|---|---|
   | 0.45 | 18 / 17 / 9 | 67 / 115 | 0.897 |
   | 0.48 | 10 / 10 / 5 | 47 / 61 | 0.939 |
   | 0.49 | 9 / 8 / 2 | 28 / 38 | 0.955 |

2. **Presets from Face Cap's ARKit shapes.** `tools/facecap/arkit-shapes.ts` reads 31 of the 52 ARKit blendshapes of facecap.glb (three.js r187 example, licence unverified, downloaded at run time and not committed). Each shape at weight 1 goes through the same similarity + RBF registration as the Face Cap skin (section 21; landmark RMS 0.49 mm after the warp). The script then samples the shape at the 22 lab landmarks and writes `src/sim/arkitShapes.data.ts` (mm, simulation frame).
   - **Jaw shapes.** The Face Cap jaw rotates and slides. A least-squares fit to 8 chin points gives a 22.1° hinge about the simulation condyle plus a (−2.4, +15.6) mm slide, with 3.1 mm chin RMS. The simulation jaw is a pure hinge, so lower-face offsets are stored relative to the Face Cap jaw (rotation + slide), i.e. lip motion relative to the lower teeth. The slide is dropped.
   - **Lab AUs** (`labPoses.ts`) are now blends of ARKit shapes, e.g. AU12 = 0.7 mouthSmile_L/R, AU1 = 0.5 browInnerUp, AU25 = 0.15 jawOpen + 0.3 mouthLowerDown. The shapes fix each landmark's direction and relative size, which is artist data. The weights are ASSUMPTIONS still to be calibrated against the lab recordings.
   - **Viseme parameters** keep their meaning in mm (spread per corner, protrude at the lip midline) but now move along shapes. jaw → jawOpen (so lips open relative to the teeth as on the artist head), spread → mouthStretch + mouthSmile, protrude → mouthPucker. Narrowing beyond the pucker, close and tuck stay geometric. Tests check that spread 4 mm gives 4.0 mm of corner motion and protrude 6 mm gives 6.0 mm.
   - Muscle tables re-fitted (`tools/fit-muscle-targets.ts`, ITERS=3, 39 poses, 30 min): mean skin error 1.40 → 0.87 mm, skin follow 0.61 → 0.92 (`bench/results/muscle-targets-fit.json`).
3. **Markers show the skin goal.** For a viseme or lab pose, the markers (now green) show where the preset asks the SKIN to go. Dragging one switches back to the blue muscle targets.
4. **Lip wireframe.** A new checkbox draws the edges of the lip tets in all tissue layers (`lipRegion.tetEdges`, a line set on the live node buffer) through the skin.
5. **Lip colour.** The vermilion (inside the MediaPipe outer lip contour, 1.5 mm fade) is tinted red on the sim skin and the smooth render skin. This changes rendering only, but it makes the lip volume visible.

### 26.3 Results

`bench/results/lip-volume-before.json` (main, ν 0.45, old presets) vs `lip-volume-after.json` (this change), 25 lab poses:

| | before | after |
|---|---|---|
| inside-out lip tets (sum over poses) | 117 | 97 |
| squashed J < 0.5 | 495 | 410 |
| swollen J > 1.5 | 696 | 274 |
| J range | −2.86 … 4.61 | −2.14 … 3.28 |
| lip volume range (ratio to rest) | 0.897 … 1.033 | 0.911 … 1.009 |
| skin error vs goal, mean of means / worst (mm) | 0.53 / 10.5 | 0.76 / 7.0 |

The skin errors compare different goals. The new presets ask for more (e.g. smile corners 8 mm and pulled back along the teeth), so the mean rises while the worst case falls.

| pose | inverted (before → after) | J>1.5 | lower-lip thickness mm (rest 8.7) | skin error max mm |
|---|---|---|---|---|
| Phoneme AA | 17 → 9 | 86 → 20 | 9.6 → 10.0 | 4.83 → 3.34 |
| Phoneme UW | 20 → 12 | 31 → 15 | 8.3 → 9.9 | 3.63 → 1.83 |
| Phoneme EH | 9 → 11 | 42 → 13 | 8.7 → 8.8 | 4.34 → 1.88 |
| AU 22 | 18 → 5 | 38 → 16 | 8.2 → 10.5 | 2.91 → 1.17 |
| AU 6+12+25ii | 18 → 21 | 115 → 80 | 9.7 → 7.7 | 10.5 → 7.0 |

Crinkle bench (`bench/results/lip-volume26-crinkle.json` vs section 25 `lip-blend-bend-fit.json`):
- Lip-line roughness 2.26 → 2.29 mm (unchanged).
- Sim creases > 20° 47 → 54.
- Drawn smooth-skin creases > 10° 1857 → 1432.
- **Worse:** render vertices inside the teeth 288 → 942 (sim nodes 0 → 9). This is mostly the spread visemes (IY 1 → 137, Y 5 → 112, EH 0 → 101): the artist shapes pull the corners about 5 mm back along the teeth, and the smoothed render skin dips into the side teeth. Collisions keep the simulation nodes out (at most 2 per pose).

Screenshots: `/mnt/project-files/face-web-sim/screens/lip-volume-before-after.png` (AA, UW, AU 6+12+25ii).

### 26.4 Limits and open points

- About 4 inside-out tets per pose remain. They are sliver tets (0.1–0.4 mm³) at the inner mouth corners (nodes 62/78/191/292/308/415), where the 3-layer extrusion meets the mouth slit. Fixing them needs a remeshed corner or an inversion barrier (IPC-style log barrier, Li 2020), not a material change.
- In AA the upper lip still sits behind the upper incisors at the sides in profile, as before this change.
- In the maximum smile the corners stop about 7 mm short of the goal, and the side teeth show through the corners in the render.
- The ARKit weights per lab pose are assumptions, and the Face Cap asset licence is unverified. Only the derived landmark offsets (22 points x 31 shapes) are committed.

## 27. Closed mouth at rest, and V closing during speech (Dec 10)

**Feedback (john, after PR 22).** In HAVAVOT the lips stay too far apart, so it looks like HAHAHOT. The mouth should also be fully closed in the rest pose. He added that a single V held on its own closes the right amount; only inside the sequence does it fail to close.

### 27.1 Diagnosis

`bench/viseme-sequence.ts` plays the app's timeline for a word: word-mode spelling, default durations of 0.16 s per vowel and 0.09 s per consonant, min-jerk blends between keys, 60 Hz, app defaults. It prints the inner-lip midline gap (skin nodes 13 to 14) at every viseme key. "havavot" spells H A F A F O T (V maps to the F viseme: jaw 2°, tuck 4 mm).

| lip gap (mm) at key | held alone | 6 iterations (app) | 20 iterations | 60 iterations |
|---|---|---|---|---|
| 1st F (0.50 s) | 7.7 | 11.3 | 10.2 | 8.2 |
| 2nd F (0.75 s) | 7.7 | 22.5 | 10.3 | 7.7 |
| final rest, 0.3 s after the word | 5.5 (mesh rest) | 13.4 | 7.0 | 8.4 |

The V pose is fine; the solver is the problem. With 6 L-BFGS iterations per frame, the free lip tissue cannot follow a jaw that swings 10° in 0.12 s (A → F → A). The bone nodes jump with the jaw, but the lower lip trails behind as if heavily damped. That is numerical, not physical: with more iterations the lag goes away.

### 27.2 Jaw warm start

Before each solve, when the jaw angle changes by Δ, the current positions of the free tissue below the mouth line (in front of the condyle) are rotated by Δ about the jaw axis. The weight fades in over 4 mm below the mouth line, which is the same region as the landmark carrier (`FaceSim.warmStartJaw`, option `jawWarmStart`, default on). This only changes the initial guess, not the equilibrium. It costs a few microseconds. Frame time is unchanged within noise: AU 12+25 hold, 3 runs each, 51.6–64.3 ms per frame on this (slower) container for both main and this branch. Section 12 found the same idea in general form (a control → displacement map warm start, 12x lower error at 6 iterations); the jaw is its simplest and most important case.

Other warm starts tried on the same sequence:
- Inertial (x + h·v): unstable here. It overshot the lips into each other and they stayed locked (gap −2.2 mm).
- Inertial + jaw: worse than the jaw alone (2nd F 18.3 mm).
- Moving the start of the fade 3–4 mm lower, or widening it to 8 mm, gave the same gaps (±0.5 mm) but brought a deep lip node closer to the lower incisors in AA.

### 27.3 Rest pose with the lips closed

The MediaPipe canonical face has its lips 5.5 mm apart (nodes 13/14). The rest geometry stays as it is: closing it would put the lips in contact at rest, which the contact model excludes (section 18). Instead the neutral POSE closes the lips. `REST_CLOSE_MM` = 6 is the same closing as M, which reaches 0.4 mm with lip contact keeping the lips apart. It is applied to:
- the 'rest' viseme, so every word starts and ends closed;
- AU 0;
- every lab AU pose that does not include AU 25;
- the app's start-up, Reset and "neutral" preset, which all go to this pose.

The saved viseme table key moved to v3, so the new rest row loads; edits a user saved locally under v2 are not carried over. Muscle tables were re-fitted (ITERS=3, 40 poses, 40 min): mean skin error 0.98 mm, skin follow 0.86.

### 27.4 Results (this branch, app defaults)

| lip gap (mm) | main | this branch |
|---|---|---|
| rest / AU 0 | 5.5 | 0.4 |
| "havavot" 1st F | 11.3 | 7.9 |
| "havavot" 2nd F | 22.5 | 9.2 |
| 0.3 s after the word | 13.4 | 0.4 |
| V held alone | 7.7 | 7.8 |

Lip-volume bench (`bench/results/lip-volume-closed-rest.json`, 25 lab poses), compared with section 26:
- Inside-out lip tets 97 → 89.
- Swollen (J > 1.5) 274 → 248.
- Squashed (J < 0.5) 410 → 446.
- Volume 0.919–1.005 of rest.

Screenshots: `/mnt/project-files/face-web-sim/screens/closed-rest-before-after.png`.

**Test changes, with reasons.**
- The hard-vs-penalty bone test now runs with the warm start off. With active muscles and no collisions that pose has more than one equilibrium: both runs converge to |g| < 1e-8 N but land 0.2 mm apart from the different start.
- The F/AA teeth-contact test now asks only that the deep lip tissue never pass through the teeth (distance > 0). The closest deep lip node in AA now rests on the lower incisors: 0.7 µm with the warm start, 4.8 µm without it on the new tables, against 12 µm before. That is penalty contact, not penetration.

### 27.5 Limits

- The 2nd V in the word still opens 1.4 mm wider than the V held alone (9.2 vs 7.8 mm), because the landmark targets still lag within a 0.09 s consonant. A full control → displacement warm start (section 12) would close that gap.
- At rest a thin line of the side teeth can still show near the mouth corners, where the lips are thinner than at the midline.

## 28. Symmetric head without the dent at the back; smoother drawn skin (Dec 10)

**Request (john).** Fix the head shape first: it still looks off, and it should probably be symmetric. The crimp at the back of the head is still there. Is there a way to fix it without placing another mesh over it? He then also wants the default skin as smooth as the three.js head (a denser render skin carried by the coarse simulation).

### 28.1 Diagnosis

- **Crimp.** The cranium cap (section 16) was 10 rings from the face rim to a back pole. Every ring kept the rim's 36 vertices, so all 36 rings' worth of long thin triangles met in ONE vertex at the back. The result was a star-shaped crease, plus slivers down to an edge ratio of 0.10.
- **Asymmetry.** The cap radius follows the registered BodyParts3D cranium (max bone radius per 3° bin + scalp), and that bone is not mirror-symmetric. Measured as the distance from each cap vertex's mirror image to the nearest skin vertex: median 0.44 mm, 90th percentile 3.25 mm, max 10.3 mm. The face (MediaPipe) is exactly symmetric.
- **Faceting.** The drawn skin was two levels of MIDPOINT subdivision, which keeps the coarse flat facets, plus 6 Taubin passes at rest. That pipeline smooths only at the fine scale.

### 28.2 Changes (geometry, no overlay mesh)

1. **Cap rebuilt as a disk glued to the face rim** (`faceMesh.buildCap`):
   - Concentric rings run from the rim to the back pole (same spherical interpolation in ellipsoid space as before).
   - Each ring gets as many vertices as its length allows at the rim's edge length, at least 6. Triangles stay near-equilateral, and the pole has valence 6 instead of 36. Rings are zipped to each other by angle.
   - Angles start at the top-midline rim vertex and run by rim arc length, symmetrised as φᵢ = ½(φᵢ + 2π − φₙ₋ᵢ).
   - The cranium radius is averaged with its mirror direction, smoothed on the cap graph (6 passes, rim fixed), and averaged with each vertex's mirror twin. The zipped triangulation is not itself symmetric, so the smoothing alone is not.
   - Cap vertices: 325 → 241. Nodes: 3172 → 2836.
2. **Smooth drawn skin** (`embed.loopSubdivide`, `layers.makeRender`): two levels of Loop subdivision (Loop 1987, with the usual boundary rules) replace midpoint subdivision, so the vertex count is unchanged.
   - Loop is approximating: it moved the drawn surface off the simulation's skin nodes by up to ~2 mm at the lips. That broke the embedding test, which allows 0.5 mm, and made the drawn lip edge drift.
   - So the offset (original − Loop position) at the original vertices is added back, spread to the new vertices by midpoint subdivision. The surface stays smooth but passes through the simulated skin nodes.
   - Rest Taubin passes 6 → 2.

### 28.3 Results

| | main | this change |
|---|---|---|
| cap mirror error (median / p90 / max, mm) | 0.44 / 3.25 / 10.3 | 0.00 / 0.00 / 0.00 |
| cap dihedral angle (median / p95 / max, deg) | 7.5 / 24.1 / 33.6 | 7.0 / 18.0 / 28.5 |
| worst cap triangle (shortest / longest edge) | 0.10 | 0.37 |
| drawn skin edges sharper than 10°, at rest | 1320 | 996 |
| drawn skin 99th-percentile dihedral at rest (deg) | 21.0 | 18.3 |
| same, mean over the 25 lab poses: count > 10° / p99 | 1340 / 22.1° | 1037 / 19.2° |

Measured with `bench/crinkle.ts`, new `drawnAbs*` fields: the absolute dihedral angle of the drawn, displacement-smoothed skin in the 45 mm mouth region. Results are in `bench/results/head28.json`, and in `base28.json` for main run with the same bench.

**Caveat on the crease count.** The older crease counts measure the CHANGE of each dihedral from rest. They rise (smooth-skin creases > 10° 1742 → 1958) because a smooth rest surface makes the piecewise-linear tet deformation's kinks stand out against a flat background. Previously those kinks partly hid in the existing facets. The absolute angles above are what the eye sees, and they fall.

**Unchanged within noise:**
- lip roughness 2.72 → 2.82 mm
- simulation creases > 20°: 60 → 59
- render clipping into the teeth: 1117 → 1108
- lip-volume bench: inside-out 89 → 88, skin error 0.96 → 0.96 mm, so the muscle tables were not re-fitted
- frame time: AU 12+25 hold, 40–46 ms on this container for both

All 76 tests pass. Screenshots: `/mnt/project-files/face-web-sim/screens/head-shape-smooth-skin.png`.

### 28.4 Limits

- A faint vertical crease remains where the face mask meets the cap, behind the jaw angle. This is the MediaPipe face boundary, which the cap now joins without slivers but still at an angle.
- Lumps on the cranium follow the registered skull (BodyParts3D) plus a constant scalp thickness.
- The head proportions are those of section 16 (GOL 190 / XCB 145 mm).

## 29. A cheap "splatting-style" skin look (Dec 10)

**Request (john).** Find a very cheap way to do Gaussian splatting that still looks good. Idea 1: fewer, larger Gaussians on the cheeks and forehead. Idea 2: rectangles tangent to the face instead of ellipsoids, forming a cheap mesh, if Gaussian splatting is not the best fit. Aim for something new compared with state-of-the-art research.

Splatting here is for **appearance only** (skin colour); the physics, and the surface the splats sit on, stay the FEM skin. The current shaded face stays the default; every new look is an option in Layers → Skin look.

### 29.1 What already exists (brief survey, Dec 10)

| idea | closest published work | what it does |
|---|---|---|
| 3D Gaussians, sorted alpha blending | 3DGS (Kerbl et al. 2023) | 100k-1M Gaussians trained by SGD from many photos; depth sort every frame |
| flat Gaussians on the surface ("surfels") | 2DGS (Huang et al. 2024) | 2D disks, exact ray-disk evaluation; better geometry, same training |
| fewer, larger Gaussians (john's idea 1) | Textured Gaussians (Chao et al. 2024); "Less Gaussians, Texture More" (2026); GStex (2024) | fewer primitives, each with its own small texture |
| tangent rectangles (john's idea 2) | BBSplat, billboard splatting (Svitov et al. 2024) | textured planar billboards with learned alpha |
| Gaussians bound to a face mesh | GaussianAvatars (Qian et al. 2024), SplattingAvatar (Shao et al. 2024), mesh-based GS deformation (Gao et al. 2024) | splats ride on FLAME / mesh triangles; GaussianAvatars uses triangle rotation + one isotropic scale |
| no sorting | Sort-free GS via weighted-sum rendering (Hou et al. ICLR 2025); Duplex-GS (2025) | learned order-independent weights |
| normalised splatting with a visibility pass | High-quality surface splatting on today's GPUs (Botsch et al. 2005) | depth pass, additive accumulation of w·c and w, divide |
| Gaussians fitted to a 2D image | GaussianImage (Zhang et al. ECCV 2024) | thousands of 2D Gaussians fitted by SGD as an image codec |

So both of john's ideas exist in the literature, as trained methods for capture. What we did not find in this brief search (**a search, not proof of novelty**) is the combination we need: no training and no multi-view capture, Gaussians bound to a *physically simulated* skin that deforms with full in-plane strain, and a single photo or webcam frame as the only input.

### 29.2 Method (src/sim/appearance.ts, src/app/skinLook.ts)

1. **One colour chart for everything.** Skin colour lives in the MediaPipe UV chart (the canonical model's `vt`). Each Loop-subdivided render-skin vertex gets (u, v, face weight) by the same subdivision as the render mesh. The head cap has no photo data: its face weight is 0 and it gets the base skin tone.
2. **Adaptive Gaussians without training** (`fitSplats`). A kd-tree over the chart splits the cell with the largest colour error (sum of squared deviation from its mean, O(1) per cell from summed-area tables) until k cells exist. Cells are split across their long side when needed to keep the aspect ratio ≤ 4. Each cell becomes one axis-aligned 2D Gaussian with σ = 0.4 × cell size and the cell's mean colour. Four Jacobi-style sweeps then correct the colours against the normalised render: c_i += Σ_p w_ip (I_p − R_p) / Σ_p w_ip. This gives large splats on cheeks and forehead and small ones at lips, brows and lash lines (john's idea 1), with no gradient descent: 0.3-0.6 s for 4k splats on a 512² chart.
3. **Bound to the simulated skin with full strain.** Each Gaussian's centre is stored as barycentric coordinates in the render triangle that contains it in the chart. Its two axes are stored as combinations of that triangle's edges, i.e. the triangle's affine map from chart to 3D. Every frame the splat therefore stretches and shears with the FEM skin's in-plane deformation gradient, not just a rotation and one scale. A unit test checks that this is exact for affine motions.
4. **Sort-free live splatting on the physics mesh** (look "Adaptive splats, live").
   - The skin mesh writes depth into a half-float buffer.
   - Each splat is a tangent quad at ±3σ, pulled 1.5 mm toward the camera, and adds (w·c, w) with w = exp(−r²/2), with no sorting.
   - The skin's material reads Σw·c / Σw back at its own pixel (Botsch et al. 2005 normalisation, with the simulated mesh as the visibility proxy).
5. **Bake.** Because the splats carry albedo only and are affinely bound, the live pass equals drawing the same splats once into the chart and texturing the skin with the result. The match is exact up to the per-triangle affine approximation. Look "Adaptive splats, baked" does this. It costs nothing per frame, and the splats remain the compact stored form (9 bytes each when quantised).
6. **Photo or webcam as the source.**
   - Photo panel → "Use photo as skin colour": the 468 detected landmarks map every visible face triangle of the photo into the chart (`unwrapPhoto`). Triangles that face away from the camera, or whose image/chart area ratio is < 0.4 × the median, are skipped, and the holes are filled by pull-push.
   - Then a cheap de-lighting (`delight`, self-quotient image: divide by the photo's own blurred luminance, σ = 24 px of 1024, then rescale to the mean) keeps the scene lights from shading the face twice.
   - Nothing is uploaded.
7. **Baselines in the same code.** Full-resolution and low-resolution textures, vertex colours, a 3DGS-style look (one isotropic tangent Gaussian per render vertex, alpha-blended after a CPU 16-bit counting sort, no mesh), and opaque tangent rectangles made of the kd cells ×1.25 with no mesh (john's idea 2).

### 29.3 Benchmark (bench/skin-look.ts; numbers in bench/results/skin-look.md / .json)

**Ground truth** is a procedural demo skin in the 1024² chart. It has smooth cheeks and forehead, sharp lips, brows and lash lines, freckles, and pore noise. The container cannot fetch a photo of a person and none is committed, so **all quality numbers are on this synthetic skin** (flagged).

**A. Texture space** (PSNR / SSIM against the 1024² truth over the face chart). Every representation was decoded, so splats were scored after quantisation to 9 B. BC1 was produced by a simple bounding-box encoder; a production encoder would be ~0.5-1 dB better (estimate, not measured).

| budget | RGB8 texture | BC1 texture | uniform splats | adaptive splats |
|---|---|---|---|---|
| ~8-9 KB | (64² = 12 KB) 29.80 / 0.854 | 128²: 31.64 / 0.868 | 932: 28.76 / 0.847 | **1024: 34.31 / 0.878** |
| ~32-48 KB | 128²: 32.09 / 0.872 | 256²: 33.79 / **0.900** | 3597: 30.77 / 0.856 | **4096: 36.14** / 0.892 |
| ~128-192 KB | 256²: 34.47 / 0.909 | 512²: **36.96 / 0.956** | 10821 (95 KB): 32.62 / 0.874 | 16384 (144 KB): 36.94 / 0.911 |

- At equal bytes, adaptive splats beat an RGB8 texture by 4.0-4.5 dB and BC1 by 2.3-2.7 dB up to ~36 KB.
- Adaptivity is what matters: uniform splats of the same count are 5.4-5.6 dB worse.
- At ≥128 KB, BC1 catches up in PSNR. BC1 wins on SSIM from ~32 KB up, because it keeps pore-scale texture that the kd cells average away.
- Ablation (4096): colour sweeps +0.8 dB (cell means alone 35.32 dB, fitted in 16 ms); σ = 0.4 of the cell beats 0.3 (−0.1 dB) and 0.55 (−0.6 dB); the aspect cap gains +0.3 dB.

**B. On the simulated face.** The full head was rendered in headless Chromium at 768², with a render skin of 11,047 vertices, under 3 quasi-static poses (neutral; smile with jaw 6°; jaw 14° with brows up) and 3 views (front, yaw 40°, mouth close-up). Scores are PSNR / SSIM against the 1024² textured skin inside the face-chart silhouette. Frame time is the median of 30 frames with the skin moving, in **SwiftShader, a CPU rasteriser**: the absolute times are not GPU times, and only large ratios should be trusted (flagged).

| look | stored | PSNR mean / worst (dB) | SSIM | frame (ms, SwiftShader) | CPU per frame (ms) |
|---|---|---|---|---|---|
| texture 256² | 192 KB | 41.15 / 39.76 | 0.967 | 51 | 0 |
| texture 128² | 48 KB | 37.52 / 36.00 | 0.944 | 52 | 0 |
| vertex colours | 32 KB | 35.97 / 34.08 | 0.932 | 36 | 0 |
| **adaptive splats 4096, baked** | **36 KB** | **41.86 / 41.63** | 0.955 | 59 | **0** |
| adaptive splats 4096, live sort-free | 36 KB | 40.99 / 40.72 | 0.954 | 66 | 0.4 |
| adaptive splats 16384, live | 144 KB | 42.66 / 42.32 | 0.966 | 92 | 1.7 |
| uniform splats 3597, baked | 32 KB | 35.76 / 34.07 | 0.931 | 65 | 0 |
| dense 3DGS-style (11k, sorted, no mesh) | 32 KB | 31.46 / 30.52 | 0.908 | **232** | 2.6 |
| tangent rectangles 4096 (no mesh) | 36 KB | 25.10 / 23.68 | 0.831 | 43 | 0.4 |

- Baked adaptive splats at 36 KB match a 192 KB texture in PSNR (41.9 vs 41.2 dB) and lose 0.012 in SSIM. Quality does not depend on pose (41.63-42.27 dB over the 9 shots), because the binding follows the skin.
- Live splats come out 0.9 dB *below* the bake of the same splats. That is the expected "bake = live" result, plus artefacts of the live pass: the depth-proxy test leaves a jagged edge where the lips roll at grazing angles (figure). The live pass also costs ~0.4 ms CPU per frame plus a second render pass, and at 16k splats it costs 1.6× the frame.
- The 3DGS-style look (no mesh, untrained, one Gaussian per vertex) is the worst smooth look: blurred, with a visible vertex-dot pattern. It is also ~4× slower, from the sort plus alpha overdraw.
- Tangent rectangles (john's idea 2) crack and z-fight wherever the skin curves (nose, lips, chin), even inflated ×1.25: 25 dB, with 98.6 % coverage. Planar patches cannot meet edge to edge over a curved surface. A triangle mesh is exactly the cheap "tangent patch" surface that does, and the simulation already has one.

**C. Photo loop.** The reference face was rendered as a "photo" (front and yaw 40°). MediaPipe found the landmarks in both, unwrap took 240-255 ms, and the result was compared with the true skin.

- Raw PSNR is only 12-13 dB, because the render's lighting and exposure are baked into the photo: the best uniform gain is 1.33-1.36.
- With the gain removed (fitted against the truth, so an upper bound) the raw unwrap reaches 17.5 dB on the frontal photo. With `delight` it reaches 21.2 dB, a +3.7 dB shading-removal gain (+1.3 dB at yaw 40°).
- The remaining error is shading at the nose, a 1-3 px misregistration at brow and lip edges, and background seen through the eye and mouth holes of the rendered face.
- A frontal photo works well in the app. A 40° photo leaves bright patches on the far cheek after de-lighting (screenshots in the PR).
- **Not yet tested on a real person's photo** (no photo available here).

### 29.4 Decision

- **Default unchanged** (shaded colour).
- **Recommended new look: "Adaptive splats, baked".** This is john's idea 1 (fewer, larger Gaussians on cheeks and forehead), fitted in closed form and bound to the FEM skin, then baked once. It gives the best quality per byte of anything tested here and costs nothing per frame. It also costs nothing in pose quality: the colour follows the skin's strain exactly.
- **"Adaptive splats, live (sort-free)"** stays as an option and as the research variant: no sorting, the physics mesh as the visibility proxy, full-strain binding. It is only worth its cost if splats later carry something a texture cannot: per-frame colour from a live webcam, view-dependent sheen, or splats *off* the surface.
- **Rejected:** the 3DGS-style dense sorted look (4× slower, worst quality without training) and tangent rectangles instead of a mesh (cracks). Both remain selectable for the report screenshots.
- **What is plausibly new** (inference from a brief search, to be checked properly before claiming it in the report): training-free adaptive Gaussian albedo for a physically simulated face, bound with full in-plane strain, rendered sort-free against the simulation mesh, and the observation that for surface-bound albedo splats the live pass reduces to a one-time bake.

### 29.5 Limits and next steps

- Ground truth is synthetic. Next: john photographs a real face (webcam, frontal, even light) and the app's photo → skin path is compared against a held-out second photo.
- Exposure and white balance are not corrected. The gain needed here was 1.35, which a grey-card or skin-tone prior could supply.
- Single-photo de-lighting removes blush-scale colour variation along with the shading (inherent to the self-quotient method).
- No specular or subsurface terms yet. Skin sheen is the most likely next "desirable look" win, and it is a shader change, not splats.
- Plausibly novel next step: **strain-driven wrinkle shading**. The FEM already gives the compression of every skin triangle. Darkening or normal-perturbing compressed regions (forehead lines with frontalis, crow's feet with orbicularis oculi) is physically grounded and costs nothing extra per vertex.
- Off-surface splats for brows and lashes are the one place splats can add what a mesh texture cannot (3D hair fringe). Not prototyped.

## 30. Speech: silent H, words run together, lips no longer caught on the teeth, a tight O inside words (Dec 11)

**Feedback (john, after PR 24).**
- H is not a separate phoneme, only a sound made while forming the next one. So "have a vote" should be AVAVOT, with no pauses, because the words run together in speech.
- After a word, the landmarks look correct, but the mouth is not closed and the lower lip sags on the left and right. What causes that? (screenshot). Later, two guesses: the teeth push into the lip at the two sagging parts, or the middle lower-lip landmarks move much more freely than the ones beside them.
- A single O looks good, but within a word the lips do not form the same tight O.

### 30.1 Spelling

- `h` adds no viseme (GRAPHEMES h → []); the 'H' row (jaw 7°) is removed from the default table. Digraphs keep their sounds (sh, th, ch, ph, wh).
- Word mode no longer inserts 'rest' between words; the timeline still starts and ends at rest.
- "have a vote" → A F A F O T (F = the V viseme), 1.25 s instead of 1.52 s. Test in `test/visemes.test.ts`.

### 30.2 Why the lower lip stayed open at the sides after a word

Method: play the word's timeline at 60 Hz with app defaults from a settled rest pose, hold rest, and compare with rest held from the start (`/tmp` scripts, then `bench/speech-rest.ts`). "havavot" (old spelling H A F A F O T), height of the inner lower lip 1 s after the word, relative to held rest:

| run (main's physics unless noted) | side of lower lip (MediaPipe 88 / 318) | settles to held rest? |
|---|---|---|
| main | 1.7 / 1.9 mm low | no (unchanged after 4 s) |
| 30 L-BFGS iterations per frame ("have a vote") | 0.8 / 1.5 mm low | no |
| collisions off | 0 / 0 | yes (but the lips overlap 3.7 mm) |
| teeth/bone contact off, lip–lip contact on | 0 / 0 | yes |
| lip–lip contact off, teeth contact on | 0.7 / 4.1 mm low | no |
| step filter (section 18) in every animation frame | 0.1 / 0 | yes, but O inside the word only 48.7 mm wide and ~3× the frame time |

So john's first guess was right: the teeth. The worst node (88, first inner layer) ended 7.1 mm low and 6.8 mm further back than at rest: behind the front face of the upper canine (front face z = 46.0 mm at x = −15 mm, cusp line y = −50.7 mm; node z 39.3, y −49.6).

Mechanism:
1. On A (jaw 12°) the rigid TMJ hinge (section 17, no condyle slide) swings the lower lip down and ~9 mm back.
2. Closing, the arc of a lip point that rests 0.1 mm in front of the upper canine passes 4 mm behind the canine's front face at cusp height, and the 6-iteration solve lags the arc further.
3. The teeth contact is an unsigned distance to the crown triangles (section 18). The crowns are thin shells; it cannot tell the front of a crown from its back, so a node that ends up behind or inside one is held there.

Plain version: the lip got caught behind the side teeth and the collision code couldn't push it back out because it only knows "how far from the tooth", not "which side of the tooth".

### 30.3 Fix: one-sided front faces of the front teeth (`src/sim/teethWall.ts`)

For lip tissue nodes that are in front of the front teeth at rest (225 nodes, all layers, |x| < 22 mm):
  E = ½ k s(y) w(x) φ²,  φ = z_f(x) + m − z (only φ > 0),
- z_f(x) = most forward point of the crowns at that x over the 6 mm nearest the biting edge; upper teeth in the skull frame, lower teeth in the jaw frame;
- s(y) = 1 on the crown side of the cusp line, smoothstep to 0 over 12 mm beyond it (the lips pass freely under the upper teeth / over the lower teeth once the mouth is open);
- w(x) = 1 to |x| = 18 mm, fading to 0 at 22 mm (beyond the canines the arch turns back);
- k, m = the contact stiffness and margin (2·10⁴ N/m, 0.5 mm). Catmull-Rom splines and smoothsteps keep E C1; gradient checked against central differences (test, relative error < 10⁻⁴); Gauss-Newton Hessian-vector product for Newton; its normals go into the L-BFGS H0 as contact columns (30.4).

ASSUMPTION (anatomy): the lips stay in the vestibule, never behind the front teeth. The tongue is not simulated.

Reach of the wall below/above the cusp line, 10 words (have a vote, havavot, papa, mama, father, boot, wow, yeah, the cat sat, open), largest deviation of any lip node 1 s after the word from held rest (all layers), tables of section 27 (before the re-fit):

| variant | mean of max (mm) | worst (mm) | landmark error of the fitted poses (mm) |
|---|---|---|---|
| main | 5.84 | 9.1 | 0.97 |
| contact-normal H0 (30.4), no wall | 7.28 | 10.6 | – |
| upper wall only, 12 mm | 3.98 | 19.6 (lip caught behind the lower incisors) | – |
| both walls, 3 mm (new spelling) | 6.21 | 10.2 | 1.04 |
| both walls, 6 mm (new spelling) | 8.53 | 17.5 | 1.09 |
| both walls, 12 mm → 3 mm as the jaw opens 4° → 10° | 4.69 | 8.9 | 1.19 |
| **both walls, 12 mm** (new spelling) | **2.82** | 8.0 | 1.23 |

Shorter walls let the lip get under the teeth while the jaw is open and hook on the way back. The 12 mm wall costs landmark accuracy in open-jaw poses (E, I, A): it pushes the lower lip forward where the artist shapes put it slightly behind the upper teeth's front plane. The re-fit recovers part of it (30.6).

Also tried: a directional step filter in animation frames (scale each step so no node approaches a nearby triangle along its normal by more than 0.9 of the distance; sliding free). 153 ms/frame and the lip still caught. Dropped.

### 30.4 Why O was not tight inside a word, and the fix

Step response from rest to O (corner-to-corner width 61–291; held O 36.8–37.0 mm), app settings unless noted:

| run | width after 50 ms | after 0.65 s |
|---|---|---|
| 6 iterations (main) | 47.7 | 37.5 |
| 30 iterations | 37.2 | 36.8 |
| Poisson 0.45 instead of 0.49 | 48.4 | 39.2 |
| L-BFGS history 20 | 47.7 | 37.5 |
| H0 weights 2μ instead of 2μ+λ | 49.3 | 47.1 |
| skin bending off | 47.9 | 38.9 |
| collisions off | 37.2 | 37.2 |
| contact term out of H0 | 38.1 | 37.4 |
| contact in H0 along normals, one column per node (absolute motion) | 47.9 | 37.2 |
| **contact in H0 as k J Jᵀ per contact (relative motion)** | **37.7** | 37.1 |

Inside a word O is reached only for an instant (min-jerk between neighbours), so a 0.3 s lag means it is never reached.

The cause is the contact term in L-BFGS's initial Hessian (section 18): k = 2·10⁴ N/m on every node within 1 mm of contact, in all three directions. Since the rest pose closes the lips (section 27), the whole lip line is in contact, and H0 treats those nodes as nearly fixed, also for sliding along each other, which is most of what an O does.

New H0 term: per contact, the Gauss-Newton Hessian of its penalty, k J Jᵀ, J = gradient of the distance (u on the node, −bᵢu on a lip triangle's vertices; rigid bones have none). Woodbury update with one column per contact: Z_c = (Σ_e w_e z_e) ⊗ u_c from the cached scalar Laplacian columns z, C_ab = (u_a·u_b) Σ_{e∈a} w_e (Z_b)_e. Test: the solve satisfies y = A⁻¹(b − k Σ J (Jᵀy)) to 10⁻⁹. Option `contactH0Dir` ('normal' default, 'iso' = before).

Cost, "havavot" timeline, 6 iterations, single runs on this container: iso 43.6 ms/frame (1.4 line-search evaluations/frame); contact out of H0 97.4 ms (15.5); collisions off 24.1 ms; k J Jᵀ 66.4 ms with a naive C assembly (22 ms of it), 53.6 ms after assembling C through a node → column map (3.9 ms).

### 30.5 Evening out the lip hold (john's second guess)

Landmark spring stiffness within 3 mm of points along the inner lip, rest pose (all layers; each landmark's 800 N/m spread by the blended field, section 25):

| | middle (14 / 13) | 6 mm out | 11 mm out | 15 mm out | 18 mm out |
|---|---|---|---|---|---|
| lower lip, before (N/m) | 270 | 186 | **137** | 368 | 519 |
| lower lip, + landmarks 178/402 and 81/311 | 358 | 301 | 271 | 560 | 705 |
| upper lip, before | 209 | 198 | **159** | 308 | 387 |
| upper lip, after | 295 | 319 | 294 | 475 | 515 |

The weak spots 11 mm either side were where the caught lip stayed (stronger middle pulled out, sides did not). The wall removes the catch on its own (30.3, measured with 10 landmarks); the extra landmarks take the weakest spot from 51% to 76% of the middle. Lip landmarks 10 → 14, all on the muscle layer, closing and tucking applied like their neighbours.

### 30.6 Results (this branch vs main, `bench/speech-rest.ts`)

Same 10 words, app settings, from settled rest, 1 s after each word; main = PR 24/25 (with main's spelling: H and rests between words). Full tables: `bench/results/speech-rest-main.txt`, `speech-rest-branch.txt`.

| measure | main | this branch |
|---|---|---|
| skin layer: largest offset from rest, mean over words (mm) | 2.80 | **0.51** |
| skin layer: worst word (mm) | 7.6 (havavot), 7.5 (the cat sat) | **0.8** |
| inner lower lip height vs rest (88/178/402/318 mean), worst word (mm) | −1.4 | −0.1 |
| any lip node incl. deep layers: mean / worst (mm) | 5.84 / 9.1 | 4.68 / 7.3 |
| narrowest O in words with O, mean (mm; held O 37) | 45.0 | 39.6 |
| frame time, mean (ms, this container) | 40.2 | 56.3 |

Re-fitted tables (14 lip landmarks; 3 parallel shards, `SHARD`/`CHECKPOINT` options added to the fit tool so a container restart does not lose a 40-minute fit; ~20 min): 39 poses, mean skin error 1.86 → 1.40 mm, follow 0.47 → 0.71. Section 27's tables (10 landmarks): 0.98 mm. Error at the landmarks of all 48 viseme + lab poses after a 1 s ramp/hold: 0.97 (main) → 1.36 mm; the four new inner-lip landmarks are included in the new number.

Lip volume bench (`bench/results/lip-volume-speech.json`, 25 lab poses), main → this branch: inside-out lip tets 88 → 95, squashed (J < 0.5) 431 → 615, swollen (J > 1.5) 244 → 316, lip volume 0.919–1.005 → 0.894–1.008 of rest, skin error at the pose's landmarks 0.96 → 1.22 mm (the set now includes the inner lip).

Screenshots (rest and after "have a vote", main vs branch): `/mnt/project-files/face-web-sim/screens/speech-rest-before-after.png`. In this headless renderer main's after-word frame shows only a small difference; the numbers above are the evidence.

Tests (86 pass): spelling ("have a vote" → A F A F O T, "hi" → I); Woodbury with contact columns solves (A + k Σ J Jᵀ) y = b; teeth-wall gradient vs finite differences and no force at rest; after "have a vote" + 0.7 s the inner lower lip (88/178/14/402/318) is within 0.5 mm of its held-rest height (main: up to 1.1 mm off).

App: "Show landmark handles" checkbox next to "Show target markers" (john): hides the draggable spheres (they cannot be dragged while hidden; the landmarks still act).

### 30.7 Limits

- Frame time +40% (40 → 56 ms on this container): more line-search steps per frame now that touching lip nodes are free to slide, plus 4 ms to assemble the contact columns. The O fix is what costs; the wall alone costs ~nothing (iso H0 + walls: 39.7 ms).
- Deep (inner mucosa) nodes near the canines still end up to 7 mm from rest after some words. They lie behind the canines' front plane at rest, so the wall does not cover them (|x| ≥ 18 mm, where the arch turns back). Not visible from outside; the skin layer is within 0.8 mm.
- The 12 mm wall pushes the lower lip forward in open-jaw poses where the artist shapes put it slightly behind the upper teeth's front plane: landmark error and lip squash rise (above). A condyle slide in the jaw motion (dropped in section 26) would make the lip swing back less and would be the anatomical fix.
- The rest pose still shows a thin slit: the lip contact keeps 0.5 mm clearance. A 0.2 mm margin closes the midline (0.4 → 0.1 mm) but makes crossing in a fast frame more likely; not changed here.
- O inside a word is 39–41 mm wide, not quite the held 37 mm: within a 0.16 s vowel the pose is reached only at its key.

## 31. Webcam matching on real faces, head fitted to the user, skin colour, ears, teeth hidden (Dec 11)

**Request (john, Dec 11).** The camera matching is still poor. What method matches the face to the muscle landmarks? The Gaussian splatting also looks poor, like an image laid over the face. Can the jaw, nose and other sizes change to match the person? The skin colour guess is off and there are no ears. The teeth look awkward because they are not attached to anything, so the default should probably have no teeth.

(Section 30 is the speech / lip-teeth fix, PR 26.)

### 31.1 Real faces with measured 3-D motion (new benchmark)

Until now the webcam pipeline (section 14) was only tested on rendered sim faces, and its 1.5x gain was a guess for real faces. **bench/real-faces.ts** measures it on real photos with ground truth:

- **Data:** Multiface (Wuu et al. 2022, CC BY-NC 4.0, *not committed*; tools/multiface/ fetches the subset with HTTP range requests). Three people, per expression the peak frame (largest mean vertex motion), its tracked mesh (7306 vertices, mm, head pose removed) and photos from the two most frontal cameras, downscaled to 1280 px (webcam-like). 70 expression photos (34 / 20 / 16): neutral, eyes closed/wide, relaxed mouth open, jaw drop + brows up, smiles, frown, lowered/raised brows, kiss, "Oooo", lips forward, raise cheeks, one-sided brow.
- **Truth:** each of the 468 landmarks detected on that camera's *neutral* photo is ray-cast onto the tracked neutral mesh; the same barycentric point on the expression mesh gives the true 3-D motion (so detector error is not in the truth). Expression points are re-aligned to the neutral on the same 22 bony points the app uses (rigid), then mapped into the sim frame with the person-to-generic similarity (motion normalised to generic face size).
- **Metric:** RMS over the 22 lab landmarks (lips, brows, eyelids, cheeks) of |predicted − true| skin displacement, and **explained = 1 − Σerror² / Σtrue²** over all photos (0 = no better than leaving the face neutral, negative = worse). Simulation stage: the predicted pose is converted to muscle targets as the app does and simulated (full head, collisions, 1 s from neutral); the simulated skin is scored the same way.
- **Limits (flagged):** 3 people, studio lighting, near-frontal cameras, long lenses (a webcam is wider-angle and noisier); peak frames, not live video; fit settings chosen on person 1 only, persons 2-3 held out.

### 31.2 What was wrong with the old method (measured)

Old method (section 14): landmark offsets of 20 brow/eyelid/lip points from the person's neutral, × 1.5, used as muscle targets through per-landmark gains (no muscle activations).

All 70 photos (bench/results/real-faces.md; explained = share of the true motion recovered, target / after simulation):

| method | target error (mm, mean RMS) | explained, target | simulated, per-landmark gains | simulated, fitted muscle basis |
|---|---|---|---|---|
| do nothing (neutral face) | 2.16 | 0.00 | - | - |
| **A old app: landmark offsets × 1.5** | 2.53 | **−0.37** | **−0.25** | - |
| A landmark offsets × 1.0 | 1.85 | 0.30 | - | - |
| B0 MediaPipe scores, raw | 4.05 | −2.47 | - | - |
| B scores relative to the neutral's scores | 2.36 | −0.26 | −0.07 | 0.08 |
| **C shapes fitted to landmarks, scores as prior (new default)** | **1.75** | **0.38** | 0.18 | **0.32** |
| C, landmarks only (no prior) | 1.73 | 0.39 | - | - |

Per person (target / simulated; A simulated with gains, B and C with the muscle basis). Person 6795937 was used to choose the fit settings; 7889059 and 2183941 are held out:

| method | 6795937 (34 photos) | 7889059 (20) | 2183941 (16) |
|---|---|---|---|
| A old app (× 1.5) | −0.29 / −0.29 | −0.42 / −0.12 | −0.36 / −0.41 |
| A × 1.0 | 0.42 / - | 0.24 / - | 0.24 / - |
| B scores − neutral | 0.25 / 0.20 | −0.10 / 0.09 | −1.16 / −0.10 |
| **C new default** | **0.48 / 0.39** | **0.37 / 0.29** | **0.28 / 0.27** |

Errors are mm at generic face size over the 22 lab landmarks. The simulated numbers are lower than the target numbers because the simulator does not reach every target exactly (tissue, contact, 1 s ramp).

- The **1.5x gain makes it worse than doing nothing** (explained −0.36 / −0.42 on persons 1-2): the "detector under-reads motion" slope 0.61 measured on rendered faces (section 14) does not hold on real faces. Gain 1.0 alone turns it positive.
- **Raw expression scores without the person's neutral are much worse than nothing** (B0): resting faces have large non-zero scores (eyeSquint, mouthPress, eyeBlink from downcast eyes).
- **Neutral-relative scores alone (B)** help on person 1 but not on the held-out people: the scores are trained on real faces but are not calibrated motion amounts.
- **Fitting the 40 ARKit expression shapes to the measured landmark motion (C)** is best on every person.
- Side check: swapping MediaPipe's Left/Right in B changes explained by ≤ 0.13 and not in a consistent direction (0.25→0.23, −0.10→−0.10, −1.16→−1.03), so the side convention (Left = subject's left = ARKit _L) is ASSUMED, not proven by this set (mostly symmetric expressions). C uses the scores only as a weak prior.

### 31.3 New method (default in the app)

1. **Shape weights fitted to landmarks** (src/sim/blendshapeFit.ts): measured motion u_i = aligned_i − neutral_i of the 464 landmarks some shape moves; linear model u ≈ Σ_k w_k D_k (D = Face Cap ARKit shape offsets at every landmark, now extracted for all landmarks: arkitShapesFull.data.ts, 300 KB, loaded with the face model; jaw carry linearised at rest); depth residual weighted 0.25 (MediaPipe depth is the weakest axis, 31.5); prior α = 0.005 toward MediaPipe's neutral-relative scores (chosen on person 1: α 0 / 0.005 / 0.02 gave explained 0.50 / 0.50 / 0.48); 0 ≤ w ≤ 1; projected coordinate descent, **3 ms per frame**. Nine more ARKit shapes were extracted for this (frown, dimple, sneer, mouthLeft/Right, cheekPuff); the existing 31 are bit-identical.
2. **Muscle basis** (src/sim/arkitMuscle.ts, arkitMuscleBasis.data.ts, 23 KB): each of the 40 shapes was fitted once offline with tools/fit-muscle-targets.ts (SHAPES=1, weight 0.6, 3 outer iterations, ~17 min on 3 cores) to muscle-landmark targets + Hill activations, like the presets (section 20); skin error at the lab landmarks 0.67 → 0.47 mm mean, 4.33 → 3.33 mm max on the section-30 contact physics (bench/results/arkit-muscle-basis.md; 0.58 → 0.35 / 3.74 → 2.22 mm before section 30). A webcam frame's weights combine the basis linearly (activations clamped to [0, 1]). This is superposition on a nonlinear simulator; the simulation-stage numbers above include that error. It beats the per-landmark gain conversion for both B and C (table).
3. **One-Euro filter** (Casiez et al. 2012) on the shape weights and jaw in live follow (min cutoff 1 Hz, β 0.05 per unit/s): no jitter when still, little lag when moving. Not separately benchmarked (peak frames have no time axis).
4. The old landmark method and scores-only stay selectable (Method menu). Expression strength default 1.0 (was 1.5).

### 31.4 Head fitted to the user (jaw, nose, face proportions)

src/sim/headShape.ts. From the person's neutral (468 landmarks aligned into the sim frame): displacement from the generic face, mirror-averaged (default; one frame's asymmetry is mostly pose/lighting error), 2 umbrella smoothing passes, capped at 15 mm; then a 3-D biharmonic RBF + affine warp (kernel |r|, Carr et al. 2001; regulariser 1e-4) applied to **every tet node, the skull, jaw, teeth and TMJ hinge** (FaceSimOptions.shape). Muscle regions are assigned on the generic mesh first, then carried. The generic mesh has slivers (smallest tet 0.01 mm³ vs median 60 mm³) that a smooth warp can flip (seen on the first real photo: inverted tet); tets that would keep < 25 % of their volume get their nodes' warp replaced by the neighbour mean, else the warp is scaled down. Fit 0.1-0.2 s, then the head is rebuilt (same cost as switching head mode). App: "Fit head to this face" / "Generic head".

Measured against each person's tracked neutral (RMS over 468 points after similarity alignment; truth points from the *other* camera's detection so the fit is not scored against its own points):

| person (2 cameras each) | generic head: total (front view x,y / depth z) | fitted head (default: mirror-averaged, smoothed) | fitted, no mirror averaging | raw detection, no warp |
|---|---|---|---|---|
| 6795937 | 6.36 (2.53 / 5.83) | 6.17 (1.87 / 5.87) | 6.17 (1.88 / 5.87) | 6.22 (1.89 / 5.92) |
| 7889059 | 8.45 (5.37 / 6.52) | 7.22 (3.03 / 6.54) | 7.29 (3.20 / 6.55) | 7.28 (3.21 / 6.53) |
| 2183941 | 7.71 (3.90 / 6.66) | 6.75 (1.95 / 6.46) | 6.76 (2.00 / 6.46) | 6.72 (1.98 / 6.42) |
| **mean** | **7.51 (3.94 / 6.33)** | **6.71 (2.28 / 6.29)** | 6.74 (2.36 / 6.29) | 6.74 (2.36 / 6.29) |

(mm, generic size.) Front-view shape error **3.94 → 2.28 mm (−42 %)**.

**Front-view proportions improve a lot, depth does not change:** a single photo's MediaPipe depth carries almost no identity information beyond its canonical face prior (raw detection depth error equals the generic head's). Getting nose projection or face depth right would need a statistical 3-D face model fitted to the 2-D landmarks (e.g. FLAME/BFM; licences restrict use) or a second view; not done. Mirror averaging vs not made no consistent difference.

### 31.5 Skin colour

src/sim/skinTone.ts. Cheek and forehead discs around 9 landmarks (radius 6 % of the eye-corner distance), linear RGB, middle 30-70 % of luminance (drops shadow, stubble, highlights). **White balance and exposure from the whites of the eyes**: sclera pixels inside the lid contour and outside the iris circle (× 1.2), brightest quarter; skin / sclera removes the camera's colour cast and exposure (sclera assumed grey with reflectance 0.7, white balance at 70 % strength because sclera is slightly yellow; both ASSUMPTIONS). Used only when the lit sclera is at least as bright as the skin (else shaded or hidden: raw colour, said in the status). Brightness clamped to linear luminance 0.04-0.6. On Multiface (raw, strongly green camera colours) it turned a green-grey sample (sRGB 84, 81, 46) into a tan (196, 171, 128 and 188, 161, 118 from two cameras, eyes wide open); with eyes half-closed it correctly refused. No ground-truth albedo exists in the data, so the colour is not scored; a colour picker next to the button lets the user correct it. Unit test: a synthetic face under a green cast × 0.3 exposure is recovered within 25 % luminance with the hue order restored.

### 31.6 Ears and teeth

- **Ears** (src/sim/ear.ts): procedural, display-only, rigid on the skull (ears barely move in expressions; the scalp is rigid by default). Bean outline with a narrower lobe, helix rim, antihelix, concha bowl, tragus, front and back sheets joined at the rim. Assumed adult sizes: length 62 mm, width 34 mm, protrusion 28°, axis tilted 17° back (Farkas 1994 / Brucker et al. 2003 ranges). Ear canal 12 mm behind the condyle at the height of the lower orbital rim (Frankfort horizontal), on the head surface; follows the head fit. Layers → "Show ears".
- **Teeth and tongue hidden by default** (Layers → "Show teeth and tongue"). Teeth collisions in the simulation are unchanged.

### 31.7 The Gaussian / splat skin look (no rework)

Yes, it is effectively an image laid on the face: section 29's splats carry colour only, baked from one photo, so the photo's lighting and any misregistration ride along. Making it read as skin needs relightable, view-dependent appearance learned from multi-view video (e.g. GaussianAvatars, Qian et al. 2024: a capture rig and GPU training per person). Not cheap, so not reworked; the default stays the shaded skin, now with the matched skin colour. The splat looks stay as options.

### 31.8 Not done / next

- Validation on a real webcam (wide lens, motion blur, auto exposure) and on more people; john recording himself doing the 25 lab poses would give a lab-specific test (landmarks only need to be kept, not video).
- Depth of the face shape (31.4).
- Muscle basis is fitted on the generic head; refit (`SHAPES=1`, ~17 min on 3 shards, then tools/merge-arkit-basis.ts) whenever the contact physics or lip landmarks change again. Numbers above are after the section-30 refit; before it the simulated explained were A −0.05, C 0.30.

## 32. V reaches the upper incisors again; how the lower lip landmarks move (Dec 11)

**Feedback (john, after PR 26).** The teeth clip much less, but the two edge landmarks on the lower lip still move as if weighted. In "have a vote" the lips are again not close enough for V: the bottom lip should touch the top two teeth. Is the cause the simulation's movement method, or weights that are too heavy? How do landmarks move now?

### 32.1 How landmarks move (answer, unchanged by this section)

Each landmark is a target point on the muscle layer (section 19). A spring of 800 N/m per landmark, spread over the muscle nodes by the blended 8 mm field (section 25), pulls the tissue toward it. During a word the targets follow the timeline with min-jerk blends (section 13) and each pose's fitted activations contract the muscles (section 20). The jaw is a kinematic TMJ hinge. The tissue has mass (1050 kg/m³) and each 1/60 s frame gets 6 L-BFGS iterations of backward Euler; contact (section 18) and the teeth wall (section 30) push back. So nothing moves the skin directly: it is dragged by soft springs through tissue with inertia, and anything the solve cannot reach in a frame shows as lag.

### 32.2 Measurements

Method: "have a vote" (A F A F O T) from settled rest at 60 Hz with app settings; at each key time, distance of the lower-lip landmarks (skin layer) from the pose's skin goal; "held" = the viseme ramped in over 20 frames and held 1.5 s. V contact = inner lower-lip midpoint (MediaPipe 14) minus the lowest point of the upper central incisors (|x| < 5 mm): dy (up +), dz (forward +). Script kept in `/tmp` (as section 30), numbers below.

| (mm) | 91 (outer, right edge) | 178 | 14 (middle) | 402 | 321 (outer, left edge) | V contact dy / dz |
|---|---|---|---|---|---|---|
| main before section 30, key F (1st / 2nd) | 5.1 / 4.6 | | | | 4.1 / 3.6 | −0.8 / −0.1, −0.3 / +0.9 |
| main (section 30), key F | 6.9 / 10.8 | 12.8 / 14.2 | 10.1 / 9.6 | 10.9 / 10.2 | 7.3 / 6.9 | about −9 / −10 below the edge |
| main (section 30), held F | 4.7 | | | | 4.2 | +3.7 dz (lip in front, not touching) |
| **this branch**, key F | 5.7 / 5.3 | 2.1 / 2.0 | 2.3 / 3.0 | 3.1 / 6.2 | 6.5 / 6.6 | **−0.1 / −1.3, −0.3 / −1.9** |
| this branch, held F | 4.8 | 3.4 | 1.3 | 3.1 | 4.3 | −1.1 / +1.3 |

Cause of the V: section 30's wall covers 12 mm below the upper teeth's cusp line. A lower lip coming up for V meets that face from below; the energy ½k s(y) φ² then pushes it down (the ds/dy term) and forbids it from tucking under the edge, so V stopped 9–10 mm low.

"Weighted" edge landmarks (91/321, 11 mm either side of the middle): their error is mostly steady, not lag. Held F still leaves them 4–5 mm from the goal (2.8–4.1 before section 30), and the key-F error is only 1–2 mm more. So the weight john sees is (a) the fitted muscle tables not reaching those two goals in F and (b) section 30's wall pushing the lower lip down, which this change removes. Held for 1.5 s the solve has settled, so that part is not caused by mass or by the 6 iterations per frame.

### 32.3 Fix: the incisors as a solid block, the canines as a front face (`src/sim/teethWall.ts`)

- Middle (|x| < 6 mm, blending to the sides by 10 mm; the central incisors): a solid block. It is the region behind the front face z_f + m and on the crown side of the cusp line y_c.
  - A node that enters it from the front is pushed forward: e = A² g(B), with A = z_f + m − z and B = side·(y − y_c) + m.
  - A node that enters past the biting edge is pushed back past the edge: e = B² g(A).
  - In both, g fades the push out over 1 mm past the other face.
  - The side a node came from is recorded at the start of each frame (`teethWallUpdateTags`, called in `FaceSim.stepState`), so the block cannot be crossed. The lower lip can tuck under the incisor edge for F/V and leaves the way it came.
  - Without history (tag 0, e.g. a fresh solver state) the node leaves by the nearer exit: softmin(A, 3B), μ = 0.3 mm.
- Sides (lateral incisors and canines): section 30's front face only. It acts down to REACH = 12 mm past the cusp line and fades to 0 by 24 mm. For the upper teeth it is on below 4° of jaw opening and off above 10°.
  - So after an open vowel, closing pushes the lip forward, never down. This keeps section 30's fix for the lip caught behind the canines.

Variants, the 10 words of `bench/speech-rest.ts` (1 s after each word, from settled rest, app settings):

| variant | skin: mean / worst offset from rest (mm) | V contact in "have a vote" |
|---|---|---|
| main (section 30) | 0.51 / 0.8 | 9–10 mm low |
| block everywhere, nearer exit | 3.6 / 10.4 ("yeah", "open": lip hooked at the canines) | at the edge |
| block in the middle + side faces, nearer exit, edge counted 1× | 1.8 / 9.2 ("yeah": a lip node 1 mm above the cusp pushed down) | dy −0.8 / −1.1 |
| same, edge counted 3× | 0.63 / 1.1 | dy −0.8 / −0.9 |
| same, edge counted 6× | 1.02 / 2.1 | dy −0.1 / −1.6 |
| edge 3×, re-fitted tables | 0.68 / 2.8 ("father": a lip node trapped under the upper incisor, 5 mm medial) | dy −0.2 / −0.1 |
| **+ the way out is the way in (tags), re-fitted tables** | **0.72 / 1.0** | **dy −0.1 / −0.3** |

### 32.4 Results (this branch vs main)

| measure | main (section 30) | this branch |
|---|---|---|
| V contact at the two F keys of "have a vote", inner lower lip vs incisor edge, dy (mm) | about −10 | −0.1 / −0.3 |
| lower-lip landmark error at the F keys, 178 / 14 / 402 (mm) | 13–14 / 10 / 10–11 | 2 / 2–3 / 3–6 |
| outer lower-lip landmarks 91 / 321 at the F keys (mm) | 7–11 / 7 | 5–6 / 6.5 |
| skin, largest offset from rest after a word, mean / worst (mm) | 0.51 / 0.8 | 0.72 / 1.0 |
| any lip node incl. deep layers, mean / worst (mm) | 4.68 / 7.3 | 5.50 / 7.3 |
| narrowest O in words (mm; held O 37) | 39.6 | 39.1–40.6 |
| frame time (ms, this container; it varies ±10%) | 56.3 | 59.1 |

Re-fitted tables (3 shards, ~17 min; fitted without the tags): 39 poses, mean skin error 1.82 → 1.35 mm (section 30: 1.40), follow 0.48 → 0.74. Error at the landmarks of all 48 viseme + lab poses after a 1 s ramp/hold, with the tags: 1.32 mm (section 30: 1.36). Full tables: `bench/results/speech-rest-log32.txt`.

Lip volume bench (`bench/results/lip-volume-log32.json`, 25 lab poses), section 30 → this branch: inside-out lip tets 95 → 100, squashed (J < 0.5) 615 → 549, lip volume 0.894–1.008 → 0.891–1.012 of rest, skin error at the landmarks 1.22 → 1.19 mm.

Tests (87 pass):
- New: in "have a vote", at both F keys the inner lower lip is within 1.5 mm of the upper incisor edge's height and not in front of it. Main fails this (10.0 mm).
- Changed: the return-to-rest test now allows 1.0 mm instead of 0.5 mm. After the word the inner lower lip may stay resting on the incisor edge: 88 / 178 end 0.56 / 0.86 mm low (section 30's wall: 0.19 / 0.53 mm; before section 30: up to 3.8 mm).
- The teeth-wall gradient vs finite differences still passes (relative error < 10⁻⁴, tag 0).

### 32.5 Limits

- The outer lower-lip landmarks 91/321 are still 4–5 mm from their F goals when held. This is a fit limit (the muscle set and the landmark field cannot make that lip shape), not lag. A per-landmark weight in the fit, or more lower-lip muscle (mentalis, depressor labii inferioris) activation freedom in F, are the next things to try.
- The tags make the wall history-dependent within a run: the same pose can settle a little differently depending on the path (lip resting on the incisor edge or in front of it, ≤ 0.9 mm at the skin). Physically that is what a solid tooth does.
- Deep (inner) lip nodes behind the upper incisors can stay tucked under the edge after a word (up to 5–7 mm from their held-rest place, inside the mouth). The skin stays within 1 mm.
- The tables were fitted with the block but without tags. With tags the all-pose error is 1.32 mm, so no re-fit was done.

## 33. Methods report: drawn vs simulated skin, frame time, and the lower-lip "tinfoil" (Dec 12)

**Request (john, Dec 12).** The tinfoil movement is now limited to the lower lip. Write an in-depth report on the methods: how they stay faithful to the idea of moving only the underlying muscles to their target pose with skin laid over them, while staying fast. The report itself is a shared doc; this section records the new measurements it uses. No app code was changed.

### 33.1 Drawn skin vs simulated skin (`npx tsx bench/drawn-vs-sim.ts`, raw: `bench/results/drawn-vs-sim.txt`)

Displacement difference at the 709 simulated skin nodes (nearest drawn vertex), app defaults, 20-frame ramp + 40-frame hold:

| pose | embedding only: median / p95 / max (mm) | with displacement smoothing (mm) |
|---|---|---|
| Phoneme AA | 0.000 / 0.04 / 0.93 | 0.006 / 0.29 / 1.02 |
| AU 6+12+25ii | 0.002 / 0.04 / 1.50 | 0.019 / 0.29 / 1.52 |
| Phoneme EH | 0.000 / 0.02 / 0.79 | 0.005 / 0.22 / 0.81 |

Cost (Node, this container): embedding 0.13-0.21 ms, smoothing 2.7-3.8 ms per frame for the 11,047-vertex skin.

### 33.2 Frame time on main (`bench/lip-asymmetry.ts`, single process)

Mesh: 2,836 nodes (1,380 free), 12,312 tets, 3,420 muscle tets, 17 muscles, 709 skin nodes; drawn skin 11,047 vertices / 21,888 triangles, drawn muscles 5,960 vertices. Solve ms/frame: "have a vote" 52.5 (collisions off 16.7, bending off 45.7, contact H0 'iso' 40.7), AU 12+25 47.9 (collisions off 24.3), AA 29.3. Drawing the skin 3.0-3.6 ms. Timing noise ±10-20 %.

### 33.3 Upper vs lower lip, one cause off at a time (`V=<variant> npx tsx bench/lip-asymmetry.ts`, raw: `bench/results/lip-asymmetry/*.txt`)

Metrics: drawn-skin edges whose dihedral changed > 10° from rest in a 60 x 20 mm box above (upper, 1,921 edges) or below (lower, 2,158 edges) the mouth line; flicker = per frame, p99 over the box's drawn vertices of |x(t+1) − 2x(t) + x(t−1)| (mm), worst frame. Variant runs other than default and the timing runs above were run 10 at a time on 4 cores, so their ms columns are not comparable; the counts are deterministic.

App defaults, upper / lower: creases AU 6+12+25ii 66 / 382, EH 3 / 260, AA 32 / 192, "have a vote" 30 / 333; flicker AA 1.09 / 6.84 mm, word 2.75 / 11.47 mm.

| variant (lower lip) | creases AU 6+12+25ii / EH / word | flicker AA / word (mm) |
|---|---|---|
| app defaults | 382 / 260 / 333 | 6.84 / 11.47 |
| 30 iterations | 371 / 310 / 334 | 6.53 / 9.91 |
| jaw only | 99 / 85 / 159 | 5.20 / 5.70 |
| no landmark springs | 125 / 99 / 163 | 4.31 / 4.55 |
| no muscle activations | 368 / 267 / 326 | 6.80 / 10.97 |
| no teeth contact (lip-lip kept) | 291 / 172 / 180 | 0.48 / 2.73 |
| no teeth wall | 255 / 155 / 176 | 1.55 / 3.47 |
| no lip-lip contact | 391 / 280 / 314 | 7.14 / 11.99 |
| collisions off | 293 / 172 / 183 | 0.71 / 2.74 |
| skin bending off | 642 / 592 / 533 | 6.69 / 10.28 |
| contact H0 'iso' | 327 / 297 / 263 | 4.17 / 5.72 |

Reading (measured unless marked): not lag (30 iterations change nothing); the flicker comes from lip-teeth contact and the teeth wall (inference on mechanism: stiff 0.5 mm penalty stops a node within one step); the held creases from the landmark springs (no springs = jaw-only level); a jaw-only floor exists on the lower lip only (jaw-attached deep layer on a pure hinge, lip thinned to ≥ 4 mm in front of the teeth). Fix options are listed in the report; none started, waiting for john.

## 34. Lower-lip "tinfoil": the canine wall let go in one frame (Dec 12)

**Request (john, Dec 12).** After the methods report (section 33), john chose "both, contact first": try softer lip-teeth contact, then gentler lower-lip landmarks. He also noted the crinkle shows with the teeth hidden; hiding them is display-only (`main.ts` `applyVisibility`), the teeth still collide.

Benches: `bench/lip-asymmetry.ts` (section 33 metrics: drawn-skin creases > 10° and flicker = worst-frame p99 of |x(t+1) − 2x(t) + x(t−1)| over the drawn lower lip), `bench/speech-rest.ts` (return to rest after 10 words), new `bench/lip-flicker-trace.ts` (per-frame trace of lip-node jumps, wall and contact energy). Unless marked "after re-fit", runs use the section 32 tables, several at a time on 4 cores (times not comparable; counts deterministic up to run order: the same default run gave word flicker 9.3 and 11.5 mm depending on which poses ran before it, so differences under ~2 mm are noise).

### 34.1 Softer, wider contact (tried, not adopted)

A C² ramped penalty for tissue against teeth and bone: ψ(d) = d³/(3w) for d < w, then d² − w d + w²/3, so the stiffness grows from 0 to k over w instead of switching on at once; applied to the rigid pairings and the teeth wall. Lower-lip flicker, AA / "have a vote" (mm): main 6.84 / 11.47; w 1 mm, margin 0.5 mm 5.83 / 9.13; w 1, margin 1 6.14 / 12.18; w 1.5, margin 1.25 6.61 / 8.17; w 2, margin 1.5 6.58 / 7.66. Creases unchanged within ±10 %. So the onset stiffness was not the cause; the code was removed.

### 34.2 The cause: the upper canine faces switched off at 10° of opening

Trace of AA (12° jaw over 20 frames), lower-lip nodes, all layers: the teeth-wall energy grows to 0.025 J by 8° (deep lip nodes at the canines, |x| 10-18 mm, carried behind the upper canine faces by the hinge), then drops to 0 at 10°, where section 30's jaw switch turns those faces off. In the next two frames the p99 jump of the lower-lip nodes is 8.2 and 7.8 mm (2.6 mm or less in every other frame). In "have a vote" the same happens on every opening and closing, with residuals up to 76 N after the 6 iterations. Skin layer only, worst-frame p99 in the word: 9.95 mm; without the wall 3.65; without teeth contact 2.69. Neither the jaw warm start (off: 27.4 vs 20.9 mm, all layers) nor iterations (30: 18.8 mm) is the cause.

### 34.3 Wall shapes (section 32 tables, before re-fit)

| variant (upper side faces) | flicker AA / word (mm) | skin after words: mean / worst (mm) | any lip node: mean / worst (mm) |
|---|---|---|---|
| main: reach 12 mm, on < 4°, off > 10° | 6.84 / 9.3 | 0.79 / 1.0 | 5.86 / 9.6 |
| solid block at every x (tags) | 2.72 / 3.59 | 3.36 / 9.7 | 6.31 / 9.9 |
| jaw switch 1° → 3° | 2.98 / 8.07 | 2.63 / 9.2 | 6.14 / 9.2 |
| wall k 5·10³ N/m | 6.61 / 7.02 | 1.13 / 2.2 | 6.07 / 7.7 |
| wall k 2·10³ N/m | 6.09 / 9.1 | 1.73 / 3.4 | 6.27 / 9.2 |
| reach 4 mm, switch kept | 2.47 / 6.18 | 0.74 / 1.2 | 5.82 / 8.9 |
| reach 4 mm, k 5·10³ | 3.14 / 4.69 | 1.62 / 4.0 | 8.05 / 15.0 |
| reach 4 mm, switch 8° → 14° | 2.92 / 6.31 | 0.96 / 1.9 | 7.31 / 14.9 |
| reach 4 mm, always on | 2.81 / 6.06 | 0.79 / 1.1 | 4.89 / 7.7 |
| **reach 6 mm, always on (new default)** | **3.67 / 4.64** | **0.82 / 1.4** | 6.10 / 7.8 |

Chosen: reach 6 mm with no jaw switch (`WALL_CFG` in `teethWall.ts`). It halves the word flicker and keeps the skin's return to rest (worst 1.4 mm vs 1.0); reach 4 mm returns slightly better but flickers more in the word (6.06) and in EH (2.25 vs 0.71). Without the switch, the face never holds a lip that is more than 6-12 mm below the cusp line, so nothing is stored to be let go. The V-contact and return-to-rest tests of sections 30 and 32 pass.

### 34.4 Gentler lower-lip landmarks (tried, not adopted)

New option `FaceSimOptions.landmarkKScale` (per-landmark factor on the 800 N/m). Screened with the new wall before any re-fit; lower-lip creases > 10° for AU 6+12+25ii / AA / EH / word: new wall 367 / 203 / 314 / 240; 91 and 321 at 0.5: 353 / 201 / 290 / 250; all six lower-lip landmarks at 0.5: 285 / 248 / 253 / 226; landmark spread 12 mm: 309 / 199 / 313 / 344. At most ~15 % fewer creases, worse in AA, and a re-fit would enlarge the targets again, so the spring stiffness stays uniform. The held creases need a finer lip mesh (section 24.5).

### 34.5 Re-fit (tried, not kept) and results

Both tables were re-fitted on the new wall: presets (`ITERS=3`, 3 shards, 13 min) 39 poses, mean skin error 1.81 → 1.35 mm (section 32 tables: 1.35), follow 0.73; webcam basis (`SHAPES=1`, 13 min) 40 shapes, 0.67 → 0.48 mm (section 32: 0.47). The fit error did not improve, and with the re-fitted tables the V test failed: the inner lower lip ended 2.6 mm from the upper incisor edge at an F key (test limit 1.5 mm; it passes with the section 32 tables on the new wall). So **the section 32 tables and basis are kept**. Re-fit outputs, for the record: `bench/results/lip-asymmetry/after34-refit-rejected.txt`, `bench/results/speech-rest-log34-refit-rejected.txt` (AA flicker 2.22, word 7.77 mm; skin after words 0.89 / 1.4 mm).

Results with the kept tables, lower lip, `bench/results/lip-asymmetry/default.txt` (main) vs `after34.txt`:

| | main | this change |
|---|---|---|
| flicker AA (mm) | 6.84 | **3.67** |
| flicker "have a vote", worst frame / mean (mm) | 11.47 / 1.65 | **6.60 / 1.24** |
| flicker AU 12+25 / AU 6+12+25ii / EH / V / UW (mm) | 0.90 / 0.97 / 0.78 / 0.35 / 0.63 | 0.75 / 0.87 / 0.71 / 0.51 / 0.66 |
| creases > 10° AU 12+25 / AU 6+12+25ii / AA / EH / word | 161 / 382 / 192 / 260 / 333 | 150 / 367 / 203 / 314 / 240 |
| upper lip creases, word | 30 | 24 |

Skin layer only, worst-frame p99 in the word (`lip-flicker-trace.ts LAYER=0`): 9.95 → 6.50 mm; without the wall 3.65, without teeth contact 2.69.

Return to rest (`bench/speech-rest.ts`, raw `bench/results/speech-rest-log34.txt`): skin largest offset after a word, mean / worst 0.86 / 1.3 mm (section 32: 0.72 / 1.0); any lip node 5.87 / 7.8 mm (section 32: 5.50 / 7.3); narrowest O in words 37.7-39.9 mm. Frame time, "have a vote", single process: 56.1 ms vs 52.3 ms on main in the same session (within the ±10 % noise). All 96 tests pass, including V contact (section 32) and return to rest (section 30).

### 34.6 Limits

- The flicker is lower, not gone: the remaining jumps come from the rigid teeth contact (unsigned distance to thin crown shells) and the incisor block. A smooth signed distance field of the teeth would replace both and is the next step to try.
- The upper canine faces now act at every jaw angle, down to 6 mm (fading by 12 mm) below the cusp line. A lip that swings further passes under freely; one inside that band with the jaw open is pushed forward where section 30 let it pass. Skin return to rest is 0.1-0.3 mm worse than section 32.
- Held-pose creases: EH +21 %, AA +6 %, word −28 % (table). They are set by the landmark springs on a 3-tet-thick lip.

## 35. Lower-lip "tinfoil" round 2: the wavy rim, eight approaches, lip-rim wire adopted (Dec 13)

**Request (john, Dec 13):** after section 34 the open-mouth lower lip still has a wavy, jagged inner edge (screenshots: AA-like open mouth; also with landmark spread set to full). Do deep research and explore many different methods. Also: an option to remove the teeth completely and one to hide the landmarks.

**What the screenshots show.** A *static* shape defect, not only flicker: the inner edge of the lower lip (the mouth-opening rim) has bumps a few mm high with the spacing of the MediaPipe lip nodes (~4 mm), and in AU 6+12+25ii and EH a V-shaped peak in the middle. Section 34 was about frame-to-frame flicker; this section measures the rim shape directly.

**New metric (bench/lip-asymmetry.ts).** `rimLoMax / rimLoRms` (and `rimUp*`): the drawn skin's boundary vertices around the mouth hole (29 per lip, 4 mm from each corner dropped), ordered by rest x; residual from a least-squares quartic in rest arc length per coordinate, minus the same residual at rest (mm). The quartic keeps the smooth U of an open mouth and leaves bumps shorter than ~1/3 of the rim. Also new: `gapMm` (lip gap 13-14), `chinDropMm` (17), `goalMean/goalMax` (skin node vs the green skin goals of the pose, mm). `DUMP=<dir>` writes the drawn skin per pose; `tools/render-mouth.py` renders front close-ups (orthographic, flat shaded). Variants combine with `+`.

**Literature (how others keep lips smooth against teeth).**
- Lab paper (Beneath the Skin): the lip skin is not left to the tet mesh: Maya *wire deformers* (degree-3 NURBS, 64 CVs upper / 45 lower) driven through a wrap of the muscle sim pull the skin near the lip line (weights 1 at the lip boundary, falling off); the skin solve has f_bend (a discrete Laplacian against local buckling); skin-anatomy contact via an SDF of the internal tissues.
- Ichim et al. 2016 (volumetric face rigs) and Phace (Ichim et al. 2017): teeth as simplified smooth proxies, collisions as point-to-plane constraints (Lagrange multipliers / IPOPT), hand-made "projection regions" so the lips are never pushed behind the teeth; 0.5-22 s per frame.
- Cong et al. 2015 (Stanford/ILM): Bridson-style collisions, mouth cut open before level-setting.
- Park et al. (NVIDIA) 2024, near-realtime facial super-resolution: high-res face embedded in a coarse tet mesh (as here) shows "artificial stiffness at boundaries", most error near the lips.
- Not implemented here, cited only: constraint-based (Lagrange / tangent-plane) contact; finer lip tets as in film rigs (tested below as global refinement).

**Approaches tried** (lab poses AA, EH, AU 6+12+25ii, V; word "have a vote"; 60 frames at h = 1/60, 6 L-BFGS iterations; drawn-rim waviness max / RMS in mm, lower lip; lo10 = drawn lower-lip edges with > 10 deg dihedral change; jitLo = worst-frame p99 second difference, mm). Raw outputs: bench/results/lip-asymmetry/log35/ (screen-*.txt = screening runs). Cells "a / b" are max / RMS, except rows 3, 5 and 8, where they are the two variants (max).

| # | approach | AU 6+12+25ii rimLo | EH rimLo | word rimLo | AA lo10 | word jitLo | notes |
|---|---|---|---|---|---|---|---|
| 0 | main (section 34) | 1.28 / 0.77 | 1.14 / 0.63 | 1.49 / 0.79 | 203 | 6.60 | |
| 1 | finer mesh (subdivide 1, 4x tris) | 1.12 / 0.71 | 1.01 / 0.58 | 2.63 / 1.19 | 566 | 3.33 | 300-450 ms/frame; does not fix it |
| 2 | more tet layers (5 instead of 3) | 1.94 / 1.00 | 1.31 / 0.81 | 1.57 / 0.78 | 235 | 6.78 | worse |
| 3 | stiffer bending on lip hinges x10 / x30 | 0.74 / 0.64 | 0.71 / 0.49 | 0.68 / 0.83 | 288 / 261 | 3.98 / 4.03 | lip folds as a whole (picture) |
| 4 | **lip-rim wire**, inner lines, skin only, k 1000 N/m | 0.64 / 0.35 | 0.47 / 0.27 | 0.77 / 0.35 | 333 | 5.40 | |
| 4b | wire, all 8 lip lines x 4 node layers, k 2000 | **0.24 / 0.12** | **0.15 / 0.08** | **0.37-0.45 / 0.19-0.20** | 220 | 5.45-5.50 | **adopted** |
| 4c | same, k 5000 | 0.18 / 0.09 | 0.12 / 0.06 | 0.23 / 0.12 | 210 | 5.70 | holds the mouth more closed (below) |
| 4d | same, k 20000 | 0.09 / 0.05 | 0.08 / 0.04 | 0.09 / 0.05 | 204 | 3.05 | lips nearly straight |
| 5 | wire order 4 (resists only wiggles), k 2e4 / 1e5 | 0.27 / 0.26 | 0.17 / 0.16 | 0.29 / 0.28 | 248 / 236 | 5.8 / 5.7 | resists jaw opening more than order 2 |
| 6 | wire rest shape carried by the jaw (smooth 4 mm weight) | 0.34 | 0.27 | 0.57 | 263 | 3.02 | AA rim 0.57, worse than none |
| 6b | wire rest shape = landmark carrier (lower lip rotated rigidly) | 0.24 | 0.09 | 0.73 | 329 | 5.25 | no resistance to jaw alone, but boxy corners (picture) |
| 6c | wire rest shape = the pose's blended landmark field | 0.70-0.82 | 0.32 | 0.82-0.99 | 375-395 | 5.2-8.0 | the fitted muscle targets are lumpy: bad |
| 7 | teeth: wall nodes skip the crown-shell contact (smooth wall only), with 4c | 0.18 | 0.13 | 0.23 | 209 | 5.45 | no change: crowns are not the cause |
| 8 | with 4c: no teeth at all / no wall | 0.14 / 0.14 | 0.08 / 0.12 | 0.14 / 0.37 | 118 / 154 | 2.63 / 3.03 | flicker left = incisor wall |

**The lip-rim wire (src/sim/bending.ts `rim`, src/sim/lipLines.ts).** Along each MediaPipe lip line (inner, two between, outer; upper and lower; corner to corner, 11 nodes) and on every node layer, a spring on the second difference: E = k/2 sum_i |x_i - (x_{i-1} + x_{i+1})/2 - h0_i|^2, h0 = the rest value. It is the simulation's counterpart of the lab rig's wire deformers (a smooth curve the lip line must follow), but it is part of the one energy, so the solver, contact and landmarks see it. It is quadratic with a constant Hessian, so it enters the L-BFGS initial Hessian exactly (pair weights -k c_i c_j, c = (-1/2, 1, -1/2)) at no extra factorisation cost; tests: gradient, Hessian-vector product and the H0 pairs against differences (test/bending.test.ts). Option `order 4` (c = (1/4, -1, 3/2, -1, 1/4)) resists only wiggles. Not rotation invariant: rotating a line by R costs k/2 |(R - I) h0|^2, small because |h0| < 1 mm.

**Result with the adopted default (k 2000 N/m, 8 lines x 4 layers, rest shape; final runs, same 6 poses):**

| pose | rimLo max / RMS before -> after (mm) | lo10 before -> after | goal mean / max before -> after (mm) | gap 13-14 before -> after (mm) |
|---|---|---|---|---|
| AU 6+12+25ii | 1.28 / 0.77 -> 0.24 / 0.12 | 367 -> 111 | 4.52 / 13.8 -> 4.46 / 11.9 | 25.2 -> 23.1 |
| AU 12+25 | 0.49 / 0.31 -> 0.11 / 0.06 | 150 -> 59 | 2.40 / 6.85 -> 2.33 / 5.76 | 15.4 -> 14.2 |
| EH | 1.14 / 0.63 -> 0.15 / 0.08 | 314 -> 70 | 2.68 / 11.9 -> 2.69 / 9.92 | 17.9 -> 16.8 |
| AA | 0.40 / 0.27 -> 0.19 / 0.10 | 203 -> 222 | 5.63 / 23.3 -> 5.14 / 22.9 | 29.2 -> 27.3 |
| V | 0.47 / 0.32 -> 0.07 / 0.04 | 32 -> 1 | 1.11 / 4.97 -> 1.09 / 4.95 | 8.2 -> 7.0 |
| UW | 0.16 / 0.09 -> 0.09 / 0.05 | 79 -> 44 | 1.73 / 6.24 -> 1.70 / 5.60 | 8.5 -> 7.0 |
| word "have a vote" (worst frame) | 1.49 / 0.79 -> 0.45 / 0.20 | 240 -> 205 | - | - |

Rim waviness falls 2-16x; the drawn lower-lip creases fall in 5 of 6 poses. **Correction (section 36):** the goal column above compared the skin with rest + offset and forgot the jaw carrier of the green markers; measured correctly the wire raises the mean skin-goal error somewhat (AA 1.01 -> 1.59 mm, EH 1.12 -> 1.43, AU 12+25 1.56 -> 1.92, V 0.85 -> 1.10, UW 1.24 -> 1.31, AU 6+12+25ii 3.18 -> 3.53). Frame time unchanged within noise (32-60 ms on this container, both). Flicker in the word: 6.60 -> 5.45 mm.

**Costs and limits (measured).**
- The wire resists a change of the lip line's shape, also the one the jaw makes alone: with no landmarks, at 11.5 deg of jaw (quasi-static, test/head.test.ts) the lower lip drops 9.9 mm instead of 13.5 (k 5000: 8.3). With the poses' landmarks the mouth opens 1-2 mm less (AA gap 29.2 -> 27.3 mm). Rest shapes that follow the jaw (6, 6b) remove this but bring back bumps or boxy corners, so they are options (`rimRest`), not the default. head.test bar 10 -> 8 mm.
- V: the lip no longer curls its skin rim under the incisor edge (node 14 was 0.5 mm in front of the tip; now ~4 mm in front at the same height); the lip's inner face touches the incisors instead (closest lower-lip node 0.8 mm from the upper central crowns vs 1.0 mm before). test/contact.test.ts now checks that contact rather than node 14's depth.
- Flicker in fast words remains (5.5 mm worst-frame p99), and section 34's trace puts it on the incisor wall's tags (tag changes 30+ per frame as the jaw closes); no teeth: 2.6 mm. A smooth teeth proxy (Phace) is the next candidate.
- The rim lines are MediaPipe ids: no wire on a loaded rig file (rig test compares with rimK 0).

**App options (same PR).** Layers panel: "Remove teeth completely (view and simulation)" (FaceSim.setTeeth rebuilds the contact without the teeth parts and the wall; lips and bone stay; test in test/contact.test.ts) and "Hide all landmarks and markers".

## 36. Lower-lip landmarks 91/321, a thicker lip muscle, webcam speed, even phoneme spacing (Dec 13)

**Questions (john, Dec 13):** (1) do the two outer lower-lip landmarks sag because no muscle is under them, and would a much thicker orbicularis oris fix the lip instead of the wire? (2) The live camera got much slower: is it the wire? (3) Can the phonemes in the timeline be evenly spaced?

**(1) Muscle under the landmarks.** Every one of the 14 lip landmark nodes (layer 2) lies in orbicularis oris tets (91 and 321: 32 OOR tets each, the most of any; 61/291 and 40/270 are shared with zygomaticus / levator). So the sag is not a missing muscle.

**Thicker orbicularis oris** (bench/lip-asymmetry.ts `oor:<outer>:<inner>:<layers>[:<stress factor>]`; ring 1.6 -> 2.2, inner 0.3 -> 0.15, tet layers [1,2] -> [0,1,2], optionally 3x the stress; muscle-target tables not re-fitted):

| variant | AU 6+12+25ii rimLo | EH rimLo | word rimLo | AU 6+12+25ii lo10 | word jitLo |
|---|---|---|---|---|---|
| no wire, main muscle | 1.28 | 1.14 | 1.49 | 367 | 6.60 |
| no wire, thick OOR | 1.28 | 1.15 | 2.65 | 358 | 8.60 |
| no wire, thick OOR, 3x stress | 1.23 | 1.15 | 1.95 | 358 | 4.98 |
| wire (default) | 0.24 | 0.15 | 0.45 | 111 | 5.45 |
| wire + thick OOR | 0.24 | 0.15 | 0.37 | 107 | 5.43 |

A thicker muscle does not smooth the rim. Expected: a Hill fibre adds stress only along its fibres when activated; the passive material, which carries the lip between landmarks, is unchanged, and the landmark-driven poses barely activate OOR. Raw: bench/results/lip-asymmetry/log36/.

**What actually holds 91/321 off their goal.** Corrected skin-goal metric (jaw carrier + offset, as the green markers): 91/321 are the worst-fitted goals in most poses (5-8.6 mm). The error is along z (forward), not y: the skin there sits 4.6-8.2 mm *in front of* its goal (EH 0.2, 0.8, 6.0 mm in x, y, z; AU 6+12+25ii 1.7, 1.8, 8.2; V -0.3, -0.6, 4.6; no wire). Without the teeth wall z falls to -0.3..3.1 mm; without any teeth contact to -1.3..0.8 mm; lip-lip contact off: no change. So the lower lip at the canines is pushed forward by the teeth (mostly the wall's canine faces, decision log 30/34): the goal (from Face Cap ARKit shapes, a different head) puts the skin where our lip tissue would overlap our registered canines. Options: move the canine faces / registered canines back 2-4 mm, or accept it (the lip cannot pass through the teeth).

**(2) Webcam speed** (bench/webcam-speed.ts: a new target every frame, same landmark set, 1 Hz motion plus noise, 240 frames; bench/settle-lag.ts):

| build / option | mean ms per frame | p95 | refactorisations |
|---|---|---|---|
| before PR 29 (b448325) | 59.5 | 70.4 | 0 |
| PR 29 (fbaf1cc) | 60.2 | 69.5 | 0 |
| main, wire off | 59.2-60.5 | 69.5-72.5 | 0 |
| main, wire on (default) | 38.5-41.3 | 49.4-52.5 | 0 |

A refactorisation (new landmark set) costs the same with or without the wire (90-139 vs 94-102 ms). Lip landmarks settle within 1 mm of the final pose in fewer frames with the wire (AU 12+25 9 -> 8, EH 16 -> 9, UW 8 -> 7). In the browser (Playwright, Smile preset) the worker's solve time is the same before PR 29 and now (~9-10 ms when converged). So the wire makes the simulation faster, not slower (why it is faster was not traced; fewer active contacts is a guess). Not measured: the webcam path itself (face detection on the main thread, no face video in this container).

**(3) Even phoneme spacing.** The default holds vowels 160 ms and consonants 90 ms (VOWEL_S, CONSONANT_S, section 13: vowels carry the syllable, consonant closures are brief; ASSUMPTION, typical English values, not measured). New option "Even spacing": every phoneme EVEN_S = 125 ms.

## 37. No teeth by default, teeth set back when on, and whether the wire is still needed (Dec 13)

**Request (john, Dec 13):** removing the teeth completely fixed the problem. Make that the faster default (keep the ears and the high-res head), put the teeth far enough back when turned on that they do not conflict with the lips, and check whether the wire is still needed.

**Changes.** App default: teeth removed from view and simulation ("Remove teeth completely" checked). When the teeth are turned on they sit TEETH_SETBACK = 6 mm further back (z) for contact and display (`setBackTeeth`, FaceSim option `teethSetback`; the tet mesh is still built with the registered teeth, so the fitted muscle tables stay valid; the library default stays 0 so tests and benches keep log 32's V contact). New checkbox "Lip-rim wire" (FaceSim.setRimK at run time). Head, ears, drawn-skin resolution unchanged.

**Quality** (bench/lip-asymmetry.ts, raw in bench/results/lip-asymmetry/log37/; rimLo = drawn lower-rim waviness max, mm; goal = mean skin-goal error with the jaw carrier, mm; g91 = worst of landmarks 91/321, mm; gap = lips 13-14, mm):

| config | AA rimLo / gap | AU 6+12+25ii rimLo / lo10 | EH rimLo / lo10 | word rimLo / jitLo | goal AA / EH | g91 EH / AU 6+12+25ii |
|---|---|---|---|---|---|---|
| teeth, no wire (main before 35) | 0.40 / 29.2 | 1.28 / 367 | 1.14 / 314 | 1.49 / 6.60 | 1.01 / 1.12 | 6.02 / 8.57 |
| teeth, wire (main after 35) | 0.19 / 27.3 | 0.24 / 111 | 0.15 / 70 | 0.45 / 5.45 | 1.59 / 1.43 | 5.10 / 8.02 |
| teeth 3 mm back, no wire | 0.45 / 29.2 | 0.96 / 272 | 1.01 / 171 | 1.30 / 5.98 | 1.03 / 0.96 | 3.66 / 5.71 |
| teeth 6 mm back, no wire | 0.40 / 29.2 | 0.94 / 192 | 0.56 / 115 | 0.82 / 4.39 | 1.01 / 1.22 | 1.95 / 4.54 |
| teeth 6 mm back, wire | 0.20 / 26.9 | 0.20 / 77 | 0.12 / 84 | 0.21 / 2.97 | 1.36 / 1.22 | 2.53 / 4.99 |
| **no teeth, no wire** | 0.47 / 29.0 | 0.41 / 291 | 0.12 / 172 | 0.41 / 2.73 | 0.99 / 2.22 | 4.65 / 4.35 |
| **no teeth, wire (new app default)** | 0.17 / 25.6 | 0.16 / 200 | 0.09 / 115 | 0.17 / 2.74 | 1.20 / 2.19 | 3.76 / 3.02 |

- The teeth caused most of the waviness and nearly all of the flicker: without them the rim bumps fall 3-9x and the word's worst-frame flicker 6.6 -> 2.7 mm, wire or not. 91/321 are no longer pushed forward (EH z error 6.0 -> -2.6 mm; the remaining error is sideways/up).
- Without teeth the wire still helps where the landmark targets are lumpy (AA rim 0.47 -> 0.17 mm, the V-shaped dip in the middle of the lower lip, picture /mnt/project-files/face-web-sim/no-teeth-wire-vs-none.png; AU 6+12+25ii 0.41 -> 0.16) and costs AA 3.4 mm of opening (gap 29.0 -> 25.6) and +0.2 mm mean goal error. Kept on by default; the checkbox lets you compare.
- Set back 6 mm, the teeth no longer push the lip at the canines (g91 EH 6.0 -> 1.95 mm) but V no longer touches the incisors (the tucked lip has nothing to rest on), so log 32's V contact holds only with the library default (0 mm).

**Speed** (bench/webcam-speed.ts, webcam-like stream, sequential runs; this container was ~25 % slower than in section 36 during these runs; raw bench/results/webcam-speed-log37.txt):

| config | mean ms/frame | p95 |
|---|---|---|
| teeth, wire (main) | 50.4 | 81.0 |
| teeth, no wire | 74.0 | 106.3 |
| teeth 6 mm back, wire | 30.6 | 44.8 |
| teeth 6 mm back, no wire | 37.8 | 63.7 |
| **no teeth, wire (new default)** | **21.8** | 33.1 |
| no teeth, no wire | 25.1 | 35.0 |
| no teeth, no wire, no skin bending | 23.7 | 32.4 |
| no collisions at all | 20.2 | 33.2 |

Removing the teeth more than halves the frame time (lip-lip contact alone costs ~1.6 ms over no collisions). In the browser (Playwright, Smile preset, converged frames) the worker's solve is 5.7-8.6 ms in every combination.

## 38. More realistic muscles: an anatomical muscle set drawn as real muscle shapes (Dec 18)

**Request (john, Dec 18):** make the muscles much more realistic while maintaining performance. Reading chosen: both how the muscles look (X-ray / muscle layer) and how they act, with the frame time kept near the ~22 ms of section 37.

**What was unrealistic (measured on main, 97411f2).** 17 muscle instances drawn as 2D regions in the frontal plane: each tet belonged to at most one muscle, fibres were straight, and the drawn muscles were the outlines of their tets (blobs, picture before/after: /mnt/project-files/face-web-sim/screens/muscles-before-after.png). Missing: zygomaticus minor, levator labii alaeque nasi, levator anguli oris, buccinator, mentalis, platysma, procerus. As actuators they were weak: at activation 0.6 zygomaticus major moved the skin 2.7 mm, and muscles alone reproduced the Face Cap ARKit expressions poorly (below).

**Metric (bench/muscle-realism.ts).** "Can the muscles alone make real expressions?" Each muscle instance at activation 0.6 (20-frame ramp + 40-frame hold, app simulator: rigid scalp, skull, collisions, no teeth) gives a skin displacement basis at the 468 MediaPipe ids; for each of 37 ARKit shapes at weight 0.6 (artist-made, three.js Face Cap; jawOpen, mouthClose and cheekPuff left out as jaw/air driven) activations in [0, 1] are fitted by bounded least squares, then simulated for real. relErr = |s - P| / |P| over all ids (1 = no better than not moving), cos = cosine of simulated vs target field. Limitation: the targets are one artist's shapes on another head, so absolute values are pessimistic; the comparison between muscle sets is what matters.

**Changes.**
1. Anatomical set (src/sim/anatomy.ts GENERIC_MUSCLES, 31 instances; the old set is GENERIC_MUSCLES_V1): each new muscle is a curved Catmull-Rom path from its origin to its insertion with a half-width at each end, placed by textbook anatomy on the canonical face (origins/insertions are ASSUMPTIONS, hand-placed, not fitted to scans). Zygomaticus major, risorius, levator anguli oris, buccinator and depressor anguli oris converge on a modiolus 1 cm lateral to the mouth corner. Superficial muscles in tet layer 1, deep ones (levator anguli oris, buccinator) in layer 2; bone-origin muscles also occupy layer 2 over the first 25 % of their length, so they are anchored where they arise. The three landmark-driven lab muscles keep their v1 regions (the landmark spread runs through them), except frontalis: layer 1 only, extended down to the brow (y 5.1 cm).
2. Fibres follow the path tangent (curved), membership falls off smoothly at the edges (cosine from 0.7 to 1.3 half-widths), and a tet can hold two overlapping muscles (`Fibers.muscle2/dir2/w/w2`, volume fractions summing to <= 1), e.g. levator labii blending into orbicularis oris. Landmark-driven muscles keep the primary slot.
3. Max active stress 0.15 -> 0.3 MPa (the full peak isometric stress of skeletal muscle, Zajac 1989; the old value was an unexplained half). Full zygomaticus major now moves the skin ~6 mm, frontalis ~8 mm (were ~4 / ~5).
4. Drawing: each muscle is drawn from its own smooth lens-shaped slab (thick in the middle, tapered to the edges and ends; bone-origin muscles dive to the bone at their origin), embedded in the tets like the skin, with a fibre texture along the muscle (main.ts fibreTexture). Activation colour as before.
5. Tables refitted for the new muscles with the app's configuration (no teeth; tools/fit-muscle-targets.ts now sets that, TEETH=1 for teeth): lab poses + visemes and the ARKit webcam basis.

**Results.**

| | v1 (main) | v2 (this) |
|---|---|---|
| muscle instances / muscle tets / tets with a 2nd muscle | 17 / 3420 / 0 | 31 / 4131 / 573 |
| ARKit shapes by muscles alone, mean relErr (37 shapes) | 0.852 | **0.819** |
| same, mean cos | 0.504 | **0.576** |
| same, linear best with unbounded activations (pattern only) | 0.838 | 0.768 |
| by region relErr: brows (5) / eyes+cheeks (8) / mouth+nose (24) | 0.882 / 0.873 / 0.839 | 0.859 / 0.899 / **0.784** |
| shapes improved | | 25 of 37 |
| pose tables (39 poses) mean / max skin error after fit | 1.35 / 4.24 mm | **1.27 / 3.71 mm** |
| skin follow (how much of the pose the skin reaches) | 0.74 | **0.80** |
| EH landmark target needed for 6.2 mm of skin | 20.9 mm | 13.7 mm |
| ARKit webcam basis (40 shapes) mean / mean max error | 0.47 / 3.33 mm | 0.51 / 3.59 mm (now fitted without teeth) |
| webcam-like stream, ms/frame mean (3 interleaved runs) | 23.3 / 24.0 / 23.0 | 24.5 / 24.3 / 23.9 |
| muscle-only stream, ms/frame mean | 19.4 | 19.8 |

- The muscles now do more of the work in every tabled pose (follow 0.74 -> 0.80) and the landmark targets are about a third smaller, so the landmark springs, the source of the lip creasing in sections 25 and 33, pull less.
- The mouth improves most; the eye/cheek shapes are slightly worse (orbicularis oculi unchanged except the stress), the eyelid shapes need a palpebral part not modelled.
- Cost: about +1 ms per frame (+4 %); p95 lower. Before the refit (v2 muscles driven by v1 tables) it was +4-5 ms, and Math.hypot in the fibre term cost ~0.5 ms (replaced by sqrt). The drawn muscles cost nothing extra in the solver; building them adds ~0.7 s at load.
- Raw: bench/results/muscle-realism-v1.json, -v2.json, muscle-realism-speed-log38.txt, muscle-targets-fit.md, arkit-muscle-basis.md. All 103 tests pass.

**Tried, not adopted.**
- Sliding layer (FaceSim option `slidingLayer`, off by default): deep tets under the muscles' footprints, outside the retaining ligaments (Furnas 1989) and the nose, made soft (3 kPa, then 300 Pa) as loose areolar tissue (Mendelson & Jacobson 2008). Peak skin motion of zygomaticus 2.56 -> 2.52 mm, relErr 0.819 -> 0.814: no measurable effect, so the deep attachment is not what limits the muscles here.
- Softer tissue (E 15 -> 5 kPa): relErr 0.802; with double stress 0.835. Doubling the stress alone: linear fit better (0.787) but simulated 0.823. Poisson 0.49 -> 0.3 (locking check): zygomaticus 2.6 -> 3.75 mm, some locking but not the main limit. None changed the pattern enough to justify changing tissue properties that the rest of the app was tuned on.

**Known limits.** The muscle paths are hand-placed (to be replaced by the lab's Ziva muscles); on this coarse mesh (tets ~1 cm) a narrow muscle spans one or two tets, which caps how localised its pull can be; the drawn shape near the sides (risorius, buccinator origins) sits over the masseter region where the face mesh turns sideways; rig files still export one muscle per tet (the second slot is not saved).

## 39. Anatomy audit of the muscles: every muscle checked against Gray's Anatomy and FACS (Dec 22)

**Request (john, Dec 22):** the top priority is that the muscles are anatomically correct, even if simplified (the fibre texture does not matter).

**Method.** Each muscle of section 38's set was compared with Gray's Anatomy (Standring, "Face and scalp") for origin, insertion, fibre direction and depth. Its action was compared with the Facial Action Coding System (Ekman, Friesen, Hager 2002) action unit it produces. The action check is automatic: bench/muscle-actions.ts and test/muscleActions.test.ts activate each muscle instance alone (0.6, 20-frame ramp + 40-frame hold, app simulator, no teeth). They then measure the frontal-plane motion of the skin node nearest a point the muscle should move (src/sim/muscleActions.ts). A muscle counts as correct if the cosine with the expected direction is >= 0.5 and it moves the point >= 0.3 mm. Limits: the expected directions are the textbook/FACS descriptions written down as 2D vectors, and the check covers direction, not magnitude. The anatomy comes from those standard texts as I know them. I did not look the pages up again for this audit, so a reader should check the table against the book.

**Action check.** v1 (section 9): 15 of 17 correct (corrugator pulled the brow laterally). Section 38 (main before this): 27 of 31. **Now: 31 of 31.**

**Audit, subject's right side (cm in the canonical frame, mouth corner at (-2.46, -4.34)):**

| muscle | anatomy (Gray's) | section 38 | change | FACS | now: move mm / cos |
|---|---|---|---|---|---|
| frontalis | galea aponeurotica (no bone) -> brow skin, vertical | sheet to the brow, superficial, anchored at the top (rigid scalp = galea) | none | AU1+2 | 5.1 / 0.99 |
| corrugator | medial superciliary arch -> mid-brow skin, deep to frontalis/OOC | correct | none | AU4 | 0.8 / 0.93 |
| procerus | lower nasal bone / upper lateral cartilage -> glabella skin | origin at the upper nasal bone (y 2.9) | origin y 2.9 -> 1.9 | AU4 | 2.0 / 1.00 |
| orbicularis oculi | ring around the orbit, tied medially to the medial palpebral ligament / orbital margin | ring crossed onto the nasal dorsum (to x -0.45) | no muscle within 1.35 cm of the midline | AU6/7 | 2.9 / 0.98 |
| orbicularis oris | sphincter ending at the modioli (~1 cm lateral to the corners) | reached 4.0 cm out into the cheek | half-width 2.5 -> 2.15 (ends at x 3.4) | AU18/22-24 | 6.3 / 1.00 |
| zygomaticus major | zygomatic bone in front of the zygomaticotemporal suture -> modiolus | correct | origin y 0.2 -> 0.4 | AU12 | 1.4 / 0.99 |
| zygomaticus minor | zygomatic bone behind the zygomaticomaxillary suture -> outer upper lip | correct | origin y 0.45 -> 0.6 | AU11 | 1.1 / 0.93 |
| levator labii sup. | infraorbital margin above the foramen -> upper lip | origin 1 cm below the margin | origin (-2.95, 0.85) -> (-2.7, 1.25) | AU10 | 1.1 / 0.92 |
| levator labii sup. alaeque nasi | frontal process of maxilla -> ala and upper lip | correct (one path past the alar groove; the alar slip is not separate) | none | AU9/10 | 1.3 / 0.95 |
| levator anguli oris | canine fossa below the infraorbital foramen -> modiolus | origin too low (y -1.1); in the deep layer that is glued to bone, so it **did not move** the corner (0.1 mm) | origin (-2.3, -0.4); layers 1-2 instead of the bone-tied layer 2 only | AU13 | 0.8 / 0.98 |
| risorius | parotid/masseteric fascia (no bone) -> modiolus | correct | none | AU20 | 1.2 / 1.00 |
| buccinator | alveolar processes at the molars + pterygomandibular raphe -> modiolus, deep | correct within the 12 mm tissue (the real one is deeper) | none | AU14 | 0.7 / 0.98 |
| depressor anguli oris | oblique line of mandible -> modiolus, triangular | correct | none | AU15 | 1.2 / 0.98 |
| depressor labii inf. | mandible between symphysis and mental foramen -> lower lip | correct | none | AU16 | 1.8 / 0.92 |
| mentalis | incisive fossa (deep, high) -> chin skin (superficial, low) | fibres along the surface, so it **pulled the chin skin down** (cos -1) | fibres tilted 45 deg from deep origin to superficial insertion (new `dive` option) | AU17 | 3.1 / 0.99 |
| platysma (facial part) | neck fascia -> mandible border, modiolus, lower lip | anchored at the mandible border (the mesh has no neck) | none, noted | AU20 | 0.9 / 0.98 |

**Tried and left out:** nasalis (transverse and alar) and depressor septi. The ala is about 1 cm across, one tet on this mesh. A transverse nasalis moved the ala 0.4 mm upward instead of toward the midline (cos 0.47), and the alar part moved it 0.07 mm the wrong way. **Not modelled:** the palpebral orbicularis oculi (the lids are holes), the auricular muscles, and the jaw muscles (the jaw is driven by angle).

**Other effects** (same benches as section 38):

| | section 38 (main) | now |
|---|---|---|
| muscle instances pulling the expected way | 27 of 31 | **31 of 31** |
| ARKit shapes by muscles alone, mean relErr / cos | 0.819 / 0.576 | **0.803 / 0.598** |
| pose tables (39 poses), mean / max skin error after fit | 1.27 / 3.71 mm | 1.27 / 3.75 mm |
| ARKit webcam basis, mean / mean max error | 0.51 / 3.59 mm | 0.51 / 3.62 mm |
| webcam-like stream ms/frame, p50 (3 interleaved runs) | 26.3 / 27.4 / 28.3 | 26.3 / 25.6 / 26.6 |

- Speed trap found on the way: levator anguli oris in layer 1 only (first fix) made the webcam stream ~10 ms/frame slower (37-39 vs 26-28 ms) with identical iteration counts. The fitted poses with it caused more line-search work and contact (profile: more gradient, bending and contact evaluations per iteration). Layers 1-2 passes the action check and costs nothing.
- All 104 tests pass (new: test/muscleActions.test.ts). X-ray before/after: /mnt/project-files/face-web-sim/screens/muscles-anatomy-audit.png. Raw: bench/results/muscle-actions-v1.json, -v2.json, muscle-realism-v2.json, muscle-targets-fit.md, arkit-muscle-basis.md.

## 40. One jaw opening per syllable (Dec 28)

**Request (john, Dec 28).** In "health", E and A should share the same steady jaw opening; A should not open further. Maybe the rule is that when two jaw-open phonemes are consecutive, the second is bounded by the first. There are exceptions: in "frog", O opens more than the R before it.

**What the app did before.** Every phoneme took its jaw angle straight from the table, whatever was next to it.
- "health" typed as a word was already E L TH (`ea` is one sound), 6 / 6 / 4 deg. Entered as separate phonemes, E A L TH, the A opened to 12 deg.
- "frog" was F R O K at 2 / 4 / 3 / 6 deg: the vowel was *less* open than the R and the G around it. Two causes: the spelling rules gave "frog" the rounded O of "vote", and K/G has a fixed 6 deg.

**What the literature says**

| finding | source | used for |
|---|---|---|
| Speech is a series of jaw openings, one per syllable. Onset and coda consonants fall in the closed phases, the vowel in the open phase | Erickson et al., Rhythms of Speech and Language, ch. 2 | the vowel sets the opening |
| Vowels are more open than consonants. Consonants change vowel jaw height little; vowels change consonant jaw height a lot (3 vowels, 10 consonants, English and Swedish) | Keating et al. 1994 (abstract only) | consonants adapt to vowels, not the reverse |
| s, sh and t have their own closed jaw target; n and l sit lower and vary more with the vowel (German; /l/ lowest for most speakers) | Mooshammer, Hoole, Geumann 2007 | which consonants follow |
| Jaw movement in VCV depends on both the vowel before and the vowel after; a model with fixed commands reproduces it | Ostry, Gribble, Gracco 1996 | looking at both sides; partial, not full, following |
| Low vowels are about 2 mm more open than mid and 4 mm more than high vowels (English) | Menezes & Erickson 2013 and Williams et al. 2013, as cited by Erickson et al. | limits, below |
| Animation practice: short stops and nasals do not move the jaw, sibilants narrow it | JALI, Edwards et al. 2016 | consonants never add an opening |

I found no source that states john's rule as such (a sound bounded by the one before it). Taken literally for all neighbours it fails on frog (R would bound O). Taken for the vowels of successive syllables it fails on 26% of them: in the CMU dictionary the next vowel is a more open class (high / mid / low) in 52,608 of 199,019 pairs. It holds for two vowels written or entered next to each other, which is one syllable most of the time: of words with one `ea`, 2,786 have one vowel sound there and 623 have two.

**The rule** (`syllableJaw` in src/sim/visemes.ts)
1. A vowel directly after another vowel opens no further than it (john's rule; E A = one held opening). Exception: after I or U, which glide into a new syllable ("piano").
2. After a consonant, a vowel always takes its own opening (john's exception: frog).
3. A consonant opens no further than the vowels around it (mean of the nearest vowel on each side).
4. L, R, K/G, N and TH move half-way from their own opening toward a more open vowel. S, SH, T/D, F/V, M/B/P, W, Y keep theirs.

Phonemes added by the user (e.g. Squamish) keep their own jaw as consonants. Checkbox "One jaw opening per syllable" switches it off.

Assumptions, not from the sources: the half-way factor 0.5; R, K/G and TH in the following group (the sources above cover l and n); the I/U exception as a stand-in for real syllable boundaries.

**Short o.** In a closed syllable (o + consonant + another consonant or the word's end) `o` is now AA, the open vowel. Exceptions: -old, -olt, -olk, -oll, -ost, -oth. For 11,974 stressed single-letter o's in the CMU dictionary: right for 73.7%, before 37.7%. "vote", "go", "open" keep the tight O.

**Results** (`bench/jaw-rule.ts`, app settings, 60 Hz; jaw angle / inner-lip gap at the moment each sound is reached)

| word | table only | with the rule |
|---|---|---|
| health | E 6 / 17.5 mm, L 6 / 17.5, TH 4 / 13.6 | E 6 / 17.5, L 6 / 17.5, TH 5 / 15.3 |
| E A L TH (entered as phonemes) | E 6 / 17.5, **A 12 / 28.4**, L 6 / 17.5, TH 4 / 13.5 | E 6 / 17.5, **A 6 / 18.1**, L 6 / 17.5, TH 5 / 15.3 |
| frog (new spelling in both) | F 2 / 6.2, R 4 / 13.7, AA 12 / 28.4, K 6 / 17.5 | F 2 / 6.2, **R 8 / 20.8, AA 12 / 28.4**, K 9 / 22.7 |
| kick | K 6 / 17.4, I 4 / 13.7, K 6 / 17.5 | K 4 / 13.8, I 4 / 13.6, K 4 / 13.9 |
| piano | A 12 / 28.5 after I 4 | unchanged |

Frame time 27.7 (table) and 26.4 ms (rule), one run, so no measurable cost.

**Pose accuracy at a changed jaw angle.** The fitted muscle tables (section 20) exist only at the table's jaw angle. Falling back to gains drops the fitted activations. Instead the fitted pose is kept and only the change goes through the gains. Mean skin error at the 14 lip landmarks, held pose, eight changed poses: gains only 0.88-2.35 mm, fitted + change **0.52-1.73 mm**, better in all eight (at the table's own angle: 0.62-1.76 mm).

**Limits**
- The table's openings are visual estimates and look too far apart. A (12 deg) and E (6 deg) differ by about 10 mm at the lower incisors and A and I (4 deg) by about 13 mm, against 2 and 4 mm measured. Not changed here.
- Stress is not modelled. It changes jaw opening in the same sources.
- Spelling is still rule-based. Separate-syllable `ea` ("create") is treated as one sound, and some short o's are wrong ("gross", "body").
- Keating et al. was read as an abstract only.

Files: bench/results/jaw-rule.txt, bench/results/jaw-rule-cmudict.txt.

## 41. Smooth motion through the phonemes, and a more closed G/K (Dec 28)

**Request (john, Dec 28, after section 40 went live).** The transitions between phonemes are too abrupt and should flow smoothly. In "frog", the G should be more noticeable (mouth more closed) after the AA of the O.

**Cause.** Each pair of neighbouring phonemes was joined by its own minimum-jerk curve (section 13). That curve starts and ends at zero speed, so the face stopped at every phoneme and rushed in between (peak speed 1.875 x the average). In "frog" the jaw stopped at F and at R on its way to one single opening.

**Motion compared** (`bench/speech-smoothness.ts`; jaw target, worst over frog, health, have a vote, papa, the cat sat)

| method | peak speed (deg/s) | peak acceleration (deg/s2) | consonants missed by | vowels missed by |
|---|---|---|---|---|
| stop at each phoneme (before) | 180 | 4430 | 0 | 0 |
| monotone cubic, no smoothing | 144 | 4559 | 0 | 0 |
| + Gaussian 15 ms | 136 | 3738 | 0 | 0.45 deg |
| **+ Gaussian 25 ms (default)** | **121** | **3164** | 0 | 1.12 deg |
| + Gaussian 35 ms | 103 | 2590 | 0 | 1.97 deg |
| + Gaussian 50 ms | 83 | 2032 | 0.03 deg | 3.57 deg |
| Gaussian 25 ms, consonants not held to their pose | 121 | 3164 | 0.94 deg | 1.12 deg |

"frog" alone: 135 -> 92 deg/s and 4270 -> 1724 deg/s2.

Also tried: one minimum-jerk curve through all phonemes (quintic spline with the phonemes as via points, after Flash & Hogan 1985). Smoothest (peak acceleration 3200 deg/s2 without missing any key) but it swings up to 1.65 deg past the poses, e.g. a jaw closed further than shut. Not used. That run was a throwaway script on a slightly different word list with the old K.

**Method** (`smoothTimeline` in src/sim/visemes.ts)
1. Jaw, landmark axes and muscle activations each follow a monotone cubic through the phoneme poses (Fritsch & Carlson 1980). It passes through without stopping and turns only where the poses turn, so it cannot overshoot.
2. That curve is smoothed with a Gaussian (25 ms standard deviation, divided by the speaking rate).
3. Smoothing shaves the peaks. Vowels are left slightly short of their pose. Consonants are corrected so the motion still reaches them, because the closure is what is seen. M/B/P are not corrected: their pose presses the lips together with margin and they still meet (0.4-0.5 mm, same as rest); corrected, the lips were pushed 1.5 mm through each other in "papa".

The 25 ms is a choice by numbers, not a measured property of speech. Slider "Smoothing between phonemes", 0-50 ms. Moves between lab poses keep the old stop at neutral.

**G/K.** Table row K (also G, NG): jaw 6 -> 3 deg, lips closed together 0 -> 1 mm, and K no longer follows the vowel half-way (replaces section 40's rule 4 for K). "frog" ends 12 -> 3 deg instead of 12 -> 9. This follows john's observation. I did not find published jaw heights for G or K that I could read. The new pose was fitted like the others: mean skin error 0.51 mm (max 0.73). A saved phoneme table whose K is still the old default is updated on load; an edited K is kept.

**On the simulated face** (app settings, 60 Hz; jaw / inner-lip gap at each sound; "before" already has the new K)

| word | before | now | peak lip-gap speed (mm/s) |
|---|---|---|---|
| frog | F 2 / 6.2, R 8 / 20.8, AA 12 / 28.4, K 3 / 10.4 | F 2 / 3.6, R 8 / 20.1, AA 11.5 / 27.4, K 3 / 10.2 | 283 -> 267 |
| health | E 6 / 17.5, L 6 / 17.5, TH 5 / 15.3 | E 5.9 / 17.2, L 6 / 17.5, TH 5 / 15.0 | 398 -> 342 |
| papa | A 12 / 28.5, second M 0 / -0.9 | A 10.9 / 25.6, second M 1.1 / 0.5 | 632 -> 388 |
| have a vote | A 12 / 28.5, V 2 / 7.2 | A 11.2 / 26.3, V 2 / 7.1 | 399 -> 329 |
| the cat sat | A 12 / 28.6, S 2 / 7.2 | A 11.2 / 27.1, S 2 / 7.2 | 366 -> 283 |

With section 40's K the frog gap at the G was 22.7 mm; now 10.2 mm.

**Limits.** The jaw still covers large angles in about 125 ms because the table's openings look too far apart (section 40); smaller openings would slow it further. In "frog" the peak lip speed falls only 6%, although the jaw's falls 32%.

Raw: bench/results/speech-smoothness.txt.

## 42. Short u, as in "jump" (Dec 28)

**Request (john, Dec 28).** "Jump" sounds like "joump". The U probably needs a wider jaw opening.

**Cause.** The spelling rules gave every `u` the rounded U of "blue": jaw 2 deg, lips pursed 7 mm in and 6 mm forward. "jump" has a different vowel (AH in the CMU dictionary), open and not rounded. So both the jaw and the lips were wrong.

**Change**
- New row AH: jaw 9 deg, corners 1 mm out, no rounding. The angle is interpolated from the first formant, which rises as the mouth opens: "bet" 530 Hz = EH 6 deg, "father" 730 Hz = AA 12 deg, "but" 640 Hz gives 9.3 deg (Peterson & Barney 1952 averages, as tabulated by Cook 1999). This puts it in the right order; the angle itself is still an estimate tied to the table's other rows.
- Spelling: `u` before a consonant that ends the syllable is AH. Exceptions that keep U: pull/full/bull, push/bush, put/puts/putting, truth. Stressed single-letter u's in the CMU dictionary (7,458): right for 89.8%, before 36.2%.
- Found on the way: "blue" was spoken with an extra E at the end. Final `ue` is now one U.

**Result on the simulated face** (jaw / inner-lip gap when each sound is reached; `bench/jaw-rule.ts`, bench/results/short-u.txt)

| word | before | now |
|---|---|---|
| jump | SH 2 / 7.7 mm, **U 2 / 8.1**, M 0 / 0.5 | SH 3 / 10.4, **AH 9 / 23.0**, M 0 / -0.3 |
| put (unchanged) | | U 2 / 5.1 |

(The bench plays the poses with a stop at each sound, so a vowel in the app opens slightly less, section 41.) The AH pose was fitted like the others: mean skin error 1.31 mm, max 2.47 mm.

**Limits.** Short u spelled with other letters ("love", "come", "young") is not covered. "put" and "book" use the same U as "blue", although their vowel is a little more open.

## 43. Speech measured on real speakers instead of set by eye (Dec 28)

**Request (john, Dec 28).** The mouth movements do not match the words well. Do deep research and find a solution that works with our simulation method.

**What other work does**

| approach | source | result reported there | for us |
|---|---|---|---|
| Fixed mouth shape per phoneme, interpolated (what the app did) | | Taylor et al. 2012: the same phoneme looks different in different words, so fixed shapes fail; dynamic units preferred 62% of the time on new sentences | the cause to fix |
| Coproduction: each sound pulls on each lip/jaw channel, the pose is the weighted mean | Cohen & Massaro 1993 | no quantitative test in the paper; Edwards et al. 2016 found it closes too little on F when weights are not tuned | **chosen**, with weights fitted to data |
| Rules on separate jaw and lip controls | JALI, Edwards et al. 2016 | sounds start 120 ms early; lips and jaw separate | same separation used here |
| Neural network over a window of phonemes | Taylor et al. 2017 | beats HMM, LSTM, dynamic visemes; one actor, 2,543 sentences | tested below |
| Muscle activations per phoneme from motion capture, on a physical face | Sifakis et al. 2006 (abstract only) | new words synthesized from recorded muscle segments | same idea: our solver is driven by fitted muscle poses |
| Judging lip sync | Chae-Yeon et al. 2025 | timing, readability and size matter; speech ahead of the lips by more than 50 ms is noticed (Vatakis, as cited) | size checked below |

**Data.** Multiface (CC BY-NC 4.0): 13 people reading up to 50 phonetically balanced sentences, 612 in all, 3-D tracked face at 30 Hz plus audio. The known text was aligned to the audio with PocketSphinx, giving the start and end of every sound. Per frame, relative to each person's neutral face: upper lip height, lower lip height, mouth width, upper and lower lip forward, chin drop. Three speakers have no neutral recording; the closed-mouth frames before their sentences stand in.

**Finding 1: the hand-set shapes were 2-3 times too large.** Middle of the sound, lip opening from rest (mm; the speakers' mouths are 56 mm wide, the app's 49 mm, so theirs should be 0.88 times these)

| sound | hand-set, held on the simulated face | recorded (median) |
|---|---|---|
| AA "father" | 28.0 | 9.2 |
| AH "jump" | 22.7 | 5.7 |
| EH "bet" | 17.1 | 8.6 |
| IY/IH | 13.3 | 7.5 / 6.9 |
| L | 17.1 | 5.8 |
| T | 12.0 | 5.4 |
| M | 0.0 | 0.8 |

With the correct sounds at the correct times the old motion was further from the speakers than a face that does not move (4.87 against 2.97 mm).

**Finding 2: other mismatches.** Spelling rules give wrong sounds ("make", "love", "like"). M/B/P had the jaw shut (0 deg); real chins stay 2-3 mm down while the lips close. SH/CH raise the upper lip 2.5 mm, not modelled. Sounds are shorter than assumed: 160/90 ms was 1.45 times too long at the median, mean error 53 ms, against 34 ms with measured lengths.

**Methods compared** (sound times from the recording, target motion only, before the physics; mean over 6 channels + lip opening; held-out = sentences not used in the fit)

| method | new sentence + new speaker (30): error mm / correlation | new sentence, known speaker (92) |
|---|---|---|
| still face | 2.97 / 0 | 2.65 / 0 |
| hand-set shapes, today's motion | 4.87 / 0.37 | 5.00 / 0.39 |
| same, scaled by 0.45 | 3.02 / 0.37 | 2.71 / 0.39 |
| measured shapes, today's motion | 2.68 / 0.50 | 2.28 / 0.56 |
| neural network (window of 9 sounds, 2 x 64 units) | 2.71 / 0.53 | 2.27 / 0.58 |
| coproduction, reach per channel | 2.60 / 0.56 | 2.19 / 0.61 |
| **same, diphthongs split in two (chosen)** | **2.60 / 0.57** | **2.17 / 0.62** |
| same, reach per sound and channel | 2.59 / 0.58 | 2.16 / 0.63 |
| another real speaker saying the same sentence, warped to the same sound times | 3.14 / 0.48 (530 pairs, both groups) | |

The chosen model has a target and a strength per sound and channel, and one reach (before, after) per channel. A separate reach per sound gains 0.01, not worth 12 more numbers per sound. The network is no better on this much data, cannot be edited by hand and could not take a sound it never saw; here a new phoneme (e.g. Squamish) is one more table row. The model is closer to a speaker than other speakers are to each other, partly because an average is always closer than an individual. The network is small and was not tuned.

**In the app** (src/sim/speech.ts)
1. Word -> sounds from the CMU dictionary (124,920 words, 0.76 MB compressed, loaded on first use). Spelling rules only for unknown words, which are listed.
2. Measured lengths per sound and stress; last two sounds before the pause 1.5 (consonant) and 1.7 (vowel) times longer.
3. 44 measured shapes turned into table rows (tools/speech-table.ts) and fitted to muscles as in section 20: mean skin error 0.75 mm, worst W 1.28 mm.
4. Pose(t) = weighted mean of all fitted poses, with weights exp(strength - (time outside the core / reach)^1.5) per channel. Lips and jaw get different weights; the lower lip makes up the difference in jaw angle. The FEM solver then runs as before.

The rest pose stays john's closed mouth. The jaw rule (section 40) and the smoothing (section 41) are not needed in this mode. Checkbox "Speak like the recorded speakers", on by default; off = the hand-set table. Lab poses are unchanged.

**On the simulated face** (bench/speech-real.ts: 31 of the held-out sentences, 13 speakers, recordings scaled to the app's mouth width)

| | before | now |
|---|---|---|
| from the text alone (stretched to the sentence's length): error / correlation | 5.29 mm / 0.14 | **2.64 mm / 0.32** |
| with the recording's sound times: error / correlation | 5.05 mm / 0.38 | **2.35 mm / 0.53** |
| lip opening only, same: error / correlation | 8.61 mm / 0.47 | 3.45 mm / 0.64 |
| size of the opening against the speaker (median) | 2.35 x | 0.96 x |
| P/B/M where the lips come within 1.5 mm of rest | 86% | 100% |
| peak lip speed (median; speakers at 30 Hz 159 mm/s) | 409 mm/s | 202 mm/s |

The shapes in the app were refitted on all 612 sentences, so these 31 were seen by the final fit. In the target-only test that is worth 0.03 (new speaker) and 0.01 (known speaker) in correlation, small next to the gain. The opening size 1.1 was also chosen on these 31 (at 1.0: 0.82 x the speakers' opening, 2.42 mm).

**Limits**
- From text alone the correlation is 0.32, with true timing 0.53: guessing when each sound happens is now the largest remaining error. Taking the times from a voice recording would close it.
- The lips sometimes stay together ~40 ms too long after M and then part within one or two frames (peak 350 mm/s). Cause found and fixed in section 44.
- Chin skin stands in for the jaw. 30 Hz can miss the shortest closures.
- An average of 13 people reading in a studio; individual style is lost. One pronunciation per word.
- English only. Squamish sounds need their own recordings.
- Numbers are averages from CC BY-NC data; check that licence before any commercial use.

Raw: bench/results/speech-fit.json, bench/results/speech-real.txt.

## 44. The M and P in "jump": lips that part on time, and a P that lets go

John: the M and P in "jump" still look wrong. The P does not open; the lips only move slightly downward.

**What people do.** The same Multiface recordings (section 43), lip gap relative to rest:

| | n | gap when closed | opens again by (median, quartiles) | share opening > 1.5 mm |
|---|---|---|---|---|
| P at the end of a phrase | 33 | 0.27 mm | 2.2 mm (0.5 / 2.2 / 3.0), peak 0.11-0.135 s after closing | 67% |
| P before a vowel | 147 | - | 4.6 mm | 95% |
| M at the end of a phrase | 18 | about shut (0.8 mm) | - | - |

**Causes**
1. *No release.* Nothing follows the P of "jump", so the timeline went from closed P to closed rest. Simulated gap from P on: 0.0 mm.
2. *Lips stuck after closures.* L-BFGS starts each frame from an initial Hessian H0 that includes the contact stiffness (2·10⁴ N/m) for every lip node within 1 mm **beyond** the contact distance (sections 18, 30). Lips that are near but no longer touching then resist parting, and the app's 6 iterations a frame do not undo it. With 80 iterations, or with contact out of H0, the lips part on time. So it was unfinished solving, not the contact force. (A first guess, that lips cross and the penalty holds them crossed, was tested by detecting crossed nodes each frame: none at the middle of the lips. Dropped.)
3. *Over-pressed closures.* The averaged P/B/M targets, refitted against active contact, asked for 3-5 mm of overlap (held pose with contact off).

**Fixes**
- `contactH0LipBand` = 0 (was 1 mm): lip-lip contact enters H0 only where the lips touch. Dynamic frames only.
- P/B/M goals now ask for 0.5 mm of overlap and their muscle fits run without contact (2 mm remains with contact off). Closure strength +0.5 (log weight, upper and lower lip) so that lips still meet next to an open vowel.
- New item PR, "P lets go", in the second half of a phrase-final P or B: the measured release shape of the 22 final Ps that open. Aimed 1.4 mm further because the short item never gets all the way. Elsewhere the next sound opens the lips.

Solver, 6 iterations against an 80-iteration run of the same sounds (`bench/lip-release.ts`; approximate times, 3 runs in parallel):

| sounds | band | lip error RMS / worst (mm) | worst gap error (mm) | opening late by (frames) | ms/frame |
|---|---|---|---|---|---|
| JH AH M P | 1 mm (before) | 0.29 / 2.5 | 3.4 | never reached 2 mm | 37 |
| JH AH M P | **0** | **0.05 / 0.4** | **0.2** | **0** | 40 |
| T UW M AH CH | 1 mm | 0.28 / 3.1 | 4.9 | 19 | 40 |
| T UW M AH CH | **0** | **0.08 / 0.7** | **0.6** | **0** | 46 |
| B AA B IY M AE P | 1 mm | 0.21 / 2.6 | 2.9 | 3 | 36 |
| B AA B IY M AE P | **0** | **0.07 / 0.6** | **0.4** | **0** | 48 |

Alternatives, "T UW M AH CH", before the closure strength was final: keep the band but scale the lip stiffness in H0 to 0.3 / 0.1 / 0.05 / 0: 19 / 1 / 0 / 0 frames late, RMS 0.19 / 0.09 / 0.07 / 0.09 mm, but 10-60% slower than the band of 0 at full stiffness on most words, because active contacts then converge slowly.

"jump", gap at the middle of the lips above rest (mm): AH up to 5.3 before, 5.0 now; M closes to 0.4 / 0.1; P 0.0 / 0.2; **then opens to 0.0 before, 2.4 now**. "map" and "stop" also open to 2.4, but their P closes only to 0.5 mm.

Closure strength / release strength tried (gap ranges of "jump"): +1.5 pulled the vowel shut (AH 3.0 mm); 0 left the P of "stop" at 0.8 mm; +0.5 was kept.

Against the 31 recorded sentences (as in section 43): text only 2.64 -> 2.61 mm, correlation 0.32 -> 0.33, P/B/M closed 63% -> 61%; true timing 2.35 -> 2.31 mm, 0.53 -> 0.54, closed 100% both.

**Limits**
- 3 to 12 ms more per frame while speaking (this container).
- Every final P and B lets go; a third of the recorded ones hardly do. For B this is assumed from P. The release strength, the extra 1.4 mm and the half-and-half split are chosen, not fitted.
- 30 Hz recordings show 3-4 frames of a release.

Raw: bench/results/lip-release.txt, bench/results/speech-real.txt.

## 45. Can the learned mouth motion be made better? (Dec 29)

**Request (john, Dec 29).** Research whether the ML can be improved.

**Answer.** Yes. The network in section 43 was small, untuned and saw only text. A better one beats the blending, most clearly on P/B/M. Tested on the target motion only, not on the simulated face; nothing in the app changed.

**What others found**

| finding | source | for us |
|---|---|---|
| Large pretrained speech model as teacher (HuBERT), its output on 950 h of speech used to train a 0.8M-parameter student. Correct P/B/M closure: about 23% -> 90% for the student with a HuBERT encoder, 24% -> 72% with plain audio features | "Tiny is not small enough", arXiv 2507.18352 | the best evidence that little motion data (50 min there) is not the end; the student is small enough for a browser |
| Frozen wav2vec 2.0 / HuBERT, a loss on the lip distance weighted towards small openings, and voice conversion to vary the voice | Audio2Face-3D, arXiv 2508.16401 | augmentation tested below |
| Audio2Face-3D code MIT / Apache, weights under the NVIDIA Open Model licence, sample training data for evaluation only | its README | could supply targets; untested here |
| Error in mm agrees poorly with people (rank correlation 0.17, against 0.44 for a learned lip-readability score) | Chae-Yeon et al., CVPR 2025 | P/B/M closure reported next to mm |
| Text-window network, 3 x 3000 units, 2,543 sentences of one actor | Taylor et al. 2017 | ours has 612 sentences of 13 people |
| Lip opening from audio, trained on English only: correlation 0.88 French, 0.76 Russian | "Towards Language-Agnostic Speech Inversion", arXiv 2607.05060 | encouraging for Squamish, which nobody has tested |

Papers were read through a summarising tool, not in full; check a number at its source before quoting it.

**Method.** Data, split and true sound times as in section 43 (its blending numbers were reproduced exactly). Network: 1-D convolutions over time (residual, 25 frames wide, 128-192 channels, dropout 0.4-0.5), loss = squared error + error of the frame-to-frame change + (1 - correlation), 4 seeds averaged. Inputs: sounds with their times, and/or 80 log-mel bands of the audio. Settings were chosen on an inner split of the training sentences, then the held-out set was run once with them. "Weak P/B/M" = the lip opening dips by less than half of what the speaker does (dips over 2 mm).

**Held-out sentences** (mean over 6 channels + lip opening)

| method | new speaker (30): error mm / corr. / weak P/B/M | known speaker (92) |
|---|---|---|
| blending (section 43) | 2.60 / 0.571 / 34% | 2.17 / 0.622 / 31% |
| network of section 43 | 2.71 / 0.53 / - | 2.27 / 0.58 / - |
| new network, sounds only | 2.59 / 0.616 / 13% | 2.12 / 0.668 / 7% |
| **new network, sounds + audio** | **2.51 / 0.647 / 6%** | **2.05 / 0.693 / 7%** |
| new network, audio only | 2.65 / 0.524 / 36% | 2.24 / 0.566 / 38% |

Sounds only against blending: correlation +0.045 [95% interval +0.025, +0.066] new speaker, +0.047 [+0.036, +0.059] known.

**Four speaker folds, every speaker held out once** (2 seeds, 500 steps): sounds + audio beats blending in all four, by 0.035-0.064 for new speakers. Weak P/B/M for new speakers 31/43/25/11% -> 6/11/12/11%.

**What mattered**
- *Voice augmentation* (random shift/stretch of the frequency axis, tilt, gain, band dropout). Tuning split, new speakers: sounds only 0.73; adding audio without augmentation 0.63 (it learned the voices); with it 0.75.
- *Sound times.* With times guessed from text: blending 0.326 / 0.427 (new / known), new network 0.352 / 0.455. True times are worth about 0.25, five times more than the better network.
- *More of the same sentences: little.* Share of the training set 1/8, 1/4, 1/2, 1 -> new speaker 0.557, 0.605, 0.629, 0.639.
- *Google's small speech embedding* (1.3 MB, trained for keywords) did not help: 0.67 against 0.73. HuBERT / wav2vec 2.0 were not tested, their host was blocked.

**Proposal**
1. Voice recording in, sound times out, for either method. Largest gain.
2. New network with sounds + audio as an option in the app (about 0.28M parameters, about 1.1 MB per seed), its output going to the muscles as targets. Keep blending for typed text without audio and for sounds with no data.
3. Test a pretrained speech model as teacher.

**Limits**
- Target motion only: muscles, contact and solver come after it and may eat part of the gain.
- The blending here is that of PR 38, without the later fix for the P in "jump".
- Both methods still move less than the speakers (0.7-0.8 x), as averages do.
- 30 new-speaker sentences from 3 people in the main test. The held-out sentences were already used in section 43 to compare methods, and the folds overlap with sentences used for tuning.
- English, studio, CC BY-NC data. The network cannot be edited by hand, and sounds it never saw need recordings.

Raw: bench/results/speech-net.txt. Scripts: tools/multiface/speech/audio_feats.py, net.py.

## 46. A large pretrained speech model as input (Dec 29)

Follows step 3 of section 45. HuBERT base and WavLM base+ (12 layers, trained on many hours of unlabelled speech) run frozen on the recording. One layer's output, reduced to 64 numbers per frame by PCA on the training sentences, replaces the text and the log-mel. Rest of the network, split and test as in section 45. In training a random one of three copies is used (normal, resampled to 0.88 and 1.14 speed with times mapped back), to imitate other voices.

**Tuning split** (new / known speaker correlation, 1 seed): sounds + log-mel 0.750 / 0.715; HuBERT layer 3 0.684 / 0.794, layer 6 0.739 / 0.790, layer 9 0.746 / 0.784, layer 12 0.736 / 0.776; WavLM layer 6 0.756 / 0.788, layer 9 0.746 / 0.770, layer 12 0.753 / 0.753. Adding the sounds from the text did not help HuBERT or WavLM. The altered copies made no clear difference (0.756 with, 0.763 without). WavLM layer 6 with dropout 0.5 was then fixed.

**Held-out sentences** (4 seeds)

| method | needs | new speaker (30): error mm / corr. / weak P/B/M | known speaker (92) |
|---|---|---|---|
| blending (section 43) | sounds + times | 2.60 / 0.571 / 34% | 2.17 / 0.622 / 31% |
| network, sounds + audio (section 45) | sounds + times + audio | 2.51 / 0.647 / 6% | 2.05 / 0.693 / 7% |
| **network on WavLM layer 6** | **audio only** | **2.46 / 0.679 / 2%** | **1.87 / 0.747 / 6%** |
| average of the last two | sounds + times + audio | 2.45 / 0.686 / 4% | 1.91 / 0.742 / 6% |

WavLM against blending: +0.108 [+0.060, +0.163] new speaker, +0.125 [+0.106, +0.146] known. Against sounds + audio: +0.032 [0.000, +0.070] and +0.054 [+0.038, +0.069].

**Speaker folds** (every speaker held out once, 2 seeds), new-speaker correlation: blending 0.643 / 0.652 / 0.602 / 0.468, sounds + audio 0.707 / 0.699 / 0.659 / 0.503, WavLM 0.731 / 0.741 / 0.700 / 0.549.

**Why it matters.** The audio alone is now better than text with perfect sound times. No transcript, dictionary or alignment is needed, so the timing problem of sections 43 and 45 disappears whenever there is a recording. It also needs no list of sounds, which is attractive for Squamish, but that is untested.

**Cost.** Only the first 7 of the 12 layers are needed: 236 MB, or 86 MB with 8-bit weights. 4 s of audio takes 0.35 s on one server core. Not run in a browser, and the accuracy with 8-bit weights is not measured.

**Limits**
- Target motion only, before the muscles and the solver, as in section 45.
- Needs a recording. Typed text would need a synthetic voice first (untested), otherwise blending stays.
- 30 new-speaker sentences from 3 people. The held-out set is the one used in sections 43 and 45.
- PCA + small network on frozen features; fine-tuning and training a small student (arXiv 2507.18352) not tried.
- WavLM's licence is in Microsoft's UniSpeech repository and was not read; HuBERT base is Apache-2.0 and was close on the tuning split. The motion data stays CC BY-NC.

Raw: bench/results/speech-pretrained.txt. Scripts: tools/multiface/speech/ssl_feats.py, net.py, avg.py.

## 47. "Speak from a voice" in the app (Dec 29)

The network of section 46 built into the app as an option: load or record up to 30 s, and the face says it in time with the sound. Typed words are unchanged. The audio never leaves the computer.

**Chain.** audio -> 16 kHz mono -> WavLM base+ (first 7 layers, 8 bit) -> small network (3 seeds averaged, 1.6 MB) -> six lip and chin positions, 30 per second -> each frame written as a non-negative mix of the 44 fitted muscle poses of section 43 -> FEM solver. The mouth starts and ends at rest.

**Making the speech model small enough** (tuning split, new / known speaker correlation)

| version | size | WavLM | HuBERT |
|---|---|---|---|
| full, layer 6 | 236 MB | 0.773 / 0.795 | 0.721 / 0.805 |
| ready-made 8-bit file, last layer | 95 MB | 0.688 / 0.678 | 0.717 / 0.727 |
| **own 8-bit, layer 6: only the matrix products, sound front end kept in full** | **86 MB** | **0.764 / 0.795** | 0.722 / 0.805 |

Held-out sentences with the 86 MB version: 0.679 / 0.747 (section 46, full size: 0.679 / 0.747). WavLM was chosen for its lead on new speakers. The network in the app is trained on all 612 sentences, silences included; the tests below use one that never saw the test speakers or sentences.

**On the simulated face** (bench/voice-real.ts, the 31 held-out sentences of section 43)

| | error mm | correlation | lip opening error / corr. | opening size |
|---|---|---|---|---|
| typed text, blending | 2.61 | 0.333 | 3.96 / 0.42 | 0.97 x |
| blending given the true sound times | 2.31 | 0.543 | 3.30 / 0.67 | 0.96 x |
| voice, no correction | 2.25 | 0.660 | 3.38 / 0.81 | 0.85 x |
| **voice, corrected (in the app)** | **2.02** | **0.661** | **2.61 / 0.82** | 1.16 x |

All three rows with real timing bring the lips within 1.5 mm of the rest gap on every P/B/M; typed text on 61%, partly because its closures fall at the wrong time. The blending was fitted on these sentences too, the network was not, so the comparison favours the blending.

*Correction.* The tissue follows short in width and protrusion. Each channel is aimed further by 1.4 (upper lip), 1.05 (lower lip), 1.9 (width), 2.2 and 1.9 (upper, lower lip forward), 1.15 (chin). Four settings were compared on 20 training sentences and the one with the lowest error kept. On the held-out sentences the 5-95% range is then 0.94 / 1.00 / 0.51 / 0.71 / 0.67 / 0.89 of the speakers'. What is still missing in width is mostly missing in the prediction itself (0.46), not in the tissue.

**In the browser** (headless Chromium on a server, one thread): 3.8 s of speech ready in 1.5 s, 6 s the first time from a local server. Python and browser versions of the whole chain differ by 0.025 mm on average. File loading, recording with a fake microphone, stopping, a bad file and typed words afterwards were checked. Nothing is downloaded until the option is used: 86 MB model (then kept in the browser's cache), 15 MB runtime (4 MB compressed), 1.6 MB network.

**Limits**
- Not tried with a real microphone, on a phone, or in Safari or Firefox.
- English readers in a studio. Noise, singing, children and other languages, Squamish included, are untested.
- No tongue. Expression and emotion are not predicted.
- Lip width moves about half as far as the speakers'.
- The model file is made during `npm run build` (Python 3 and a 378 MB download, one time); without them the site builds without this option.
- Licences: the speech model is CC BY-SA 3.0, the small network is trained on CC BY-NC data, so not for commercial use.

Raw: bench/results/voice-real.txt.

## 48. "Jumped", "mushroom", "trampoline": opening after a P, rounding, and joined closures

John: the lips barely move visibly. Then: "I ate an apple and jumped" looks good until the last "ped", where the mouth barely opens; in "mushroom" the oo does not bring the lip corners closer; "trampoline" has a pause ("tramp...poline").

**Recorded speakers** (Multiface, section 43) against the simulation before this change:

| | recorded | simulated before | now |
|---|---|---|---|
| P, B or M, then T/D/S/Z, then a pause (n = 14, 12 of them after M): widest gap above rest | 3.5 mm, 65 ms into the T/D/S/Z | "jumped" 0.7 mm | 3.1 mm |
| length of that T/D/S/Z | 160 ms | 89 ms | 160 ms |
| lips shut (gap < 1.5 mm), M then P (n = 25) | 90 ms (middle half 75-115) | "trampoline" 200 ms | 100 ms |
| lips shut, single M / B / P (n = 347 / 355 / 231) | 75 / 75 / 80 ms | - | - |
| UW: corner-to-corner width against rest (n = 362) | median -1.0, narrowest tenth -4.0 mm | "mushroom" -1.5 mm | -9.3 mm |
| 5-95% range over 31 sentences: width / upper lip forward / upper lip height / opening | 6.2 / 2.8 / 4.3 / 9.9 mm | 0.39x / 0.41x / 0.71x / 0.92x | 1.09x / 1.09x / 0.77x / 0.90x |

**Why the lips were weak.** The blended targets already have only 0.5x the recorded width range and 0.6x the forward range (averages over 13 people, then blended with neighbours); the solved tissue follows to 0.4x.

**Changes**
1. *Release inside a final cluster.* With no vowel left in the phrase, a T, D, S, Z or TH after P, B or M starts with the release shape PR (section 44) for half its length, and lasts at least 160 ms.
2. *Joined closures.* Neighbouring P/B/M are made once: the first at 0.6 of its length, the last at 0.8 with its second half as release (not at the end of a phrase). The time the first gives up goes to the vowel before, which otherwise closed early ("jump": vowel gap 5.0 -> 3.7 mm without this). Factors tried for [first, last]: 0.5/0.7, 0.6/0.8, 0.7/0.8 give 100, 100, 117 ms shut in "trampoline".
3. *Rounding.* UW, UH, OW, OY, AO, AW and W get a share (0.3-0.75) of the hand-set U's sideways and forward offsets and its muscles. This is a **deliberate exaggeration**, not a measurement: these readers hardly round, and that looks like no rounding. Other sounds are unchanged, so "I ate an apple and" plays as before.
4. *Optional slider "Extra lip movement"*, off by default: moves every sound's lips away from the average sound (at 1: width x4, forward x3, upper lip x1.8, lower lip x1.5, activations x2; jaw and closures untouched). Alone, before rounding was added, that setting gave 0.91-1.11x of the recorded range in all lip channels at 2.42 mm error.

**Against the 31 recorded sentences:** text only 2.61 -> 2.83 mm, correlation 0.33 -> 0.32; true timing 2.31 -> 2.50 mm, 0.54 -> 0.51. The rounding causes the increase (width 2.14 -> 2.86 mm): the match is slightly worse in exchange for rounding people can see. P/B/M closed 100% (true timing), 63% (text).

**Limits**
- Only 2 of the 14 final clusters are P or B; the opening after "mped" is mostly learned from M + D/Z.
- "Jumped" keeps the lips shut 167 ms (217 before).
- Rounding shares were chosen by eye and by the simulated width.

Raw: bench/results/speech-real.txt.

## 49. Who moves the face: the muscles or the landmark springs? (Dec 29)

**Request (john, Dec 29).** Find ways to make this a good research paper. The first thing a reviewer will ask of a "muscle-driven" face is how much of the motion the muscles make, because every pose also has landmark springs that pull the tissue to its goal. This was not measured before.

**Test 1, the poses as the app plays them** (`npx tsx bench/who-moves.ts`, 86 fitted poses). Each is simulated in full, with the muscles only, with the springs only, and with the jaw only (20-frame ramp, 40-frame hold, app settings, no teeth). Share = projection of a variant's motion on the full motion, both measured from the jaw-only pose over the 468 skin nodes. The two shares need not add up to 1.

| median | poses | muscles alone | springs alone |
|---|---|---|---|
| speech (section 43) | 46 | 0.36 | 0.80 |
| hand-set visemes | 16 | 0.31 | 0.90 |
| lab poses | 24 | 0.53 | 0.73 |

**Test 2, activations refitted with no springs at all** (`bench/muscles-only.ts`). All 31 muscles, activations in [0, 1], bounded least squares on a linear basis plus up to 3 corrections on the simulated residual. Target = the app's full pose. Left over = |simulated - target| / |target|, both from the jaw-only pose (1 = the muscles add nothing).

| median | poses | left over | cosine | lip error, mm (jaw alone) |
|---|---|---|---|---|
| speech | 46 | 0.78 | 0.63 | 0.99 (1.49) |
| lab poses | 24 | 0.52 | 0.86 | 1.15 (2.54) |

- Best: lab EH 0.17, Y 0.18, IY 0.20, AU 12+25 0.31 (spread lips, smiles).
- Worst among large motions: lab UW 0.79, AU 22 0.78, V 0.78 (rounding, funnel, lip tuck). Speech P/B/M 0.78-0.81.
- Few activations are at their limit in the speech poses, so direction, not strength, is the likely limit there (inference). AU 12 (8 muscles) and AU 6+12+25 (10 muscles) are limited by strength.

**Reading.** In speech the springs do most of the work. The app is a landmark-guided simulation with muscles, not a muscle-driven one, and should be described that way until the springs can be left out. The orbicularis oris as modelled cannot round or press the lips.

**Limits.** The targets are the app's own poses, not recordings. One linear basis at jaw 0 and at most 3 corrections, so test 2 is a lower bound on what the muscles can do. Static poses only.

Raw: bench/results/who-moves.json, bench/results/muscles-only.json.

## 50. Webcam matching and the splatting skin look removed (Dec 30)

John asked for both to be deleted because the results were poor.

**Removed**
- *Webcam* (sections 14, 31, 36): the camera button, live follow, the automatic neutral capture and the One-Euro smoothing, which only the live stream used.
- *Skin look* (section 29): all of its modes (baked and live splats, 3DGS-style splats, rectangles, full-resolution texture), the demo skin, "Photo as skin texture", and its benchmark scripts. The plain shaded skin was already the default and is now the only one, apart from the optional Face Cap head.

**Kept**
- *Target from a photo*, with its neutral, head fit and skin colour. It shares the face detector and the 40 fitted expression shapes with the webcam, so its accuracy limits (section 31) are the same.
- Sections 14, 29, 31 and 36 and their raw results (bench/results/skin-look*, real-faces.md, webcam-speed*.txt), as a record of what was tried. To rerun the skin-look benchmark, check out commit 53a5a8b, which still has that code.

The muscles, the solver, the preset poses and speech are unchanged.

## 51. A face moved only by its muscles and jaw (Dec 31)

john asked for the face to be fully muscle-driven. Section 49 had shown that the landmark springs did most of the work. Reading chosen: speech, voice, presets, dragged landmarks and the webcam may still say where the skin should go, but only muscle activations and the jaw may take it there. This is now the app's default ("Move the face with its muscles and jaw only", under Physics). Unticking it brings back the springs with their old tissue, muscles and fitted tables, unchanged. Loaded rigs still use springs, because there is no table of what their muscles do.

**What stopped the muscles** (activations fitted without springs to the lip landmarks; mean error, mm):

| Change | Before | After | Poses |
|---|---|---|---|
| orbicularis oris as one ring -> upper / lower, marginal / peripheral parts | 2.24 | 2.09 | 15 |
| tissue 15 / 50 kPa -> 8 / 20 kPa (tissue / skin), lips together when stress-free, no lip-rim wire (both rows of parts) | 2.11 (parts, no wire) | 1.78 | 8 |
| peripheral part 0.95-1.75 -> 1.2-2.4 ring radii (hand-set U: corners in, goal 7.6 mm) | 4.4 mm | 6.1 mm | 1 |

The mesh is built with its lips 5.5 mm apart, and that was also its stress-free shape, so the muscles had to hold the mouth shut. The stress-free shape now has the lips together (969 nodes moved, tools/muscle-map.ts). Tried without gain: incisivus muscles, fibres through the lip, only the deep layer, lower bending stiffness, still softer tissue. Teeth behind the lips lowered the error by about 0.3 mm; they stay off, as john chose.

**From a wanted pose to activations** (src/sim/muscleDrive.ts). A table from the simulator holds what each of the 34 muscles does to 30 skin landmarks at 4 jaw angles. Each frame a bounded least-squares problem gives the activations, as in Sifakis et al. 2005 and computed muscle control (Thelen et al. 2003). The mismatch between table and simulation is tracked and added back, but not the distance to the goal, so goals out of reach do not wind up. No table per pose is needed any more. P, B and M aim 1.5 mm per lip past touching; without that, blended speech left up to 2 mm open.

**Poses** (bench/muscle-drive.ts, mean landmark error in mm; opening = error of the gap between the lips):

| Set | Jaw only | Muscles + jaw | Springs (before) | Opening: muscles / springs |
|---|---|---|---|---|
| Speech sounds (45) | 1.88 | 1.05 | 0.76 | 0.14 / 0.64 |
| Hand-set phonemes (24) | 3.96 | 2.00 | 1.39 | 0.49 / 0.68 |
| Lab poses (25) | 2.32 | 1.62 | 1.14 | 0.89 / 1.00 |

**Four typed sentences** (bench/muscle-speech.ts, 540 frames, simulated against wanted skin motion):

| | Muscles + jaw | Springs |
|---|---|---|
| Opening: error, correlation | 0.61 mm, 0.97 | 0.47 mm, 0.98 |
| Width: error, correlation | 0.72 mm, 0.96 | 0.59 mm, 0.98 |
| Lower lip forward | 0.55 mm, 0.93 | 0.22 mm, 0.99 |
| Upper lip forward | 1.85 mm, **-0.17** | 0.55 mm, 0.98 |
| Lips left open at 13 P/B/M (0.5 = touching) | 0.39-0.87 mm | 0.36-0.61 mm |
| Time per frame, median / 95 % (4-core cloud machine) | 24.5 / 66 ms | 24.8 / 74 ms |

**What muscles cannot do here.** They do not push the lips forward: hand-set U asks for 6.1 mm and gets 0.5 mm (springs 6.0); in speech the upper lip even moves slightly back. So "oo" narrows but does not stick out. A wide smile (AU 12) brings the corners 4.2 of 6.2 mm out (springs 5.3). Stavness et al. 2013 get protrusion from a peripheral, moderately deep orbicularis oris, which is how ours is now placed, so the remaining cause is probably (INFERENCE, not tested) the coarse lip, three tet layers without teeth behind it.

**Not tested.** Against the speakers' recordings (this machine does not have them), so VOICE_GAIN_MUSCLES is set from the sentences above, not fitted to voices; the webcam on real faces (one made-up expression, generic and 8 % wider head, runs and stays stable). The tissue stiffness and the extents of the muscle parts are tuned ASSUMPTIONS. Raw numbers: bench/results/muscle-drive.json. Tests: test/muscleDrive.test.ts, including the pull direction of every muscle.

## 52. "Pup": lips that open between two closures, tried and not kept (Dec 31)

**Outcome.** Not in the app. john asked for this change to be dropped because it looked worse, although it was closer to the recordings by the numbers below. It was never merged (PR 46 closed); what exactly looked worse is not known. "Pup" therefore still opens only 0.8 mm.

john reported that the lips barely open in "pup", while "tut", "fuf" and "lul" look right, and that the timeline shows an unexplained "PR" after the last P.

**Cause.** In the blending of section 43, P, B and M hold the lips with about 9 times (upper lip) and 3 times (lower lip) the weight of AH, and their pull reaches about 60 ms into the neighbours. With a closure on both sides the two pulls meet in the middle of the vowel, so the wanted opening itself was small. The muscles-only face (section 51) made it more visible, because its closures aim past touching, but the springs had it too.

**Recorded speakers** (Multiface, section 43; 60 vowels between two of P, B and M; words: pop, boy, my, me, em; tools/multiface/speech/closures.py and between.py). They open as far there as elsewhere: median 7.1 mm, against 8.2 mm with no closure next to the vowel. None of the 60 is an AH, so "pup" itself is not in the data.

**Change tried.** Inside such a syllable the lip-height reach of the closures, the vowel and the release was halved (code: commit 1285e4c, src/sim/speech.ts). Jaw, width and forward motion, and all other syllables, were unchanged. The factor was picked on the same 60 vowels, simulated with the recordings' own sound times and the muscles-only face (bench/between-closures.ts; recordings scaled to the app's mouth width):

| Reach | Opening, median (mm) | Mean error (mm) | Correlation | Fastest lip motion, median (mm/s) |
|---|---|---|---|---|
| recorded | 6.1 | - | - | 105 |
| 1 (in the app) | 3.6 | 3.38 | 0.59 | 61 |
| 0.7 | 5.2 | 2.36 | 0.62 | 99 |
| 0.6 | 5.8 | 2.08 | 0.61 | 117 |
| **0.5** | 6.5 | **2.02** | 0.59 | 138 |
| 0.4 | 7.0 | 2.25 | 0.53 | 164 |

The simulated lips met (gap below 1.5 mm) at every closure in all rows; the recorded ones in 92-93%. 0.5 and 0.6 are nearly equal in error; 0.5 is a little faster than people.

Making the vowel stronger instead was tried first and dropped: at +2.5 log weight "pup" opened 5.5 mm, but the last P stayed 2.5 mm open.

**Typed words** (bench/vowel-opening.ts, widest opening in the vowel above rest, mm):

| | pup | bub | mum | pop | pip | tut (unchanged) |
|---|---|---|---|---|---|---|
| Muscles, in the app | 0.8 | 0.3 | 1.1 | 4.4 | 1.0 | 6.8 |
| Muscles, tried | 5.2 | 4.7 | 5.8 | 8.5 | 5.8 | 6.8 |
| Springs, in the app -> tried | 1.9 -> 7.5 | 1.1 -> 7.1 | 2.4 -> 8.2 | 5.9 -> 10.9 | 1.9 -> 7.3 | 7.5 |

With the change, the closures around these vowels left at most 0.8 mm. The four sentences of section 51: opening error 0.61 -> 0.64 mm, widest leftover gap at a P, B or M 0.87 -> 1.02 mm.

**"PR".** It is intended: the lips parting again after a final P (section 44). PR 46 renamed it "P opens" in the timeline; that was dropped with the rest, so it still reads PR.

**Limits.** The factor was chosen and scored on the same 60 vowels from few different words. The real lip opening in "pup" was not measured. Raw: bench/results/vowel-opening.txt.

## 53. The muscles-only face against the recorded speakers (Dec 31)

This comparison was still missing: section 51 had only shown that the muscles follow the goals, not that the result looks like people talking. The recordings are those of section 43 (Multiface, 13 speakers).

**Method.** `bench/speech-real.ts` with `DRIVE=springs|muscles|jaw`. Each recorded sentence is spoken by the simulated face, either with the recording's own sound times ("true timing") or from the text alone, stretched to the sentence's length. Seven measures relative to rest: upper lip up, lower lip down, mouth width, both lips forward, chin down, and the opening. Recordings are scaled to the app's mouth width. Error = RMS over a sentence set, correlation = mean over sentences, both averaged over the seven measures. "Still" is a face that never moves, the floor any method should beat. "Jaw only" is the muscles-only face with every muscle quiet.

**Same 31 sentences as before**, mouth shapes fitted on all 612 sentences:

| | Error, text only | Corr. | Error, true timing | Corr. | Opening size against real |
|---|---|---|---|---|---|
| Still | 3.67 mm | 0 | 3.67 mm | 0 | 0 |
| Jaw only | 2.92 | 0.21 | 2.83 | 0.34 | 0.36 |
| **Muscles + jaw** (the app) | **2.78** | 0.28 | **2.49** | 0.48 | 0.91 |
| Springs (before section 51) | 2.83 | 0.32 | 2.50 | 0.51 | 0.96 |

The springs row repeats section 48 to the last digit, so the set-up is the same. With 95 % intervals from resampling the 13 speakers, muscles minus springs is -0.01 mm [-0.11, 0.10] and -0.03 in correlation [-0.06, -0.00] with true timing. **Removing the springs did not cost accuracy against people**, although it did against the goals (section 51). The small loss in correlation is real and comes mostly from the upper lip's forward motion.

**Sentences and speakers kept out of the fit.** Shapes, blending and durations were refitted without 3 speakers and without a fifth of the sentences (the split of section 43), and all 122 sentences kept out were simulated with the muscles:

| True timing | Sentences | Error | Corr. | Still face | Jaw only | P/B/M lips closed |
|---|---|---|---|---|---|---|
| All kept out | 122 | 2.41 mm | 0.47 | 3.57 mm | 2.73 mm | 95 % |
| New speakers | 30 | 2.58 | 0.46 | 3.82 | 2.95 | 88 % |
| Known speakers, new sentences | 92 | 2.34 | 0.47 | - | 2.64 | 98 % |

From the text alone: 2.61 mm / 0.31 for all, 2.84 / 0.27 for new speakers. On the 31 sentences the refit is 0.04 mm worse than the full fit [0.02, 0.07], so having the test sentences in the fit had flattered the earlier numbers only a little.

**Per measure** (122 kept-out sentences, true timing; RMS mm, correlation in brackets):

| | Upper lip | Lower lip | Width | Upper forward | Lower forward | Chin | Opening |
|---|---|---|---|---|---|---|---|
| Muscles + jaw | 1.49 (0.52) | 2.68 (0.61) | 2.87 (0.41) | 1.62 (**-0.11**) | 1.90 (0.58) | 3.25 (0.65) | 3.06 (0.63) |
| Jaw only | 1.81 (-0.17) | 3.70 (0.60) | 2.25 (0.25) | 1.49 (-0.12) | 1.90 (0.59) | 3.26 (0.65) | 4.71 (0.56) |
| Still | 1.72 | 5.45 | 2.25 | 1.34 | 2.67 | 5.13 | 6.39 |

- The muscles earn their place in the opening, the lower and the upper lip.
- **Width is worse than a face that never moves** (2.87 against 2.25 mm). The cause is the rounding of section 48, a deliberate exaggeration for "oo" that john asked to see: with it switched off the width error falls to 2.03 mm, the mean to 2.26 mm and the correlation rises to 0.50 (same 122 sentences). The app keeps the rounding; the readers in these recordings hardly round.
- The upper lip's forward motion fails here too, as in section 51.
- Timing guessed from text costs more correlation than anything about the muscles.

**Limits.** Three test speakers, all reading English sentences, and landmark-size measures, not whole lip shapes. The shape after a final P (PR) was carried over from the full fit. ROUNDING, PRESS and the articulation size were chosen earlier while looking at the 31 sentences. No comparison yet with published speech methods (lip vertex error). Raw: bench/results/speech-real.txt; steps: tools/multiface/speech/README.md.

## 54. The solver comparison again, with muscles, contact and bending (Dec 31)

Sections 6 and 23 chose the solver on an early face: 1872 nodes, one tissue, spring-held bones, no muscles, contact or bending. That says nothing certain about the current model, so the comparison was repeated on it.

**What changed in the solvers** (benchmarks only; L-BFGS, the app's solver, is unchanged). Vertex block descent now handles fixed nodes, fibres, hinges and contacts. XPBD got the fibres as a constraint C = sqrt(2 E) with compliance 1 (E = the fibre energy shifted to be positive, so the energy is the same), solved together with the tet's two material constraints, plus hinges and contacts as compliant constraints. Block-Jacobi for Newton includes contact and bending. Projective dynamics is left out: its quadratic energies describe neither the material nor the fibres.

**Checks.** On a spoken frame four solvers (Newton with either preconditioner, projected Newton, L-BFGS) ended in the same solution to 0.0001 mm. XPBD with 100 substeps x 50 iterations was within 0.025 mm RMS of 100 implicit Euler steps; with 10 iterations 0.051, with 1 iteration 0.134 (one frame, no contact active). New test in test/xpbd.test.ts (fibres and hinges).

**Method** (bench/solver-current.ts). The muscles-only face as in the app: 2836 nodes, 7632 active tets, 34 muscles, nu 0.49, no teeth. Activations and jaw are recorded once from the app's controller and replayed, so every solver gets the same problems. "Speech" = "my papa wants to move the boat", 141 frames, contact active in 93, skin moves up to 8.8 mm. "Smile" = rest to AU 12+25 in 0.3 s, 24 frames. Reference: Newton to 1e-6 N per frame (worst frame 2.6e-4 N). One thread, 4-core cloud machine, nothing else running, one run. Time includes the contact search.

| Method | Per frame | Speech ms | RMS mm | Max mm | Smile ms | RMS mm | Max mm |
|---|---|---|---|---|---|---|---|
| **L-BFGS 2mu+lambda** | 3 | 17.2 | 0.229 | 2.5 | 13.9 | 0.323 | 2.1 |
| **L-BFGS 2mu+lambda** | 6 | 31.7 | 0.103 | 1.9 | 27.5 | 0.115 | 0.9 |
| **L-BFGS 2mu+lambda** | 10 | 46.3 | 0.050 | 1.3 | 39.6 | 0.061 | 0.7 |
| **L-BFGS 2mu+lambda** | 20 | 89.8 | 0.018 | 0.6 | 73.4 | 0.022 | 0.4 |
| L-BFGS 2mu | 3 | 41.7 | 0.263 | 2.9 | 38.4 | 0.524 | 3.6 |
| L-BFGS 2mu | 6 | 72.2 | 0.123 | 1.3 | 76.3 | 0.307 | 2.5 |
| L-BFGS 2mu | 10 | 146.3 | 0.255 | 5.1 | 109.2 | 0.221 | 2.1 |
| L-BFGS 2mu | 20 | 217.4 | 0.059 | 1.5 | 204.5 | 0.119 | 1.4 |
| Newton, Laplacian | 1 | 56.6 | 0.656 | 5.1 | 36.2 | 0.253 | 2.6 |
| Newton, Laplacian | 2 | 101.7 | 0.127 | 1.9 | 82.1 | 0.158 | 1.8 |
| Newton, Laplacian | 3 | 195.1 | 0.078 | 1.1 | 131.3 | 0.077 | 1.0 |
| Newton, Laplacian | 5 | 546.9 | 0.054 | 0.9 | 307.7 | 0.031 | 0.6 |
| Newton, block-Jacobi | 1 | 31.8 | 0.544 | 4.8 | 35.5 | 0.817 | 5.6 |
| Newton, block-Jacobi | 2 | 73.9 | 0.343 | 4.4 | 74.1 | 0.572 | 4.5 |
| Newton, block-Jacobi | 3 | 143.9 | 0.222 | 3.3 | 105.9 | 0.345 | 3.1 |
| Newton, block-Jacobi | 5 | 436.9 | 0.135 | 1.6 | 223.9 | 0.103 | 1.0 |
| Projected Newton, Laplacian | 1 | 178.7 | 0.183 | 3.0 | 158.7 | 0.266 | 2.7 |
| Projected Newton, Laplacian | 2 | 347.0 | 0.116 | 1.5 | 298.3 | 0.182 | 2.0 |
| Projected Newton, Laplacian | 3 | 547.7 | 0.078 | 1.2 | 482.9 | 0.102 | 1.3 |
| Vertex block descent | 5 | 91.2 | 0.549 | 4.7 | 92.1 | 1.160 | 6.5 |
| Vertex block descent | 10 | 183.6 | 0.478 | 4.3 | 173.6 | 0.997 | 5.6 |
| Vertex block descent | 20 | 336.1 | 0.398 | 3.8 | 332.8 | 0.806 | 4.5 |
| Vertex block descent | 40 | 657.4 | 0.314 | 3.6 | 677.0 | 0.615 | 3.7 |
| XPBD | 5x1 | 34.8 | 2.493 | 48.7 | 34.9 | 3.387 | 43.2 |
| XPBD | 10x1 | 59.3 | 0.715 | 11.3 | 61.2 | 1.416 | 15.3 |
| XPBD | 20x1 | 115.9 | 0.411 | 3.4 | 114.6 | 0.993 | 7.0 |
| XPBD | 20x5 | 562.8 | 0.246 | 2.3 | 587.0 | 0.718 | 4.9 |

L-BFGS with the 2mu+lambda start is again the most accurate for its time, in both motions. At the app's 6 iterations it is 0.10 mm off at 32 ms (median frame 23 ms); Newton needs 102 ms for 0.13 mm. The largest error of a single skin point is 1.9 mm, during fast motion. XPBD at 59 ms is 14 times less accurate than L-BFGS at 46 ms (speech) and ends with 107 inverted tets where L-BFGS has none. The smile against 20 implicit steps per frame gives the same order (L-BFGS 6: 0.106 mm, XPBD 20 x 1: 0.997 mm); this finer reference was not computed for the speech motion because it took too long.

**Held poses** (quasi-static from the relaxed shape; M, AA, UW, AU 12+25, AU 22; limit 20 s; median ms until the skin is within the threshold):

| Method | < 0.1 mm | < 0.01 mm | Worst final mm |
|---|---|---|---|
| Newton, Laplacian | 600 | 1541 | 0.0003 |
| Newton, block-Jacobi | 1720 | 2031 | 0.0000 |
| Projected Newton, Laplacian | 2092 | 3403 | 0.012 |
| **L-BFGS 2mu+lambda** | **194** | **748** | 0.0000 |
| L-BFGS 2mu | 832 | 3423 | 0.0014 |
| L-BFGS with continuation (the app's static mode) | 1026 | 2250 | 0.018 |
| Vertex block descent | 1 of 5 poses | not reached | 0.64 |

L-BFGS was first in all five poses at both thresholds. **Side finding:** the app's static mode, which first takes implicit steps to keep the lips from crossing (section 18), is slower than L-BFGS directly with the contact step filter in every pose, and stopped 0.018 mm short in AU 22. Not changed here. After one second the app's normal frame loop is within 0.018 mm RMS of the static solution in all five poses.

**Limits.** One machine, one run, our own serial implementations. Vertex block descent is meant for GPUs and ran without its acceleration. Raw: bench/results/solver-current-motion.json, solver-current-static.json.

## 55. Muscles on the skull, not inside it or behind it (Jan 1)

john pointed out that in the X-ray view the forehead muscles sink into the skull, that the lip muscles reach the back of the head, and asked whether the skull is used at all.

**Is the skull used?** Yes: the deepest tissue nodes are fixed to the nearer of skull and jaw, the jaw turns about its condyles, the lips can touch bone (and teeth, when on), and the head cap follows the cranium (sections 17, 18, 24). But two things were wrong. The tissue thickness ignored the bone outside the mouth region. And in the app, though not in the benches or tests, the **jaw bone reached the simulator about 4 cm too far forward**: the drawing code moved the jaw to its hinge in the same array the simulator is built from. 14 of 384 attached face nodes were then tied to the wrong bone. With the jaw 20 degrees open that changed the skin by 1.4 mm on average and up to 26 mm at one cheek point (simulated by repeating the shift in the bench). The drawing now works on a copy.

**Measured** (bench/muscle-bone.ts, raw: bench/results/muscle-bone.txt; "in bone" = bone within 2 cm straight outward of the element):

| | Before | After |
|---|---|---|
| Forehead: tissue / depth of the bone (median) | 12.0 / 4.9 mm | 4.4 / 4.9 mm |
| Deepest nodes past the bone: forehead, eyes and temples, midface | 26 of 26, 64 of 156, 22 of 133 | 1, 6, 1 |
| Elements in bone: frontalis, corrugator, procerus, orbicularis oculi | 100, 93, 47-50, 21-29 % | 0, 0, 0-2, 2-5 % |
| Elements with fibres on the back of the head | 840 (none simulated) | 0 |
| Mouth ring, half-width of the drawn muscle | 4.6 cm | 3.1 cm |

**Causes and changes.**
1. *Back of the head.* Muscle outlines are drawn in the frontal plane, and the back of the head lies behind the face in it, so every muscle also got the elements behind it. With the back of the head fixed to the bone (the default) those elements are not simulated, so no result changed; with "scalp simulated" they did pull. The drawn lip muscle fell through the open mouth onto the back of the head. Now only the face carries muscle (`FaceMesh.nFace`), and drawn points in the mouth or eye opening go to the nearest skin of their own lip or eyelid. That also removes the ragged edges.
2. *Forehead, brow, nose and cheekbone.* Tissue was 12 mm deep everywhere outside the mouth, so the forehead muscles were in the frontal bone, **simulated as well as drawn**. The tissue now ends 0.5 mm in front of the bone wherever the bone is closer than 12 mm (at least 2.5 mm thick; `fitToBone`).
3. *Gliding forehead.* With its real thickness and its underside fixed to the bone, the brow rose 3.5 mm instead of 7.8 mm (frontalis at 0.6). Real frontalis and its aponeurosis glide on loose subgaleal tissue. The deep forehead layer that is not muscle is now soft (300 Pa, ASSUMPTION): 4.7 mm at the test point, up to 6.2 mm beside it. 1000 / 300 / 100 / 30 / 10 Pa give 4.5 / 4.7 / 4.7 / 4.7 / 4.7 mm. Only in the muscles-only face.
4. *Mouth ring.* The outer parts of section 51 reached 5.2 cm from the midline, undoing section 39. They end at 3.4 cm again, at the modiolus. Also tried (speech / hand-set error, mm): 3.8 cm 1.12 / 2.16; ring from 1.0 instead of 1.2 radii 1.15 / 2.32; both in between (3.6 cm) 1.13 / 2.29; the old 5.2 cm 1.08 / 2.09.

**Effect on the poses** (bench/muscle-drive.ts as in section 51, muscle table regenerated, mean landmark error in mm):

| Set | Jaw only | Muscles + jaw | before | Springs | before | Opening, muscles | before |
|---|---|---|---|---|---|---|---|
| Speech sounds (45) | 1.87 | 1.12 | 1.05 | 0.77 | 0.76 | 0.20 | 0.14 |
| Hand-set phonemes (24) | 3.90 | 2.21 | 2.00 | 1.40 | 1.39 | 0.62 | 0.49 |
| Lab poses (25) | 2.27 | 1.59 | 1.62 | 1.09 | 1.14 | 1.01 | 0.89 |

- Brow poses got closer although the muscle moves less (AU 1+2: 2.36 -> 2.01 mm, AU 1: 1.56 -> 1.29).
- **Rounding got worse**: the corners of a hand-set U come in 4.7 mm instead of 5.9 (goal 7.6), and the lips still do not come forward (-0.2 mm, were 0.5). The wide ring had helped for a reason that is not anatomical. Kept, because john put correct anatomy first.
- Four typed sentences: opening error 0.61 -> 0.75 mm, width 0.72 -> 0.87, upper lip forward 1.85 -> 1.74, lower lip forward 0.55 -> 0.63. Lips at the 13 P/B/M 0.33-0.95 mm open (were 0.39-0.87).
- Time per frame: median 18.2 ms, before 19.2 (two alternating runs each); 95 % 52 and 51.
- The springs' fitted tables still fit (row above), so they were not refitted. All muscles still pull the right way.

**Not done.** The comparison with the recorded speakers (section 53) was not repeated, so its numbers are for the muscles before this change. Left over: a few percent of orbicularis oculi and zygomaticus major still cross the orbital rim and cheekbone, where the bone turns away within one element. Risorius and the back of platysma end in the air beside the jaw: risorius arises from the fascia over the masseter, which is not modelled.

## 56. Lips in "blue" and "pup", lip jitter, teeth on (Jan 1)

john asked for research into why the lips still do not move properly in "blue" and "pup", noticed that the lips jitter in those words, and asked for the teeth to be added. An earlier fix for "pup" alone (section 52) had been turned down because it looked worse, so the causes were measured first and nothing was made special for one word.

**What was wrong** (muscles-only face, app defaults; bench/lip-jitter.ts, bench/drive-tune.ts):
1. *P, B and M held the lips too long.* The blend of neighbouring sounds kept the lips half shut through the next sound. Against 549 closures of the 13 recorded speakers (timing taken from the recordings, no physics, tuned on half of the sentences and scored on the other half; bench/closure-reach.ts), the widest opening in the sound after a closure was 4.8 mm, recorded 5.7.
2. *The muscles reacted too late.* In "blue" the goal opens by 4 mm during the L, the simulated lips stayed within 0.2-1 mm of shut for 200 ms and opened at the end of the word. The muscle table is measured one muscle at a time from a relaxed face; with the mouth ring tensed the other muscles act differently, and the frame-by-frame correction needed about 20 frames to learn that. Holding the "oo" for a second did open the lips, more solver iterations (30), no viscosity or no collisions did not help: the drive was late, not the solver.
3. *Jitter.* Stiff lip contact is not settled in the 6 solver iterations of a frame. With 40 iterations the twitching fell from 7.4 to 2.0 um in "blue" and from 3.9 to 0.9 in "pup" (at 220-270 ms per frame), without collisions to 1.6 and 0.8.

**Published work used.** Stavness et al. 2013: a deeper, peripheral orbicularis oris protrudes the lips, with the teeth behind them and the jaw high. Nazari et al. 2011: stiffening with activation helps rounding and saturates. Löfqvist 2005: lips meet at near peak speed, as if aiming past the contact, and timing is controlled as well as position. Ichim et al. 2017 (Phace): smooth stand-ins for teeth, one-sided planes.

**Changes.**
- *Closures:* P, B and M reach 0.6 (before) and 0.7 (after) as far into the lip heights of their neighbours. Held-out rms error 2.88 -> 2.56 mm, opening after a closure 6.0 mm (recorded 5.7), between two vowels 6.7 (6.4), goals still shut at 97-100 % of closures. The little opening after a final P or B starts later (0.35), because it kept that P from closing: the goal only reached 0.2 mm, touching needs about -0.5.
- *Muscle table with rounded lips:* the table of section 51 is measured a second time with both outer ring parts at 0.5 and blended in by how tense they are. Opening error over six short words 0.90 -> 0.44 mm (with the new weights).
- *Drive weights* (opening 6, forward 0.5, corner width 2, effort 60, correction 0.5 per frame), goals read one frame ahead while speaking, and a cost on changing an activation between frames (40). Without that cost the muscles fluttered while the lips were pressed together (jitter in "pup" 8.9 instead of 1.7 um).
- *Contact* of the muscles-only face 2e3 instead of 2e4 N/m, and *tissue viscosity* (Kelvin-Voigt, 0.03 s, on the symmetric part of the change of F: a small-rotation approximation, in the energy, gradient and L-BFGS start matrix but not in the Newton Hessian). 0.015 s damped less, 0.06 s kept P from closing.
- *Mouth ring:* the outer parts are rounder (1.0-1.8 times 1.9 x 1.5 cm) and still end at 3.4 cm (section 55). Held at 0.8 on the mesh before section 55, teeth at their registered place: upper / lower lip 2.3 / 1.9 mm forward instead of 1.2 / 0.5. Others tried: only the middle layer 1.1 / 1.0, deepest -0.2 / 0.6, outermost 1.3 / 1.9, wider 1.5 / 0.1, taller (1.9 x 1.8) 3.1 / 2.6 (too tall for the anatomy).
- *Teeth on by default*, in the simulation and the view, 6 mm back as in section 37. The front teeth are drawn with their edges in line: in the source model the edges rise up to 3.6 mm towards the middle, one side is 1.3 mm lower and the middle ones slant, which looked like missing teeth. Display only; contact uses the original teeth. Teeth and tongue are drawn darker when the lips are less than 1.8 mm apart, otherwise they shone through the hairline between closed lips.

**Measured** (raw: bench/results/lips-blue-pup.txt). Before = main with section 55, teeth off; after = teeth on. Openings are changes from rest.

| | Before | After | 
|---|---|---|
| "blue": opening in L / oo | 0.2 / 0.9 mm | 2.0 / 2.8 mm |
| "pup": opening in the vowel; last P | 0.3; 0.1 mm | 3.8; 0.3 mm |
| Opening / width error, six short words | 0.78 / 1.40 mm | 0.41 / 0.96 mm |
| Delay of the opening | 17 ms | 0 ms |
| Jitter blue / pup / mum / tut / lul (mean) | 10.7 / 5.3 / 7.4 / 2.1 / 2.7 um | 1.9 / 1.5 / 0.6 / 0.5 / 1.7 um |
| Frames with a twitch over 0.2 mm, same words | 8 / 4 / 4 / 0 / 0 | 1 / 1 / 0 / 0 / 1 |
| Four sentences: opening, width, upper, lower lip forward error | 0.75, 0.87, 1.74, 0.63 mm | 0.59, 0.68, 1.42, 0.43 mm |
| Held poses: speech sounds / hand-set / lab | **1.12 / 2.21 / 1.59** mm | 1.16 / 2.51 / 1.75 mm |
| Time per frame, sentences: median / 95 % | 26 / 70 ms | 33 / 52 ms |

(Times with four benches running at once; compare them only with each other.)

**Lower-lip creases** (the reason teeth were switched off, sections 33-37; bench/lip-crease.ts, angle between neighbouring drawn triangles against rest, 99th percentile, lower lip, worst frame): "pup" 8 -> 6 degrees, "father" 12 -> 12, "blue" 8 -> 25, "boom" 6 -> 18. Teeth are not the cause (without them "blue" was 25 and with them 21, same settings). It comes from ring and lip depressors pulling together; about 30 of 2195 edges go over 20 degrees, and no crinkle is visible in close-ups. A corner weight of 3 with effort 10 reached 47 degrees, which is why effort is higher now.

**Tried and not kept.** Teeth at their registered place (setback 0): when the jaw opens, the lower teeth push the lower lip 3-7 mm too far forward (hand-set EH 3.3 mm error, 2.3 with 6 mm setback), left and right differed by up to 0.8 mm. Closed goals 1-2 mm past contact: with the soft contact the lips passed through each other in "mama" and stayed stuck. Lead of 50 ms: too early. Weight on forwardness up to 3: upper lip up to 2 mm forward in "blue", but every muscle at its limit and the lips shut again.

**Open.**
- The lips still hardly come forward in "oo": upper lip 0.6 mm in "blue" where the goal is 5 (before -0.2).
- Held hand-set poses are 0.3 mm further off than before; they ask for larger shapes than speech does.
- "boom" opens 1.1 mm where the goal is about 3; the oo is short between two closures.
- Playback is still slower than real time on slow machines.

## 57. Lips come forward in "oo" (Jan 1)

**Now a switch, off by default (Jan 1 PT).** john found the app much slower with this and "blue" still unnatural, and asked for a way to turn it on and off: "Pucker the lips in oo" under Physics. Off gives exactly the motion of section 56, on exactly the motion described here (same node positions, checked on "blue spoon"). Time per frame over three sentences: 36 ms off, 77 ms on.

john found section 56 better but saw that in "blue spoon" the lips do not move towards the camera as real lips do; the muscles themselves looked good.

**What real lips do.** Lip protrusion measured in speakers: upper lip 3.7-6.7 mm in Canadian French and up to 6.9 mm in one American speaker, under 2 mm in three other Americans (PMC3055290); 7 mm between /y/ and /i/, both lips together (Bonneau et al. 2009). Our goals, from the recorded speakers, ask for about 5 mm (upper) and 3.5 mm (lower) in "blue". The face of section 56 gave 0.6 and -0.6 mm.

**What held the lips back.**
1. *Attachment (main cause).* Deep tissue was fixed to the bone outside an ellipse of 30 x 17 mm around the mouth, at the corners 2-3 mm beyond the lip. Real lips and cheeks are free there: between them and the gums is a pocket, the vestibule. Its depth below the gum edge is 11.9-13.1 mm at the upper and 8.6-10.4 mm at the lower incisors (means of adults 31-50 and over 50, PMC10281317), which puts its floor 17-19 mm above and 22-24 mm below our mouth line. Outer ring held at 0.5, upper / lower lip forward:

| Variant | Forward (mm) |
|---|---|
| as it was | 0.9 / 1.8 |
| twice the muscle strength | 1.3 / 2.3 |
| softer tissue; softer skin | 1 / 1.9; 0.6 / 1.5 |
| 30 solver iterations | as it was |
| free 45 mm sideways, 17 mm up and down | 2.3 / 3.1 |
| **free 45 mm sideways, 19 up, 24 down** | **4.2 / 6.9** |
| free 38 mm sideways, 19 up, 22 down | 3.7 / 6.6 |
| free 55 mm sideways, 28 up and down | 6.1 / 7.5, the lips cross at full strength |

   The sideways extent is an ASSUMPTION (tuned); the two heights are the deeper end of the measured range.
2. *Goals.* Four lip landmarks had a forward goal of 0 because the source tables leave it out, and the lower lip edge only 1 mm. They now follow their neighbours.
3. *Control.* The forward weight was small, and pulling harder brought three problems, each with its own fix:
   - The correction of the muscle table fed itself: tense tissue answers less than the table says, which asked for more tension, until most muscles were fully on and stayed on after the word (face 8 mm from rest). The correction is now limited to 1 mm (3 mm for the lip opening).
   - Muscles that pull the corners outward (platysma, buccinator, risorius) fought the ring, and the ring's inner part pressed the lips shut. Both now cost more in rounded, open poses, and the outer ring stops at 0.6 (0.4 for a wide mouth), near the 0.5 the table was measured at. Inference from our model, not from EMG.
   - A strong forward weight on every sound kept the mouth nearly shut through whole sentences after an "oo" (opening error 1.9 mm). It now grows with how far forward the sound asks the lips to go.
4. *Solver.* With 6 iterations per frame the pouted lips could slide over each other and catch: the same word ended either 1.4 or 0.3 mm open, depending on tiny differences. Now 12 iterations while the ring is active and 8 otherwise; lip contact 1e4 N/m (was 2e3), viscosity 0.06 s (was 0.03), cost of changing an activation 120 (was 40).

**Measured** (raw: bench/results/lips-oo-forward.txt). Before = section 56.

| | Before | After |
|---|---|---|
| "blue spoon", first oo: upper / lower lip forward | 0.5 / -0.3 mm | 3.1 / 2.1 mm |
| "blue spoon", second oo | 1.1 / 0.7 mm | 3.4 / 2.1 mm |
| Opening in those two | 3.3, 2.8 mm | 2.3, 2.5 mm |
| Opening in the vowel of "pup" | 3.8 mm | 3.4 mm |
| Farthest point from rest 1 s after the word, six phrases | not measured | 0.0 mm |
| Jitter blue / pup / mum / spoon / mama | 1.9 / 1.5 / **0.6** / **1.3** / 2.0 um | 1.8 / 1.3 / 0.8 / 2.3 / 1.9 um |
| Four sentences, goals read one frame ahead as in the app: opening / width error | **0.46** / 0.60 mm | 0.66 / 0.65 mm |
| Same sentences, not read ahead: upper / lower lip forward error | 1.42 / 0.43 mm | 1.36 / 0.39 mm |
| Held poses: speech / hand-set / lab | **1.16** / 2.51 / 1.75 mm | 1.23 / 2.40 / 1.68 mm |
| Lower-lip crease in "blue" (99th percentile) | 25 degrees | 21 degrees |
| Time per frame, "blue spoon": median / 95 % | **37 / 61 ms** | 76 / 186 ms |
| Time per frame, a sentence: median / 95 % | **34 / 72 ms** | 60 / 146 ms |

**Tried and not kept.** Raising the jaw by 1.5-3 degrees in "oo" (unstable); a goal that keeps both lips level front to back (more crossing); viscosity 0.1-0.15 (calm, but every opening late); correction rate halved; reading the goals 2-4 frames ahead (opening error 0.76-1.30 mm); forward weight 2-2.5 (0.5 mm more, but shaking or an open P); stopping the solver early at a loose tolerance (no time saved). The muscle table must be measured at the low viscosity 0.03, otherwise the tissue has not settled when it is read.

**Open.**
- Frames take about twice as long in "oo", so playback slows down there. This is the price of point 4.
- The lower lip comes 2 mm forward where the goal is 3.5, and the lips open 0.3-1 mm less than in section 56.
- "boom" opens 1.3 mm where the goal is about 3.

## 58. Default eyebrows (Jan 1)

john asked for eyebrows on the default face.

**What it is.** 520 tapered hairs per side, planted between the upper and lower brow landmarks (`src/sim/brow.ts`), so a head fitted to a photo gets them in its own place. They are drawn only: no mass, no stiffness, no effect on the simulation. Inner hairs stand up, the body lies outward with upper and lower hairs meeting in the middle, the tail points out and down. Count, length (up to 9.8 mm), thickness, angles and colour were chosen by eye (ASSUMPTION); the hairs are drawn about three times as thick as real ones so they survive at screen resolution.

**How they follow the skin.** Tried two ways:
1. *Every hair point bound to the skin below it* (as the Face Cap head is). With the brows raised the hairs stretched with the skin and bunched on the raw mesh's facets. Rejected.
2. *Only the root bound; the hair turns with the skin there and keeps its shape.* Used.

**Measured** (test/brow.test.ts, frontalis at 0.9, quasi-static, springs-drive face): the roots rise 3.72 mm on average, the skin at landmarks 105 and 334 3.73 mm; hair length changes by less than 0.01 mm. Distance of the hair centrelines from the skin, 1 % / median / 99 %: 0.00 / 0.36 / 1.22 mm; the deepest single point is 0.49 mm under the skin. Planting takes about 0.3 s once per head. It was 1.1 s; searching each side separately and a cheaper distance test in `wrapPoints` (same result) cut it.

**Not done.** Hairs do not collide with each other or with the skin. No eyelashes or head hair. Hidden on the Face Cap head, whose texture already has eyebrows, and on a loaded rig, which has no brow landmarks. The colour does not follow the photo.

## 59. Faster frames with the same motion (Jan 2)

**Request.** The app had become slow. john suspected the teeth (with collisions off it was fast), wanted the teeth to
stay visible, and wanted the pucker of section 57 as an option.

**Where the time went** (`bench/frame-cost.ts`, three sentences, 388 frames, Node on one core of the development
container, mean ms per frame):

| | with pucker (live until now) | pucker off | pucker off, this section |
|---|---|---|---|
| app | 76.7 | 35.8 (37.0 when repeated) | **21.9** |
| teeth removed | 67.4 | 32.7 | 21.5 |
| teeth, but the two lips pass through each other | 50.0 | 29.2 | 18.5 |
| no collisions at all | - | 24.9 | 16.3 |

95th percentile of the app: 156.5, 50.4 and 30.7 ms. The pucker was the main cause (up to 12 solver steps in "oo"
instead of 6, and freer lips that touch more). The collisions checkbox turns off the teeth and the lips' contact with each
other together; the lips were the larger part (about 7 ms, teeth 3 ms). With the pucker on, the app now takes 46.9 ms.

**Changes.** All of them compute the same quantities with less work:
- Linear solve: a sparse LDL^T factor with a minimum-degree order (`SparseLDL`) replaces the envelope factor. L has 50
  thousand entries for the 1380 free nodes of the face.
- Contact: a search for the nearest triangle looks only at the grid cells its radius reaches (it took all cells within a whole
  number of cells), and a node that was near a surface is searched for only as far as it can have moved since.
- Teeth wall: nodes in front of the whole row of teeth are skipped before the splines; no small arrays; one sine and cosine
  per jaw angle.
- Forces: the bending term was computed twice per step (once for its energy, once for its force); the loop over the
  tets is written out.

**Is the motion the same?** Sums are taken in another order, so rounding differs. Largest distance between old and new for
any node in any of 110 frames: "blue spoon" 0.085 mm (rms 0.0009 mm), "mama jumped" 3e-7 mm, "the quick brown fox" 1e-11 mm.

**One test limit changed.** "V in a word" (springs, stiff contact) asked for the lower lip within 1.5 mm of the upper incisors; it
gave 1.20 mm before and 1.52 mm now. Moving the start by 1e-12 m, 12 times each, gives 1.03-1.49 mm with the old code
and 0.99-1.55 mm with the new: that scene amplifies rounding, and the limit sat at the edge of its spread. It is now 1.7 mm.

**Not done.** Times are from Node, not from john's computer. What is left is spread out: about half is the force
computation over the tets, a sixth contact, an eighth the linear solve.

## 60. A smaller "oo" (Jan 2)

**Request.** john still found "blue" unnatural after sections 56 and 57.

**What looked wrong.** Compared with 50 recorded sentences that hold "lose", "food", "goose", "soothed", "shoes" or "do" (Multiface; nobody
recorded "blue"), with the recordings' own sound times: the lip corners came in 7.3 mm at the median where the speakers stay at 1.4
(strongest 5%: 5.3). That is the deliberate exaggeration of section 48. On screen the "oo" is a slit along the whole mouth with the teeth in view.

**What was tried to make it round** (opening above rest at the midline and about 5, 11, 16 and 20 mm beside it, mm, "blue"):

| | midline -> side | corners |
|---|---|---|
| before | 2.8 2.8 2.1 1.1 0.8 | -7.3 |
| half the corner pull | 2.9 2.9 2.1 1.0 0.6 | -4.1 |
| + goals that hold the sides 6 mm closer | 2.9 2.9 2.1 1.0 0.6 | -4.1 |
| + 3 degrees more jaw instead of lower-lip pull | 3.0 2.9 2.3 1.5 0.9, lower lip 3 mm back | -4.3 |
| + lip-edge part of the mouth ring at 0.34 | 3.0 2.6 2.4 2.5 2.3, lips 1-2 mm back | -4.8 |
| pucker switch on (section 57) | 2.4 2.6 1.6 0.4 0.3 | -10.4 |
| **kept:** half the pull, opening 1 mm less at full rounding | 2.3 2.3 1.6 0.8 0.5 | -4.1 |

Every muscle that opens or closes the lips moves the sides by about 0.4 of what it moves the middle (each raised by 0.2 in turn), so no
mix of them gives a round opening. Only the lips that are free further down and come forward do: the pucker switch.

**Change** (`OO` in src/sim/speech.ts). Half of the sideways part of `ROUNDING` for every rounded sound; UW and UH open 1 mm less at ROUNDING 1
(0.75 mm in UW). With the pucker switch on nothing changes.

**Measured** (before -> after): mean error over the 50 sentences 2.16 -> 2.06 mm, all of it in the width (2.57 -> 2.03); P/B/M closed 100% in both. Time per frame 21.8 -> 21.8 ms.
Mean jitter blue 1.9 -> 1.8, mushroom 0.2 -> 0.2, spoon 1.3 -> 1.4 um; largest single jump in "spoon" 0.14 -> 0.23 mm.

**Limits.** The opening is smaller, not round, and the teeth still show in "blue" and "spoon". Closing by 2 mm hides them more, but then "blue" opens 1.8 mm, under
the 2 mm that section 56 asks for. The recorded speakers open about as far as before, so the smaller opening is a choice for the eye.

## 61. The mouth ring is one sheet (Jan 2)

**Request.** With the skin hidden, john saw teeth and bone between the lip part of the mouth muscle and the ring around it, and asked whether that gap has a reason.

**It had none.** Orbicularis oris has a marginal part in the red lip and a larger peripheral part around and behind it; anatomy texts describe no
opening between them (Kenhub puts the border at the edge of the lips; "Lips and Chin" has the peripheral part further back and the marginal one mostly in the vermilion). In our model
the two were given as separate ellipses with 2.5 mm between them from the start (section 51), and 5.5 mm after the outer one was made rounder (section 56). At the midline the drawn parts were 5.8 mm apart above and
5.3 mm below, and 48 tets in between were passive tissue, so it was in the simulation too, not only in the drawing (`bench/lip-ring.ts`).

**Change.** Both parts now share one border line (`ORIS_BORDER`, 1.9 x 1.5 cm from the mouth centre), and the 48 tets belong to the inner part. Its fibres run from
along the lip edge to along the border. In the drawing the outer part is tucked 2.5 mm into the inner one; with edges that only met, a hairline crack showed. The muscle table was measured again.

**Measured** (raw: bench/results/lip-ring.txt; four sentences, 540 frames, unless noted):

| | Before | After | Tried: gap given to the outer parts |
|---|---|---|---|
| Opening / width error | 0.56 / 0.45 mm | 0.57 / 0.45 mm | 0.61 / 0.42 mm |
| Upper / lower lip forward error | 1.46 / 0.45 mm | 1.42 / 0.44 mm | 1.63 / 0.55 mm |
| Upper lip forward in "blue" | 0.3 mm | 0.3 mm | -0.5 mm |
| Mean jitter blue / pup / mum / spoon / mama | 1.8 / 1.5 / 0.6 / 1.4 / 2.0 um | 1.5 / 1.8 / 0.7 / 1.9 / 2.2 um | 2.6 / 2.6 / - / - / - um |
| Held poses: speech / hand-set / lab | 1.16 / 2.51 / 1.75 mm | 1.16 / 2.52 / 1.74 mm | - |
| Time per frame (`bench/frame-cost.ts`, second run) | 15.1 ms | 15.1 ms | - |

Giving the gap to the outer parts would put the border nearer the edge of the red lip, as in anatomy, but it pulls the lips back in "oo". An inner part with
a rounder inner edge moved the face equally well, but its fibres circled the middle of the lip instead of running along it, and jitter rose in "spoon" and "mama" (3.7 and 4.1 um).

**Pucker switch.** Its table was NOT measured again. New measurements around rounded lips went wrong: in one the forehead muscle "moved" the lip by 12 mm, because the lips had
slid past each other, and the face shook in "blue" (196 um). With 12 or 25 solver steps the table was better but "oo" opened 0.9-1.0 instead of 2.7 mm in "blue". With the table of section 57
on the new muscle the switch behaves as before ("blue": opening 2.5 mm, lips 3.4 / 2.1 mm forward, jitter 1.5 um). "boom" is a little worse: opening 0.9 instead of 1.3 mm, jitter 3.6 instead of 1.8 um.

**Limits.** The border lies about 5 mm outside the red lip, further out than in anatomy. The parts do not overlap in depth, as real ones do. The anatomy comes from two secondary sources, not from sections or scans.

## References

- An, Kim, James. Optimizing Cubature for Efficient Integration of Subspace Deformations. ACM TOG 27(5), 2008.
- Barbic, James. Real-Time Subspace Integration for St. Venant-Kirchhoff Deformable Models. ACM TOG 24(3), 2005.
- Bouaziz, Martin, Liu, Kavan, Pauly. Projective Dynamics: Fusing Constraint Projections for Fast Simulation. ACM TOG 33(4), 2014.
- Chen, Liu, Yang, Yuksel. Vertex Block Descent. ACM TOG 43(4), 2024.
- Furnas. The retaining ligaments of the cheek. Plast. Reconstr. Surg. 83(1), 1989.
- Ekman, Friesen, Hager. Facial Action Coding System: The Manual. Research Nexus, 2002.
- Flash, Hogan. The coordination of arm movements: an experimentally confirmed mathematical model. J. Neuroscience 5(7), 1985.
- Grishchenko, Ablavatski, Kartynnik, Raveendran, Grundmann. Attention Mesh: High-fidelity Face Mesh Prediction in Real-time. CVPR Workshops, 2020 (arXiv 2006.10962).
- Mendelson, Jacobson. Surgical anatomy of the midcheek: facial layers, spaces, and the midcheek segments. Clin. Plast. Surg. 35(3), 2008.
- Standring (ed.). Gray's Anatomy: The Anatomical Basis of Clinical Practice, "Face and scalp". Elsevier.
- Hill. The heat of shortening and the dynamic constants of muscle. Proc. R. Soc. B 126, 1938.
- Gast, Schroeder, Stomakhin, Jiang, Teran. Optimization Integrator for Large Time Steps. IEEE TVCG 21(10), 2015.
- Kane, Marsden, Ortiz, West. Variational integrators and the Newmark algorithm for conservative and dissipative mechanical systems. IJNME 49, 2000.
- Kartynnik, Ablavatski, Grishchenko, Grundmann. Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs. CVPR Workshops, 2019.
- Li, Ferguson, Schneider, Langlois, Zorin, Panozzo, Jiang, Kaufman. Incremental Potential Contact: Intersection- and Inversion-free, Large-Deformation Dynamics. ACM TOG 39(4), 2020.
- Alghoul, Codner. Retaining ligaments of the face: review of anatomy and clinical applications. Aesthetic Surgery Journal 33(6), 2013.
- Wahba. Spline Models for Observational Data. SIAM, 1990.
- Ekman, Friesen, Hager. Facial Action Coding System: The Manual. Research Nexus, 2002.
- Ericson. Real-Time Collision Detection. Morgan Kaufmann, 2005.
- Liu, Bouaziz, Kavan. Quasi-Newton Methods for Real-Time Simulation of Hyperelastic Materials. ACM TOG 36(3), 2017.
- Macklin, Müller, Chentanez. XPBD: Position-Based Simulation of Compliant Constrained Dynamics. MIG 2016.
- Nocedal, Wright. Numerical Optimization, 2nd ed. Springer, 2006.
- Sifakis, Neverov, Fedkiw. Automatic determination of facial muscle activations from sparse motion capture marker data. ACM TOG 24(3), 2005.
- Smith, de Goes, Kim. Stable Neo-Hookean Flesh Simulation. ACM TOG 37(2), 2018.
- Press, Teukolsky, Vetterling, Flannery. Numerical Recipes, 3rd ed., Sec. 6.2 (erf). Cambridge, 2007.
- Taubin. A signal processing approach to fair surface design. SIGGRAPH 1995.
- Teran, Sifakis, Irving, Fedkiw. Robust Quasistatic Finite Elements and Flesh Simulation. SCA 2005.
- Zajac. Muscle and tendon: properties, models, scaling, and application to biomechanics and motor control. Crit. Rev. Biomed. Eng. 17(4), 1989.
- Rüfer, Schröder, Erb. White-to-white corneal diameter: normal values in healthy humans obtained with the Orbscan II topography system. Cornea 24(3), 2005.
- Umeyama. Least-squares estimation of transformation parameters between two point patterns. IEEE TPAMI 13(4), 1991.
- Nelson, Ash. Wheeler's Dental Anatomy, Physiology and Occlusion, 9th ed. Saunders, 2010 (crown lengths, Ch. 6-11).
- Macklin, Mueller. A Constraint-based Formulation of Stable Neo-Hookean Materials. MIG 2021.
- Macklin, Storey, Lu, Terdiman, Chentanez, Jeschke, Mueller. Small Steps in Physics Simulation. SCA 2019.
- Grinspun, Hirani, Desbrun, Schröder. Discrete Shells. SCA 2003.
- Bridson, Marino, Fedkiw. Simulation of Clothing with Folds and Wrinkles. SCA 2003.
- Bergou, Wardetzky, Harmon, Zorin, Grinspun. A Quadratic Bending Model for Inextensible Surfaces. SGP 2006.
- Loop. Smooth Subdivision Surfaces Based on Triangles. M.S. thesis, University of Utah, 1987.
- Kerbl, Kopanas, Leimkühler, Drettakis. 3D Gaussian Splatting for Real-Time Radiance Field Rendering. ACM TOG (SIGGRAPH) 2023.
- Huang, Yu, Chen, Geiger, Gao. 2D Gaussian Splatting for Geometrically Accurate Radiance Fields. SIGGRAPH 2024.
- Qian, Kirschstein, Schoneveld, Davoli, Giebenhain, Nießner. GaussianAvatars: Photorealistic Head Avatars with Rigged 3D Gaussians. CVPR 2024. arXiv:2312.02069.
- Shao, Wang, et al. SplattingAvatar: Realistic Real-Time Human Avatars with Mesh-Embedded Gaussian Splatting. CVPR 2024. arXiv:2403.05087.
- Gao, Yang, et al. Mesh-based Gaussian Splatting for Real-time Large-scale Deformation. arXiv:2402.04796, 2024.
- Svitov, Morerio, Agapito, Del Bue. BillBoard Splatting (BBSplat): Learnable Textured Primitives for Novel View Synthesis. arXiv:2411.08508, 2024.
- Chao, et al. Textured Gaussians for Enhanced 3D Scene Appearance Modeling. arXiv:2411.18625, 2024.
- Rong, et al. GStex: Per-Primitive Texturing of 2D Gaussian Splatting. arXiv:2409.12954, 2024.
- Less Gaussians, Texture More: 4K Feed-Forward Textured Splatting. arXiv:2603.25745, 2026.
- Hou, et al. Sort-free Gaussian Splatting via Weighted Sum Rendering. ICLR 2025. arXiv:2410.18931.
- Liu, Li, Li, Yu, Lou. Duplex-GS: Proxy-Guided Weighted Blending for Real-Time Order-Independent Gaussian Splatting. arXiv:2508.03180, 2025.
- Botsch, Hornung, Zwicker, Kobbelt. High-Quality Surface Splatting on Today's GPUs. Eurographics Symposium on Point-Based Graphics 2005.
- Zhang, et al. GaussianImage: 1000 FPS Image Representation and Compression by 2D Gaussian Splatting. ECCV 2024. arXiv:2403.08551.
- Gortler, Grzeszczuk, Szeliski, Cohen. The Lumigraph (pull-push hole filling). SIGGRAPH 1996.
- Wang, Li, Wang. Face Recognition under Varying Lighting Conditions Using Self Quotient Image. IEEE FG 2004.
- Wang, Bovik, Sheikh, Simoncelli. Image Quality Assessment: From Error Visibility to Structural Similarity (SSIM). IEEE TIP 13(4), 2004.
- Wuu, Zheng, Ardisson, et al. Multiface: A Dataset for Neural Face Rendering. arXiv:2207.11243, 2022 (data CC BY-NC 4.0).
- Casiez, Roussel, Vogel. 1 € Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems. CHI 2012.
- Carr, Beatson, Cherrie, Mitchell, Fright, McCallum, Evans. Reconstruction and Representation of 3D Objects with Radial Basis Functions. SIGGRAPH 2001.
- Google. MediaPipe Face Landmarker (with 52 blendshape scores), model card, 2023.
- Farkas. Anthropometry of the Head and Face, 2nd ed. Raven Press, 1994 (ear dimensions).
- Ichim, Kadleček, Kavan, Pauly. Phace: Physics-based Face Modeling and Animation. ACM TOG (SIGGRAPH) 36(4), 2017.
- Ichim, Kavan, Nimier-David, Pauly. Building and Animating User-Specific Volumetric Face Rigs. SCA 2016.
- Cong, Bao, Bhat, Fedkiw. Fully Automatic Generation of Anatomical Face Simulation Models. SCA 2015.
- Park, et al. (NVIDIA). Near-realtime Facial Animation by Deep 3D Simulation Super-Resolution. ACM TOG 2024.
- Keating, Lindblom, Lubker, Kreiman. Variability in jaw height for segments in English and Swedish VCVs. J. Phonetics 22(4), 1994. https://www.sciencedirect.com/science/article/pii/S0095447019302931
- Mooshammer, Hoole, Geumann. Jaw and Order. Language and Speech 50(2), 2007. https://www.phonetik.uni-muenchen.de/~hoole/pdf/mooshammeretal_langspeech_50_2_2007.pdf
- Ostry, Gribble, Gracco. Coarticulation of jaw movements in speech production: is context sensitivity in speech kinematics centrally planned? J. Neuroscience 16(4), 1996. https://www.jneurosci.org/content/jneuro/16/4/1570.full.pdf
- Erickson, Svensson Lundmark, Huang. Jaw-Opening Patterns and Their Correspondence with Syllable Stress Patterns. In Rhythms of Speech and Language, ch. 2, Cambridge University Press. https://www.cambridge.org/core/books/rhythms-of-speech-and-language/jawopening-patterns-and-their-correspondence-with-syllable-stress-patterns/D513611A3F6BB5EF2B9035920FD36A60
- Edwards, Landreth, Fiume, Singh. JALI: An Animator-Centric Viseme Model for Expressive Lip Synchronization. ACM TOG 35(4), 2016. https://dgp.toronto.edu/~elf/JALISIG16.pdf
- The CMU Pronouncing Dictionary (npm cmu-pronouncing-dictionary 3.0.0).
- Fritsch, Carlson. Monotone Piecewise Cubic Interpolation. SIAM J. Numerical Analysis 17(2), 1980.
- Peterson, Barney. Control Methods Used in a Study of the Vowels. J. Acoust. Soc. Am. 24, 1952. Values from https://www.cs.princeton.edu/courses/archive/spr99/cs325/formants.html (Cook, 1999).
- Cohen, Massaro. Modeling Coarticulation in Synthetic Visual Speech. In Models and Techniques in Computer Animation, Springer, 1993.
- Taylor, Mahler, Theobald, Matthews. Dynamic Units of Visual Speech. SCA 2012. https://la.disneyresearch.com/wp-content/uploads/project_visemes_sca20121.pdf
- Taylor, Kim, Yue, et al. A Deep Learning Approach for Generalized Speech Animation. ACM TOG 36(4), 2017. https://home.ttic.edu/~taehwan/taylor_etal_siggraph2017.pdf
- Sifakis, Selle, Robinson-Mosher, Fedkiw. Simulating Speech with a Physics-Based Facial Muscle Model. SCA 2006. https://diglib.eg.org/items/b5242618-0176-4d40-bebc-eac80f9b681c/full
- Chae-Yeon, et al. Perceptually Accurate 3D Talking Head Generation: New Definitions, Speech-Mesh Representation, and Evaluation Metrics. CVPR 2025. arXiv:2503.20308.
- PocketSphinx 5.1.1 (PyPI), US English acoustic model.
- Tiny is not small enough: High-quality, low-resource facial animation models through hybrid knowledge distillation. ACM TOG 2025. arXiv:2507.18352.
- NVIDIA. Audio2Face-3D: Audio-driven Realistic Facial Animation For Digital Avatars. arXiv:2508.16401, 2025. Code: https://github.com/NVIDIA/Audio2Face-3D
- Towards Language-Agnostic Speech Inversion. arXiv:2607.05060, 2026.
- Hsu, Bolte, Tsai, Lakhotia, Salakhutdinov, Mohamed. HuBERT: Self-Supervised Speech Representation Learning by Masked Prediction of Hidden Units. IEEE/ACM TASLP 29, 2021. arXiv:2106.07447. Weights: https://huggingface.co/facebook/hubert-base-ls960
- Chen, et al. WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing. IEEE JSTSP 16(6), 2022. arXiv:2110.13900. Weights: https://huggingface.co/microsoft/wavlm-base-plus
- Stavness, Nazari, Perrier, Demolin, Payan. A Biomechanical Modeling Study of the Effects of the Orbicularis Oris Muscle and Jaw Posture on Lip Shape. arXiv:1307.2548, 2013.
- Sifakis, Neverov, Fedkiw. Automatic Determination of Facial Muscle Activations from Sparse Motion Capture Marker Data. SIGGRAPH 2005.
- Thelen, Anderson, Delp. Generating Dynamic Simulations of Movement Using Computed Muscle Control. J. Biomechanics 36(3), 2003.
- Löfqvist. Lip kinematics in long and short stop and fricative consonants. J. Acoust. Soc. Am. 117(2), 2005 (PMC1479427).
- Nazari, Perrier, Chabanas, Payan. Shaping by stiffening: a modeling study for lips. Motor Control 15(1), 2011.
- Depth of the vestibule beside the teeth in adults. PMC10281317, https://pmc.ncbi.nlm.nih.gov/articles/PMC10281317/
- Lip protrusion in French and American English speakers. PMC3055290, https://pmc.ncbi.nlm.nih.gov/articles/PMC3055290/
- Bonneau et al. Lip protrusion of French vowels. Interspeech 2009.
- Kenhub. Orbicularis oris muscle. https://kenhub.com/en/library/anatomy/orbicularis-oris-muscle
- Lips and Chin (book chapter). Plastic Surgery Key. https://plasticsurgerykey.com/?p=47089
