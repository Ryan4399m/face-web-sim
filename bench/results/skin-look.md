# Skin appearance: textures vs adaptive splats vs 3DGS-style splats

2026-12-10T22:58:55.176Z, Node v22.23.5, headless Chromium + SwiftShader (CPU rasteriser), 4-core container, no GPU. Method: header of bench/skin-look.ts. Ground truth = procedural demo skin (not a photo).

## A. Texture space (1024² chart, 1818 ms to generate the demo skin)

| representation | bytes | PSNR (dB) | SSIM | fit (ms) |
|---|---|---|---|---|
| BC1 texture 64² | 2.0 KB | 29.32 | 0.854 |  |
| BC1 texture 128² | 8.0 KB | 31.64 | 0.868 |  |
| uniform splats 932 (quantised 9 B) | 8.2 KB | 28.76 | 0.847 | 305 |
| adaptive splats 1024 (quantised 9 B) | 9.0 KB | 34.31 | 0.878 | 414 |
| RGB8 texture 64² | 12 KB | 29.80 | 0.854 |  |
| uniform splats 1789 (quantised 9 B) | 16 KB | 29.90 | 0.852 | 270 |
| adaptive splats 2048 (quantised 9 B) | 18 KB | 35.45 | 0.885 | 370 |
| uniform splats 3597 (quantised 9 B) | 32 KB | 30.77 | 0.856 | 284 |
| BC1 texture 256² | 32 KB | 33.79 | 0.900 |  |
| adaptive splats 4096 (quantised 9 B) | 36 KB | 36.14 | 0.892 | 324 |
| RGB8 texture 128² | 48 KB | 32.09 | 0.872 |  |
| uniform splats 6971 (quantised 9 B) | 61 KB | 31.91 | 0.867 | 331 |
| adaptive splats 8192 (quantised 9 B) | 72 KB | 36.55 | 0.899 | 355 |
| uniform splats 10821 (quantised 9 B) | 95 KB | 32.62 | 0.874 | 382 |
| BC1 texture 512² | 128 KB | 36.96 | 0.956 |  |
| adaptive splats 16384 (quantised 9 B) | 144 KB | 36.94 | 0.911 | 482 |
| RGB8 texture 256² | 192 KB | 34.47 | 0.909 |  |
| BC1 texture 1024² | 512 KB | 42.39 | 0.988 |  |
| RGB8 texture 512² | 768 KB | 38.27 | 0.967 |  |

Ablation (adaptive, 4096 requested, unquantised):

| setting | PSNR (dB) | SSIM | fit (ms) |
|---|---|---|---|
| overlap 0.4, aspect 4, 4 sweeps (default) | 36.15 | 0.892 | 459 |
| no colour sweeps (cell means only) | 35.32 | 0.889 | 16 |
| overlap 0.3 | 36.05 | 0.892 | 187 |
| overlap 0.55 | 35.53 | 0.889 | 641 |
| unlimited aspect | 35.83 | 0.890 | 322 |

## B. On the simulated face (render skin 11047 vertices, 21888 triangles)

Fit time in the browser (ms): A1k 460, A4k 619, A16k 444, U4k 268; demo skin 1332 ms.

| look | primitives | stored bytes | PSNR mean (dB) | PSNR worst | SSIM mean | coverage min | frame (ms, SwiftShader) | of which CPU update (ms) |
|---|---|---|---|---|---|---|---|---|
| texture 1024² (reference) | 11047 vertices | 3072 KB | ∞ | ∞ | 1.000 | 100.0 % | 64.6 | 0.00 |
| texture 256² | 11047 vertices | 192 KB | 41.15 | 39.76 | 0.967 | 100.0 % | 51.1 | 0.00 |
| texture 128² | 11047 vertices | 48 KB | 37.52 | 36.00 | 0.944 | 100.0 % | 51.5 | 0.00 |
| texture 64² | 11047 vertices | 12 KB | 34.39 | 32.56 | 0.929 | 100.0 % | 47.8 | 0.00 |
| vertex colours | 11047 vertices | 32 KB | 35.97 | 34.08 | 0.932 | 100.0 % | 36.1 | 0.00 |
| adaptive splats 1024, live (sort-free) | 874 bound of 1024 splats | 9.0 KB | 37.88 | 36.90 | 0.943 | 100.0 % | 60.4 | 0.10 |
| adaptive splats 4096, live (sort-free) | 3749 bound of 4096 splats | 36 KB | 40.99 | 40.72 | 0.954 | 100.0 % | 65.6 | 0.40 |
| adaptive splats 16384, live (sort-free) | 15907 bound of 16384 splats | 144 KB | 42.66 | 42.32 | 0.966 | 100.0 % | 92.0 | 1.70 |
| adaptive splats 4096, baked to 1024² texture | 11047 vertices | 36 KB | 41.86 | 41.63 | 0.955 | 100.0 % | 58.6 | 0.00 |
| uniform splats 3597, baked to 1024² texture | 11047 vertices | 32 KB | 35.76 | 34.07 | 0.931 | 100.0 % | 64.8 | 0.00 |
| dense sorted splats (3DGS-style, 1 per vertex) | 11047 splats | 32 KB | 31.46 | 30.52 | 0.908 | 100.0 % | 232.1 | 2.60 |
| tangent rectangles 4096 (adaptive cells x1.25, no mesh) | 3749 bound of 4096 quads | 36 KB | 25.10 | 23.68 | 0.831 | 98.6 % | 43.3 | 0.40 |

Per pose and view (PSNR dB / SSIM):

| look | neutral, front | neutral, yaw 40° | neutral, mouth close-up | smile, jaw 6°, front | smile, jaw 6°, yaw 40° | smile, jaw 6°, mouth close-up | jaw open 14°, brows up, front | jaw open 14°, brows up, yaw 40° | jaw open 14°, brows up, mouth close-up |
|---|---|---|---|---|---|---|---|---|---|
| texture 1024² (reference) | ∞ / 1.000 | ∞ / 1.000 | ∞ / 1.000 | ∞ / 1.000 | ∞ / 1.000 | ∞ / 1.000 | ∞ / 1.000 | ∞ / 1.000 | ∞ / 1.000 |
| texture 256² | 40.06 / 0.968 | 40.48 / 0.965 | 43.03 / 0.966 | 40.03 / 0.968 | 40.50 / 0.966 | 43.06 / 0.967 | 39.76 / 0.969 | 40.25 / 0.966 | 43.18 / 0.968 |
| texture 128² | 36.21 / 0.941 | 36.80 / 0.941 | 39.65 / 0.949 | 36.19 / 0.942 | 36.83 / 0.941 | 39.66 / 0.950 | 36.00 / 0.943 | 36.63 / 0.941 | 39.71 / 0.951 |
| texture 64² | 32.70 / 0.920 | 33.35 / 0.923 | 37.15 / 0.943 | 32.71 / 0.920 | 33.40 / 0.923 | 37.22 / 0.944 | 32.56 / 0.920 | 33.26 / 0.923 | 37.22 / 0.945 |
| vertex colours | 34.12 / 0.923 | 34.59 / 0.925 | 39.08 / 0.945 | 34.14 / 0.924 | 34.63 / 0.926 | 39.18 / 0.947 | 34.08 / 0.925 | 34.59 / 0.927 | 39.36 / 0.948 |
| adaptive splats 1024, live (sort-free) | 36.96 / 0.941 | 37.32 / 0.939 | 39.50 / 0.947 | 36.90 / 0.941 | 37.30 / 0.940 | 39.36 / 0.948 | 36.92 / 0.941 | 37.27 / 0.940 | 39.41 / 0.950 |
| adaptive splats 4096, live (sort-free) | 40.86 / 0.956 | 40.74 / 0.951 | 41.43 / 0.953 | 40.78 / 0.956 | 40.72 / 0.951 | 41.32 / 0.954 | 40.88 / 0.957 | 40.79 / 0.952 | 41.35 / 0.956 |
| adaptive splats 16384, live (sort-free) | 42.52 / 0.969 | 42.47 / 0.964 | 43.21 / 0.962 | 42.45 / 0.969 | 42.40 / 0.964 | 43.13 / 0.964 | 42.32 / 0.970 | 42.47 / 0.964 | 42.98 / 0.965 |
| adaptive splats 4096, baked to 1024² texture | 41.80 / 0.957 | 41.65 / 0.952 | 42.03 / 0.954 | 41.77 / 0.957 | 41.68 / 0.952 | 42.13 / 0.956 | 41.78 / 0.958 | 41.63 / 0.953 | 42.27 / 0.957 |
| uniform splats 3597, baked to 1024² texture | 34.21 / 0.922 | 34.91 / 0.925 | 38.19 / 0.942 | 34.21 / 0.923 | 34.95 / 0.926 | 38.25 / 0.944 | 34.07 / 0.924 | 34.79 / 0.926 | 38.30 / 0.945 |
| dense sorted splats (3DGS-style, 1 per vertex) | 30.75 / 0.898 | 30.82 / 0.901 | 32.98 / 0.926 | 30.58 / 0.897 | 30.71 / 0.900 | 32.50 / 0.925 | 30.52 / 0.896 | 30.76 / 0.900 | 33.50 / 0.925 |
| tangent rectangles 4096 (adaptive cells x1.25, no mesh) | 23.83 / 0.823 | 23.68 / 0.842 | 27.57 / 0.830 | 23.85 / 0.822 | 23.73 / 0.842 | 27.58 / 0.831 | 24.03 / 0.821 | 23.96 / 0.841 | 27.67 / 0.832 |

## C. Photo loop (render the reference face, detect with MediaPipe, unwrap into the chart, compare with the true demo skin)

The rendered "photo" has the app's lighting baked in, which the true albedo does not, so this measures detector + unwrap + baked shading together. Centre = chart within ±0.3 of its middle (eyes, nose, mouth, inner cheeks).

Raw = as unwrapped; gain-corrected = after the best per-channel gain (exposure and white balance, fitted against the truth, so an upper bound on what an automatic exposure fix could give).

De-lit = delight() (self-quotient, sigma 24 px of 1024) on the skin pixels only (background seen through the eye and mouth holes of the rendered face excluded), next to the raw unwrap on the same pixels; this is the automatic option the app uses.

| view | face found | unwrap (ms) | raw PSNR chart / centre (dB) | raw SSIM | gain (R, G, B) | gain-corrected PSNR chart / centre (dB) | gain-corrected SSIM | skin pixels: raw / de-lit PSNR (dB) | de-lit SSIM | skin pixels, gain-corrected: raw / de-lit PSNR (dB) |
|---|---|---|---|---|---|---|---|---|---|---|
| front | yes | 254 | 12.39 / 12.38 | 0.751 | 1.36, 1.36, 1.35 | 16.45 / 15.61 | 0.775 | 12.78 / 13.43 | 0.765 | 17.51 / 21.23 |
| yaw 40° | yes | 239 | 12.66 / 12.40 | 0.748 | 1.33, 1.33, 1.33 | 16.41 / 15.17 | 0.768 | 13.43 / 13.79 | 0.754 | 18.46 / 19.74 |
