# Comparison figures for decision log 29 from the per-shot PNGs of bench/skin-look.ts.
# Run from the repo root: python3 bench/skin-look-grid.py  (needs Pillow)
from PIL import Image, ImageDraw
D = 'bench/results/skin-look-shots/'
items = [('texture-1024-reference', 'reference: texture 1024^2 (3 MB)'), ('adaptive-splats-4096-baked-to-1024-texture', 'adaptive splats 4096, baked (36 KB)'),
         ('adaptive-splats-4096-live-sort-free', 'adaptive splats 4096, live sort-free'), ('texture-128', 'texture 128^2 (48 KB)'),
         ('uniform-splats-3597-baked-to-1024-texture', 'uniform splats 3597, baked (32 KB)'), ('dense-sorted-splats-3dgs-style-1-per-vertex', 'dense 3DGS-style splats (11k, sorted)'),
         ('tangent-rectangles-4096-adaptive-cells-x1-25-no-mesh', 'tangent rectangles 4096 (no mesh)'), ('vertex-colours', 'vertex colours (11k)')]
for suf, out in [('smile-jaw-6-mouth-close-up', 'bench/results/skin-look-compare-mouth.png'), ('neutral-yaw-40', 'bench/results/skin-look-compare-yaw40.png')]:
    g = Image.new('RGB', (384 * 4, 384 * 2))
    for i, (f, label) in enumerate(items):
        im = Image.open(f'{D}{f}-{suf}.png').convert('RGB').resize((384, 384))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, 384, 22), fill=(0, 0, 0))
        d.text((6, 5), label, fill=(255, 255, 255))
        g.paste(im, ((i % 4) * 384, (i // 4) * 384))
    g.save(out)
