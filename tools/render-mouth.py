# Decision log 35. Input: bench/lip-asymmetry.ts with DUMP=<dir> (drawn skin per pose + tris.bin).
# Tiny orthographic z-buffer renderer of the drawn skin for mouth close-ups.
# usage: render.py tris.bin out.png pos1.bin [pos2.bin ...]  (side by side, label = file name)
import sys, numpy as np
from PIL import Image, ImageDraw
tris = np.frombuffer(open(sys.argv[1],'rb').read(), dtype=np.uint32).reshape(-1,3)
W, H = 420, 300
def render(P, cx, cy):
    # view from front, slightly below (pitch up 12 deg) as in the screenshots
    a = np.radians(-12); R = np.array([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])
    Q = P @ R.T
    s = W / 0.075
    X = (Q[:,0]-cx)*s + W/2; Y = H/2 - (Q[:,1]-cy)*s; Z = Q[:,2]
    img = np.zeros((H,W,3)); zb = np.full((H,W), -1e9)
    v0,v1,v2 = Q[tris[:,0]],Q[tris[:,1]],Q[tris[:,2]]
    n = np.cross(v1-v0, v2-v0); n /= np.linalg.norm(n,axis=1,keepdims=True)+1e-12
    L = np.array([0.3,0.4,1.0]); L/=np.linalg.norm(L)
    shade = np.clip(np.abs(n@L),0,1)*0.85+0.15
    for t in range(len(tris)):
        if n[t,2] <= 0: continue
        i = tris[t]; xs, ys, zs = X[i], Y[i], Z[i]
        x0,x1 = int(max(0,np.floor(xs.min()))), int(min(W-1,np.ceil(xs.max())))
        y0,y1 = int(max(0,np.floor(ys.min()))), int(min(H-1,np.ceil(ys.max())))
        if x0>x1 or y0>y1: continue
        gx, gy = np.meshgrid(np.arange(x0,x1+1)+0.5, np.arange(y0,y1+1)+0.5)
        d = (ys[1]-ys[2])*(xs[0]-xs[2]) + (xs[2]-xs[1])*(ys[0]-ys[2])
        if abs(d) < 1e-12: continue
        l0 = ((ys[1]-ys[2])*(gx-xs[2]) + (xs[2]-xs[1])*(gy-ys[2]))/d
        l1 = ((ys[2]-ys[0])*(gx-xs[2]) + (xs[0]-xs[2])*(gy-ys[2]))/d
        l2 = 1-l0-l1
        m = (l0>=0)&(l1>=0)&(l2>=0)
        if not m.any(): continue
        z = l0*zs[0]+l1*zs[1]+l2*zs[2]
        sub = zb[y0:y1+1, x0:x1+1]; upd = m & (z > sub)
        sub[upd] = z[upd]
        img[y0:y1+1, x0:x1+1][upd] = np.array([0.72,0.78,0.88])*shade[t]
    img[zb < -1e8] = [0.17,0.1,0.1]
    return (img*255).astype(np.uint8)
files = sys.argv[3:]
P0 = np.frombuffer(open(files[0],'rb').read(), dtype=np.float32).reshape(-1,3).astype(float)
cx, cy = 0.0, -0.045
cols = 2 if len(files) > 1 else 1; rows = (len(files)+cols-1)//cols
canvas = Image.new('RGB', (W*cols, (H+18)*rows), 'white'); dr = ImageDraw.Draw(canvas)
for k,f in enumerate(files):
    P = np.frombuffer(open(f,'rb').read(), dtype=np.float32).reshape(-1,3).astype(float)
    im = Image.fromarray(render(P, cx, cy)); c, r = k % cols, k // cols
    canvas.paste(im, (c*W, r*(H+18)+18)); dr.text((c*W+4, r*(H+18)+3), f.split('/')[-1][:-4], fill='black')
canvas.save(sys.argv[2])
