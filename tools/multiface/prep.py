# Multiface -> JSON for bench/real-faces.ts: head-local vertices (mm) and per-camera projections
import sys, json, os, glob, numpy as np
sys.path.insert(0,'/tmp/mf'); from cams import cams, D
ENT=sys.argv[1]; base=f'/tmp/mf/set/{ENT}'
import glob as G
krt=([f for f in G.glob(f'/tmp/mf/meta/{ENT}/*/KRT')]+[D+'KRT'])[0]
C=cams(krt)
objp=glob.glob(D+'tracked_mesh/E001_Neutral_Eyes_Open/*.obj')[0]
tris=[]
for l in open(objp):
    if l.startswith('f '):
        ids=[int(t.split('/')[0])-1 for t in l.split()[1:]]
        for k in range(1,len(ids)-1): tris += [ids[0],ids[k],ids[k+1]]
out={'tris':tris,'expr':{}}
for e in sorted(os.listdir(base)):
    p=f'{base}/{e}'
    if not os.path.isdir(p) or not os.path.exists(p+'/world.npy'): continue
    loc=np.load(p+'/world.npy'); T=np.loadtxt(p+'/transform.txt')  # .bin = head-local mm
    V=loc@T[:,:3].T+T[:,3]
    rec={'frame':json.load(open(p+'/info.json'))['frame'],'local':np.round(loc,4).ravel().tolist(),'cams':{}}
    for png in glob.glob(p+'/4*.png'):
        c=os.path.basename(png)[:-4]; K,E=C[c]
        X=V@E[:,:3].T+E[:,3]; u=X@K.T; uv=u[:,:2]/u[:,2:3]
        rec['cams'][c]={'png':png,'uvz':np.round(np.c_[uv,X[:,2]],3).ravel().tolist()}
    out['expr'][e]=rec
json.dump(out,open(f'{base}/multiface.json','w'))
print({k:list(v['cams']) for k,v in out['expr'].items()})
