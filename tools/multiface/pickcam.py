import sys, subprocess, tarfile, io, os, glob, numpy as np
ENT=sys.argv[1]; R=f"https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/MugsyDataRelease/v0.0/identities/{ENT}/"
d=f'/tmp/mf/meta/{ENT}'; os.makedirs(d,exist_ok=True)
if not os.path.exists(d+'/metadata.tar'): subprocess.run(['curl','-s','-o',d+'/metadata.tar',R+'metadata.tar'],check=True)
tarfile.open(d+'/metadata.tar').extractall(d)
os.makedirs(f'/tmp/mf/set/{ENT}',exist_ok=True)
mt=f'/tmp/mf/set/{ENT}/mesh_E001_Neutral_Eyes_Open.tar'
if not os.path.exists(mt): subprocess.run(['curl','-s','-o',mt,R+'tracked_mesh--E001_Neutral_Eyes_Open.tar'],check=True)
tf=tarfile.open(mt); ms=[m for m in tf.getmembers() if m.name.endswith('_transform.txt')]
T=np.loadtxt(io.BytesIO(tf.extractfile(ms[0]).read()))
krt=glob.glob(d+'/*/KRT')[0]; L=open(krt).read().split('\n'); i=0; res=[]
c=T[:,3]; fwd=T[:,:3]@np.array([0,0,1.])
while i<len(L):
    if not L[i].strip(): i+=1; continue
    n=L[i].strip(); E=np.array([l.split() for l in L[i+5:i+8]],float); C=-E[:,:3].T@E[:,3]; v=(C-c)/np.linalg.norm(C-c)
    res.append((v@fwd,n)); i+=8
res.sort(); print(krt, res[-3:])
