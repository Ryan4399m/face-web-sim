# fetch peak frame (tracked mesh + images from chosen cams) for one Multiface expression
import sys, os, io, tarfile, json, subprocess, numpy as np
sys.path.insert(0,'/tmp/mf'); from rtar import walk
ENT=sys.argv[1]; EXP=sys.argv[2]; CAMS=sys.argv[3].split(',')
R=f"https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/MugsyDataRelease/v0.0/identities/{ENT}/"
out=f'/tmp/mf/set/{ENT}/{EXP}'; os.makedirs(out,exist_ok=True)
mt=f'/tmp/mf/set/{ENT}/mesh_{EXP}.tar'
if not os.path.exists(mt): subprocess.run(['curl','-s','-o',mt,R+f'tracked_mesh--{EXP}.tar'],check=True)
tf=tarfile.open(mt)
frames={}
for m in tf.getmembers():
    b=os.path.basename(m.name)
    if b.endswith('.bin'): frames.setdefault(b[:-4],{})['bin']=m
    if b.endswith('_transform.txt'): frames.setdefault(b[:-14],{})['T']=m
    if b.endswith('.obj'): frames.setdefault(b[:-4],{})['obj']=m
def local(f):
    V=np.frombuffer(tf.extractfile(frames[f]['bin']).read(),np.float32).reshape(-1,3).astype(float)
    T=np.loadtxt(io.BytesIO(tf.extractfile(frames[f]['T']).read()))
    return V,T
keys=sorted(k for k in frames if 'bin' in frames[k] and 'T' in frames[k])
loc=[]
for k in keys:
    V,T=local(k); loc.append((V-T[:,3])@T[:,:3])
L=np.array(loc); mean0=L[0]
if EXP.startswith('E001') or EXP.startswith('E003'): pick=len(keys)//2
else:
    d=np.linalg.norm(L-L[0],axis=2).mean(1); pick=int(np.argmax(d))
f=keys[pick]
V,T=local(f)
np.save(out+'/world.npy',V); np.savetxt(out+'/transform.txt',T)
json.dump({'frame':f,'nframes':len(keys)},open(out+'/info.json','w'))
want={f'{c}/{f}.png' for c in CAMS}; got=set()
for name,data in walk(R+f'images--{EXP}.tar', want=lambda n: any(n.endswith(w) for w in want), stop=lambda n: False):
    if name=='__list__': break
    c=name.split('/')[-2]; open(f'{out}/{c}.png','wb').write(data); got.add(c)
    if len(got)==len(CAMS): break
print(EXP,f,sorted(got))
