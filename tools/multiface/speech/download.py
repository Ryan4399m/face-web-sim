# Downloads one Multiface speaker: 50 sentences, tracked meshes and audio. python3 download.py <speaker>
import sys,os,subprocess,tarfile,io,re,numpy as np
from concurrent.futures import ThreadPoolExecutor
S=sys.argv[1]; B=f"https://fb-baas-f32eacb9-8abb-11eb-b2b8-4857dd089e15.s3.amazonaws.com/MugsyDataRelease/v0.0/identities/{S}/"
O=f'/tmp/mf/sp/d/{S}'; os.makedirs(O,exist_ok=True)
def curl(u): return subprocess.run(['curl','-sf','--retry','4',u],stdout=subprocess.PIPE,check=True).stdout
ck=curl(B+'CHECKSUM').decode(); names=re.findall(r'(tracked_mesh--(?:SEN_[^\s]*|E001_Neutral_Eyes_Open|E006_Jaw_Drop_Brows_Up|E026_Oooo|E0\d\d_Pressed[^\s]*))\.tar',ck)
if not os.path.exists(O+'/audio'):
    a=tarfile.open(fileobj=io.BytesIO(curl(B+'audio.tar')))
    os.makedirs(O+'/audio')
    for m in a.getmembers():
        if m.isfile() and m.name.endswith('.wav'): open(O+'/audio/'+os.path.basename(m.name),'wb').write(a.extractfile(m).read())
def one(n):
    p=f'{O}/{n[14:]}.npz'
    if os.path.exists(p): return
    t=tarfile.open(fileobj=io.BytesIO(curl(B+n+'.tar'))); fr=[];V=[];T=[]
    ms={os.path.basename(m.name):m for m in t.getmembers()}
    for k in sorted(ms):
        if k.endswith('.bin'):
            fr.append(int(k[:-4])); V.append(np.frombuffer(t.extractfile(ms[k]).read(),np.float32).reshape(-1,3))
            q=ms.get(k[:-4]+'_transform.txt'); T.append(np.loadtxt(io.BytesIO(t.extractfile(q).read())) if q else np.eye(3,4))
    np.savez(p,frames=np.array(fr),V=np.array(V,np.float32),T=np.array(T,np.float32))
with ThreadPoolExecutor(6) as ex: list(ex.map(one,names))
print(S,len(names),len(os.listdir(O+'/audio')))
