# per sentence: phones (ARPAbet, start, end s) + lip channels (mm) at 30 fps
import sys,os,glob,subprocess,numpy as np,pickle,re
from pocketsphinx import Decoder,get_model_path
S=sys.argv[1]; D=f'd/{S}'
FIX={'youre':"you're",'theyre':"they're",'theyve':"they've",'werent':"weren't",'aint':"ain't",'stirrin':'stirring','wont':"won't",'id':"i'd",'im':"i'm",'its':"it's"}
mp=get_model_path()
dec=Decoder(hmm=mp+'/en-us/en-us',dict=mp+'/en-us/cmudict-en-us.dict',lm=None,loglevel='FATAL',bestpath=False,beam=1e-80,wbeam=1e-60,pbeam=1e-80)
p0=f'{D}/E001_Neutral_Eyes_Open.npz'
if os.path.exists(p0): N=np.load(p0)['V'].mean(0)
else:
    Q=np.array([np.load(f)['V'][:3].mean(0) for f in sorted(glob.glob(D+'/SEN_*.npz'))]); g=Q[:,4053,1]-Q[:,3363,1]; N=Q[g<=np.quantile(g,.3)].mean(0); print('no neutral recording:',S)
M=dict(ui=4053,li=3363)
def near(p): return int(np.argmin(np.linalg.norm(REF-np.array(p),axis=1)))
REF=np.load('d/6795937/E001_Neutral_Eyes_Open.npz')['V'].mean(0)
def mid(y):  # frontmost midline vertex at height y
    c=np.where((abs(REF[:,0])<1.6)&(abs(REF[:,1]-y)<2.5)&(REF[:,2]>25))[0]; return int(c[np.argmax(REF[c,2]-5*abs(REF[c,1]-y))])
M.update(uo=mid(-24),lo=mid(-44),chin=mid(-70),nose=mid(10),R=near((-28,-36,33)),L=near((29.5,-34,33)),fore=mid(100))
def ch(V):
    d=V-N[None]; w=lambda i:d[:,i]
    G=w(M['ui'])[:,1]-w(M['li'])[:,1]
    return np.c_[G, w(M['L'])[:,0]-w(M['R'])[:,0], (w(M['uo'])[:,2]+w(M['lo'])[:,2])/2, -w(M['chin'])[:,1], w(M['ui'])[:,1], -w(M['li'])[:,1], w(M['li'])[:,2], w(M['uo'])[:,2], w(M['lo'])[:,2], w(M['chin'])[:,2], np.linalg.norm(w(M['fore']),axis=1)]
out=[]
for f in sorted(glob.glob(D+'/SEN_*.npz')):
    n=os.path.basename(f)[4:-4]; wav=f'{D}/audio/SEN_{n}.wav'
    if not os.path.exists(wav): continue
    z=np.load(f); fr=z['frames']; t=(fr-fr[0])/90.
    pcm=subprocess.run(['ffmpeg','-v','error','-i',wav,'-map_channel','0.0.0','-ar','16000','-f','s16le','-'],stdout=subprocess.PIPE,stderr=subprocess.PIPE).stdout
    if not pcm: pcm=subprocess.run(['ffmpeg','-v','error','-i',wav,'-af','pan=mono|c0=c0','-ar','16000','-f','s16le','-'],stdout=subprocess.PIPE).stdout
    ws=[FIX.get(w,w) for w in re.findall(r'[a-z]+',n.lower())]
    try:
        dec.set_align_text(' '.join(ws)); 
        dec.start_utt();dec.process_raw(pcm,full_utt=True);dec.end_utt()
        dec.set_alignment(); dec.start_utt();dec.process_raw(pcm,full_utt=True);dec.end_utt()
        ph=[];
        for w in dec.get_alignment():
            for p in w: ph.append((p.name,p.start/100,(p.start+p.duration)/100,w.name,p.score))
    except Exception as e: print(S,n,'FAIL',e); continue
    out.append(dict(name=n,t=t,ch=ch(z['V']),ph=ph,dur=len(pcm)/32000,words=ws))
pickle.dump(dict(S=S,M=M,sent=out,width=float(N[M['L'],0]-N[M['R'],0])),open(f'f_{S}.pkl','wb'))
print(S,len(out),M, 'forehead drift mm',round(np.mean([s['ch'][:,10].mean() for s in out]),2),'dur-vs-video',np.round(np.mean([s['dur']-s['t'][-1] for s in out]),3),'missing',sum((np.diff(s['t'])>.04).any() for s in out))
