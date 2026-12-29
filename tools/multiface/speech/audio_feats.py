# audio features per aligned sentence at the video frame times: log-mel (80, 25/10ms) and Google speech_embedding (96-d, 1.3 MB onnx)
import sys,os,pickle,subprocess,numpy as np,onnxruntime as ort
from scipy.fft import rfft
S=sys.argv[1]; R='/tmp/mf/sp'; M='/tmp/oww/x/openwakeword/resources/models/'
so=ort.SessionOptions(); so.intra_op_num_threads=1
mel=ort.InferenceSession(M+'melspectrogram.onnx',so); emb=ort.InferenceSession(M+'embedding_model.onnx',so)
def fb(n=80,N=512,sr=16000):
    m=lambda f:2595*np.log10(1+f/700); h=700*(10**(np.linspace(m(50),m(7800),n+2)/2595)-1); f=np.arange(N//2+1)*sr/N
    return np.maximum(0,np.minimum((f-h[:-2,None])/(h[1:-1]-h[:-2])[:,None],(h[2:,None]-f)/(h[2:]-h[1:-1])[:,None]))
F=fb(); out={}
for s in pickle.load(open(f'{R}/f_{S}.pkl','rb'))['sent']:
    wav=f"{R}/d/{S}/audio/SEN_{s['name']}.wav"
    p=subprocess.run(['ffmpeg','-v','error','-i',wav,'-af','pan=mono|c0=c0','-ar','16000','-f','s16le','-'],stdout=subprocess.PIPE,check=True).stdout
    x=np.frombuffer(p,np.int16).astype(np.float32); t=s['t']
    P=8000; y=np.r_[np.zeros(P,np.float32),x,np.zeros(P*2,np.float32)]
    n=(len(y)-400)//160; fr=np.lib.stride_tricks.sliding_window_view(y/32768,400)[::160][:n]*np.hanning(400)
    lm=np.log(np.abs(rfft(fr,512))**2@F.T+1e-7); tm=(np.arange(n)*160+200-P)/16000
    v=lm[(tm>0)&(tm<len(x)/16000)]; lm=(lm-v.mean(0))/(v.std(0)+.3)
    # 10 ms steps around each video frame: -20..+20 ms stacked
    L=np.stack([np.stack([np.interp(t+o,tm,lm[:,c]) for c in range(80)],1) for o in(-.013,0,.013)],1).reshape(len(t),-1)
    Z=np.r_[np.zeros(16000,np.float32),x,np.zeros(16000,np.float32)]
    me=mel.run(None,{mel.get_inputs()[0].name:Z[None]})[0].squeeze()/10+2 # 10 ms hop
    st=np.arange(0,len(me)-76,3); W=np.stack([me[i:i+76] for i in st])[...,None].astype(np.float32)
    e=emb.run(None,{emb.get_inputs()[0].name:W})[0].reshape(len(st),96); te=(st+38)*.01-1.0+.0125
    E=np.stack([np.interp(t,te,e[:,c]) for c in range(96)],1)
    out[s['name']]=dict(mel=L.astype(np.float32),emb=E.astype(np.float32),wav=len(x)/16000)
pickle.dump(out,open(f'a_{S}.pkl','wb')); print(S,len(out))
