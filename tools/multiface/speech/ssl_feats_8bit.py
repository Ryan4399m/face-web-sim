# output of the 8-bit model of the app (tools/voice-model.py, copied to /tmp/hf/wavlm_q.onnx) at the video frame times. argv: wavlm speaker
import sys,pickle,subprocess,numpy as np,onnxruntime as ort
m,S=sys.argv[1:3]; R='/tmp/mf/sp'; so=ort.SessionOptions(); so.intra_op_num_threads=1; s=ort.InferenceSession(f'/tmp/hf/{m}_q.onnx',so); out={}
for d in pickle.load(open(f'{R}/f_{S}.pkl','rb'))['sent']:
    p=subprocess.run(['ffmpeg','-v','error','-i',f"{R}/d/{S}/audio/SEN_{d['name']}.wav",'-af','pan=mono|c0=c0','-ar','16000','-f','s16le','-'],stdout=subprocess.PIPE,check=True).stdout
    x=np.frombuffer(p,np.int16).astype(np.float32)/32768; y=(x-x.mean())/np.sqrt(x.var()+1e-7)
    o=s.run(None,{'input_values':y[None]})[0][0]; te=(np.arange(len(o))*320+200)/16000
    out[d['name']]=np.stack([np.interp(d['t'],te,o[:,c]) for c in range(768)],1).astype(np.float16)[None,None].repeat(4,1)
pickle.dump(out,open(f'/tmp/hf/{m}q_{S}.pkl','wb')); print(m,S,len(out),flush=True)
