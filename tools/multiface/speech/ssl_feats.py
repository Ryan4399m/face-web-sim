# pretrained speech model layers per aligned sentence at the video frame times. argv: model speaker. Copies played at 0.88 / 1.14 speed stand in for other voices.
import sys,pickle,subprocess,numpy as np,onnx,onnxruntime as ort,os
from scipy.signal import resample
m,S=sys.argv[1:3]; R='/tmp/mf/sp'; LAY=(3,6,9); f=f'/tmp/hf/{m}_l.onnx'
if S=='prep':
    g=onnx.load(f'/tmp/hf/{m}.onnx')
    for l in LAY: g.graph.output.append(onnx.helper.make_tensor_value_info(f'/encoder/layers.{l}/final_layer_norm/Add_1_output_0',onnx.TensorProto.FLOAT,None))
    onnx.save(g,f); sys.exit()
so=ort.SessionOptions(); so.intra_op_num_threads=1; s=ort.InferenceSession(f,so); names=[f'/encoder/layers.{l}/final_layer_norm/Add_1_output_0' for l in LAY]+['last_hidden_state']; out={}
for d in pickle.load(open(f'{R}/f_{S}.pkl','rb'))['sent']:
    p=subprocess.run(['ffmpeg','-v','error','-i',f"{R}/d/{S}/audio/SEN_{d['name']}.wav",'-af','pan=mono|c0=c0','-ar','16000','-f','s16le','-'],stdout=subprocess.PIPE,check=True).stdout
    x=np.frombuffer(p,np.int16).astype(np.float32)/32768; t=d['t']; q=[]
    for v in(1.,.88,1.14):
        y=x if v==1 else resample(x,int(len(x)/v)).astype(np.float32); y=(y-y.mean())/(y.std()+1e-6)
        o=s.run(names,{'input_values':y[None]}); n=o[0].shape[1]; te=(np.arange(n)*320+200)/16000*v
        q.append(np.stack([np.stack([np.interp(t,te,e[0][:,c]) for c in range(768)],1) for e in o]))
    out[d['name']]=np.array(q,np.float16) # copy, layer, frame, 768
pickle.dump(out,open(f'/tmp/hf/{m}_{S}.pkl','wb')); print(m,S,len(out),flush=True)
