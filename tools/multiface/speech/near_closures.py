# Every recorded P, B, M with 4 sounds either side and the lip opening over time, for bench/closure-reach.ts: python3 near_closures.py > /tmp/mf/near.json
import glob,pickle,json,numpy as np
out=[]
for f in sorted(glob.glob('f_*.pkl')):
    d=pickle.load(open(f,'rb'))
    for si,s in enumerate(d['sent']):
        p=s['ph'];g=s['ch'][:,0];t=s['t']
        for i in range(1,len(p)-1):
            if p[i][0] not in('P','B','M'): continue
            a,b=max(0,i-4),min(len(p),i+5); k=(t>=p[i][1]-.14)&(t<=p[i][2]+.16)
            if k.sum()<5: continue
            out.append(dict(speaker=d['S'],name=s['name'],i=i-a,word=p[i][3],phones=[[('SIL' if x[0] in('SIL','SPN','NSN') else x[0]),round(x[1],3),round(x[2],3)] for x in p[a:b]],scale=49/d['width'],t=[round(float(x),4) for x in t[k]],gap=[round(float(x),2) for x in g[k]]))
print(json.dumps(out))
