# Excerpts (3 sounds either side) around every recorded vowel between two of P, B, M, for bench/between-closures.ts: python3 between.py > /tmp/mf/between.json
import glob,pickle,json,numpy as np
out=[]
for f in sorted(glob.glob('f_*.pkl')):
    d=pickle.load(open(f,'rb'))
    for s in d['sent']:
        p=s['ph'];g=s['ch'][:,0];t=s['t']
        for i in range(1,len(p)-1):
            if p[i][0][0] in 'AEIOU' and p[i-1][0] in 'PBM' and p[i+1][0] in 'PBM':
                a,b=max(0,i-4),min(len(p),i+5); q=[x for x in p[a:b]]
                cut=lambda x,m,f:(lambda k:float(f(g[k])) if k.any() else None)((t>=x[1]-m)&(t<=x[2]+m))
                k=(t>=p[i-1][1])&(t<=p[i+1][2]); v=np.abs(np.diff(g[k])/np.diff(t[k])).max() if k.sum()>2 else None
                out.append(dict(speaker=d['S'],vowel=i-a,phones=[[('SIL' if x[0] in('SIL','SPN','NSN') else x[0]),x[1],x[2]] for x in q],scale=49/d['width'],peak=cut(p[i],.02,np.max),shutBefore=cut(p[i-1],.02,np.min),shutAfter=cut(p[i+1],.02,np.min),speed=None if v is None else float(v)))
print(json.dumps(out))
