# Fitted parameters (glob-split1.pkl, all sentences) and measured durations -> speech_fit.json (= bench/results/speech-fit.json)
# HELDOUT=1: glob-split.pkl, fitted without the test sentences and test speakers, durations from the same training part -> speech_fit_heldout.json
import pickle,numpy as np,json,collections,os
HO=bool(os.environ.get('HELDOUT'))
from data import *
T,p=pickle.load(open('glob-split.pkl' if HO else 'glob-split1.pkl','rb')); D=split(load())[0] if HO else load(); W=np.mean(list({d['S']:d['W'] for d in D}.values()))
def fin(ph,j): return any(r[0]=='SIL' for r in ph[j+1:j+3])
G=collections.defaultdict(list)
for d in D:
    ph=d['ph']
    for j,q in enumerate(ph):
        if q[0]!='SIL' and not fin(ph,j): G[(q[0],q[3])].append(q[2]-q[1])
names=sorted({k[0] for k in G}); base={k:np.exp(np.mean(np.log(x))) for k,x in G.items()}; R=[[],[]]
for d in D:
    ph=d['ph']
    for j,q in enumerate(ph):
        if q[0]!='SIL' and fin(ph,j): R[q[0][0] in 'AEIOU'].append(np.log((q[2]-q[1])/base[(q[0],q[3])]))
a=p['a']-p['a'].mean(0); r3=lambda x:[round(float(q),4) for q in x]
out=dict(width=round(float(W),1),final=[round(float(np.exp(np.mean(r))),2) for r in R],reach=dict(before=r3(np.exp(p['l'].mean(0))),after=r3(np.exp(p['r'].mean(0))),shift=r3(p['off'].mean(0)),flat=round(float(1/(1+np.exp(-p['h']))),3)),
 sounds={t[0]:dict(mm=[round(float(x),1) for x in p['T'][i]*10],k=[round(float(x),1) for x in a[i]]) for i,t in enumerate(T)},
 ms={n:[round(1e3*base.get((n,s),base.get((n,0),0))) for s in((0,1) if n[0] in 'AEIOU' else (0,))] for n in names})
json.dump(out,open('speech_fit_heldout.json' if HO else 'speech_fit.json','w')); print(out['width'],out['final'],out['reach'],out['ms'],{k:len(v) for k,v in G.items() if len(v)<60})
for k,v in out['sounds'].items(): print(k,v)
