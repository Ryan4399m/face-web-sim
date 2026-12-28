from fit import *  # run with MODE=stress

from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
A,Te,Tk=pack(tr),pack(te),pack(tk)
from models_map import CUR,MAP
def table(X,tab,sig=.025):
    out=np.zeros_like(X['Y'])
    for b in np.unique(X['sen']):
        k=np.where(X['sen']==b)[0]; ks={}
        for i in k:
            for a,s,e in zip(X['tok'][i],X['s'][i],X['e'][i]):
                if -5<s<90 and tab(a) is not None: ks[(s+e)/2]=tab(a)
        x=np.array(sorted(ks)); y=np.array([ks[q] for q in x]); g=np.arange(x[0],x[-1],.005); f=gaussian_filter1d(PchipInterpolator(x,y)(g),sig/.005,axis=0)
        for c in range(6): out[k,c]=np.interp(X['t'][k],g,f[:,c])
    return out
cur=lambda i: CUR[MAP[T[i][0]]] if MAP[T[i][0]] else None
for n,X in(('new speaker',Te),('known speaker',Tk)):
    print('==',n); rep('still face (average)',np.broadcast_to(A['Y'].mean(0),X['Y'].shape)+1e-6*np.random.rand(*X['Y'].shape),X)
    rep('today: table+motion, right phones+timing',table(X,cur),X); rep('today x0.45',.45*table(X,cur),X); rep('measured poses, today motion',table(X,lambda i:TM[i]),X)
    rep('measured, unstressed merged,no smoothing',table(X,lambda i:TM[i],.001),X)
# human ceiling: another real speaker, same sentence, warped phone by phone
def warp(d,o):
    a=[p for p in d['ph'] if p[0]!='SIL'];b=[p for p in o['ph'] if p[0]!='SIL']
    if [p[4] for p in a]!=[p[4] for p in b] or [p[0] for p in a]!=[p[0] for p in b]: return None
    x=[a[0][1]-.15]+[q for p in a for q in(p[1],p[2])]+[a[-1][2]+.15]; y=[b[0][1]-.15]+[q for p in b for q in(p[1],p[2])]+[b[-1][2]+.15]
    x=np.maximum.accumulate(np.array(x)+1e-5*np.arange(len(x)))
    k=(d['t']>x[0])&(d['t']<x[-1]); tt=np.interp(d['t'][k],x,y); return d['ch'][k],np.stack([np.interp(tt,o['t'],o['ch'][:,c]) for c in range(6)],1)
import itertools
R=[];C=[]
by={}
for d in te+tk: by.setdefault(d['name'],[]).append(d)
for n,l in by.items():
    for d,o in itertools.permutations(l,2):
        w=warp(d,o)
        if w is None: continue
        y,a=[np.c_[q,q[:,0]+q[:,1]] for q in w]; R.append(((a-y)**2).mean(0)); C.append([np.corrcoef(a[:,c],y[:,c])[0,1] for c in range(7)])
print('another real speaker, same phones, warped:',len(R),'RMSE',np.sqrt(np.mean(R,0)).round(2),'mean %.2f'%np.sqrt(np.mean(R,0)).mean(),'corr',np.mean(C,0).round(2),'mean %.3f'%np.mean(C))
# durations
dur=lambda Ds:[(p[0],p[3],p[2]-p[1],j) for d in Ds for q in[[p for p in d['ph'] if p[0]!='SIL']] for j,p in enumerate(q)]
def rows(Ds):
    o=[]
    for d in Ds:
        ph=d['ph']
        for j,p in enumerate(ph):
            if p[0]=='SIL': continue
            fin=any(q[0]=='SIL' for q in ph[j+1:j+3]); v=p[0] in V
            o.append((p[0],p[3],fin,p[2]-p[1]))
    return o
a,b=rows(tr),rows(te+tk); import collections
G=collections.defaultdict(list); 
for p,s,f,x in a: G[(p,s,f)].append(x); G[(p,s)].append(x)
pr=[np.exp(np.mean(np.log(G[(p,s,f)]))) if len(G[(p,s,f)])>15 else np.exp(np.mean(np.log(G[(p,s)]))) for p,s,f,x in b]; y=np.array([x for *_,x in b]); old=np.array([.16 if p in V else .09 for p,*_ in b])
for n,q in(('today 160/90',old),('measured table',np.array(pr))): print(n,'MAE ms %.0f'%(1e3*abs(q-y).mean()),'corr log %.2f'%np.corrcoef(np.log(q),np.log(y))[0,1],'median ratio %.2f'%np.median(q/y))
fr=[np.mean([np.log(x) for p,s,f,x in a if f and (p in V)==v])-np.mean([np.log(x) for p,s,f,x in a if not f and (p in V)==v]) for v in(True,False)]; print('phrase-final lengthening vowels, consonants x',np.exp(fr).round(2))
