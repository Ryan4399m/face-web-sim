# Recorded peak lip opening (mm above the speaker's neutral face) of a vowel by its neighbours (decision log 52): python3 closures.py, after align.py
import glob,pickle,re,numpy as np
LIP=re.compile('^[PBM]$'); DI={'AY','AW','OY','EY','OW'}
rows=[]
for f in sorted(glob.glob('f_*.pkl')):
    d=pickle.load(open(f,'rb'))
    for s in d['sent']:
        p=s['ph']; g=s['ch'][:,0]; t=s['t']
        for i in range(1,len(p)-1):
            if p[i][0][0] not in 'AEIOU': continue
            a,b=LIP.match(p[i-1][0]),LIP.match(p[i+1][0])
            m=(t>=p[i][1]-.01)&(t<=p[i][2]+.03)
            if not m.any(): continue
            c=lambda q:(lambda k:g[k].min() if k.any() else np.nan)((t>=q[1]-.02)&(t<=q[2]+.02))
            rows.append(((('both' if b else 'before') if a else 'after' if b else 'none'),p[i][0],p[i][2]-p[i][1],g[m].max(),d['S'],p[i][3],c(p[i-1]),c(p[i+1])))
def show(n,R):
    x=np.array([r[3] for r in R]); 
    if len(x): print(f"{n:28s} n {len(x):4d} opening median {np.median(x):.1f} (quartiles {np.quantile(x,.25):.1f} / {np.quantile(x,.75):.1f}), vowel {np.median([r[2] for r in R])*1e3:.0f} ms")
for k in('none','before','after','both'):
    R=[r for r in rows if r[0]==k]; show('lips closed: '+k,R)
    show('   AH',[r for r in R if r[1]=='AH']); show('   not rounded, not diphthong',[r for r in R if r[1] not in DI|{'UW','UH','AO','ER'}])
B=[r for r in rows if r[0]=='both']
for v in sorted({r[1] for r in B}): show('both '+v,[r for r in B if r[1]==v])
for lo,hi in((0,.06),(.06,.09),(.09,.13),(.13,1)): show(f'both {lo}-{hi} s',[r for r in B if lo<=r[2]<hi])
print('speakers',len({r[4] for r in B}),'words',sorted({r[5] for r in B})); print('gap at closure before/after',np.round(np.nanmedian([[r[6],r[7]] for r in B],0),2))
