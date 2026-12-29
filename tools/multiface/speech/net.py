# sequence nets on the same split as fit.py. argv: comma list of input sets, e.g. ph | mel | emb | ph+emb ; env: SEEDS, FRAC (share of training sentences), VAL=1 (tune on inner split), H, DROP, VEL, WD, STEPS, RES=1 (add to the blending model)
import sys,os,pickle,numpy as np,time
os.environ.setdefault('MODE','split'); sys.path.insert(0,'/tmp/mf/sp'); cwd=os.getcwd(); os.chdir('/tmp/mf/sp'); av=sys.argv; sys.argv=['x','glob']
import fit; from fit import *; os.chdir(cwd); sys.argv=av
E=os.environ.get; SEEDS=int(E('SEEDS',3)); FR=float(E('FRAC',1)); H=int(E('H',96)); DROP=float(E('DROP',.3)); VEL=float(E('VEL',1)); WD=float(E('WD',3e-3)); ST=int(E('STEPS',700)); LR=float(E('LR',3e-3)); COR=float(E('COR',0))
A={}
for s in {d['S'] for d in D}: 
    if os.path.exists(f'a_{s}.pkl'): A[s]=pickle.load(open(f'a_{s}.pkl','rb'))
if E('VAL'):
    n=sorted({d['name'] for d in tr}); vs=set(n[1::5]); vp={'5067077','002539136'}
    te=[d for d in tr if d['name'] in vs and d['S'] in vp]; tk=[d for d in tr if d['name'] in vs and d['S'] not in vp]; tr=[d for d in tr if d['name'] not in vs and d['S'] not in vp]
if E('FOLD'):
    n=sorted({d['name'] for d in D}); vs=set(n[2::5]); sp=sorted({d['S'] for d in D}); vp=set(sp[int(E('FOLD'))::4])
    te=[d for d in D if d['name'] in vs and d['S'] in vp]; tk=[d for d in D if d['name'] in vs and d['S'] not in vp]; tr=[d for d in D if d['name'] not in vs and d['S'] not in vp]
if E('ALLDATA'): tr=D
if FR<1:
    r=np.random.default_rng(int(E('FSEED',0))); tr=[tr[i] for i in r.permutation(len(tr))[:int(len(tr)*FR)]]
if E('NSPK'): k=sorted({d['S'] for d in tr})[:int(E('NSPK'))]; tr=[d for d in tr if d['S'] in k]
spk=sorted({d['S'] for d in tr}); sid={s:i for i,s in enumerate(spk)}
PH=sorted({p[0] for d in D for p in d['ph']}); pid={p:i for i,p in enumerate(PH)}
SSL={}; LI={'3':0,'6':1,'9':2,'12':3}
import re
def ssl(d,k):
    m,l=re.match(r'([a-z]+?)(\d+)$',k).groups(); key=(m,d['S'])
    if (key,l) not in SSL:
        z=pickle.load(open(f'/tmp/hf/{m}_{d["S"]}.pkl','rb')); SSL[(key,l)]={n:v[:,LI[l]].astype(np.float32) for n,v in z.items()}
    return SSL[(key,l)][d['name']]
PCA={}
def pca(k):
    if k not in PCA:
        X=np.concatenate([ssl(d,k)[c][mask(d)] for d in tr for c in range(1 if E("NOCOPY") else 3)]); mu=X.mean(0); X=X-mu; w,V_=np.linalg.eigh(X.T@X/len(X)); PCA[k]=(mu,V_[:,::-1][:,:int(E('NPC',64))])
    return PCA[k]
COPY=[0]
def phf(d):
    t=d['t']; o=np.zeros((len(t),len(PH)+2),np.float32); hw=1/60
    for p in d['ph']:
        ov=np.clip(np.minimum(t+hw,p[2])-np.maximum(t-hw,p[1]),0,None)/(2*hw); o[:,pid[p[0]]]+=ov
        if p[2]>p[1]: k=(t>=p[1])&(t<p[2]); o[k,-1]=(t[k]-p[1])/(p[2]-p[1]); o[k,-2]=min(.3,p[2]-p[1])*5
    return o
def x_of(d,kinds):
    q=[]
    for k in kinds.split('+'):
        
        if k=='ph': q.append(phf(d))
        elif re.match('(hubertq|wavlmq|hubert|wavlm)',k):
            mu,B=pca(k); q.append((ssl(d,k)[COPY[0]]-mu)@B)
        elif k=='loud':
            z=A[d['S']][d['name']]['mel'].reshape(len(d['t']),3,80); q.append(np.stack([z[...,a:b].mean(-1) for a,b in((0,20),(20,45),(45,80))],-1).reshape(len(z),-1))
        else: q.append(A[d['S']][d['name']][k])
    return np.concatenate(q,1)
def mask(d):
    q=[p for p in d['ph'] if p[0]!='SIL']; return (d['t']>=q[0][1]-.15)&(d['t']<=q[-1][2]+.15)
def batch(Ds,kinds,T=None):
    X=[x_of(d,kinds) for d in Ds]; T=T or max(map(len,X)); B=len(Ds)
    x=np.zeros((B,T,X[0].shape[1]),np.float32); y=np.zeros((B,T,6),np.float32); m=np.zeros((B,T),np.float32)
    for i,d in enumerate(Ds): n=min(T,len(X[i])); x[i,:n]=X[i][:n]; y[i,:n]=d['ch'][:n]; m[i,:n]=1 if E('FULL') else mask(d)[:n]
    return x,y,m
def conv(x,w,b,dil=1): return jax.lax.conv_general_dilated(x,w,(1,),'SAME',rhs_dilation=(dil,),dimension_numbers=('NWC','WIO','NWC'))+b
def init(r,di):
    q=lambda *s: jnp.asarray(r.normal(size=s)/np.sqrt(np.prod(s[:-1])),jnp.float32)
    return dict(W0=q(1,di,H),b0=jnp.zeros(H),C=[(q(5,H,H),jnp.zeros(H)) for _ in range(3)],Wo=q(1,H,6)*.3,bo=jnp.zeros(6),g=jnp.zeros((len(spk),6)),o=jnp.zeros((len(spk),6)))
def fwd(p,x,key=None):
    dr=lambda h,k:h if key is None else h*jax.random.bernoulli(jax.random.fold_in(key,k),1-DROP,(h.shape[0],1,h.shape[2]))/(1-DROP)
    h=dr(jax.nn.gelu(conv(x,p['W0'],p['b0'])),0)
    for i,(w,b) in enumerate(p['C']): h=h+dr(jax.nn.gelu(conv(h,w,b,[1,2,2][i])),i+1)
    return conv(h,p['Wo'],p['bo'])*3
AUG=float(E('AUG',0))
def aug(x,r,c0):
    B=x.shape[0]; z=x[...,c0:c0+240].reshape(B,-1,3,80).copy(); f=np.arange(80)
    for i in range(B):
        w=np.clip(f*np.exp(r.normal()*.12*AUG)+r.normal()*3*AUG,0,78.999); j=w.astype(int); a=(w-j).astype(np.float32); z[i]=z[i][...,j]*(1-a)+z[i][...,j+1]*a
        z[i]=(z[i]+(r.normal()*.3+r.normal()*.4*(f/40-1))*AUG)*np.float32(np.exp(r.normal()*.15*AUG)); u=r.integers(0,70); z[i][...,u:u+r.integers(0,1+int(14*AUG))]=0
    x=x.copy(); x[...,c0:c0+240]=z.reshape(B,-1,240)
    if E('PDROP') and c0: x[...,c0:]*=(r.random((B,1,1))>float(E('PDROP')))
    return x
NETS=[]
def trainnet(kinds,seed):
    x,y,m=batch(tr,kinds); w=m>0; XC=[x]
    if re.search('hubert|wavlm',kinds) and not E('NOCOPY'):
        for c in(1,2): COPY[0]=c; XC.append(batch(tr,kinds)[0])
        COPY[0]=0
    mu=x[w].mean(0); sd=x[w].std(0)+.1 if 'ph'!=kinds else np.ones(x.shape[2],np.float32); mu=mu if 'ph'!=kinds else 0*mu
    XC=np.stack([(q-mu)/sd*m[...,None] for q in XC]); x=XC[0]; r=np.random.default_rng(seed); p=init(r,x.shape[2]); S=np.array([sid[d['S']] for d in tr]); T0=96
    opt=optax.chain(optax.clip_by_global_norm(5.),optax.adamw(optax.cosine_decay_schedule(LR,ST),weight_decay=WD*10)); st=opt.init(p)
    def lf(p,x,y,m,S,k):
        h=fwd(p,x,k); g=.6*jnp.tanh(p['g']); h=h*jnp.exp(g-g.mean(0))[S][:,None]+(p['o']-p['o'].mean(0))[S][:,None]
        M=m[...,None]; e=(h-y)*M; l=(e**2).sum()/M.sum(); m2=(m[:,1:]*m[:,:-1])[...,None]
        l+=VEL*((((h[:,1:]-h[:,:-1])-(y[:,1:]-y[:,:-1]))*m2)**2).sum()/m2.sum()
        if COR:
            c=lambda a:(a-(a*M).sum(1,keepdims=True)/(M.sum(1,keepdims=True)+1e-3))*M
            a,b=c(h),c(y); l+=COR*(1-(a*b).sum(1)/jnp.sqrt((a**2).sum(1)*(b**2).sum(1)+1e-2)).mean()
        return l+.3*(p['g']**2).mean()+.1*(p['o']**2).mean()
    @jax.jit
    def step(p,st,x,y,m,S,k):
        l,g=jax.value_and_grad(lf)(p,x,y,m,S,k); u,st=opt.update(g,st,p); return optax.apply_updates(p,u),st,l
    key=jax.random.PRNGKey(seed); n=len(tr); L=np.array([m[i].nonzero()[0].max() for i in range(n)])
    for i in range(ST):
        b=r.integers(0,n,32); s=np.array([r.integers(0,max(1,L[j]-T0//2)) for j in b]); ix=np.minimum(s[:,None]+np.arange(T0),x.shape[1]-1)
        xb=XC[(r.integers(0,len(XC),len(b))[:,None],b[:,None],ix)]
        if AUG and 'mel' in kinds: xb=aug(xb,r,x.shape[2]-240)
        p,st,l=step(p,st,xb,y[b[:,None],ix],m[b[:,None],ix]*(s[:,None]+np.arange(T0)<x.shape[1]),S[b],jax.random.fold_in(key,i))
    NETS.append((jax.tree.map(np.asarray,p),np.asarray(mu,np.float32)*np.ones(x.shape[2],np.float32),np.asarray(sd,np.float32)*np.ones(x.shape[2],np.float32)))
    return lambda Ds:(lambda q:np.asarray(fwd(p,(q[0]-mu)/sd*q[2][...,None])))(batch(Ds,kinds))
def score(name,P,Ds,boot=None):
    rm=[];co=[];dip=[];amp=[]
    for q,d in zip(P,Ds):
        k=mask(d); a=q[:len(k)][k]; y=d['ch'][k]; a=np.c_[a,a[:,0]+a[:,1]]; y=np.c_[y,y[:,0]+y[:,1]]
        rm.append(((a-y)**2).mean(0)); co.append([np.corrcoef(a[:,c],y[:,c])[0,1] if a[:,c].std()>1e-6 else 0 for c in range(7)]); amp.append(a[:,6].std()/y[:,6].std())
        t=d['t'][k]
        for p in d['ph']:
            if p[0] in 'PBM':
                i=(t>=p[1]-.04)&(t<=p[2]+.04); j=(t>=p[1]-.15)&(t<=p[2]+.15)
                if i.sum()>1 and j.sum()>4: 
                    f=lambda v:v[j].max()-v[i].min()
                    if f(y[:,6])>2: dip.append(f(a[:,6])/f(y[:,6]))
    rm=np.array(rm);co=np.array(co); r=np.sqrt(rm.mean(0)); dip=np.array(dip)
    print(f"{name:34s} n={len(Ds)} err {r.mean():.2f} open {r[6]:.2f} | corr {co.mean():.3f} open {co[:,6].mean():.3f} width {co[:,2].mean():.3f} | size {np.median(amp):.2f} | PBM dip {np.median(dip):.2f} of real, weak(<half) {np.mean(dip<.5)*100:.0f}%",flush=True)
    return co.mean(1)
def blend():
    a=fit.pack(tr); fit.GL=True; f=lambda p,X:dom(p,X,1.5); fit.spk=spk; fit.sid=sid; a=fit.pack(tr)
    p,_=train(initp(),f,reg,a,1200)
    def g(Ds):
        X=fit.pack(Ds); h=np.asarray(f(p,X)); o=[]
        for b,d in enumerate(Ds):
            z=np.zeros((len(d['t']),6),np.float32); k=X['sen']==b; z[np.searchsorted(d['t'].astype(np.float32),X['t'][k])]=h[k]; o.append(z)
        return o
    return g
def durtab():
    import collections; G=collections.defaultdict(list)
    for d in tr:
        ph=d['ph']
        for j,p in enumerate(ph):
            if p[0]!='SIL': f=any(q[0]=='SIL' for q in ph[j+1:j+3]); G[(p[0],f)].append(p[2]-p[1]); G[p[0]].append(p[2]-p[1])
    return lambda n,f: np.exp(np.mean(np.log(G[(n,f)] if len(G[(n,f)])>15 else G[n])))
def retime(Ds):
    tab=durtab(); out=[]
    for d in Ds:
        q=[p for p in d['ph'] if p[0]!='SIL']; w=np.array([tab(p[0],i>=len(q)-2) for i,p in enumerate(q)]); a,z=q[0][1],q[-1][2]; c=a+np.r_[0,np.cumsum(w)]/w.sum()*(z-a)
        out.append({**d,'ph':[('SIL',a-.3,a,0,'')]+[(p[0],c[i],c[i+1],p[3],p[4]) for i,p in enumerate(q)]+[('SIL',z,z+.3,0,'')]})
    return out
if __name__=='__main__':
    t0=time.time(); R={}; print('train',len(tr),'speakers',len(spk),'new-spk',len(te),'known-spk',len(tk))
    for kinds in sys.argv[1].split(','):
        if kinds=='blend':
            g=blend(); pr=[g(te),g(tk)]
            if E('TEXT'): score('blend, guessed timing / new',g(retime(te)),te); score('blend, guessed timing / known',g(retime(tk)),tk)
        else:
            fs=[trainnet(kinds,s) for s in range(SEEDS)]; pr=[np.mean([f(q) for f in fs],0) for q in(te,tk)]
            if E('TEXT') and kinds=='ph':
                for n,q in(('new',te),('known',tk)): score('ph, guessed timing / '+n,np.mean([f(retime(q)) for f in fs],0),q)
        R[kinds]=[score(kinds+' / new speaker',pr[0],te),score(kinds+' / known speaker',pr[1],tk)]; pickle.dump(pr,open(f"p_{kinds}{E('TAG','')}.pkl",'wb'))
    b=next(iter(R)); r=np.random.default_rng(0)
    for k in R:
        if k!=b:
            for i,n in enumerate(('new','known')):
                d=R[k][i]-R[b][i]; q=[d[r.integers(0,len(d),len(d))].mean() for _ in range(4000)]; print(f'{k} minus {b}, {n} speaker: corr {d.mean():+.3f} [{np.quantile(q,.025):+.3f},{np.quantile(q,.975):+.3f}]')
    print('%.0fs'%(time.time()-t0))

    if E('EXPORT'):
        # float16 file: uint32 header length, JSON header, then all arrays in header order
        import json,struct
        mu0,B=PCA[sys.argv[1]]; arr=[('pcaMean',mu0),('pca',B)]
        for i,(p,mu,sd) in enumerate(NETS):
            g=.6*np.tanh(p['g'])
            arr+=[(f'{i}.mu',mu),(f'{i}.sd',sd),(f'{i}.w0',p['W0'][0]),(f'{i}.b0',p['b0'])]+[q for j,(w,b) in enumerate(p['C']) for q in((f'{i}.w{j+1}',w),(f'{i}.b{j+1}',b))]+[(f'{i}.wo',p['Wo'][0]),(f'{i}.bo',p['bo'])]
        h=json.dumps(dict(seeds=len(NETS),width=float(np.mean([d['W'] for d in {d['S']:d for d in D}.values()])),fps=30,dilations=[1,2,2],arrays=[[n,list(a.shape)] for n,a in arr])).encode(); h+=b' '*(-len(h)%4)
        open(E('EXPORT'),'wb').write(struct.pack('<I',len(h))+h+b''.join(np.asarray(a,'<f2').tobytes() for _,a in arr)); print('exported',os.path.getsize(E('EXPORT')),'max',max(abs(a).max() for _,a in arr))
