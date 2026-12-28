# frame-wise dominance / window models; argv: variant name
import sys,numpy as np,jax,jax.numpy as jnp,optax,pickle,time
from data import *
import os
D=load(); MODE=os.environ.get('MODE','stress')
if MODE!='stress':
    for d in D:
        q=[]
        for p in d['ph']:
            if MODE=='split' and p[0] in('AY','AW','OY','EY','OW'):
                m=(p[1]+p[2])/2; q+=[(p[0]+'a',p[1],m,0,p[4]),(p[0]+'b',m,p[2],0,p[4])]
            else: q.append((p[0],p[1],p[2],0,p[4]))
        d['ph']=q
tr,te,tk=split(D)
if os.environ.get('ALL'): tr=D

P=['SIL']+sorted({p[0] for d in D for p in d['ph']}-{'SIL'}); V=[p for p in P if p[0] in 'AEIOU']
T=[(p,s) for p in P for s in((0,1) if p in V and MODE=='stress' else (0,))]; tid={t:i for i,t in enumerate(T)}
spk=sorted({d['S'] for d in tr}); sid={s:i for i,s in enumerate(spk)}; K=9
def pack(Ds):
    tok=[];s=[];e=[];t=[];Y=[];S=[];sen=[]
    for b,d in enumerate(Ds):
        ph=d['ph']; # merge consecutive silences
        q=[]
        for p in ph:
            if p[0]=='SIL' and q and q[-1][0]=='SIL': q[-1]=('SIL',q[-1][1],p[2],0,'')
            else: q.append(tuple(p))
        if q[0][0]!='SIL': q=[('SIL',-.3,q[0][1],0,'')]+q
        if q[-1][0]!='SIL': q.append(('SIL',q[-1][2],q[-1][2]+.3,0,''))
        c=np.array([(p[1]+p[2])/2 for p in q]); a,z=q[1][1],q[-2][2]
        q=[('SIL',-9,-9,0,'')]*K+q+[('SIL',99,99,0,'')]*K
        A=np.array([p[1] for p in q]);Z=np.array([p[2] for p in q]);I=np.array([tid[(p[0],p[3])] for p in q])
        for f,x in enumerate(d['t']):
            if x<a-.15 or x>z+.15: continue
            i=int(np.searchsorted(Z,x)); r=slice(i-K//2,i+K//2+1)
            tok.append(I[r]);s.append(A[r]);e.append(Z[r]);t.append(x);Y.append(d['ch'][f]);S.append(sid.get(d['S'],-1));sen.append(b)
    return dict(tok=np.array(tok),s=np.array(s,np.float32),e=np.array(e,np.float32),t=np.array(t,np.float32),Y=np.array(Y,np.float32),S=np.array(S),sen=np.array(sen))
def dom(p,X,POW=1.5):
    tok=X['tok'];s,e,t=X['s'],X['e'],X['t'][:,None]
    c=(s+e)/2; h=(e-s)/2*jax.nn.sigmoid(p['h'])
    if GL: p={**p,'l':p['l'].mean(0)*jnp.ones_like(p['l']),'r':p['r'].mean(0)*jnp.ones_like(p['r']),'off':p['off'].mean(0)*jnp.ones_like(p['off'])}
    o=p['off'][tok]; dt=t[...,None]-c[...,None]-o
    L=jnp.maximum(1e-6,-dt-h[...,None])/jnp.exp(p['l'][tok]); R=jnp.maximum(1e-6,dt-h[...,None])/jnp.exp(p['r'][tok])
    w=jax.nn.softmax(p['a'][tok]-L**POW-R**POW,axis=1)
    return (w*p['T'][tok]*10).sum(1)
def initp():
    n=len(T); return dict(T=jnp.asarray(TM/10),a=jnp.zeros((n,6)),l=jnp.full((n,6),np.log(.07)),r=jnp.full((n,6),np.log(.07)),off=jnp.zeros((n,6)),h=jnp.zeros(()),g=jnp.zeros((len(spk),6)),o=jnp.zeros((len(spk),6)))
GL=False
def reg(p): return .05*(p['g']**2).mean()+.02*(p['o']**2).mean()+3e-3*(p['a']**2).sum(1).mean()+3e-2*((p['l']-np.log(.07))**2+(p['r']-np.log(.07))**2).sum(1).mean()+20*(p['off']**2).sum(1).mean()+1e-1*((p['T']-TM/10)**2).sum(1).mean()
def spkr(p,y,S):
    g=.6*jnp.tanh(p['g']); return y*jnp.exp(g-g.mean(0))[S]+(p['o']-p['o'].mean(0))[S]
def train(init,pred,reg,X,steps=1500,lr=.03,bs=6000):
    opt=optax.adam(optax.cosine_decay_schedule(lr,steps)); st=opt.init(init); p=init
    XJ={k:jnp.asarray(v) for k,v in X.items() if k!='sen'}; n=len(X['t']); rng=np.random.default_rng(0)
    def lf(p,B): return ((spkr(p,pred(p,B),B['S'])-B['Y'])**2).mean(0).sum()+reg(p)
    @jax.jit
    def step(p,st,i):
        B={k:v[i] for k,v in XJ.items()}; l,g=jax.value_and_grad(lf)(p,B); u,st=opt.update(g,st); return optax.apply_updates(p,u),st,l
    for i in range(steps): p,st,l=step(p,st,jnp.asarray(rng.integers(0,n,bs)))
    return p,float(l)
def evalp(yh,X):
    Y=X['Y']; yh=np.asarray(yh); a=np.c_[yh,yh[:,0]+yh[:,1]]; y=np.c_[Y,Y[:,0]+Y[:,1]]; rm=[];co=[]
    for b in np.unique(X['sen']):
        k=X['sen']==b; rm.append(((a[k]-y[k])**2).mean(0)); co.append([np.corrcoef(a[k,c],y[k,c])[0,1] for c in range(7)])
    return np.sqrt(np.mean(rm,0)),np.mean(co,0)
def rep(n,yh,X):
    r,c=evalp(yh,X); print(n.ljust(40),'RMSE',r.round(2),'mean %.2f'%r.mean(),'| corr',c.round(2),'mean %.3f'%c.mean(),flush=True)
def meanT():
    acc=[[] for _ in T]
    for d in tr:
        for p in d['ph']:
            m=(p[1]+p[2])/2
            if m<=d['t'][-1]: acc[tid[(p[0],p[3])]].append([np.interp(m,d['t'],d['ch'][:,c]) for c in range(6)])
    return np.array([np.mean(a,0) for a in acc],np.float32)
TM=meanT()
# MLP on window: one-hot phones + relative times
def feats(X):
    n=len(T); oh=np.eye(n,dtype=np.float32)[X['tok']].reshape(len(X['t']),-1); r=np.clip(np.c_[X['s']-X['t'][:,None],X['e']-X['t'][:,None]],-.6,.6)*5
    return np.c_[oh,r]
def mlp(p,X): 
    h=jnp.tanh(X['F']@p['W1']+p['b1']); h=jnp.tanh(h@p['W2']+p['b2']); return h@p['W3']+p['b3']
if __name__=='__main__':
    v=sys.argv[1]; A,Te,Tk=pack(tr),pack(te),pack(tk); t0=time.time()
    if v=='mlp':
        for X in(A,Te,Tk): X['F']=feats(X)
        r=np.random.default_rng(0); d=A['F'].shape[1]; H=64; q=lambda a,b: jnp.asarray(r.normal(size=(a,b))/np.sqrt(a),jnp.float32)
        i=dict(W1=q(d,H)*.5,b1=jnp.zeros(H),W2=q(H,H),b2=jnp.zeros(H),W3=q(H,6),b3=jnp.zeros(6),g=jnp.zeros((len(spk),6)),o=jnp.zeros((len(spk),6)))
        p,l=train(i,mlp,lambda p:3e-3*((p['W1']**2).sum()+(p['W2']**2).sum()),A,1500,.003,2000); f=mlp
    else:
        POW={'dom1':1.,'dom15':1.5,'dom2':2.,'glob':1.5,'glob1':1.}[v]; GL=v.startswith('glob'); f=lambda p,X:dom(p,X,POW); p,l=train(initp(),f,reg,A,1200)
    pickle.dump((T,{k:np.asarray(x) for k,x in p.items()}),open(f'{v}-{MODE}'+os.environ.get('ALL','')+'.pkl','wb'))
    print(v,MODE,'frames',len(A['t']),'loss %.2f'%l,'%.0fs'%(time.time()-t0))
    rep(v+' new sentence+new speaker',f(p,Te),Te); rep(v+' new sentence known speaker',f(p,Tk),Tk)
