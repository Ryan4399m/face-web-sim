import numpy as np
D='/tmp/mf/data/m--20180227--0000--6795937--GHS/'
def obj(p):
    return np.array([l.split()[1:4] for l in open(p) if l.startswith('v ')],float)
def cams(krt=D+'KRT'):
    L=open(krt).read().split('\n'); out={}; i=0
    while i<len(L):
        if not L[i].strip(): i+=1; continue
        name=L[i].strip(); K=np.array([l.split() for l in L[i+1:i+4]],float); E=np.array([l.split() for l in L[i+5:i+8]],float)
        out[name]=(K,E); i+=8
    return out
