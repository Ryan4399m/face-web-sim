# Loads the aligned sentences (f_*.pkl from align.py), adds lexical stress from the CMU dictionary, splits train / held-out.
import pickle,glob,re,numpy as np
CMU={}
for l in open('/tmp/cmu/package/index.js'):
    m=re.match(r"""\s*['"]?([a-z'.()0-9-]+)['"]?:\s*['"](.*)['"],?$""",l)
    if m: CMU[m[1]]=m[2].split()
SMALL=set("a an the to of and or in on at it is was be been you your he she they we i me my his her their them us our that this for from with as are would could should have has had do does did can will if when than then em i'd it's i'm by".split())
def load():
    out=[]
    for f in sorted(glob.glob('f_*.pkl')):
        d=pickle.load(open(f,'rb'))
        for s in d['sent']:
            ph=[];prev=None;group=[]
            seq=[list(p) for p in s['ph']]
            # stress by word group (same word object: consecutive phones with same word; repeated words are rare)
            i=0
            while i<len(seq):
                j=i
                while j<len(seq) and seq[j][3]==seq[i][3]: j+=1
                w=re.sub(r'\(\d\)$','',seq[i][3]); st=[]
                vi=[k for k in range(i,j) if seq[k][0][0] in 'AEIOU']
                for v in [w]+[f'{w}({n})' for n in(1,2,3,4)]:
                    if v in CMU and len([q for q in CMU[v] if q[-1].isdigit()])==len(vi): st=[int(q[-1]) for q in CMU[v] if q[-1].isdigit()];break
                if not st: st=[1]*len(vi)
                for k in range(i,j):
                    p=seq[k]; s1=0
                    if k in vi: s1=st[vi.index(k)]; s1=1 if s1==1 and w not in SMALL else 0
                    ph.append(('SIL' if p[0] in('SIL','SPN','NSN') else p[0],p[1],p[2],s1,w))
                i=j
            out.append(dict(S=d['S'],name=s['name'],t=s['t'],ch=s['ch'][:,[4,5,1,7,8,3]],ph=ph,words=s['words'],W=d['width']))
    return out
CH=['upper up','lower dn','width','upper z','lower z','chin']
TEST_SENT=None
def split(D):
    names=sorted({d['name'] for d in D}); ts=set(names[2::5]); tp={'002421669','002914589','7889059'}
    return [d for d in D if d['name'] not in ts and d['S'] not in tp],[d for d in D if d['name'] in ts and d['S'] in tp],[d for d in D if d['name'] in ts and d['S'] not in tp]
if __name__=='__main__':
    D=load();a,b,c=split(D);print(len(D),[len(x) for x in(a,b,c)],len(CMU)); print([p for p in D[3]['ph']][:12])
