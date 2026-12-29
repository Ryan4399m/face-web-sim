# average the saved predictions of two runs. argv: tagA tagB (files p_<kind><TAG>.pkl); VAL/FOLD env as in net.py
import sys,pickle; a=sys.argv[1:]; sys.argv=['x','none']
from net import *
P=[pickle.load(open(f'p_{k}.pkl','rb')) for k in a]
for i,(n,D_) in enumerate((('new',te),('known',tk))): score('mean('+' , '.join(a)+') / '+n,[sum(q[i][j] for q in P)/len(P) for j in range(len(D_))],D_)
