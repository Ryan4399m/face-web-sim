CUR={}
for l in open('/tmp/mf/sp/cur.txt'):
    q=l.split(); v=list(map(float,q[1:])); CUR[q[0]]=[v[4],v[5],v[1],v[2],v[2],v[3]]
MAP=dict(SIL='M',AA='AA',AO='O',AE='A',AH='AH',AW='A',AY='I',EH='E',ER='R',EY='E',IH='I',IY='I',OW='O',OY='O',UH='U',UW='U',P='M',B='M',M='M',F='F',V='F',TH='TH',DH='TH',T='T',D='T',N='T',L='L',S='S',Z='S',SH='SH',ZH='SH',CH='SH',JH='SH',R='R',W='W',K='K',G='K',NG='K',Y='Y',HH=None)
CUR['AA']=CUR['A']
