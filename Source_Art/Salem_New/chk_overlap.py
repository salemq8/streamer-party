"""how much of the body atlas is used twice (faces that lie on top of each other), and by which parts"""
import numpy as np, json, numba as nb, math
from sal_lib import B,N
D=np.load(B('model.npz')); U=np.load(B('uv.npz')); names=json.loads(str(D['names']))
@nb.njit(cache=True)
def fill(uv,cnt,fid,first,N,A,Bo):
    for k in range(len(cnt)):
        o=first[k]
        for t in range(cnt[k]-2):
            ax,ay=uv[o]; bx,by=uv[o+t+1]; cx,cy=uv[o+t+2]; e=(bx-ax)*(cy-ay)-(by-ay)*(cx-ax)
            if abs(e)<1e-9: continue
            for y in range(max(int(min(ay,by,cy)),0),min(int(max(ay,by,cy))+2,N)):
                for x in range(max(int(min(ax,bx,cx)),0),min(int(max(ax,bx,cx))+2,N)):
                    X=x+.5; Y=y+.5; w1=((X-ax)*(cy-ay)-(Y-ay)*(cx-ax))/e; w2=((bx-ax)*(Y-ay)-(by-ay)*(X-ax))/e
                    if w1<1e-6 or w2<1e-6 or w1+w2>1-1e-6: continue
                    if A[y,x]<0: A[y,x]=fid[k]
                    elif A[y,x]!=fid[k]: Bo[y,x]=fid[k]
A=np.full((N,N),-1); Bo=np.full((N,N),-1); base=0; own=[]
for i,(g,n,_) in enumerate(names):
    if g!='Body' or n in('handR','rollsR'): continue
    q=D[f'{i}_q']; c=(q>=0).sum(1); f=np.concatenate([[0],np.cumsum(c)])[:-1]; fill((U[f'{i}_luv']*N).astype(np.float64),c,np.arange(len(q))+base,f,N,A,Bo); own+=[n]*len(q); base+=len(q)
own=np.array(own); m=Bo>=0; print('texels used',int((A>=0).sum()),'twice',int(m.sum()))
from collections import Counter; print(Counter((own[a],own[b]) for a,b in zip(A[m],Bo[m])).most_common(8))
