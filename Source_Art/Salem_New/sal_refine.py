"""Salem, step 1b2: finer faces where the outline of the head has to be round -> build/quad_head.npz (written over)
The ears, the jaw with the mouth and the nose: every face there becomes four, its neighbours are closed without gaps, and all points of the place are set exactly on the sculpted form again."""
import numpy as np
from sal_base import *
import sal_head as HD
def places(p):
    """0..1: where the finer faces are wanted (points in px)"""
    x,y,h=p.T; ax=np.abs(x); e=HD.earf(HD.earspace(np.stack([ax,y,h],1).astype(F))); ear=(e<3.5)&(ax>52); jaw=(h>372)&(h<442)&(y<6)&(HD.neck(np.stack([ax,y,h],1).astype(F))>2.5); return ear|jaw
def split(v,q,mark):
    """marked faces into four, the ones beside them into fans round their middle -> v, q, index of the first new point"""
    V=list(map(tuple,v)); E={}; n0=len(v)
    def mid(a,b):
        k=(min(a,b),max(a,b))
        if k not in E: E[k]=len(V); V.append(tuple((v[a]+v[b])/2))
        return E[k]
    for f in q[mark]: f=[i for i in f if i>=0]; [mid(f[i],f[(i+1)%len(f)]) for i in range(len(f))]
    out=[]
    for f,m in zip(q,mark):
        f=[int(i) for i in f if i>=0]; k=len(f)
        if m and k==4:
            c=len(V); V.append(tuple(v[f].mean(0))); e=[mid(f[i],f[(i+1)%4]) for i in range(4)]; out+=[[f[0],e[0],c,e[3]],[e[0],f[1],e[1],c],[c,e[1],f[2],e[2]],[e[3],c,e[2],f[3]]]
        elif m: e=[mid(f[i],f[(i+1)%3]) for i in range(3)]; out+=[[f[0],e[0],e[2],-1],[e[0],f[1],e[1],-1],[e[2],e[1],f[2],-1],[e[0],e[1],e[2],-1]]
        else:
            r=[]
            for i in range(k):
                r.append(f[i]); t=E.get((min(f[i],f[(i+1)%k]),max(f[i],f[(i+1)%k])))
                if t is not None: r.append(t)
            if len(r)==k: out.append(f+[-1]*(4-k))
            else: c=len(V); V.append(tuple(v[f].mean(0))); out+=[[c,r[i],r[(i+1)%len(r)],-1] for i in range(len(r))]
    return np.array(V),np.array(out,np.int32),n0
def onto(p,n=8,cap=5.):
    """points (px) moved onto the sculpted surface along its slope"""
    q=p.copy(); f=lambda a:HD.head((a*S).astype(np.float64))/S
    for _ in range(n):
        d=f(q); g=np.stack([(f(q+e)-f(q-e))/.6 for e in np.eye(3)*.3],1); g2=np.maximum((g*g).sum(1),.15); q=q-np.clip(d,-1.5,1.5)[:,None]*g/g2[:,None]
    m=np.linalg.norm(q-p,axis=1); return np.where((m<cap)[:,None],q,p)
if __name__=='__main__':
    D=np.load(B('quad_head.npz')); v=D['v'].astype(float)/S; q=D['q']; k3=np.where(q[:,3:]>=0,q,q[:,[0,1,2,0]]); hit=places(v); mark=hit[k3].sum(1)>=2; V,Q,n0=split(v,q,mark)
    touched=np.unique(Q[np.isin(Q,np.arange(n0,len(V))).any(1)]); touched=touched[touched>=0]; W=V.copy(); W[touched]=onto(V[touched])
    # a little relaxing along the surface keeps the small faces even
    nb=[set() for _ in V]
    for f in Q: f=[i for i in f if i>=0]; [(nb[f[i]].add(f[(i+1)%len(f)]),nb[f[(i+1)%len(f)]].add(f[i])) for i in range(len(f))]
    for _ in range(3): A=np.array([W[list(nb[i])].mean(0) for i in touched]); W[touched]=onto(W[touched]*.6+A*.4,4)
    # in the crease between ear and jaw points can slip over each other: such places are drawn smooth until no face is turned
    T=np.concatenate([Q[:,:3],Q[Q[:,3]>=0][:,[0,2,3]]]); T=T[np.isin(T,touched).any(1)]; tm=np.zeros(len(V),bool); tm[touched]=True; f_=lambda a:HD.head((a*S).astype(np.float64))/S
    def turned():
        a,b,c=W[T[:,0]],W[T[:,1]],W[T[:,2]]; n=np.cross(b-a,c-a); m=(a+b+c)/3; g=np.stack([f_(m+e)-f_(m-e) for e in np.eye(3)*.4],1); d=(n*g).sum(1)/np.maximum(np.linalg.norm(n,axis=1)*np.linalg.norm(g,axis=1),1e-9); d*=np.sign(np.median(d)); return T[d<.15]
    first=len(turned())
    for k in range(40):
        t=np.unique(turned()); t=t[tm[t]]
        if not len(t): break
        A=np.array([W[list(nb[i])].mean(0) for i in t]); W[t]=.35*W[t]+.65*A
        if k<25: W[t]=onto(W[t],1,.6)
    print('turned faces',first,'->',len(turned()),'after',k,'rounds')
    x=np.abs(W[:,0])<.02; W[x,0]=0; d=np.abs(HD.head((W[touched]*S).astype(np.float64))/S); np.savez(B('quad_head.npz'),v=(W*S).astype(np.float32),q=Q); print('head refined',len(q),'->',len(Q),'faces, points',len(v),'->',len(V),'; off the sculpted form at most',d.max().round(2),'px')
