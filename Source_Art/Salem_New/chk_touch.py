"""How far the hands go into the clothes (or stay away from them) during a clip.
py -3.12 chk_touch.py "lean clap@8 ..."  -> per clip, over n phases: smallest signed distance of the hand (cm, negative = inside) to trousers / hoodie, the phase where it happens and how many vertices are deeper than 4 mm; max = the phase where the hand is farthest away"""
import sys, math, numpy as np
from scipy.spatial import cKDTree
import sal_view as SV, sal_clips as CL, sal_pose as PO
from sal_lib import normals
D,names=SV.load()
def surf(v,q):
    t=q[:,3]<0; a,b,c=(v[q[:,i]] for i in range(3)); e=np.where(t[:,None],c,v[q[:,3]]); m=(a+b+c+np.where(t[:,None],0,e))/np.where(t,3,4)[:,None]; fn=np.cross(b-a,c-a)+np.where(t[:,None],0,np.cross(c-a,e-a)); fn/=np.maximum(np.linalg.norm(fn,axis=1,keepdims=True),1e-12)
    P,Q=[v,m],[normals(v,q),fn]
    for x,y in ((a,b),(b,c),(c,e),(e,a)): P.append((x+y)/2); Q.append(fn)
    return np.concatenate(P),np.concatenate(Q)
if __name__=='__main__':
    for s in sys.argv[1].split():
        c,_,n=s.partition('@'); n=int(n or 6); best={}
        for u in range(n):
            p,L=SV.posed(D,names,getattr(CL,c,None) or getattr(PO,c),(),2*math.pi*u/n); M={n_:(v,q) for _,n_,v,q in L}
            for cl in ('trousers','hoodie','rollsL','rollsR'):
                P,Q=surf(*M[cl]); T=cKDTree(P)
                for h in ('handL','handR'):
                    if cl=='rolls'+h[-1]: continue
                    v=M[h][0]; b='hand.'+h[-1]; x=(v-p.pos(b))@p.d(b); ok=np.linalg.norm(x,axis=1)<.23; ok&=np.abs((x@(PO.HD['hand.'+h[-1]]-PO.HD['lowerarm.'+h[-1]])))>-9; al=x@PO.unit(PO.HD['hand.'+h[-1]]-PO.HD['lowerarm.'+h[-1]]); ok&=al>-.03; d,k=T.query(v); sd=((v-P[k])*Q[k]).sum(1); sd=np.where(d<.07,np.sign(sd)*d,np.where(sd<0,9,9)); r=np.where(ok,sd,9); best.setdefault((cl,h),[]).append((r.min(),u/n,int((r<-.004).sum())))
        print(f'{c:10s}','; '.join(f'{k[0][:4]+k[0][5:]}-{k[1][-1]} {min(b)[0]*100:+.1f} @{min(b)[1]:.2f} ({min(b)[2]}v) max {max(b)[0]*100:+.1f}' for k,b in best.items() if min(b)[0]<8))
