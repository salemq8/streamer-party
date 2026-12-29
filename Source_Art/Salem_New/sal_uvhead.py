"""Salem, step 4a: places of head, ears, locks and face patches in the head texture (2048) -> build/uv_head.npz  (one row per face corner; triangles have three)
Head: unrolled round its axis, the face in front gets the most room. Ears: outer side and back as two flat pieces, shared by both ears. Locks: one strip each, the hidden side narrow."""
import numpy as np
from sal_base import *
import sal_head as HD
from scipy.spatial import cKDTree
N=2048; PADX=10
TH=Pchip([-1.,-.5,-.36,-.2,0,.2,.36,.5,1.],[-540.,-205,-110,-55,0,55,110,205,540.])                 # u in -.5..5 -> degrees; the seam lies at the back of the head
_u=np.linspace(-.62,.62,2481); _a=np.interp(_u,[-.62,-.5,-.375,-.3,0,.3,.375,.5,.62],[-226,-180,-112,-80,0,80,112,180,226]); from scipy.ndimage import gaussian_filter1d as _g; _a=_g(_a,30,mode='nearest'); _a=_a*(180/np.interp(.5,_u,_a))
ang2u=lambda a:np.interp(a,_a,_u)
HV_=np.array([340,372,380,383,386,390,398,408,420,440,470,490,505,520,540,556.]); HW=np.array([0,.012,.045,.085,.150,.215,.305,.390,.480,.625,.840,.930,.958,.974,.990,1.]); h2v=Pchip(HV_,HW)
HEADH=1150                                                                      # rows of the texture for the unrolled head
def corners(q): return np.concatenate([np.array(f[:3] if f[3]<0 else f) for f in q])
def flat(p,E,q,o,room):
    """one side of his left ear laid flat with little stretch (as rigid as possible, begun with the view from the side); the right ear takes the same places. -> texels for every vertex"""
    T=np.concatenate([q[:,:3],q[q[:,3]>=0][:,[0,2,3]]]); u,T=np.unique(T,return_inverse=True); T=T.reshape(-1,3); P=p[u]; X=E[u,1:]*1.; n=len(u); a=P[T[:,1]]-P[T[:,0]]; b=P[T[:,2]]-P[T[:,0]]; l=np.linalg.norm(a,axis=1); e=a/l[:,None]; bx=(b*e).sum(1); by=np.linalg.norm(b-bx[:,None]*e,axis=1); s=np.sign((X[T[:,1]]-X[T[:,0]])[:,0]*(X[T[:,2]]-X[T[:,0]])[:,1]-(X[T[:,1]]-X[T[:,0]])[:,1]*(X[T[:,2]]-X[T[:,0]])[:,0]).sum(); R=np.stack([np.stack([0*l,0*l],1),np.stack([l,0*l],1),np.stack([bx,by*np.sign(s)],1)],1); A=np.maximum(l*by,.3)
    L=np.eye(n)*1e-6; d=[(0,1,2),(1,2,0),(2,0,1)]; W=[]
    for i,j,k in d: g,h=R[:,i]-R[:,k],R[:,j]-R[:,k]; c=np.clip((g*h).sum(1)/A,.05,8)/2; W.append(c); [np.add.at(L,(T[:,x],T[:,y]),z*c) for x,y,z in ((i,i,1),(j,j,1),(i,j,-1),(j,i,-1))]
    L=np.linalg.inv(L)
    for _ in range(400):
        M=sum(np.einsum('t,ta,tb->tab',c,X[T[:,i]]-X[T[:,j]],R[:,i]-R[:,j]) for (i,j,k),c in zip(d,W)); U,_s,V=np.linalg.svd(M); U[:,:,1]*=np.sign(np.linalg.det(U@V))[:,None]; Q=U@V; B_=np.zeros((n,2))
        for (i,j,k),c in zip(d,W): g=np.einsum('tab,tb->ta',Q,R[:,i]-R[:,j])*c[:,None]; np.add.at(B_,T[:,i],g); np.add.at(B_,T[:,j],-g)
        X=L@B_
    X=(X-X.min(0))*EPX; X*=min(1.,(room/X.max(0)).min()); print('ear laid flat',X.max(0).round()); Z=np.full((len(p),2),np.nan); Z[u]=X+o; d,k=cKDTree(P*[-1,1,1]).query(p); m=d<.4; Z[m]=(X+o)[k[m]]; return Z
def headuv(v,q):
    p=v/S; x,y,h=p.T; a=np.degrees(np.arctan2(x,-(y-HD.YC))); sg=np.where(x>=0,1.,-1.); E=HD.earspace(np.stack([np.abs(x),y,h],1).astype(F)); out=[]; isl=[]
    # by the side a face looks to: what looks at the head is the back of the ear, what looks outwards and belongs to the ear its front, the rest the head; so no piece lies over itself
    k3=np.where(q[:,3:]>=0,q,q[:,[0,1,2,0]]); w=np.where(q[:,3:]>=0,.25,[[1/3,1/3,1/3,0]])[...,None]; m=lambda A:(A[k3]*w).sum(1); C=m(p); mir=np.where(C[:,:1]<0,-1,1)*[1,0,0]+[0,1,1]; c=C*mir; unit=lambda a:a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-9); K=[p[k3[:,i]] for i in range(4)]; f1=unit(np.cross(K[1]-K[0],K[2]-K[0]))*mir; f2=np.where(q[:,3:]>=0,unit(np.cross(K[2]-K[0],np.where(q[:,3:]>=0,K[3],K[1])-K[0]))*mir,f1); rad=unit((c-[0,HD.YC,0])*[1,1,0]); fx=(unit(f1+f2)@HD.EARM)[:,0]; rn=np.minimum((f1*rad).sum(1),(f2*rad).sum(1))      # rn: how squarely the unrolled head sees the face
    ec=HD.earspace(c.astype(F)); de=HD.earf(ec); near=(de<3.)&(np.abs(ec[:,0])<14); mine=de<HD.bald(c.astype(F)); side=np.where(near&((fx<0)&(-fx>rn)|~mine&(rn<.6)),2,np.where(near&mine,1,0)); Z=[None]+[flat(p,E,q[(side==k)&(C[:,0]>0)],*o) for k,o in ((1,EARO),(2,EARB))]
    for f,k in zip(q,side):
        ix=f[:3] if f[3]<0 else f
        if k: out.append(Z[k][ix]/N); isl.append(k)
        else:
            t=a[ix].copy(); c=t[np.argmin(np.abs(np.abs(t)-90))]; t=np.where(t-t[0]>180,t-360,np.where(t-t[0]<-180,t+360,t)); m=t.mean(); t=t-360 if m>180 else t+360 if m<-180 else t; uu=(ang2u(t)+.5)*(N-2*PADX)+PADX; out.append(np.stack([uu,8+h2v(np.clip(h[ix],340,556))*(HEADH-16)],1)/N); isl.append(0)
    return np.concatenate(out),np.array(isl)
from sal_lib import normals
EPX=5.2; EARO=((6,HEADH+6),(238,258)); EARB=((6,HEADH+269),(238,284))                    # ears: texels per drawing pixel; place and room of the front and the back
# ---- locks: strips (length to the right, round the section upwards); face patches in the upper right corner
def strips(meta,lens,x0,y0,w,h,rows):
    """shelves: every lock gets a strip whose width follows its length"""
    order=np.argsort(-lens); per=int(np.ceil(len(lens)/rows)); T={}; rh=h/rows
    rowsl=[[] for _ in range(rows)]; tot=[0.]*rows
    for i in order: r=int(np.argmin(tot)); rowsl[r].append(i); tot[r]+=lens[i]+14
    k=w/max(tot)
    for r,L in enumerate(rowsl):
        x=x0
        for i in L: ww=(lens[i]+14)*k; T[i]=(x+3,y0+r*rh+3,x+ww-3,y0+(r+1)*rh-3); x+=ww
    return T
def lockuv(H):
    """every tile of hair is a strip: root to tip to the right, its upper edge on top"""
    v,q,lk=H['v']/S,H['q'],H['lock']; n,m=H['shape']; k=len(H['names']); p=v.reshape(k,n,m,3).mean(2); lens=np.linalg.norm(np.diff(p,axis=1),axis=2).sum(1)+6; T=strips(None,lens,LX,HEADH+4,N-LX-4,N-HEADH-8-FACEH,4); R=np.array([T[i] for i in range(k)]); r=R[lk]; uv=np.stack([r[:,0]+(r[:,2]-r[:,0])*H['u'],r[:,3]-(r[:,3]-r[:,1])*(.02+.96*H['c']/1.06)],1)/N; return uv[q].reshape(-1,2),R
FACEH=0; LX=250; TILES=dict(brow=(6,1712,100,138),gape=(112,1712,134,138),mouth=(6,1862,240,176),lash=(2004,1170,32,32)); DISC=(1890,1268,104)      # x, y, width, height in texels (rows bottom up)
if __name__=='__main__':
    Q=np.load(B('quad_head.npz')); H=np.load(B('hair.npz')); uh,ih=headuv(Q['v'],Q['q']); ul,T=lockuv(H); r=H['mass_po']/max(H['mass_po'].max(),1)*DISC[2]; a=np.radians(H['mass_az']); um=np.stack([DISC[0]+np.sin(a)*r,DISC[1]+np.cos(a)*r],1)/N; um=np.concatenate([um[f[:3] if f[3]<0 else f] for f in H['mass_q']]); np.savez(B('uv_head.npz'),mass=um.astype(F),head=uh.astype(F),head_island=ih,hair=ul.astype(F),tiles=T); print('uv head',uh.min(0).round(3),uh.max(0).round(3),'islands',np.bincount(ih),'locks',ul.min(0).round(3),ul.max(0).round(3))
