"""Salem, step 1b: the volume of the hair, measured lock by lock in the drawings -> build/hairvol.npz (radius of its smooth outside over direction). The visible hair is laid on it by sal_hair.py.
A lock is traced as a band: at every station its two edges (pixels of one drawing + how deep they lie) and its half thickness.
F front (000): u,v,Y | R his right side (090): u,v,X | L his left side (270): u,v,X | B back (180): u,v,Y | P a point in space: X,Y,H
Every view of the turnaround shows round ends on the left of the picture: the hair is parted on his left, sweeps across the front to his right and fans out round the crown."""
import numpy as np, sys
from sal_base import *
C0=np.array([0,8.,478.])                                                        # the locks face away from this point
def pt(k,a,b,d):
    if k=='F': return (a-326.5,d,(580-b-.07*d)/.9976)
    if k=='R': return (d,378-a,577-b)
    if k=='L': return (d,a-333,577-b)
    if k=='B': return ((316-a)/1.012,d,(588-b)/1.012)
    return (a,b,d)
LOCKS={}
def L(name,*st,**k): LOCKS[name]=dict(A=np.array([pt(s[0],*s[1:4]) for s in st],float),B=np.array([pt(s[0],*s[4:7]) for s in st],float),t=np.array([s[7] for s in st],float),**k)
# ---- the front: the big sweep, the forelock under it, two rolls to his right
L('Q',('F',366,75,-32,353,75,-41,4),('F',367.5,65,-43,345,72,-58,8),('F',361.5,53,-45,334,67,-63,10),('F',350,41,-44,322,62,-63,11),('F',335,33.5,-42,310,59,-61,11),('F',318,29.5,-41,299,55.5,-59,10.5),('F',301,29.5,-36,289,49.5,-51,9.5),('F',290,28.5,-29,282,43,-43,8),('P',-43,-22,549,-47,-26,536,6),('P',-42,-10,543,-44,-12,534,3))
L('G',('F',369,71,-28,368,77,-32,3),('F',358,65,-51,357,79,-49.5,8),('F',345,60,-62,346,78,-57,10.5),('F',331,60,-63,334,82,-58.5,11),('F',319,64.5,-62,322,86,-58.5,9.5),('F',311.5,71,-63,313,85.5,-60,6.5),('F',306,78,-60,307,82.5,-59,1.5))
L('D1',('F',312,40,-36,311,60,-44,6),('F',298,35,-34,299,59,-44,8),('F',285,31.5,-28,286,58.5,-41,9.5),('F',275,33.5,-20,274,57,-34,9.5),('P',-53,-10,543,-56,-20,525,8),('P',-54,4,538,-57,-4,526,4.5))
L('D2',('F',326,60.5,-58,325,64,-60,2),('F',313,57,-57,313.5,71.5,-61,7),('F',299,55,-53,299,79,-59,9),('F',286,55.5,-47,285,78,-54,10),('F',276,57,-39,275,72,-46,9),('F',269,60,-30,268.5,66,-33,4))
L('E',('F',310,75,-57,308,78.5,-57,1.5),('F',298,72.5,-55,298,82.5,-56,6),('F',286,68,-46,286,86.5,-46.5,9),('F',274,60,-35,273,86,-37,10),('P',-60,-18,526,-62,-21,501.5,10.5),('P',-66,-2,528,-68,-2,500.5,10.5),('P',-67,18,529,-69,18,502.5,10),('P',-62,33,528,-65,34,508,8.5),('P',-56,44,523,-58,45,514,4))
# ---- the top: two crossing locks whose round tips lie over his right brow, seen from the left (270) and from the right (090)
L('A1',('L',307.5,18,-17,307,25,-16,4.5),('L',313,14.5,-15,312,31.5,-4,7.5),('L',327,17.5,-2,325,38.5,15,8.5),('L',342,23,14,340,45,33,9.5),('L',356,28,26,355,48,42,9),('L',367,36,35,367,50,46,7),('L',374,45,41,374,50,46,3))
L('A2',('R',364.5,15.5,-17,365,20.5,-19,4.5),('R',369.5,11.5,-11,371,24,-21,7.5),('R',380,12,-4,382,28,-18,8),('R',391,16,3,392,30,-11,8),('R',401,21.5,10,401,31,-2,6.5),('R',410,27.5,16,410,31,8,3))
# ---- his left, top
L('L2',('L',280,31.5,16,280,38,16,4),('L',287,28,18,284.5,45,25,8),('L',300,29.5,28,296,51.5,40,9.5),('L',314,32,36,312,54.5,49,10),('L',329,37,43,330,56,53,9.5),('L',343,43,48,344,57,55,8),('L',354,49,50,354,55,54,3))
L('L4',('P',30,14,553,18,26,553,4.5),('P',45,22,547,27,40,547,9),('P',55,31,539,35,51,539,10.5),('P',59,39,528,39,59,528,11),('P',54,45,517,38,62,517,9),('P',45,51,508,36,60,508,4.5))
L('T1',('B',286,37,26,288,45,42,5),('B',300,30,22,302,45,45,8),('B',316,27.5,20,316,44,47,8.5),('B',332,30,22,330,45,45,8),('B',346,37,26,344,45,42,5))
# ---- his right
L('R4',('R',395,31,-10,388,36,-26,5),('R',375,27.5,-13,373,42,-36,9),('R',358,24.5,-13,357,43,-39,10.5),('R',342,24.5,-12,341,43,-37,10),('R',330,30,-10,330,41.5,-31,7.5),('R',323.5,36,-10,324,40,-23,3.5))
L('R5',('R',362,42,-42,362,48,-46,4),('R',346,38,-40,347,52,-51,9),('R',330,37.5,-35,332,56,-50,11),('R',314,44,-24,316,59,-42,11),('R',304,53,-14,306,62,-32,6))
L('R7',('R',352,60,-60,350,70,-66,4),('R',338,54.5,-60,336,78,-69,9),('R',322,54.5,-54,320,83,-65,11.5),('R',306,58.5,-45,306,90,-57,12.5),('R',294,65.5,-35,295,94.5,-45,11.5),('R',286,75,-27,287,96,-35,8.5),('R',282,85,-23,283,94,-27,4))
L('R8',('R',366,79,-67,365,91,-64,3),('R',353,76.5,-76,353,98.5,-70,8),('R',338,76,-78,340,104.5,-71,10),('R',321,80,-74,323,110,-67,10.5),('R',306,88,-63,309,113,-58,10),('R',295,98,-50,298,115,-47,7),('R',289,106,-41,291,114,-40,3))
# ---- his left
L('L6',('L',292,60,40,294,68,42,6),('L',305,55.5,52,306,72.5,55,9),('L',321,52.5,60,322,76.5,63,10.5),('L',341,50.5,64.5,341,78.5,67,11),('L',357,50,63,357,77,67,10.5),('L',371,50.5,57,372,70.5,62,9),('L',381,54,51,382,64,54,5.5),('L',386,58,47,386,60,48,1.5))
L('L7',('L',360,62,60,361,72,65,4),('L',373,60.5,58,374,78,67,9),('L',388,61.5,52,389,84,63,11.5),('L',403,65.5,44,403,91,55,12.5),('L',413.5,73,34,413,95,43,11.5),('L',420.5,82,26,419,97,33,8.5),('L',424,90,22,423,96,25,4))
L('L8',('L',345,80,66,346,92,63,3),('L',358,77,75,358,99,69,8),('L',373,76,77,371,105,70,10),('L',390,80,73,388,110,66,10.5),('L',405,88,62,402,113,57,10),('L',416,98,49,413,115,46,7),('L',422,106,40,420,114,39,3))
# ---- the back
L('B3',('B',277,50,43,278,55,46,4),('B',285,41.5,42,285,65,56,9),('B',299,37,43,299,75,61,12),('B',316,36,44,316,78,63,13),('B',334,37.5,43,334,75,61,12),('B',347,43,42,347,66,56,9),('B',354.5,50,43,354,56,46,4))
L('B9',('B',285,90,79,286,95,81,4),('B',293,80,78,294,99,85,8),('B',304,76,79,305,102,88,10),('B',316,75,80,316,103,89,11),('B',328,76,79,327,102,88,10),('B',339,80,78,338,98.5,85,8),('B',346.5,89,79,346,94,81,4))
TIP=dict(A1=0,A2=0,L2=0,L4=0,T1=None,B3='both',B9=None)                         # which end is the free round tip: 0 the first station, None neither; all others the last one
def sinking(name,u,depth=7.5):
    """how far (px) each station is pulled towards the middle of the head: the root of a lock grows out of the mass"""
    t=TIP.get(name,1); a=.5*(1+np.cos(np.pi*np.clip(u/.30,0,1))); b=.5*(1+np.cos(np.pi*np.clip((1-u)/.30,0,1))); return depth*(0*u if t=='both' else b if t==0 else a if t==1 else .6*(a+b))
def lock(k,n=22,seg=16,name=''):
    """-> rings (n,seg,3), middle line, half band, thickness"""
    M=(k['A']+k['B'])/2; m=len(M); f=lambda X:spline(X,16); a,b=f(k['A']),f(k['B']); c=(a+b)/2; tt=Pchip(np.arange(m),k['t'])(np.arange(len(c))/16.); s=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1)+.35*np.abs(np.diff(np.linalg.norm(a-b,axis=1))))]); u=np.linspace(0,1,n); u=.35*(.5-.5*np.cos(u*np.pi))+.65*u; q=u*s[-1]
    A,Bb=[np.stack([np.interp(q,s,x[:,i]) for i in range(3)],1) for x in (a,b)]; t=np.interp(q,s,tt); sk=sinking(name,u)[:,None]; A,Bb=[x-(x-C0)/np.linalg.norm(x-C0,axis=1,keepdims=True)*sk for x in (A,Bb)]; C=(A+Bb)/2; W=(A-Bb)/2; T=np.gradient(C,axis=0); T/=np.linalg.norm(T,axis=1,keepdims=True)+1e-9
    for _ in range(2): T[1:-1]=(T[:-2]+2*T[1:-1]+T[2:])/4
    N=np.cross(W,T); N/=np.linalg.norm(N,axis=1,keepdims=True)+1e-9; N*=np.sign((N*(C-C0)).sum(1,keepdims=True)); 
    for _ in range(3): N[1:-1]=(N[:-2]+2*N[1:-1]+N[2:])/4
    N/=np.linalg.norm(N,axis=1,keepdims=True); an=np.arange(seg)*2*np.pi/seg; p=2/2.2; ca,sa=(np.sign(x)*np.abs(x)**p for x in (np.cos(an),np.sin(an))); V=C[:,None]+W[:,None]*ca[None,:,None]+N[:,None]*(sa[None,:,None]*t[:,None,None])
    for e,d in ((0,-1),(-1,1)):                                                 # each end closes in a little dome
        r=min(t[e],np.linalg.norm(W[e]))*k.get('dome',1.); R=[C[e]+T[e]*d*r*np.sin(x)+(V[e]-C[e])*np.cos(x) for x in (.45,.9,1.3)]; R=np.array(R); V=np.concatenate([R[::-1],V]) if e==0 else np.concatenate([V,R])
    f=lambda X:np.concatenate([np.repeat(X[:1],3,0),X,np.repeat(X[-1:],3,0)]); return V,f(C),f(W),f(N),f(t),f(u)
def quads(n,seg):
    q=[[i*seg+j,i*seg+(j+1)%seg,(i+1)*seg+(j+1)%seg,(i+1)*seg+j] for i in range(n-1) for j in range(seg)]; q+=[[0,j+1,j,-1] for j in range(1,seg-1)]; e=(n-1)*seg; q+=[[e,e+j,e+j+1,-1] for j in range(1,seg-1)]; return np.array(q)
def build():
    V=[];Q=[];I=[];K=[];o=0; meta=[]
    for i,(n,k) in enumerate(LOCKS.items()):
        v,C,W,N,t,u=lock(k,name=n); q=quads(*v.shape[:2]); f=v.reshape(-1,3); cc=np.repeat(C,v.shape[1],0); a=f[q[:,1]]-f[q[:,0]]; b=f[q[:,2]]-f[q[:,0]]; m=(np.cross(a,b)*(f[q[:,0]]-cc[q[:,0]])).sum()
        if m<0: q=np.where(q[:,3:]>=0,q[:,::-1],q[:,[0,2,1,3]])
        V.append(f*S); Q.append(np.where(q>=0,q+o,-1)); I.append(np.full(len(f),i)); o+=len(f); meta.append(v.shape[:2]); up=((f-cc)@[0,0,1.])/np.repeat(np.maximum(np.linalg.norm(W,axis=1),t),v.shape[1]); K.append(up)
    return np.concatenate(V),np.concatenate(Q),np.concatenate(I),np.array(meta),np.concatenate(K)
CM=np.array([0,9.,482.])
G_=np.arange(-116,116.5,1.)
def chartdir(x,y): po=np.radians(np.hypot(x,y)); az=np.arctan2(x,-y); return np.stack([np.sin(az)*np.sin(po),-np.cos(az)*np.sin(po),np.cos(po)],-1)
def fields(v,q):
    """radius over direction, on the flat disc seen from above (degrees from the zenith; front at the bottom, his left at the right): outside of the locks, how far beyond its rim, surface of the head"""
    from scipy.ndimage import gaussian_filter, maximum_filter, binary_closing, binary_erosion, distance_transform_edt, map_coordinates
    import sal_head as HD
    f=v[q[q[:,3]>=0]]; g=np.array([.1,.3,.5,.7,.9]); p=np.concatenate([f[:,0]*(1-a)*(1-b)+f[:,1]*a*(1-b)+f[:,2]*a*b+f[:,3]*(1-a)*b for a in g for b in g])-CM; r=np.linalg.norm(p,axis=1); az=np.arctan2(p[:,0],-p[:,1]); po=np.degrees(np.arccos(p[:,2]/r)); n=len(G_); R=np.zeros((n,n)); ix=np.clip(np.round(np.sin(az)*po+116).astype(int),0,n-1); iy=np.clip(np.round(-np.cos(az)*po+116).astype(int),0,n-1); np.maximum.at(R,(iy,ix),r)
    c=binary_closing(np.pad(maximum_filter(R,3)>0,20),iterations=11)[20:-20,20:-20]; c=binary_erosion(c,iterations=4); E=R.copy()
    for k in (3,5,9,15,25,41): E=np.where(E>0,E,maximum_filter(E,k))
    k=(E>0)*1.; S_=gaussian_filter(E*k,4.2)/np.maximum(gaussian_filter(k,4.2),1e-6); beyond=distance_transform_edt(~c)
    X,Y=np.meshgrid(G_,G_); D=chartdir(X,Y); rr=np.arange(36,132,1.); best=np.zeros((n,n)); prev=None
    for t in rr:                                                                # last crossing of the surface of the head seen from the middle
        s_=HD.head(((D*t+CM)*S).astype(F).reshape(-1,3)).reshape(n,n)/S
        if prev is not None: m=(prev<0)&(s_>=0); best[m]=(t-1+prev/(prev-s_))[m]
        prev=s_
    return S_,beyond,gaussian_filter(best,1.)
if __name__=='__main__':
    v,q,i,meta,up=build(); E,Bd,Hd=fields(v/S,q); np.savez(B('hairvol.npz'),env=E,beyond=Bd,head=Hd,g=G_,cm=CM); print('hair volume',E.min().round(1),E.max().round(1),'head',Hd.min().round(1),Hd.max().round(1))
