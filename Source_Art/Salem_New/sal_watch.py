"""Salem's watch on the back of the LEFT wrist: red band, round red case, black glass without any marks.
Arm frame of sal_base: x along the arm (wrist at WR), y to his back when the arm hangs, z out of the back of the hand. Writes build/watch.npz."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from sal_base import F,B,WR,st
from sal_hand import shape,cast,project,_n
hx=lambda s:np.array([int(s[i:i+2],16)/255 for i in (0,2,4)])
X0,X1,SLANT=-.0225,.0145,.0035                                                 # the band along the arm, from the wrist; on the palm side it lies 2*SLANT nearer to the elbow
CX,CY=-.0030,.0040                                                            # middle of the case
TX,TY=7.,9.                                                                   # the case leans to the fingers and to the thumb side (degrees): as drawn the face is seen from the front
NB,NC=24,24                                                                   # pieces round the wrist and round the case
# across the band: way from X0 (or back from X1), height over the band line (None: just under the skin), colour. A light line under the upper edge, dark edges
BAND=[(0,.0000,None,'5E1A13'),(0,.0007,.0031,'74211A'),(0,.0024,.0046,'8E2C22'),(0,.0052,.0052,'D25B4D'),(0,.0100,.0054,'BC3C32'),(1,.0052,.0050,'B4372D'),(1,.0024,.0045,'82281E'),(1,.0007,.0030,'6A1E17'),(1,.0000,None,'541710')]
# rings of the case: radius, height over the skin, colour
CASE=[(.0345,-.0175,'5E1A13'),(.0375,.0000,'8E2C24'),(.0381,.0066,'B63A2F'),(.0361,.0106,'CE5142'),(.0329,.0116,'B0382D'),(.0310,.0108,'2A110E'),(.0301,.0140,'1C1717'),(.0284,.0172,'2A2626'),(.0252,.0193,'3E3A3A'),(.0195,.0208,'433F3F')]
DOME=(.0219,'433F3F')                                                         # middle of the glass
def around(x,n):
    """skin of the wrist at h.x = x: distance from the axis in n directions, starting at the back of the hand"""
    a=np.arange(n)*2*np.pi/n; D=np.stack([0*a,np.sin(a),np.cos(a)],1); return cast(np.array([x,0,0.]),D,np.linspace(.03,.11,321))[0],D
def tube(R,c,close):
    """rings (m,n,3) with colours (m,3) or (m,n,3) -> vertices, quads, colours; close: the last ring joins the first one"""
    m,n=R.shape[:2]; i=np.arange(m if close else m-1)[:,None]; j=np.arange(n)[None]; k=(i+1)%m; l=(j+1)%n; q=np.stack([i*n+j,k*n+j,k*n+l,i*n+l],-1).reshape(-1,4); return R.reshape(-1,3),q,np.broadcast_to(c if c.ndim==3 else c[:,None],R.shape).reshape(-1,3)
def outwards(v,q):
    """closed mesh: volume must be positive"""
    t=np.concatenate([q[:,:3],q[q[:,3]>=0][:,[0,2,3]]]); return q if np.einsum('ij,ij->i',v[t[:,0]],np.cross(v[t[:,1]],v[t[:,2]])).sum()>0 else np.where(q[:,3:]>=0,q[:,::-1],q[:,[2,1,0,3]])
def band():
    X=np.linspace(X0-.010,X1,13); r=np.array([around(x,NB)[0] for x in X]); D=around(0,NB)[1]; sh=SLANT*(1-D[:,2]); G=np.linspace(X0,X1,9); skin=lambda x:np.array([np.interp(x-sh[k],X,r[:,k]) for k in range(NB)]); K=np.array([skin(x) for x in G])
    s=gaussian_filter1d(np.polyfit(G,K,1),1.1,axis=1,mode='wrap'); s[0]*=.55; line=lambda x:s[1]+s[0]*x      # a straight strip over the skin
    need=(K-np.array([line(x) for x in G])).max(0); s[1]+=gaussian_filter1d(np.maximum(gaussian_filter1d(need+.0008,1.6,mode='wrap'),need+.0004),.8,mode='wrap'); R=[]; C=[]
    dark=1/(1+np.exp((D[:,2]+.42)*14))                                        # the palm side lies in the shade
    for e,d,h,c in BAND: x=X1-d if e else X0+d; R.append(np.stack([x-sh,0*sh,0*sh],1)+D*(skin(x)-.0016 if h is None else line(x)+h)[:,None]); C.append(hx(c)+(hx(c)*.76-hx(c))*dark[:,None])
    v,q,c=tube(np.array(R),np.array(C),True); return v,outwards(v,q),c
def dial():
    o=project(np.array([[CX,CY,.062]]))[0]; N=_n([np.sin(np.radians(TX)),-np.sin(np.radians(TY)),1]); U=_n(np.array([1,0,0])-N*N[0]); V=np.cross(N,U)
    a=np.arange(NC)*2*np.pi/NC; E=np.cos(a)[:,None]*U+np.sin(a)[:,None]*V; R=np.array([o+E*r+N*h for r,h,_ in CASE]); C=np.array([np.broadcast_to(hx(c),(NC,3)) for _,_,c in CASE]).copy()
    k=st(.15,.9,np.cos(a-np.radians(225)))[:,None]; C[8]+=(hx('6B6666')-C[8])*k; C[7]+=(hx('4A4646')-C[7])*k      # the light on the edge of the glass: towards the elbow and the thumb
    v,q,c=tube(R,C,False); m=len(CASE); n=len(v); j=np.arange(NC); l=(j+1)%NC; e=-np.ones(NC,int); v=np.concatenate([v,[o+N*CASE[0][1]],[o+N*DOME[0]]]); c=np.concatenate([c,[hx(CASE[0][2])],[hx(DOME[1])]])
    q=np.concatenate([q,np.stack([j,l,np.full(NC,n),e],1),np.stack([(m-1)*NC+l,(m-1)*NC+j,np.full(NC,n+1),e],1)]); return v,outwards(v,q),c
def build():
    o={}
    for k,(v,q,c) in (('band',band()),('dial',dial())): o[k+'_v'],o[k+'_q'],o[k+'_c']=(v+[WR,0,0]).astype(F),q.astype(np.int32),c.astype(F); print(k,len(v),'vertices',int((q[:,3]>=0).sum()+len(q)),'triangles')
    np.savez(B('watch.npz'),**o)
if __name__=='__main__': build()
