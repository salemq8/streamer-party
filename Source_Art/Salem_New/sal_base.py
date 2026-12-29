"""Salem (new, from ref/Salem): numbers and tools shared by every step.
Metres, he looks along -Y, +X is his LEFT, soles at z=0. 1 px of ref/Salem/Turnaround = S metres (hair top 566 px above the ground = 1.85 m, as tall as the Salem he replaces)."""
import numpy as np, os, sys, time, math
from scipy.interpolate import PchipInterpolator as Pchip
from skimage.measure import marching_cubes
HERE=os.path.dirname(os.path.abspath(__file__)); B=lambda n:os.path.join(HERE,'build',n); F=np.float32
S=.00327
# ---------------------------------------------------------------- the extra sole of his LEFT shoe: change LIFT, run all.sh and then Tools/salem_import.sh: everything above it follows. (To try another depth only: lift_depth on SalemRig in out/Salem.blend, or Lift Depth on NPC_SALEM.prefab in Unity)
LIFT=.0900                                                                      # depth under the heel (metres); Footwear/L_Lift_Profile.png shows 18.4 % of the length of the shoe
FORE=.62                                                                        # depth under the ball of the foot, as a part of LIFT
# ---------------------------------------------------------------- the drawings: file, angle, screen x of the body axis, screen y of the ground, size against the front view
VIEWS={'000':('000_Front',0,326.5,581,1.),'045':('045_FrontRight',45,330,601,1.007),'090':('090_Right_Standard',90,378,577,1.),'135':('135_BackRight',135,322,595,1.009),'180':('180_Back',180,316,588,1.012),'225':('225_BackLeft',225,356,588.5,1.015),'270':('270_Left_Lift',270,333,577,.995),'315':('315_FrontLeft',315,302,599,1.007)}
def V(*a): return np.array(a,F)
def smin(a,b,k): h=np.clip(.5+.5*(b-a)/k,0,1); return b+(a-b)*h-k*h*(1-h)
def smax(a,b,k): return -smin(-a,-b,k)
def ell(P,c,r,R=None):
    q=P-V(*c)
    if R is not None: q=q@np.asarray(R,F)
    r=V(*r); k0=np.linalg.norm(q/r,axis=-1); k1=np.linalg.norm(q/(r*r),axis=-1); return k0*(k0-1)/np.maximum(k1,1e-6)
def cone(P,a,b,r1,r2):
    a=V(*a); b=V(*b); d=b-a; t=np.clip((P-a)@d/(d@d),0,1); return np.linalg.norm(P-a-t[...,None]*d,axis=-1)-(r1+(r2-r1)*t)
def sup(P,c,r,p):
    q=np.abs(P-V(*c)); r=V(*r); f=((q/r)**p).sum(-1)**(1/p); l=np.linalg.norm(q,axis=-1); return l*(1-1/np.maximum(f,1e-4))
def rot(ax,deg):
    a=np.radians(deg); c,s=np.cos(a),np.sin(a); return np.array({'x':[[1,0,0],[0,c,-s],[0,s,c]],'y':[[c,0,s],[0,1,0],[-s,0,c]],'z':[[c,-s,0],[s,c,0],[0,0,1]]}[ax],F)
def spline(pts,n):
    P=np.array(pts,float); P=np.vstack([2*P[0]-P[1],P,2*P[-1]-P[-2]]); out=[]
    for i in range(1,len(P)-2):
        a,b,c,d=P[i-1:i+3]
        for t in np.arange(n)/n: out.append(.5*((2*b)+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
    out.append(P[-2]); return np.array(out)
class Loft:
    """Stack of super-ellipses: rows of (z, half width, front y, back y[, centre x])."""
    def __init__(s,rows,n=2.35,z0=0):
        a=np.array(rows,float); s.z=a[:,0]+z0; s.f=[Pchip(s.z,a[:,i]) for i in range(1,a.shape[1])]; s.n=n
    def __call__(s,P,side=1):
        z=np.clip(P[...,2],s.z[0],s.z[-1]); a,yf,yb=(f(z).astype(F) for f in s.f[:3]); cx=s.f[3](z).astype(F)*side if len(s.f)>3 else 0
        x=np.abs(P[...,0]-cx); y=np.abs(P[...,1]-(yf+yb)/2); b=(yb-yf)/2; f=((x/a)**s.n+(y/b)**s.n)**(1/s.n); l=np.hypot(x,y)
        d=l-l/np.maximum(f,1e-4); d=np.where(l<1e-4,-np.minimum(a,b),d); return np.maximum(d*.85,np.abs(P[...,2]-z)+np.where(P[...,2]==z,-1,0))
ab=lambda P:np.stack([np.abs(P[...,0]),P[...,1],P[...,2]],-1)
st=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((np.asarray(x,float)-a)/(b-a),0,1))
def evaluate(f,pts,chunk=400000): return np.concatenate([f(pts[i:i+chunk].astype(F)) for i in range(0,len(pts),chunk)])
def sculpt(n,f,lo,hi,h,keep=None):
    """distance field -> (vertices, triangles wound outwards); keep: also saves the field as build/sdf_<keep>.npz"""
    t=time.time(); ax=[np.arange(l,u+h,h,dtype=F) for l,u in zip(lo,hi)]; G=np.empty([len(a) for a in ax],F); X,Y=np.meshgrid(ax[0],ax[1],indexing='ij')
    for k in range(0,len(ax[2]),24):
        z=ax[2][k:k+24]; P=np.stack([np.repeat(X[...,None],len(z),2),np.repeat(Y[...,None],len(z),2),np.broadcast_to(z,X.shape+(len(z),))],-1).astype(F); G[:,:,k:k+24]=f(P)
    if keep: np.savez(B(f'sdf_{keep}.npz'),G=G,lo=np.array(lo,F),h=F(h))
    v,t3,_,_=marching_cubes(G,0,spacing=(h,)*3); v+=np.array(lo); print(f'{n:9s} grid {G.shape} -> {len(t3)} tris {time.time()-t:.1f}s',flush=True); return v.astype(F),t3[:,::-1].astype(np.int32)
def loop(P,n):
    """quads between rows of n points that run once round"""
    return np.concatenate([np.stack([np.arange(n)+k*n,(np.arange(n)+1)%n+k*n,(np.arange(n)+1)%n+(k+1)*n,np.arange(n)+(k+1)*n],1) for k in range(len(P)//n-1)])
# ---------------------------------------------------------------- feet: a shoe is built in its own frame (x across, y to the heel, z up from the ground) and set down here
FOOTX,TOEOUT=.180,18.                                                            # middle of the ankle beside the body axis, how far the toes turn out (degrees)
HEELY,TIPY=.163,-.331                                                           # the shoe from the end of the heel to the tip of the toe
def place(p,side):
    """foot frame -> world; side 1 = his left foot, -1 = his right foot. In both foot frames +x is the outer side."""
    a=math.radians(TOEOUT); c,s=math.cos(a),math.sin(a); p=np.asarray(p); return np.stack([side*(FOOTX+p[...,0]*c-p[...,1]*s),p[...,0]*s+p[...,1]*c,p[...,2]],-1)
def unplace(P,side):
    a=math.radians(TOEOUT); c,s=math.cos(a),math.sin(a); P=np.asarray(P); x=P[...,0]*side-FOOTX; y=P[...,1]; return np.stack([x*c+y*s,-x*s+y*c,P[...,2]],-1)
def lift(y):
    """depth of the extra sole at y (foot frame): LIFT under the heel, LIFT*FORE under the ball of the foot"""
    return LIFT*np.interp(y,[-.20,-.05,.10],[FORE,FORE+.06,1.])
# ---------------------------------------------------------------- arms: arm frame = x along the arm from the shoulder, y = to his back, z = out of the back of the hand. In the rest pose they are ARM degrees below the horizontal
ARM=45.; SH=(.222,.006,1.141); L1,L2=.215,.190; WR=L1+L2                        # shoulder joint (his left), upper arm, forearm, wrist
def armspace(P,side):
    """world -> arm frame"""
    Q=np.stack([P[...,0]*side,P[...,1],P[...,2]],-1)-V(*SH); a=np.radians(ARM); c,s=np.cos(a),np.sin(a); return np.stack([Q[...,0]*c-Q[...,2]*s,Q[...,1],Q[...,0]*s+Q[...,2]*c],-1).astype(F)
def armworld(q,side):
    """arm frame -> world"""
    a=np.radians(ARM); c,s=np.cos(a),np.sin(a); v=np.stack([q[...,0]*c+q[...,2]*s,q[...,1],-q[...,0]*s+q[...,2]*c],-1)+np.array(SH); return v*[side,1,1]
