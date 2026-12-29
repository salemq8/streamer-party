"""Salem at the wheel without Unity: what KartDriverRig.Pose()/Human() (KartVisual.cs) and HumanLimbs.cs do with a driver after his clip, line by line in numpy (the same twin as ../Dahoom/dah_ride.py, with the extra sole). ride_view.py draws it, ride_clear.py measures distances.
Kart space of the car scripts: metres, x = the car's left, y = to the back, z up, origin on the ground in the middle of the car. STD: the numbers of Omar and Dhari; CAR: Salem's own. They must be the same as in his KartHuman (Kart.cs): csharp() writes them out."""
import numpy as np, math, json, os
import sal_pose as PO
from sal_pose import aa, unit, diff, half, ID, A_
from sal_base import HERE
SRC=os.environ.get('SALEM',HERE); B=lambda n:os.path.join(SRC,'build',n)          # another folder with build/ and textures/ can stand in: a copy that keeps still while the model is being remade
# ---------------------------------------------------------------- the numbers of the game: size, hips, steering wheel, ankles, grip (Unity axes: x right, y up, z ahead)
STD=dict(size=.68,seat=(0,.445,-.145),wheel=(0,.665,.195),tilt=28,rim=.135,tube=.021,gripin=.072,gripdown=.064,roll=34,follow=.55,turn=33,ankle=(.118,.300,.095),foot=(10,-24),kneepole=(.45,1,.35),pole=(.55,-1,-.25),lean=4,liftl=0.)
LIFTL=.0754                                                                      # his left ankle stands so much higher above the sole than the right one (contact offsets .1934 and .1180)
CAR=dict(STD,wheel=(0,.670,.146),tilt=27,gripin=.096,gripdown=.066,roll=18,follow=.25,turn=28,ankle=(.112,.368,.085),foot=(-8,-22),pole=(1.3,-1,-.2),liftl=LIFTL)          # his arms are a tenth shorter than those of the others, so the wheel stands five centimetres closer (its hub still sits on the end of the column) and turns less; the shoes turn out by themselves (18 degrees in the model), the heels rest on the front edge of the seat
M=np.array([[-1.,0,0],[0,0,1],[0,-1,0]])                                         # Blender -> Unity; its transpose leads back
def AA(g,a): return aa(a,math.radians(g))                                        # Quaternion.AngleAxis
def look(f,u): z=unit(A_(f)); x=unit(np.cross(A_(u),z)); return np.stack([x,np.cross(z,x),z],1)       # Quaternion.LookRotation
def ss(a,c,x): x=max(0,min(1,(x-a)/(c-a))); return x*x*(3-2*x)
def flat(v,n): n=unit(n); return v-n*(v@n)                                       # Vector3.ProjectOnPlane
def angle(a,b): return math.degrees(math.atan2(np.linalg.norm(np.cross(a,b)),a@b))
def signed(a,b,ax): return angle(a,b)*(1 if np.cross(a,b)@ax>=0 else -1)
def slerp(a,b,k): return half(b@a.T,k)@a if k<1 else b
def vslerp(a,b,k): g=math.radians(angle(a,b)); return a if g<1e-6 else (a*math.sin((1-k)*g)+b*math.sin(k*g))/math.sin(g)
def reach(a,l1,l2,target,pole): v=target-a; d=max(abs(l1-l2)+.002,min(np.linalg.norm(v),l1+l2-.002)); v=unit(v); n=unit(flat(pole,v)); k=max(-1,min(1,(l1*l1+d*d-l2*l2)/(2*l1*d))); e=v*(k*l1)+n*(math.sqrt(max(0,1-k*k))*l1); return unit(e),unit(v*d-e)
class Rig:
    """the bones of the model in Unity's axes: how far every bone is turned from its rest pose (D, model space) and where it is"""
    def __init__(s,pose):
        s.at={n:M@h for n,h in PO.HD.items()}; s.D={n:M@pose.d(n)@M.T for n in PO.BL}; s.k=dict(pose.scale); s.loc=M@A_(pose.loc); s.off={n:s.D[PO.PA[n]].T@M@A_(o) for n,o in pose.off.items()}; s.info={}; s.origin=np.zeros(3); s.size=1.
        s.kids={n:[c for c in PO.BL if PO.PA[c]==n] for n in PO.BL}
    def sc(s,n): p=PO.PA[n]; return (s.sc(p) if p else 1.)*s.k.get(n,1)
    def pos(s,n):
        p=PO.PA[n]
        if p is None: return s.at[n].copy()
        return s.pos(p)+s.D[p]@(s.at[n]-s.at[p]+s.off.get(n,0))*s.sc(p)+(s.loc if n=='pelvis' else 0)
    def under(s,n): return [n]+[x for c in s.kids[n] for x in s.under(c)]
    def turn(s,n,ax,deg):
        """the game turns a bone about an axis of the kart: everything that hangs on it comes along"""
        R=AA(deg,ax)
        for c in s.under(n): s.D[c]=R@s.D[c]
    def set(s,n,d):
        """HumanLimbs.Set: only this bone gets the new rotation, its children keep their pose against it"""
        R=d@s.D[n].T
        for c in s.under(n): s.D[c]=R@s.D[c]
    def world(s,n): return s.origin+s.pos(n)*s.size                              # in the kart, metres
    def model(s,p): return (A_(p)-s.origin)/s.size
    # ---- HumanLimbs.cs
    def arm(s,i,wrist,finger,back,pole,w=1):
        S='.L' if i==0 else '.R'; X0=unit(s.at['lowerarm'+S]-s.at['upperarm'+S]); Z0=unit(flat(A_(0,1,0),X0)); l1=np.linalg.norm(s.at['lowerarm'+S]-s.at['upperarm'+S]); l2=np.linalg.norm(s.at['hand'+S]-s.at['lowerarm'+S]); wrist=s.model(wrist)
        now=s.D['hand'+S]; want=slerp(now,look(finger,back)@look(X0,Z0).T,w); wrist=s.pos('hand'+S)*(1-w)+wrist*w; finger=want@X0
        C0=s.D['chest']; clip=s.D['shoulder'+S]; up,_=reach(s.pos('upperarm'+S),l1,l2,wrist,pole); h=C0.T@up; fl=A_(math.copysign(1,X0[0]),0,0); fw,rise=24*ss(.25,1,h[2])-10*ss(.25,1,-h[2]),26*ss(-.15,.95,h[1])
        rule=C0@AA(fw,np.cross(fl,A_(0,0,1)))@AA(rise,np.cross(fl,A_(0,1,0))); C=slerp(clip,rule,w); s.set('shoulder'+S,C)
        sh=s.pos('upperarm'+S); far=np.linalg.norm(wrist-sh)/(l1+l2); up,low=reach(sh,l1,l2,wrist,pole)
        if w<.999: e0=unit(s.pos('lowerarm'+S)-sh); up,low=reach(sh,l1,l2,wrist,vslerp(e0,unit(pole),w))
        U=diff(C@X0,up)@C; L=diff(up,low)@U; g=angle(low,finger)
        if g>PO.WMAX: f=half(diff(low,finger),PO.WMAX/g)@low; want=diff(finger,f)@want; finger=f
        sw=diff(low,finger); t=PO.turnof(L.T@sw.T@want,X0); T=lambda k:aa(X0,math.radians(t*k)); s.info[S]=dict(twist=t,bend=min(g,PO.WMAX),asked=g,reach=far,elbow=180-angle(up,low),shoulder=(fw,rise))
        s.set('deltoid'+S,half(U@C.T)@C); s.set('upperarm'+S,U); s.set('uptwist'+S,U@T(.16)); s.set('elbow'+S,half(L@U.T)@U@T(.30)); s.set('lowerarm'+S,L@T(.42)); s.set('lowtwist'+S,L@T(.72)); s.set('wrist'+S,half(sw)@L@T(1)); s.set('hand'+S,want)
    def leg(s,i,ankle,pole,foot):
        S='.L' if i==0 else '.R'; ankle=s.model(ankle); a,k,f=(s.at[n+S] for n in ('upperleg','lowerleg','foot')); P=s.D['pelvis']; l1,l2=np.linalg.norm(k-a),np.linalg.norm(f-k); o=s.pos('upperleg'+S); up,low=reach(o,l1,l2,ankle,pole); s.info['leg'+S]=dict(reach=np.linalg.norm(ankle-o)/(l1+l2),knee=180-angle(up,low))
        U=diff(P@unit(k-a),up)@P; L=diff(U@unit(f-k),low)@U; s.set('hip'+S,half(U@P.T)@P); s.set('upperleg'+S,U); s.set('knee'+S,half(L@U.T)@U); s.set('lowerleg'+S,L); s.set('foot'+S,foot)
    # ---- KartDriverRig.Pose()
    def sit(s,c,steer=0.,wheel=None,accel=0.,ik=1.,wob=0.,arms=True):
        """steer: what the rig is told (-1..1, 1.15 in a drift), wheel: turn of the steering wheel in degrees as Unity counts it (negative = to the right), ik 1 = hands on the rim, 0 = as in the clip"""
        right,up,fwd=ID; wt=-steer*c['turn'] if wheel is None else wheel; s.size=c['size']; s.origin=np.zeros(3)
        hf=flat(s.world('upperleg.R')-s.world('upperleg.L'),up); f=np.cross(hf,up); s.turn('pelvis',up,max(-90,min(90,signed(f,fwd,up)))); s.origin=A_(c['seat'])-s.world('pelvis')
        s.turn('spine',right,-accel*5); s.turn('chest',fwd,-steer*6+wob); s.turn('spine',right,c['lean']+abs(wt)*.14); s.turn('spine',up,-wt*.24*ik); s.turn('head',up,steer*26); s.turn('head',fwd,steer*5-wob*1.6)
        s.W=AA(c['tilt'],right)@AA(wt,fwd); s.hub=A_(c['wheel']); s.err=0
        for i in (0,1):
            side=-1 if i==0 else 1; F=footturn(c,side); s.leg(i,ankle(c,side),A_(*c['kneepole'])*[side,1,1],F)
            if not arms: continue
            wrist,finger,back=hold(c,side,wt); s.arm(i,wrist,finger,back,A_(*c['pole'])*[side,1,1],ik); s.err=max(s.err,np.linalg.norm(s.world('hand'+'.L.R'[2*i:2*i+2])-wrist)) if ik>.99 else s.err
        return s
    def skin(s,v,w):
        o=np.zeros((len(v),3)); u=np.asarray(v,float)@M.T
        for j,n in enumerate(PO.BL):
            k=w[:,j]; m=k>0
            if m.any(): o[m]+=((u[m]-s.at[n])@s.D[n].T*s.sc(n)+s.pos(n))*k[m,None]
        return (o*s.size+s.origin)@M                                              # back to the axes of the car scripts
def footturn(c,side): return AA(side*c['foot'][0],ID[1])@AA(c['foot'][1],ID[0])
def ankle(c,side):
    """KartDriverRig.Human(): where the ankle goes (kart, Unity axes); the left one is raised along the foot by the extra sole, so that both soles lie in one plane"""
    a=A_(*c['ankle'])*[side,1,1]; return a+footturn(c,side)[:,1]*(c['liftl']*c['size'] if side<0 else 0)
def hold(c,side,wt):
    """KartDriverRig.Human(): where one hand goes: wrist, fingers, back of the hand (Unity axes, kart space)"""
    up,fwd,right=ID[1],ID[2],ID[0]; W=AA(c['tilt'],right)@AA(wt,fwd); ahead=W[:,2]; rim=A_(c['wheel'])+W[:,0]*side*c['rim']; outer=AA(-wt*c['follow'],ahead)@W[:,0]*side; r=math.radians(c['roll']); finger=ahead*math.cos(r)-outer*math.sin(r); back=outer*math.cos(r)+ahead*math.sin(r); return rim+(back*c['gripdown']-finger*c['gripin'])*c['size'],finger,back
# ---------------------------------------------------------------- the figure
_D=None
def model():
    """parts of build/model.npz with their skin: (group, name, index, v, q, w)"""
    global _D
    if _D is None:
        d=np.load(B('model.npz')); PO.setup(json.loads(str(d['bones']))); _D=[(g,n,i,d[f'{i}_v'].astype(float),d[f'{i}_q'].astype(np.int64),d[f'{i}_w'].astype(float)) for i,(g,n,_) in enumerate(json.loads(str(d['names'])))]
    return _D
def clip(name,t):
    """a moment of a clip: name of a function in sal_seat.py or sal_clips.py"""
    import sal_seat as SEAT, sal_clips as CL
    model(); p=PO.Pose(); getattr(SEAT if hasattr(SEAT,name) and name in ('drive','cheer') else CL,name)(p,t); return p
def mix(p,q,k):
    """two clips half way through a cross-fade: every bone's own turn against its parent, place and scale are blended"""
    o=PO.Pose(); o.loc=A_(p.loc)*(1-k)+A_(q.loc)*k
    for n in PO.BL:
        P=PO.PA[n]; a,b=((x.d(P).T if P else ID)@x.d(n) for x in (p,q)); o.D[n]=(o.d(P) if P else ID)@slerp(a,b,k); o.scale[n]=p.scale.get(n,1)*(1-k)+q.scale.get(n,1)*k
    return o
def fade(sec,a=('drive',0.,90),b=('cheer',0.,42),c=None,length=.25,cheer=True,**kw):
    """sec seconds after the game has begun to cheer (cheer=False: has stopped): KartDriverRig.Cheer() fades the clips in .25 s while the hands leave the rim (or come back) within .2 s"""
    at=lambda x:x[1]+2*math.pi*sec*30/x[2]; k=min(1,sec/length); ik=1-min(1,5*sec) if cheer else min(1,5*sec); return Rig(mix(clip(a[0],at(a)),clip(b[0],at(b)),k)).sit(c or CAR,ik=ik,**kw)
def seated(name='drive',t=0.,c=None,**k): return Rig(clip(name,t)).sit(c or CAR,**k)
def mesh(r):
    """[(group, name, index in model.npz, vertices in the kart, faces)]"""
    return [(g,n,i,r.skin(v,w),q) for g,n,i,v,q,w in model()]
def wheelmesh(c,wt,n=96,m=24):
    """the rim alone, in the kart (x left, y back, z up)"""
    a,b=np.meshgrid(np.linspace(0,2*np.pi,n,endpoint=False),np.linspace(0,2*np.pi,m,endpoint=False),indexing='ij'); R,r=c['rim'],c['tube']; p=np.stack([(R+r*np.cos(b))*np.cos(a),(R+r*np.cos(b))*np.sin(a),r*np.sin(b)],-1).reshape(-1,3); W=AA(c['tilt'],ID[0])@AA(wt,ID[2]); i,j=np.meshgrid(np.arange(n),np.arange(m),indexing='ij'); k=lambda x,y:((x%n)*m+y%m).ravel(); return (p@W.T+A_(c['wheel']))@M,np.stack([k(i,j),k(i+1,j),k(i+1,j+1),k(i,j+1)],1)
def csharp(c=None):
    """the initialiser for Kart.cs: only what differs from the standard numbers"""
    c=c or CAR; f=lambda x:('%.4f'%x).rstrip('0').rstrip('.')+('f' if x!=int(x) else ''); vec=lambda v:'new Vector%d(%s)'%(len(v),', '.join(f(x) for x in v)); N=(('size','size'),('seat','seat'),('lean','lean'),('wheel','wheel'),('tilt','tilt'),('rim','rim'),('turn','turn'),('gripin','gripIn'),('gripdown','gripDown'),('roll','roll'),('follow','follow'),('ankle','ankle'),('foot','foot'),('kneepole','knee'),('pole','elbow'),('liftl','liftL'))
    return 'new KartHuman { '+', '.join(n+' = '+(vec(c[k]) if isinstance(c[k],tuple) else f(c[k])) for k,n in N if c[k]!=STD[k])+' }'
if __name__=='__main__': print(csharp())
