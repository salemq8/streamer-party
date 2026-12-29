"""Salem's bare forearm with hand: distance field, joints, skin weights, named shapes and paint of his LEFT hand (the right one is its mirror image).
Hand frame = arm frame of sal_base minus (WR,0,0): wrist at the origin, x to the fingers, y to the little finger (thumb at -y), z out of the back of the hand."""
import numpy as np, math, sys, time
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.interpolate import CubicSpline
from sal_base import F,V,B,smin,ell,cone,Pchip,st,sculpt
NAMES=('index','middle','ring','pinky')
# knuckle (centre of the joint), heading in the palm plane (deg), lengths of the three links, radius at the knuckle and at the tip
FING={'index':((.0885,-.0590,.007),-9.0,(.0485,.0325,.0245),.0238,.0275),'middle':((.1050,-.0135,.010),4.0,(.0465,.0330,.0245),.0238,.0281),
      'ring':((.0965,.0305,.008),17.5,(.0410,.0295,.0225),.0234,.0275),'pinky':((.0705,.0668,.003),32.5,(.0340,.0235,.0180),.0228,.0262)}
REST=(10.,38.,24.)                                                           # curl of the modelled hand: loosely bent, near the hanging hand, half way between the open hand and the fist
TR=(.0340,.0285,.0288,.0292)
def ax(v,deg):
    """rotation about an axis (degrees)"""
    v=np.asarray(v,float); v=v/np.linalg.norm(v); a=np.radians(deg); K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); return np.eye(3)*np.cos(a)+K*np.sin(a)+np.outer(v,v)*(1-np.cos(a))
def az(a,e): a,e=np.radians(a),np.radians(e); return np.array([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)])      # direction from its angle in the palm plane (thumb side negative) and out of the back of the hand
THUMB=[np.array([.0200,-.0400,-.0180])]                                      # the thumb: four points, modelled half way between the open and the hanging hand
for _l,_a,_e in ((.0540,-50,-21),(.0293,-47,-20),(.0239,-44,-17)): THUMB.append(THUMB[-1]+_l*az(_a,_e))
def lat(n): return ax((0,0,1),FING[n][1]*.55)@np.array([0,1.,0])             # a finger curls round this axis
def joints(n):
    """knuckle, middle joint, last joint, centre of the tip"""
    if n=='thumb': return [np.array(p,float) for p in THUMB]
    b,a,l,_,_=FING[n]; a=np.radians(a); d=np.array([np.cos(a),np.sin(a),0]); p=np.array(b,float); out=[p]; k=0
    for L,r in zip(l,REST): k+=r; p=p+L*(ax(lat(n),k)@d); out.append(p)
    return out
def radii(n): return TR if n=='thumb' else tuple(np.linspace(FING[n][3],FING[n][4],4))
# ---------------------------------------------------------------- the form
BALL=ax((0,0,1),-38)                                                         # the ball of the thumb lies along the thumb
FW=Pchip([-.26,-.215,-.150,-.103,-.070,-.037,-.005,.020,.040,.060],[.0870,.0870,.0860,.0835,.0800,.0745,.0700,.0630,.0510,.0340])     # forearm: half width across (y); it ends inside the palm
FT=Pchip([-.26,-.215,-.150,-.098,-.065,-.033,.000,.020,.040,.060],[.0790,.0790,.0780,.0735,.0700,.0655,.0615,.0585,.0500,.0340])      # and half thickness (z)
def fore(h):
    x=np.clip(h[...,0],-.26,.06); a,b=FW(x).astype(F),FT(x).astype(F); y,z=h[...,1],h[...,2]; f=((np.abs(y)/a)**2.2+(np.abs(z)/b)**2.2)**(1/2.2); l=np.hypot(y,z); d=np.where(l<1e-4,-np.minimum(a,b),l-l/np.maximum(f,1e-4)); return np.maximum(d*.90,np.maximum(h[...,0]-.060,-.215-h[...,0]))
def chain(h,p,r,k=.004):
    d=cone(h,p[0],p[1],r[0],r[1])
    for i in range(1,len(p)-1): d=smin(d,cone(h,p[i],p[i+1],r[i],r[i+1]),k)
    return d
def ray(h,P,A,C,l,s0,k=.005,n=3.):
    """rounded chain with a full oval section: A half width along l, C half height; also the length along the chain, measured from point s0"""
    l=V(*l); d=None; L=np.concatenate([[0],np.cumsum([np.linalg.norm(np.subtract(b,a)) for a,b in zip(P,P[1:])])]); L=L-L[s0]
    for i in range(len(P)-1):
        a=V(*P[i]); e=V(*P[i+1])-a; m=np.linalg.norm(e); e=e/m; b=l-e*(l@e); b=b/np.linalg.norm(b); q=h-a; w=q@e; t=np.clip(w,0,m); o=w-t; u=np.abs(q@b); v=np.sqrt(np.maximum((q*q).sum(-1)-u*u-w*w,0)); t=t/m; aa=A[i]+(A[i+1]-A[i])*t; c=C[i]+(C[i+1]-C[i])*t
        f=np.sqrt(((u/aa)**n+(v/c)**n)**(2/n)+(o/np.sqrt(aa*c))**2); r=np.linalg.norm(np.stack([u,v,o],-1),axis=-1); g=np.where(f<.05,-np.minimum(aa,c),r-r/np.maximum(f,.05)); s=L[i]+t*(L[i+1]-L[i])
        if d is None: d,S,D=g,s,g
        else: S=np.where(g<D,s,S); D=np.minimum(D,g); d=smin(d,g,k)
    return d,S
def palm(h):
    """back of the hand, heel under the little finger, ball of the thumb"""
    d=ell(h,(.040,.002,.010),(.073,.064,.049)); d=smin(d,ell(h,(.031,.047,-.020),(.0385,.039,.041)),.014); return smin(d,ell(h,(.0445,-.0605,-.024),(.0415,.041,.040),BALL),.014)
def bow(P,A,C,k=.42):
    """the same chain with cut corners at the two bends: a bent finger is one round curve"""
    for i in (4,3):
        a,b,c=P[i-1:i+2]; q,r=b+(a-b)*k,b+(c-b)*k; P[i:i+1]=[q,(q+r+2*b)/4,r]
        for R in (A,C): R[i:i+1]=[R[i]+(R[i-1]-R[i])*k,R[i],R[i]+(R[i+1]-R[i])*k]
    return P,A,C
def finger(h,n):
    """one finger with its part of the palm"""
    p=joints(n); r=radii(n); K=p[0]; i=NAMES.index(n); a=np.radians(FING[n][1]); u=np.array([np.cos(a),np.sin(a),0]); o=np.array([0,0,-.003])
    return ray(h,*bow([np.array([.008,(i-1.5)*.012,0]),K-u*.030+o,K+o]+p[1:],[.050,.0300,r[0]+.0008]+list(r[1:]),[.050,.0440,.0385,r[1]*1.03,r[2],r[3]*.97]),lat(n),2,.0018)
WEB=[.0107,.0010,.0000,.0]                                                     # how far in front of the knuckles the hand ends between the fingers
def arch(h):
    """the hand between the knuckles, up to the bottoms of the gaps"""
    d=None
    for z,f,r in ((0,0,0),(.0165,.0050,.0085),(-.0085,.0080,.0085)):
        g=chain(h,[np.array(FING[n][0])+(w+f)*np.array([np.cos(np.radians(FING[n][1])),np.sin(np.radians(FING[n][1])),0])+[0,0,z] for n,w in zip(NAMES,WEB)],[FING[n][3]+.0004-r for n in NAMES],.006); d=g if d is None else smin(d,g,.006)
    return d
def shape(h):
    """signed distance of hand and forearm"""
    h=np.asarray(h,F); p=smin(palm(h),fore(h),.010); p=smin(p,arch(h),.016); f=[finger(h,n) for n in NAMES]; d,s=f[0]
    for g,t in f[1:]: d=smin(d,g,.0015); s=np.where(g<d+.001,t,s)
    k=.0030+.0170*st(.024,-.004,s); d=smin(d,p,k.astype(F)); t=chain(h,joints('thumb'),TR,.008); k=.0030+.0110*st(.082,.050,(h-V(*THUMB[0]))@V(*(THUMB[1]-THUMB[0]))/.054)*st(.030,.010,t); return smin(d,smin(t,p,.022),k.astype(F))
# ---------------------------------------------------------------- skin weights
TB=.012                                                                      # the skin between thumb and index finger belongs to the hand
WJ=.75                                                                       # half length of the bend at the finger joints, in radii
def bones(): return [n+str(k) for n in NAMES+('thumb',) for k in (1,2,3)]
def weights(h):
    """(n,16): hand, then index1..3, middle1..3, ring1..3, pinky1..3, thumb1..3; rows sum to one, at most four bones"""
    h=np.asarray(h,float); D=[]; W=[]
    for n in NAMES+('thumb',):
        p=joints(n); r=radii(n); d=np.full(len(h),9.)
        for a,b,ra,rb in zip(p,p[1:],r,r[1:]): t=np.clip((h-a)@(b-a)/((b-a)@(b-a)),0,1); d=np.minimum(d,np.linalg.norm(h-a-t[:,None]*(b-a),axis=1)-(ra+(rb-ra)*t))
        u=[(b-a)/np.linalg.norm(b-a) for a,b in zip(p,p[1:])]; e=lambda a,b:(a+b)/np.linalg.norm(a+b); s=[(h-p[0])@u[0],(h-p[1])@e(u[0],u[1]),(h-p[2])@e(u[1],u[2])]
        k0=st(-.016,.024,s[0]) if n!='thumb' else st(-.004,.046,s[0])*st(-.010,.024,h[:,0]); k1=st(-r[1]*WJ,r[1]*WJ,s[1]); k2=st(-r[2]*WJ,r[2]*WJ,s[2]); D.append(d); W.append(np.stack([k0*(1-k1),k0*k1*(1-k2),k0*k1*k2],1))
    D=np.array(D); D[4]+=TB; m=np.stack([np.prod([st(-.009,.009,D[j]-D[i]) for j in range(5) if j!=i],0) for i in range(5)]); m/=np.maximum(m.sum(0),1e-6); o=np.concatenate([m[i][:,None]*W[i] for i in range(5)],1); o=np.concatenate([1-o.sum(1,keepdims=True),o],1)
    o=np.maximum(o-np.sort(o,1)[:,-5:-4],0)*(o>.004); return o/o.sum(1,keepdims=True)                     # four bones at most; a bone that drops out does so smoothly
# ---------------------------------------------------------------- named shapes: curl of the three joints of every finger (degrees from the straight finger), spread between the fingers, directions of the thumb links
def _f(a,b,c,step=(0,0,0)): return [[a+step[0]*i,b+step[1]*i,c+step[2]*i] for i in range(4)]
_u=lambda a,b:tuple((np.array(b)-np.array(a))/np.linalg.norm(np.array(b)-np.array(a)))
SHAPES={
 'rest':  dict(curl=_f(*REST),spread=0,thumb=[_u(a,b) for a,b in zip(THUMB,THUMB[1:])]),
 'relax': dict(curl=[[14,28,24],[16,31,24],[19,34,24],[15,29,14]],spread=-20.,thumb=[az(-40,-32),az(-34,-31),az(-20,-22)]),        # hanging: fingers a little bent, the thumb stands off them (Turnaround/000_Front.png)
 'open':  dict(curl=_f(-2,3,3),spread=1.,thumb=[(.60,-.79,-.12),(.56,-.82,-.05),(.55,-.83,0)]),
 'flat':  dict(curl=_f(3,18,10),spread=-11.,thumb=[(.62,-.71,-.33),(.76,-.60,-.24),(.80,-.56,-.20)]),
 'fist':  dict(curl=[[80,92,50],[82,92,50],[85,92,50],[88,94,50]],spread=-11.,thumb=[az(-48,-46),az(6,-36),az(66,-8)]),        # raised in Details/Celebrate.png: round knuckles on top, the thumb across them
 'thumb': dict(curl=[[54,104,48],[56,105,48],[59,106,48],[62,107,48]],spread=-7.,thumb=[az(-68,-8),az(-82,-3),az(-95,2)]),
 'grip':  dict(curl=[[24,23,23],[38,26,25],[40,22,20],[31,17,11]],spread=-10.,thumb=[az(-43,-40),az(-71,-41),az(-62,-36)]),            # round RIM
 'knee':  dict(curl=[[34,17,8],[34,18,8],[33,17,8],[31,14,7]],spread=-7.5,thumb=[az(-60,-8),az(-50,-5),az(-45,-2)]),
 'clap':  dict(curl=_f(1,3,2),spread=-10.5,thumb=[(.80,-.60,-.05),(.93,-.36,-.03),(.97,-.24,0)]),
}
RIM=((.098,0.,-.068),(-.242,.970,0.),.031)                                    # the tube the 'grip' closes round: a point of its middle line, its direction, its radius
def blend(a,b=None,k=0):
    """shape a, moved towards shape b by k; names or dicts"""
    A=SHAPES[a] if isinstance(a,str) else a
    if b is None or k<=0: return A
    C=SHAPES[b] if isinstance(b,str) else b; m=lambda x,y:np.asarray(x,float)*(1-k)+np.asarray(y,float)*k; return dict(curl=m(A['curl'],C['curl']),spread=float(m(A['spread'],C['spread'])),thumb=m(A['thumb'],C['thumb']))
def swing(a,b):
    a,b=(np.asarray(x,float)/np.linalg.norm(x) for x in (a,b)); c=np.cross(a,b); s=np.linalg.norm(c); return ax(c,np.degrees(np.arctan2(s,a@b))) if s>1e-9 else np.eye(3)
def frames(shape):
    """rotation and place of every bone of the posed hand, the way Pose.fingers() turns them: [(M, posed joint, joint at rest)] in the order of weights()"""
    S=blend(shape); T=[(np.eye(3),np.zeros(3),np.zeros(3))]
    for i,n in enumerate(NAMES):
        p=joints(n); q=p[0]; M=ax((0,0,1),S['spread']*(i-1.5)); l=lat(n)
        for k in range(3): M=M@ax(l,S['curl'][i][k]-REST[k]); T.append((M,q,p[k])); q=q+M@(p[k+1]-p[k])
    p=joints('thumb'); q=p[0]; M=np.eye(3)
    for k in range(3): r=p[k+1]-p[k]; M=swing(M@r,S['thumb'][k])@M; T.append((M,q,p[k])); q=q+M@r
    return T
def posed(n,shape):
    """the four joints of a finger in a shape"""
    T=frames(shape); i=1+3*(NAMES+('thumb',)).index(n); p=joints(n); return [T[i][1],T[i+1][1],T[i+2][1],T[i+2][1]+T[i+2][0]@(p[3]-p[2])]
def bend(v,w,shape,side=1):
    """vertices of the hand (hand frame) in a shape, linear blend skinning; side -1: the mirrored right hand (thumb at +y)"""
    m=np.array([1,side,1.]); v=np.asarray(v,float)*m; o=np.zeros_like(v)
    for j,(M,q,p) in enumerate(frames(shape)): o+=w[:,j:j+1]*((v-p)@M.T+q)
    return o*m
# ---------------------------------------------------------------- mesh: loops of quads round the forearm, the palm and every finger, laid on the surface of shape()
XR=[-.215,-.186,-.158,-.132,-.108,-.086,-.066,-.048,-.032,-.018,-.006]          # hoops of the forearm; the last one is row 0 of the palm
NC=46; ROWS=12; TROW=4                                                          # columns round the hand, rows of the palm, row where the thumb begins (it takes the place of 4 x 4 quads)
ROWU=np.array([0,.062,.128,.20,.285,.375,.465,.555,.645,.735,.825,.915,1.])     # wanted places of the rows between wrist and fingers
_n=lambda x:x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-9)
def project(v,it=4,mx=.02,e=.0008):
    """onto the surface of the distance field"""
    v=np.asarray(v,float).copy()
    for _ in range(it):
        g=np.stack([(shape(v+d)-shape(v-d)).astype(float) for d in np.eye(3)*e],1)/(2*e); s=(shape(v).astype(float)/np.maximum((g*g).sum(1),.25))[:,None]*g; v-=s*np.minimum(1,mx/np.maximum(np.linalg.norm(s,axis=1,keepdims=True),1e-9))
    return v
def cast(c,D,q):
    """distances along the rays c + q*D where they leave the hand; -1: never"""
    d=shape((c+D[:,None]*q[None,:,None]).astype(F)); o=(d[:,:-1]<0)&(d[:,1:]>=0); k=o.argmax(1); i=np.arange(len(D)); return np.where(o.any(1),q[k]+(q[1]-q[0])*d[i,k]/(d[i,k]-d[i,k+1]),-1.),d
class Line:
    """smoothed centre line of a finger, s = length from the knuckle: at(s) = place, direction, sideways (to the little finger), up (back of the hand)"""
    def __init__(s,n):
        p=joints(n); d0=_n(p[1]-p[0]) if n=='thumb' else az(FING[n][1],0); P=np.array([p[0]-.06*d0]+p+[p[3]+.06*_n(p[3]-p[2])]); L=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))])-.06; s.J=L[1:5]; s.r=radii(n)
        s.g=np.arange(L[0],L[-1],.0005); s.C=gaussian_filter1d(np.stack([np.interp(s.g,L,P[:,i]) for i in range(3)],1),28,axis=0,mode='nearest'); s.T=_n(np.gradient(s.C,axis=0)); s.l=lat(n) if n!='thumb' else np.array([.77,.63,.10])
    def get(s,x,C): return np.stack([np.interp(x,s.g,C[:,i]) for i in range(3)],-1)
    def at(s,x): t=_n(s.get(x,s.T)); e=_n(s.l-t*(s.l@t)); return s.get(x,s.C),t,e,np.cross(t,e)
    def ring(s,x,j):
        """points j = 0..15 of the loop at x: 0..4 back, 4..8 side to the little finger, 8..12 palm side, 12..16 side to the thumb"""
        c,_,e,u=s.at(x); a=np.radians(np.asarray(j)*22.5-45); D=np.cos(a)[:,None]*u+np.sin(a)[:,None]*e; q=np.linspace(0,.055,111); r,d=cast(c,D,q); near=np.interp(x,[s.J[0],s.J[3]],[s.r[0],s.r[3]]); b=(q>near*.7)&(q<near*1.3)
        for i,k in enumerate(np.asarray(j)%16):                                 # a ray that runs into the next finger stops at the thinnest place between them
            if r[i]<0 or r[i]>(.054 if k<5 or 8<k<12 else near*1.45): r[i]=q[b][d[i][b].argmax()]
        return c+D*r[:,None]
    def cap(s,b,th):
        """points of the round tip, b degrees away from the direction of the finger"""
        c=s.at(s.J[3])[0]; _,t,e,u=s.at(s.J[3]+.03); b,th=np.radians(b),np.radians(th); D=np.cos(b)[:,None]*t+np.sin(b)[:,None]*(np.cos(th)[:,None]*u+np.sin(th)[:,None]*e); return c+D*cast(c,D,np.linspace(0,.045,91))[0][:,None]
def gap(A,C):
    """bottom of the gap between two fingers, five points from the back of the hand to the palm: place, way from finger a to finger c, length along both fingers"""
    t=np.arange(-.02,.080,.0005); g=np.arange(-.04,.09,.0005); a,c=A.get(t,A.C),C.get(g,C.C); j=np.linalg.norm(a[:,None]-c[None],axis=2).argmin(1); M=(a+c[j])/2; E=_n(c[j]-a); U=_n(np.cross(A.get(t,A.T)+C.get(g[j],C.T),E)); o=[]
    for l in range(5):
        P=M+U*math.cos(math.radians(45+22.5*l))*.024; d=shape(P.astype(F)).astype(float); k=np.flatnonzero((d[:-1]<0)&(d[1:]>=0)); k=k[0] if len(k) else len(d)-2; o.append((P[k]+(P[k+1]-P[k])*d[k]/(d[k]-d[k+1]),E[k],t[k],g[j[k]]))
    return o
_G=[]
def gaps():
    """the centre lines and the four gaps: index/middle, middle/ring, ring/little finger, thumb/index"""
    if not _G: L=[Line(n) for n in NAMES+('thumb',)]; _G.extend([L,[gap(L[i],L[i+1]) for i in range(3)]+[gap(L[4],L[0])]])
    return _G
def loops():
    """places, quads, name of every vertex: a = forearm (hoop, column), p = palm (row, column; 0..18 back, 19..22 side of the little finger, 23..42 palm side, 43..45 side of the thumb), wa / wb = the two sides of a gap, f = finger (finger, loop, point), t = finger tip"""
    LN,GP=gaps(); V_={}; ph=np.radians(-19*180/NC+np.arange(NC)*360/NC); D=np.stack([0*ph,np.sin(ph),np.cos(ph)],1); N0=len(XR)-1; G=lambda r,c:('a',N0,c%NC) if r==0 else ('p',r,c%NC)
    for r,x in enumerate(XR): x=max(x,-.2145); V_.update({('a',r,c):p for c,p in enumerate(np.array([x,0,0])+D*cast(np.array([x,0,0]),D,np.linspace(.03,.11,161))[0][:,None])})
    def base(i,j):
        """name of point j of the first loop of finger i (4: thumb); the loops of neighbours share the gap"""
        j%=16
        if i==4: return G(TROW+j,0) if j<=4 else G(TROW+4,NC-(j-4)) if j<=8 else G(TROW+12-j,42) if j<=12 else G(TROW,42+j-12)
        if j<=4: return G(ROWS,5*i+j)
        if 8<=j<=12: return G(ROWS,38-5*i+j-8)
        if j<8: return G(ROWS,19+j-4) if i==3 else ('wa',i,j-4)
        return G(ROWS,42+j-12) if i==0 else ('wb',i-1,16-j)
    SB=[]
    for i,L in enumerate(LN):                                                   # where the free finger begins on every side
        A=np.array([(.036,.022,.0195,.015,GP[3][2][2])[i]]*5+[(.026,.022,.022,.0276,.054)[i]]*5); sr=GP[i-1][2][3] if 0<i<4 else A[5]; su=GP[i][2][2] if i<3 else A[0]
        if i<3: A[:5]=[GP[i][l][2] for l in range(5)]
        if 0<i<4: A[5:]=[GP[i-1][l][3] for l in range(4,-1,-1)]
        sj=np.interp(np.arange(17),[4,5,6,7,8,12,13,14,15,16],A); sj[:4]=sj[16]+(sj[4]-sj[16])*np.arange(4)/4; sj=sj[:16]
        if i==3: sj[9:12]-=np.array([.0035,.005,.0035])
        SB.append((sj,(sr+su)/2)); V_.update({base(i,j):L.ring(sj[j],[j])[0] for j in range(16)})
    for i in range(3):
        for l,(p,e,_,_) in enumerate(GP[i]): V_[base(i,4+l)],V_[base(i+1,16-l)]=project([p-e*.0028,p+e*.0028])
    for l in range(5): V_[base(4,4+l)]=GP[3][l][0]
    for c in range(NC):                                                         # the palm: straight rows first
        a,b=V_[G(0,c)],V_[G(ROWS,c)]; V_.update({G(r,c):a+(b-a)*r/ROWS for r in range(1,ROWS) if G(r,c) not in V_ and not(42<c<46 and TROW<r<TROW+4)})
    K=[]; th=np.arange(16)*22.5-45.; ab=[(a,b) for a in (1,2,3) for b in (1,2,3)]; xy=np.array(ab,float)-2
    for i,L in enumerate(LN):
        J=L.J; sj,s0=SB[i]; m,k=((7,5),(7,5),(7,5),(5,4),(0,0))[i]; e=J[1]+.0026*m; S=np.concatenate([np.linspace(s0,e,m+1)[1:],np.linspace(e,J[3],k+1)[1:]]) if i<4 else np.append(np.linspace(s0,J[3]-.007,5)[1:],J[3]+.001); n=len(S)
        for k,x in enumerate(S,1): t=max(0,1-k/5); V_.update({('f',i,k,j):p for j,p in enumerate([L.ring(x+(sj[j]-s0)*t,[j])[0] for j in range(16)] if t else L.ring(x,np.arange(16)))})
        for k,b in ((n+1,66.),(n+2,42.)): V_.update({('f',i,k,j):p for j,p in enumerate(L.cap(b-(4 if b<50 else 1.5)*np.cos(np.radians(th*4)),th))})
        V_.update({('t',i,a,b):p for (a,b),p in zip(ab,L.cap(np.hypot(*xy.T)*19.,np.degrees(np.arctan2(xy[:,0],-xy[:,1]))))}); K.append(n+2)
    f=lambda i,k,j:base(i,j) if k==0 else ('f',i,k,j%16)
    Q=[(('a',r,c),('a',r,(c+1)%NC),('a',r+1,(c+1)%NC),('a',r+1,c)) for r in range(N0) for c in range(NC)]+[(G(r,c),G(r,c+1),G(r+1,c+1),G(r+1,c)) for r in range(ROWS) for c in range(NC) if not(c>=42 and TROW<=r<TROW+4)]
    Q+=[(base(i,4+l),base(i+1,16-l),base(i+1,15-l),base(i,5+l)) for i in range(3) for l in range(4)]
    for i in range(5):
        Q+=[(f(i,k,j),f(i,k,j+1),f(i,k+1,j+1),f(i,k+1,j)) for k in range(K[i]) for j in range(16)]; t=lambda a,b:f(i,K[i],a) if b==0 else f(i,K[i],4+b) if a==4 else f(i,K[i],12-a) if b==4 else f(i,K[i],16-b) if a==0 else ('t',i,a,b); Q+=[(t(a,b),t(a+1,b),t(a+1,b+1),t(a,b+1)) for a in range(4) for b in range(4)]
    V_['end']=np.array([-.215,0,0.]); keys=list(V_); ix={k:n for n,k in enumerate(keys)}                        # a fan closes the end inside the sleeve
    return np.array([V_[k] for k in keys]),np.array([[ix[k] for k in x[::-1]] for x in Q]+[[ix['end'],ix['a',0,c],ix['a',0,(c+1)%NC],-1] for c in range(NC)],np.int32),keys,ix
def slide(v,q,keys,ix,it=160):
    """slides the palm and the beginnings of the fingers along the surface until the quads are regular"""
    free=np.array([k[0]=='p' or (k[0]=='f' and k[2]<(5,5,5,1,4)[k[1]]) for k in keys]); stay=[('p',ROWS,c%NC) for i in range(3) for c in (5*i+4,5*i+5,38-5*i,37-5*i)]+[('p',TROW+4,c%NC) for c in range(42,47)]+[('p',ROWS,c) for c in range(23,28)]; free[[ix[k] for k in stay]]=False      # the gaps stay
    e=np.concatenate([q[:,[0,1]],q[:,[1,2]],np.where(q[:,3:4]>=0,q[:,[2,3]],q[:,[2,0]]),np.where(q[:,3:4]>=0,q[:,[3,0]],q[:,[2,0]])]); e=np.unique(np.sort(e,1),axis=0); a,b=e.T
    row=np.array([k[1]+0. if k[0]=='p' else 0. if k[0]=='a' and k[1]==len(XR)-1 else -1 for k in keys]); fi=np.array([k[0]=='f' for k in keys]); w=np.ones(len(e)); m=(row[a]>=0)&(row[b]>=0)&(np.abs(row[a]-row[b])==1); w[m]=.1/np.diff(ROWU)[np.minimum(row[a],row[b])[m].astype(int)]
    m=fi[a]|fi[b]; w[m]=np.clip(.0065/np.linalg.norm(v[a[m]]-v[b[m]],axis=1),.7,4); e=np.concatenate([e,e[:,::-1]]); w=np.concatenate([w,w]); m=free[e[:,0]]; e,w=e[m],w[m]; I=np.flatnonzero(free); pos=np.full(len(v),-1); pos[I]=np.arange(len(I)); i=pos[e[:,0]]; sw=np.bincount(i,w,len(I))[:,None]; v=v.copy()
    for k in range(it): p=v[I]*.3+np.stack([np.bincount(i,w*v[e[:,1],d],len(I)) for d in range(3)],1)/sw*.7; v[I]=project(p,1) if k%2 or k>it-20 else p
    v[I]=project(v[I]); return v
# ---------------------------------------------------------------- paint
hx=lambda s:np.array([int(s[i:i+2],16)/255 for i in (0,2,4)])
SKIN,SHADE,LINE,DEEP=[hx(c) for c in ('FDB17C','EC945F','CC6C3A','B9582B')]    # flat colours of the drawings: light, shade, inner lines, darkest line
CUFF=-.125                                                                    # where the rolled sleeve ends (h.x)
def dense(p,step):
    """a smooth line through points, with a point every `step`"""
    p=np.array(p,float); t=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]); return CubicSpline(t,p)(np.linspace(0,t[-1],int(t[-1]/step)+2))
def under(p):
    """points of Details/Wave.png (pixels) on the palm: the places of the modelled hand that come to lie there when it opens"""
    p=dense(p,2.)
    x,y=(204.5-p[:,1])*.003114,(117-p[:,0])*.003114; g=np.stack([.9925*x+.1219*y,.9925*y-.1219*x],1); u=g.copy(); q=np.linspace(-.14,.02,321)
    for _ in range(4):
        o=[]
        for a,b in u: d=shape(np.stack([0*q+a,0*q+b,q],1)); o.append((a,b,q[(d<0).argmax() if (d<0).any() else d.argmin()]))
        o=project(np.array(o)); e=g-bend(o,weights(o),'open')[:,:2]; u+=e*.9
    return o[(np.linalg.norm(e,axis=1)<.004)&((o[:,2]<-.021)|(o[:,0]>.02))]     # what lies beside the hand is left out
# line, width, strength, share of its length where it fades in and out
PALM=[([(146,172),(139,175),(131,176.5),(124,180),(119,187),(117.3,194),(117.6,201)],.0054,.55,.06,.75),      # round the ball of the thumb
      ([(92,174),(100,169.5),(108,165.5),(117,162.5),(126,162),(135,164)],.0052,.24,.3,.4),                     # under the fingers
      ([(90.7,206),(93.5,208.2),(98,210.4),(105,212),(113,210.5),(119,207)],.0085,.26,.25,.6),                          # wrist, side of the little finger
      ([(144.2,201.3),(141.3,203.6),(138,205),(132,206),(125,204.5),(119,202)],.0085,.26,.25,.6)]                       # wrist, under the ball of the thumb
_P=[]
def trace(h,P,w,fa=.3,fb=.3):
    """1 on a line through the points P (width w, thinner where it fades), 0 away from it; second: soft halo of three widths"""
    P=np.asarray(P,float); L=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]); L/=L[-1]; o=np.zeros(len(h)); g=np.zeros(len(h)); I=np.flatnonzero(((h>P.min(0)-w*3)&(h<P.max(0)+w*3)).all(1)); q=h[I]; d=np.full(len(I),9.); t=np.zeros(len(I))
    for a,b,s0,s1 in zip(P,P[1:],L,L[1:]): u=b-a; k=np.clip((q-a)@u/(u@u),0,1); e=np.linalg.norm(q-a-k[:,None]*u,axis=1); m=e<d; d[m]=e[m]; t[m]=(s0+k*(s1-s0))[m]
    f=st(-.02,fa,t)*st(1.02,1-fb,t); o[I]=(1-st(.20,1,2*d/(w*(.55+.45*f))))*f; g[I]=(1-st(.2,1,d/(w*3)))*f; return o,g
def ring_of(h,L):
    """distance to the skin of a finger, length along it from the knuckle, angle round it (0 = back, + to the little finger)"""
    d,k=cKDTree(L.C).query(h); T=L.T; e=_n(L.l-T*(T@L.l)[:,None]); u=np.cross(T,e); o=h-L.C[k]; return d-np.interp(L.g[k],L.J,L.r),L.g[k],np.degrees(np.arctan2((o*e[k]).sum(1),(o*u[k]).sum(1))),L.J[3]
def touch(h,shape='relax'):
    """distance of every point of the hand to the skin of each finger and of the thumb in a pose (metres, below 0: inside): (5,n)"""
    T=frames(shape); P=bend(h,weights(h),shape); o=[]
    for i,n in enumerate(NAMES+('thumb',)):
        K=joints(n); c=[K[0]-.05*(az(FING[n][1],0) if i<4 else _n(K[1]-K[0]))]+posed(n,shape); b=[T[0]]+T[1+3*i:4+3*i]; E=np.array([np.linalg.norm(P-u-np.clip((P-u)@(w-u)/((w-u)@(w-u)),0,1)[:,None]*(w-u),axis=1) for u,w in zip(c,c[1:])]).argmin(0); r=P.copy()
        for k,(M,q,p) in enumerate(b): m=E==k; r[m]=(P[m]-q)@M+p
        o.append((finger(r.astype(F),n)[0] if i<4 else chain(r.astype(F),K,TR,.008)).astype(float))
    return np.array(o)
def paint(h,n):
    """sRGB colours for points h of the modelled hand with normals n: flat skin, the shade and the inner lines of the drawings; any number of points, it works through them in pieces"""
    if len(h)>60000: return np.concatenate([paint(h[i:i+60000],n[i:i+60000]) for i in range(0,len(h),60000)])
    h=np.asarray(h,float); n=np.asarray(n,float); C=np.broadcast_to(SKIN,h.shape).copy(); x,y,z=h.T; sh=.14*st(.3,-.8,n[:,2])*st(-.02,.03,x); ln=np.zeros(len(h)); dp=np.zeros(len(h)); LN,GP=gaps(); up=lambda a,b:np.maximum(a,b)
    # forearm: shade under the sleeve and along the side of the little finger
    a=np.degrees(np.arctan2(y,z)); k=np.clip((x-CUFF)/(-.020-CUFF),0,1); d=smin((x-CUFF-.0150).astype(F),((np.abs(a-112)-29+17*k**2)*.0014).astype(F),.030); sh=up(sh,(1-st(-.0025,.0035,d))*(1-.25*st(-.115,-.085,x))*(1-st(-.050,-.012,x)))
    # lines and creases of the palm side
    if not _P: _P.extend([under(P[0]) for P in PALM])
    for P,(_,w,s,fa,fb) in zip(_P,PALM): l,g=trace(h,P,w,fa,fb); ln=up(ln,l*s); sh=up(sh,g*s*.75)
    # sides of the fingers that face each other, darkest at the bottom of the gap
    R=[ring_of(h,L) for L in LN]; D=np.array([r[0] for r in R]); own=np.array([st(.004,-.004,D[i]-np.delete(D,i,0).min(0)) for i in range(5)])      # soft membership
    T=touch(h)
    for i in range(4):
        _,s,p,L=R[i]
        for sg in (1,-1):
            if not 0<=i+sg<4: continue
            g=GP[i if sg>0 else i-1][2][2 if sg>0 else 3]; f=p*sg; m=own[i]*st(g-.016,g+.006,s)*(1-st(L+.002,L+.022,s)); k=1-st(g+.004,g+.036,s)      # k: near the gap the line is broad, so it also shows on the open hand
            sh=up(sh,m*st(44-6*k,64-6*k,f)*(1-st(112+16*k,140+16*k,f))); ln=up(ln,m*(.45+.55*k)*st(63-5*k,75-5*k,f)*(1-st(100+18*k,118+18*k,f)))
            m=own[i]*st(g-.012,g+.010,s)*(1-st(84,106,f))*(1-st(L-.004,L+.012,s)); b=up(st(24,42,f),st(8,26,f)*(1-st(g+.012,g+.030,s))*((i,sg) in ((1,1),(1,-1),(2,1)))); ln=up(ln,m*b*st(.0052,.0022,np.abs(T[i+sg]))); sh=up(sh,m*b*st(.013,.002,T[i+sg])*st(-.012,-.002,T[i+sg])*.75)      # where the neighbour lies against it when the hand hangs; not on the palm side
    # bottoms of the gaps, with a tail that runs out on the back of the hand
    if len(_P)==len(PALM):
        for i,G in enumerate(GP): P=np.array([q[0] for q in G]); back=np.array([0,0,.004])-.024*az((FING[NAMES[i]][1]+FING[NAMES[i+1]][1])/2,0) if i<3 else np.array([-.016,-.004,.012]); _P.append(project(dense(np.concatenate([project([P[0]+back]),P[[0,2,4]],project([P[4]+[-.007,0,-.002]])]),.002)))
    for i,P in enumerate(_P[len(PALM):]): l,g=trace(h,P,.0062 if i<3 else .0120,.62 if i<3 else .36,.22 if i<3 else .36); dp=up(dp,l*.75*(i<3)); sh=up(sh,g*(.9 if i<3 else .55))      # beside the thumb only a soft shade: the skin lies open there when the hand is closed
    # inner side of the thumb and the skin of the index finger beside it
    _,s,p,L=R[4]; sh=up(sh,own[4]*st(.050,.075,s)*(1-st(L-.012,L+.010,s))*st(40,70,p)*(1-st(120,150,p))*.8)
    for i,j,a,e,c in ((4,0,.050,L-.012,p),(0,4,.038,R[0][3]-.006,-R[0][2])): m=own[i]*st(a-.014,a+.014,R[i][1])*(1-st(e-.012,e+.006,R[i][1]))*st(20,50,c)*(1-st(95,120,c))*st(-.55,-.15,n[:,2]); sh=up(sh,m*st(.016,.003,T[j])*st(-.012,-.002,T[j])*.7)
    C+=(SHADE-C)*np.clip(sh,0,1)[:,None]; C+=(LINE-C)*np.clip(ln,0,1)[:,None]; C+=(DEEP-C)*np.clip(dp,0,1)[:,None]; return C
# ---------------------------------------------------------------- build
def build(raw=True):
    t=time.time()
    if raw: a,b=sculpt('hand',shape,(-.222,-.175,-.125),(.215,.150,.080),.0028); np.savez(B('raw_hand.npz'),v=a,t=b)                # only for comparison: the quads are laid on shape() itself
    from sal_lib import normals
    v,q,keys,ix=loops(); v=slide(v,q,keys,ix); f=v.astype(F); w=weights(f).astype(F); np.savez(B('hand.npz'),v=f,q=q,w=w,c=paint(f,normals(v,q)).astype(F)); print('hand',len(v),'vertices',len(q),'faces',int((q[:,3]>=0).sum()+len(q)),'triangles, off the surface',round(float(np.abs(shape(f)).max()),5),round(time.time()-t,1),'s')
if __name__=='__main__': build()
