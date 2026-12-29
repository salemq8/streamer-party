"""Salem, both shoes: builds shoeL, shoeR and liftL -> build/shoes.npz and textures/Salem_Shoes.png.   py -3.12 sal_shoe.py
A shoe is a set of clean strips of quads instead of a remeshed blob, so that every seam of the drawings is a row of edges: midsole (rows run round the foot), pods, upper with
rolled collar, tongue, sock, ten strands of lace. Everything is built ONCE in the foot frame of the right shoe (x = outer side, y to the heel, z up), measured in the pixels of
ref/Salem/Footwear/R_Standard_Profile.png; the left shoe is the same shoe without the thin outsole, raised by rise(y,z), which follows LIFT and FORE in sal_base.py."""
import numpy as np, math, os, sys, time, numba as nb
from scipy.interpolate import CubicSpline
import sal_base as SB, sal_lib as SL
from sal_base import HEELY,TIPY,place,B,F,Pchip,st
from sal_lib import hx,mix,Sheet,curve,normals,N
# ================================================================ the drawing: 942 px of length = HEELY-TIPY, heights 1.05 times
KP=(HEELY-TIPY)/942; KZ=KP*1.05
Y=lambda p:HEELY-(np.asarray(p,float)-80)*KP; Z=lambda p:(430-np.asarray(p,float))*KZ; PX=lambda y:80+(HEELY-np.asarray(y,float))/KP; PY=lambda z:430-np.asarray(z,float)/KZ
nums=lambda s:np.array([[float(v) for v in t.split(',')] for t in s.split()])
def line(s):
    """traced line 'px,py px,py ...' -> height at y"""
    a=nums(s); f=Pchip(a[:,0],a[:,1]); return lambda y:Z(f(np.clip(PX(y),a[0,0],a[-1,0])))
TOP=line('107,273.5 120,275 140,277 160,278.8 200,281.5 240,284.5 280,287.5 320,291.5 360,296.5 400,303 440,310.5 480,318.5 520,326 560,333 600,338 640,342 680,345 740,346 800,345 840,341.5 880,337 900,334 920,330 940,325 960,318.5 980,310.5 1000,301 1010,295')     # rail / upper
RAI=line('98,295 110,297 120,298.7 140,301 160,303 200,306 240,309 280,312 300,313.5 340,316.5 380,320.5 420,326 450,332 480,337 500,342 540,353 580,366 620,380 660,390 700,395 740,397 780,396.5 820,393 860,386 900,376 940,361 960,351 980,338 1000,320 1010,302 1017,289 1022,284')      # under the rail, in front the lower edge of the ribbed band
BEA=line('97,301.5 110,304.5 130,308.5 150,311 200,315 240,317 300,319.5 340,322 380,328 420,335 440,340 460,345.5 480,351 500,356 520,361 540,366.5 560,372 580,377 600,382 620,387.5 660,394.5 700,399 740,401 780,400.5 820,397 860,390 900,380 940,365 960,355 980,342 1000,324.5 1010,308 1017,295 1022,290')      # under the thin bead: here the pods begin
OUT=line('87,384.5 95,386 104,388.5 120,393 140,398.8 160,403.2 180,407 200,409.5 240,413 280,414.5 320,414.5 400,413 440,412 480,412.5 520,414 560,416 600,417 640,418.5 700,419.5 740,419 780,416 820,410 860,401 880,395.5 900,389 920,381 940,372 960,361 980,347 995,335 1005,325.5 1012,317 1017,308 1022,301')      # midsole / outsole
GRO=line('88,392 94,393 100,394.5 110,398 120,403 140,411 160,417 180,421 200,424.5 220,427.3 250,429.6 280,430 740,430 780,428 800,425.5 820,421.5 840,417 860,411.5 880,406 900,400 920,393 940,385 960,375 980,363 1000,346 1010,333 1018,314')      # what touches the ground
# ================================================================ plan: the widest line of the midsole seen from above, th = 0 heel, 0..1 outer side, 1 tip of the toe, 1..2 inner side
PLAN=[(0,.163),(.0425,.1578),(.0735,.1400),(.0935,.1090),(.1020,.0640),(.1028,.0150),(.1042,-.0350),(.1100,-.0850),(.1180,-.1350),(.1203,-.1800),(.1140,-.2250),(.0955,-.2680),(.0640,-.3020),(.0250,-.3240),(-.0150,TIPY),(-.0540,-.3215),(-.0860,-.2960),(-.1075,-.2550),(-.1172,-.2050),(-.1185,-.1550),(-.1125,-.1000),(-.1045,-.0450),(-.1010,.0100),(-.1015,.0640),(-.0935,.1090),(-.0735,.1400),(-.0425,.1578)]
def _plan():
    P=np.array(PLAN+PLAN[:1]); t=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1)**.5)]); d=CubicSpline(t,P,bc_type='periodic')(np.linspace(0,t[-1],20001)); L=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(d,axis=0),axis=1))]); i=d[:,1].argmin()
    th=np.linspace(0,2,8001); s=np.where(th<1,th*L[i],L[i]+(th-1)*(L[-1]-L[i])); xy=np.stack([np.interp(s,L,d[:,k]) for k in (0,1)],1); g=np.gradient(xy,axis=0); g[0]=g[-1]=xy[1]-xy[-2]; n=np.stack([-g[:,1],g[:,0]],1); return th,s,xy,n/np.linalg.norm(n,axis=1,keepdims=True)
_T,_S,_XY,_N=_plan(); HALF=(np.interp(1,_T,_S),_S[-1]-np.interp(1,_T,_S))
def ring(th,o=0):
    """point on the plan, moved outwards by o metres"""
    th=np.asarray(th)%2; xy,n=(np.stack([np.interp(th,_T,a[:,k]) for k in (0,1)],-1) for a in (_XY,_N)); n/=np.linalg.norm(n,axis=-1,keepdims=True); return xy+n*np.asarray(o)[...,None] if np.ndim(o) else xy+n*o
fold=lambda th:1-np.abs(1-np.asarray(th)%2)                                   # both sides: 0 heel .. 1 toe
arc=lambda th:np.interp(np.asarray(th)%2,_T,_S)                               # metres round the plan
tipd=lambda th:np.abs(arc(th)-HALF[0])                                         # metres from the tip of the toe
BUMP=lambda th:.0275*np.exp(-(tipd(th)/.050)**4)                                      # the rail climbs over the tip of the toe: a broad cap with steep sides
def tab(f,*rows):
    """numbers given at places f of a side -> smooth functions of th"""
    f=np.array(f,float); X=np.concatenate([-f[3:0:-1],f,2-f[-2:-5:-1]]); return [(lambda c:lambda th:c(fold(th)))(Pchip(X,np.concatenate([r[3:0:-1],r,r[-2:-5:-1]]))) for r in np.array(rows,float)]
def quads(r,c,closed=True):
    """quads of r rows (going up) with c points (heel, outer side, toe, inner side), seen from outside counter-clockwise"""
    m=c if closed else c-1; i,j=np.meshgrid(np.arange(r-1),np.arange(m),indexing='ij'); a=(i*c+j).ravel(); b=(i*c+(j+1)%c).ravel(); return np.stack([a,a+c,b+c,b],1)
flip=lambda q:np.where(q[:,3:]>=0,q[:,::-1],np.stack([q[:,2],q[:,1],q[:,0],q[:,3]],1))
def cols(f0): return np.concatenate([f0,2-f0[-2:0:-1]])                         # the same places on both sides
def spaced(w,n):
    """n+1 places 0..1, density w(f)"""
    g=np.linspace(0,1,2001); c=np.concatenate([[0],np.cumsum((w(g[1:])+w(g[:-1]))/2)]); return np.interp(np.linspace(0,1,n+1),c/c[-1],g)
# ================================================================ midsole and outsole
SF=(0,.18,.38,.60,.78,1)                                                       # heel, side (twice), ball (twice), tip
MF=cols(spaced(lambda f:1-.42*st(.52,.68,f)+.95*st(.89,.94,f),42))
def sole(left):
    """-> vertices row by row, rows, columns, names of the rows"""
    th=MF; o=lambda *v:tab(SF,[v[0],v[1],v[1],v[2],v[2],v[3]])[0](th)*.001; rows=[]; names=[]; b=BUMP(th)
    def add(name,off,z):
        xy=ring(th,off); h=z(xy[:,1]) if callable(z) else z
        if name[0] in 'mbr' and rows and names[-1][0]!='g': h=np.maximum(h,rows[-1][:,2]+.0006)
        rows.append(np.c_[xy,h]); names.append(name)
    top=lambda y:TOP(y)+b; pod=lambda t:(lambda y:OUT(y)+.0022+(BEA(y)-OUT(y)-.0022)*t)
    if left: add('u0',o(-24,-24,-24,-24),lambda y:OUT(y)-.0006); add('u1',o(-8,-8,-7,-7),lambda y:OUT(y)-.0010)
    else: add('g0',o(-34,-34,-34,-34),lambda y:GRO(y)); add('g1',o(-10,-11,-10,-11),lambda y:GRO(y)); add('g2',o(-5.6,-6,-5,-5.6),lambda y:GRO(y)+.0030); add('o1',o(-4.0,-4.1,-3.2,-3.4),lambda y:np.maximum(OUT(y)-.0022,GRO(y)+.0042)); add('mg',o(-5.0,-5.1,-4.2,-4.2),lambda y:np.maximum(OUT(y),GRO(y)+.0062))
    add('m0',o(-3.3,-3.4,-2.6,-2.8),pod(0))
    for i,(t,a,s,c,e) in enumerate(((.18,-1.2,-1.0,-1.5,-1.7),(.40,0,0,-.7,-.8),(.62,-.5,-.7,-.2,-.2),(.84,-2.5,-2.5,0,0))): add(f'm{i+1}',o(a,s,c,e),pod(t))
    add('b1',o(-4.7,-4.9,-.3,0),lambda y:BEA(y)*.62+RAI(y)*.38); add('b2',o(-8.8,-8.6,-.8,-.1),RAI)
    add('r1',o(-7.9,-7.6,-.3,-.1),lambda y:RAI(y)+.0022); add('r2',o(-8.0,-7.7,-1.9,-1.4),lambda y:RAI(y)*.45+top(y)*.55-.0014); add('r3',o(-8.7,-8.5,-5.0,-5.2),lambda y:top(y)-.0052); add('r4',o(-10.8,-11.2,-8.4,-8.4),lambda y:top(y)-.0011); add('r5',o(-16.2,-17.0,-13.6,-13.0),lambda y:top(y)-.0004)
    return np.concatenate(rows),len(rows),len(th),names
def plate(c,base=0):
    """closes the bottom: strips from the outer to the inner side under a ring of c points"""
    h=c//2; i=np.arange(1,h-1); q=[np.stack([i,i+1,c-i-1,c-i],1)]; t=[[0,1,c-1,-1],[h-1,h,h+1,-1]]; q=np.concatenate([q[0],np.array(t)]); return np.where(q>=0,q+base,-1)
def closed(v,r,c): return dict(v=np.concatenate([v,v[:c]]),q=np.concatenate([quads(r,c),plate(c,len(v))]))          # the underside has vertices of its own: a crisp edge on the ground
# ================================================================ upper: every column climbs from the rail to the groove under the collar (or to the edge of the lacing)
UF=(0,.05,.10,.15,.20,.25,.30,.35,.40,.45,.50,.55,.60,.65,.70,.77,.85,.92,1)
KE=nums('137.5,123.5 146,121.5 165,120.5 193,129 230,154 265,166 305,164.5 365,132.5 418,92.5 470,79 525,99.5 585,123 642,153 694,176 733,193.5 757,201.5 770,204.5 776,205.3 778,205.5')   # that groove in the profile drawing ...
KX=np.array([0,.0165,.0305,.0460,.0618,.0732,.0792,.0790,.0696,.0528,.0435,.0395,.0355,.0310,.0245,.0165,.0095,.0045,0])       # ... and how far it is from the middle (heel drawing, 000)
MID=Pchip([-.34,-.205,-.12,-.04,.03,.17],[-.013,-.011,-.008,-.004,0,0])                        # the middle line of the instep leans to the big toe
UZ,UW,UT,UE,UD,UH=tab(UF,(.104,.104,.106,.111,.117,.121,.121,.117,.111,.102,.092,.078,.071,.065,.062,.063,.068,.077,.085),       # height of the widest place
    (13.1,12.8,12.2,11.3,10.5,10.0,9.7,9.7,9.8,10,10.2,10.5,10.4,10.3,10.2,9.8,9.2,8.4,7.8),(1.2,1.6,2.3,3.4,4.3,4.6,4.5,4.1,3.6,3.0,2.5,2,1.6,1.3,1,.8,.7,.6,.5),       # how far inside the midsole; tucked in at the rail (mm)
    (2,2,2,2,2,2,2,2,2,2,1.97,1.90,1.82,1.76,1.84,2.25,2.9,3.9,5.0),(.100,.0995,.098,.095,.093,.092,.092,.094,.095,.096,.100,.104,.109,.119,.1185,.1155,.1165,.1195,.1195),       # roundness; distance of the (unseen) highest point
    (0,0,0,0,0,0,0,0,0,0,0,0,0,.0004,.0012,.0028,.0050,.0066,.0072))                               # how much the top still climbs behind the edge of the toe box
def _edge():
    y=Y(KE[:,0]); z=Z(KE[:,1]); m=MID(y); o=np.stack([m+KX,y,z],1); i=np.stack([m-KX,y,z],1); o[0,0]=0; X=np.array(UF); t=np.concatenate([X,2-X[-2:0:-1],[2]]); P=np.concatenate([o,i[-2:0:-1],o[:1]]); g=np.linspace(0,2,4001); v=CubicSpline(t,P,bc_type='periodic')(g)
    from scipy.ndimage import gaussian_filter1d
    v[:-1]=gaussian_filter1d(v[:-1],18,axis=0,mode='wrap'); v[-1]=v[0]; return g,v
_G,_K=_edge(); edge=lambda th:np.stack([np.interp(np.asarray(th)%2,_G,_K[:,k]) for k in range(3)],-1)
def column(th,n=90):
    """dense curve of every column: (len(th),n,3), first point 6 mm below the rail; second result: metres from the groove (0 there)"""
    th=np.asarray(th,float); W=ring(th,-UW(th)*.001); K=edge(th); zw=UZ(th); zt=TOP(W[:,1])+BUMP(th)*0; p=UE(th); d=K[:,:2]-W; de=np.linalg.norm(d,axis=1); q=np.clip(de/UD(th),.02,1); G=lambda u:(1-(1-u)**p)**(1/p)
    h1=zw+(K[:,2]-zw)/G(q); dh=UH(th); n0=22; t=np.linspace(0,1,n0+1)[:-1]; z0=zt-.006; low=[]
    for a in t: z=z0+(zw-z0)*a; k=UT(th)*.001*((zw-z)/(zw-zt))**2; low.append(np.c_[W+d/de[:,None]*k[:,None],z])
    f1=np.arccos(np.clip((1-q)**(p/2),0,1)); up=[]
    for a in np.linspace(0,1,n-n0): f=f1*a; u=1-np.cos(f)**(2/p); g=np.sin(f)**(2/p); e=h1-dh*(1-(u/q)**2); up.append(np.c_[W+d*(u/q)[:,None],zw+g*(e-zw)])
    C=np.stack(low+up,1); L=np.concatenate([np.zeros((len(th),1)),np.cumsum(np.linalg.norm(np.diff(C,axis=1),axis=2),1)],1); return C,L[:,-1:]-L
def skin(th,e):
    """place on the upper e metres below the groove, and the normal there"""
    th=np.atleast_1d(np.asarray(th,float)); e=np.broadcast_to(np.asarray(e,float),th.shape); at=lambda t,e:(lambda C,L:np.stack([[np.interp(-a,-l,c[:,k]) for k in range(3)] for a,l,c in zip(e,L,C)]))(*column(t)); p=at(th,e); a=at(th+.004,e)-at(th-.004,e); b=at(th,e-.002)-at(th,e+.002); n=np.cross(b,a); return p,n/np.linalg.norm(n,axis=1,keepdims=True)
UC=cols(spaced(lambda f:1.40-.55*st(.12,.26,f)+.20*st(.27,.38,f)-.25*st(.52,.66,f),40)); UR=10
RU,RN,RB=tab((0,.05,.10,.15,.20,.25,.30,.40,.45,.50,.60,.70,.85,1),(15.2,14.9,14.0,12.0,7.0,4.4,3.8,4.1,4.1,3.5,2.9,2.7,2.7,2.7),(14.6,15.0,14.6,11.6,6.8,4.5,3.9,4.1,3.8,3.2,2.7,2.6,2.6,2.6),(6,6,5.5,4.5,3,2,1.6,1.2,.6,.2,0,0,0,0))        # rolled collar: half height, half thickness (mm), how upright it stands
ROLL=(-68,-45,-22,1,24,48,72,97,130,182)
def rounded(P,r,n=1200):
    """closed line, its corners rounded over about r metres"""
    from scipy.ndimage import gaussian_filter1d
    s=np.concatenate([[0],np.cumsum(np.linalg.norm(np.roll(P,-1,0)-P,axis=1))]); Q=np.concatenate([P,P[:1]]); g=np.arange(n)/n*s[-1]; return np.stack([np.interp(s[:-1],np.append(g,s[-1]),(lambda a:np.append(a,a[0]))(gaussian_filter1d(np.interp(g,s,Q[:,k]),r/s[-1]*n,mode='wrap'))) for k in range(3)],1)
def upper():
    """-> vertices row by row (rail .. groove, roll, lining), rows, columns, metres from the groove of every row"""
    th=UC; C,L=column(th); full=L[:,0]; b=full-.006*1.02; rows=[]; E=[]
    t=np.diff(C,axis=1); t/=np.linalg.norm(t,axis=2,keepdims=True)+1e-12; g=np.zeros(L.shape); g[:,1:-1]=np.arccos(np.clip((t[:,1:]*t[:,:-1]).sum(2),-1,1)); g[:,-4:]=0; g=np.where(L>b[:,None],0,g); g=np.cumsum(g,1); j=.55*np.clip(1-L/b[:,None],0,1)+.45*g/g[:,-1:]
    for r in range(UR+1): e=full if r==0 else np.array([np.interp((r-1)/(UR-1),k,l) for k,l in zip(j,np.minimum(L,b[:,None]))]); rows.append(np.stack([[np.interp(-a,-l,c[:,k]) for k in range(3)] for a,l,c in zip(e,L,C)])); E.append(e)
    K=rows[-1]; U=C[:,-1]-np.stack([[np.interp(-.004,-l,c[:,k]) for k in range(3)] for l,c in zip(L,C)]); U/=np.linalg.norm(U,axis=1,keepdims=True); U[:,2]+=RB(th); U/=np.linalg.norm(U,axis=1,keepdims=True); t=np.roll(K,-1,0)-np.roll(K,1,0); t/=np.linalg.norm(t,axis=1,keepdims=True); N=np.cross(U,t); N/=np.linalg.norm(N,axis=1,keepdims=True); U=np.cross(t,N)
    ru,rn=RU(th)[:,None]*.001,RN(th)[:,None]*.001; c=K+U*ru*.97-N*(rn-.0013-.0010*st(.0055,.0135,ru)); rows[-1]=K-N*.0009; dn=st(.40,.47,fold(th))[:,None]; 
    fu=1-.72*st(.0055,.0120,ru)                              # the big cushion of the heel is full down to the groove
    for a in ROLL: a=math.radians(a); rows.append(c+N*rn*(math.cos(a)**fu if a<0 else math.cos(a))+U*ru*math.sin(a)); E.append(-ru[:,0]*(1+math.sin(a)))
    for j,m in ((-4,.005),(-3,.009),(-2,.011),(-1,.011)): rows[j][:,:2]=mix(rows[j],rounded(rows[j],m),1-st(.18,.32,fold(th)))[:,:2]            # the inner rim goes round the heel in a soft curve, not in a corner
    i=rows[-1]; fl=np.stack([i[:,0]*.97,(i[:,1]-SOCK['c'][1])*.97+SOCK['c'][1],0*ru[:,0]+SOCK['floor']-.004],1); m=MID(i[:,1]); web=np.stack([m+(i[:,0]-m)*.03,i[:,1],np.interp(-i[:,1],-Y(TR[::-1,0]),Z(TR[::-1,1]))-.019],1); rows.append((i*.5+fl*.5)*(1-dn)+(i-N*.0040)*dn); rows.append(fl*(1-dn)+web*dn); E+=[-.05*np.ones(len(th)),-.08*np.ones(len(th))]; return np.concatenate(rows),len(rows),len(th),np.concatenate(E)
# ================================================================ tongue: a padded shield whose top is an arch (heel drawing); sock: closes the shoe
TR=nums('788,222 762,211.5 722,193.5 682,171 642,149 604,127.5 568,107.5 538,88.5 512,69 487,51 464,37.5 445,28 432,23.3'); TW=(30,36,41,45,48,50.5,52.5,54.5,56,57.5,58.8,59.8,60); TD=(4.5,6.5,8.5,10.5,12,14,16,18.5,21,25,30,36,40); TB=(0,0,0,0,0,0,1,2.4,4.6,8.6,13,17.5,20.5); TA=(35,38,42,45,48,50,54,58,62,68,74,80,84)
half=lambda y:np.interp(-np.asarray(y,float),-_K[(_G<=1),1],(_K[:,0]-MID(_K[:,1]))[_G<=1])         # half width of the opening at y (at the groove)
def tongue(up,nc=9):
    """closed loops from the toe to the top: nc points outside, nc inside -> vertices, quads, attributes (row, across -1..1, inside)"""
    q=np.linspace(-1,1,nc); y0,z0=Y(TR[:,0]),Z(TR[:,1]); loops=[]; A=[]; hu=heights([dense(*up[:3])])
    def arch(i,dy=0,dz=0,shr=0):
        a=math.radians(TA[i]); s=np.sin(q*a)/math.sin(a); c=(1-np.cos(q*a))/(1-math.cos(a)); hw=TW[i]*.001-shr; return np.stack([MID(y0[i])+hw*s,y0[i]+dy+TB[i]*.001*(np.sqrt(s*s+.2)-.4472)/.6482,z0[i]+dz-TD[i]*.001*c],1)
    n=len(TR); g=np.gradient(np.stack([y0,z0],1),axis=0); g/=np.linalg.norm(g,axis=1,keepdims=True); th=np.interp(np.arange(n),[0,6,n-1],[.003,.005,.0085])
    for i in range(n):
        o=arch(i); w=np.abs(o[:,0]-MID(o[:,1]))-half(o[:,1]); o[:,2]=np.minimum(o[:,2],np.where(w>-.004,hu(o[:,0],o[:,1])-.0035-.0030*st(-.004,.006,w),9.)); s=np.sin(q*math.radians(TA[i])); inn=np.stack([-s,.75*np.sqrt(np.maximum(0,1-s*s)),-.66*np.sqrt(np.maximum(0,1-s*s))],1); inn/=np.linalg.norm(inn,axis=1,keepdims=True); loops.append((o,o+inn*th[i],i))
    o,ii,_=loops[-1]; up=np.array([0,g[-1,0],g[-1,1]]); mid=(o+ii)/2; loops.append((o*.86+mid*.14+up*.0030,ii*.86+mid*.14+up*.0030,n)); loops.append((o*.45+mid*.55+up*.0046,ii*.45+mid*.55+up*.0046,n+1))
    V=[];
    for o,ii,i in loops: V+=[o,ii[::-1]]; A+=[np.stack([np.full(nc,i),q,0*q],1),np.stack([np.full(nc,i),q[::-1],0*q+1],1)]
    m=2*nc; Q=quads(len(loops),m); base=(len(loops)-1)*m; k=np.arange(nc-1); cap=np.stack([base+m-1-k,base+m-2-k,base+k+1,base+k],1); return np.concatenate(V),np.concatenate([Q,cap]),np.concatenate(A),m
SOCK=dict(c=(0,.0405),a=(.0585,.0515),floor=.118,top=.236)
def sock(tg=None,n=16):
    """floor, ankle whose front leans on the inside of the tongue, closed top"""
    c,a,fl,tp=(SOCK[k] for k in ('c','a','floor','top')); t=np.linspace(0,2*np.pi,n,endpoint=False); V,_,A,m=tg; T=V.reshape(-1,m,3)[:,m//2:]; u=np.linspace(0,1,9)[:,None,None,None]; T=(T[None,:-1]*(1-u)+T[None,1:]*u).reshape(-1,3); pt=np.arctan2(T[:,0]-c[0],T[:,1]-c[1])%(2*np.pi); rt=np.hypot(T[:,0]-c[0],T[:,1]-c[1])
    def ring_(w,z,fr):
        ay=np.where(np.cos(t)>0,a[1],fr); r=w/np.sqrt((np.sin(t)/a[0])**2+(np.cos(t)/ay)**2)
        g=np.array([(lambda k:max(.028,rt[k].min()+.0015) if k.any() else 9.)((np.abs((pt-a_+np.pi)%(2*np.pi)-np.pi)<.22)&(np.abs(T[:,2]-z)<.009)) for a_ in t]); r=np.minimum(r,g); lim=np.minimum(np.roll(r,1),np.roll(r,-1))*1.13; r=np.minimum(r,lim); r=.25*np.roll(r,1)+.5*r+.25*np.roll(r,-1); r=np.minimum(r,g)
        return np.stack([c[0]+r*np.sin(t),c[1]+r*np.cos(t),np.full(n,z)],1)
    R=[ring_(1.42,fl-.006,.10),ring_(1.04,fl+.004,.13),ring_(1,.155,.13),ring_(1,.180,.115),ring_(1,.198,.095),ring_(1,.214,.075),ring_(.97,tp-.009,.056),ring_(.80,tp-.001,.054),ring_(.42,tp+.002,.054)]
    v=np.concatenate(R+[np.array([[c[0],c[1],tp+.003]])]); q=quads(len(R),n); b=(len(R)-1)*n; k=np.arange(n); return v,np.concatenate([q,np.stack([b+k,np.full(n,len(v)-1),b+(k+1)%n,np.full(n,-1)],1)]),np.stack([v[:,2],np.repeat(np.arange(len(R)+1),[n]*len(R)+[1])],1)
# ================================================================ laces
EYE=nums('467,21 541,19.5 597,23 648,26 702,26 750,28'); LW,LT=.0128,.0072; BOW=(0,2.4,2.1,1.35,1.35,1.15)                       # eyelets: px along the drawing, mm below the edge; width and thickness of the cord
def eyelets():
    g=np.linspace(.36,.86,260); out={}
    for sd in (1,-1):
        th=g if sd>0 else 2-g; E=[]
        for px,e in EYE: p,_=skin(th,e*.001); i=np.interp(-Y(px),-p[:,1],th); E.append((i,e*.001))
        t=np.array([a for a,_ in E]); e=np.array([b for _,b in E]); out[sd]=(t,)+skin(t,e)
    return out
def heights(parts,h=.0015):
    """height map of some surfaces seen from above"""
    X0,Y0=-.085,-.26; W,H=int(.17/h),int(.26/h); m=np.full((H,W),-1.);
    for P in parts: i=((P[...,1]-Y0)/h).round().astype(int).ravel(); j=((P[...,0]-X0)/h).round().astype(int).ravel(); k=(i>=0)&(i<H)&(j>=0)&(j<W); np.maximum.at(m,(i[k],j[k]),P[...,2].ravel()[k])
    from scipy.ndimage import distance_transform_edt,gaussian_filter,map_coordinates
    a,b=distance_transform_edt(m<0,return_distances=False,return_indices=True); m=gaussian_filter(m[a,b],1.0); return lambda x,y:map_coordinates(m,[(np.asarray(y)-Y0)/h,(np.asarray(x)-X0)/h],order=1,mode='nearest')
def dense(v,r,c,k=6):
    """rows x columns of points, k times finer"""
    a=v.reshape(r,c,3); u=np.linspace(0,1,k,endpoint=False)[:,None,None,None]; a=(a[None,:-1]*(1-u)+a[None,1:]*u).reshape(-1,c,3); b=np.roll(a,-1,1); return np.concatenate([a*(1-t)+b*t for t in np.linspace(0,1,k,endpoint=False)])
def taut(l,z):
    """a string laid over the heights z: upper hull"""
    h=[0]
    for i in range(1,len(l)):
        while len(h)>1 and (z[h[-1]]-z[h[-2]])*(l[i]-l[h[-1]])<=(z[i]-z[h[-1]])*(l[h[-1]]-l[h[-2]]): h.pop()
        h.append(i)
    return np.interp(l,l[h],z[h])
def laces(up,tg):
    """ten strands: from each eyelet up over the tongue to the next higher eyelet of the other side; those of the outer side lie on top -> list of (centre line, normals, half visible)"""
    from scipy.ndimage import gaussian_filter1d
    E=eyelets(); hu=heights([dense(*up[:3])]); ht=heights([dense(tg[0].reshape(-1,tg[3],3)[:, :tg[3]//2].reshape(-1,3),len(tg[0])//tg[3],tg[3]//2)]); out=[]
    for i in range(5,0,-1):
        for sd in (-1,1):
            a,b=E[sd][1][i],E[-sd][1][i-1]; na,nb=E[sd][2][i],E[-sd][2][i-1]; hid=i>1; kb=edge(E[-sd][0][i-1]); n=81; l=np.linspace(0,1,n);
            end=b if not hid else kb+(b-kb)*.12-nb*.0050; xy=a[:2]+(end[:2]-a[:2])*l[:,None]; xy[:,1]=a[1]+(end[1]-a[1])*(l*.12+.88*l**BOW[i]); mx=(xy[:,0]-MID(xy[:,1]))*sd; L=np.linalg.norm(end[:2]-a[:2])
            under=st(.004,-.010,mx) if hid else 0*mx; a_,b_=hu(*xy.T),ht(*xy.T); z=(np.maximum(a_,b_)*(1-under)+b_*under)+LT/2+.0004
            z=taut(l,z); cross=np.exp(-((mx)/.017)**2); z=gaussian_filter1d(z,2.5,mode='nearest')+(LT*.98 if sd>0 else 0)*cross; z=gaussian_filter1d(z,3.2,mode='nearest')
            if hid: w=st(-.013,-.0025,-mx-half(xy[:,1])); z=z*(1-w)+np.minimum(z,hu(*xy.T)-LT*.5-.0032)*w; z=np.where(l>.5,gaussian_filter1d(z,1.5,mode='nearest'),z)
            P=np.c_[xy,z]; dv=lambda p,q,n:(lambda e:e/np.linalg.norm(e))((p-q)-n*((p-q)@n)); P=np.concatenate([[a-na*.0048+dv(a,P[8],na)*.0042,a+na*.0008],P[4:]])
            if not hid: P=np.concatenate([P[:-4],[b+nb*.0008,b-nb*.0048+dv(b,P[-9],nb)*.0042]])
            t=np.linspace(0,1,len(P))[:,None]; g=np.gradient(P,axis=0); up_=np.array([0,-.5,.866]); m=na*np.clip(1-t*3,0,1)+nb*np.clip(t*3-2,0,1)+up_*np.clip(np.minimum(t*3,3-3*t),0,1); m-=g*((m*g).sum(1)/(g*g).sum(1))[:,None]; m/=np.linalg.norm(m,axis=1,keepdims=True); out.append((P,m,(i,sd)))
    return out
def cord(P,m,n=12,sect=((-1,0),(-.62,.86),(.62,.86),(1,0),(.62,-.86),(-.62,-.86))):
    """sweeps the oval along P -> vertices, quads, (along, round)"""
    L=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]); from scipy.ndimage import gaussian_filter1d
    k=np.linalg.norm(np.gradient(np.gradient(P,axis=0),axis=0),axis=1); w=1+1.6*np.minimum(k/np.maximum(np.percentile(k,90),1e-9),1); c=np.concatenate([[0],np.cumsum(np.diff(L)*(w[1:]+w[:-1])/2)]); s=np.interp(np.linspace(0,1,n),c/c[-1],L); I=lambda a:np.stack([np.interp(s,L,a[:,j]) for j in range(3)],1); p,u=I(P),I(m); g=np.gradient(p,axis=0); u-=g*((u*g).sum(1)/(g*g).sum(1))[:,None]; u/=np.linalg.norm(u,axis=1,keepdims=True); b=np.cross(g,u); b/=np.linalg.norm(b,axis=1,keepdims=True)
    v=np.stack([p+b*(x*LW/2)+u*(y*LT/2) for x,y in sect],1).reshape(-1,3); e=len(sect); A=np.stack([np.repeat(s,e),np.tile(np.arange(e),n)],1); return v,quads(n,e),A,L[-1]
# ================================================================ pods: leaf shaped cushions on the wall of the midsole, px,py in the profile drawing of each shoe: left tip, right tip, top, bottom of the outer ring, the cushion and the leaf on it
PODR=(((94.5,334.5,226,336,145,314,141,356.5),(103.5,334,203,334.6,145,321,141,350),(115,333.7,181,334.8,147,326.8,144,344)),((220,350.4,375.4,346.4,298.6,329.6,284,368),(242.5,350.4,353,347.5,298.6,334.6,288,362.5),(260,349.3,331.4,348.2,298.6,340.4,291.4,357)),
    ((373,373,476.8,363.6,427,348,409.3,381.4),(385,371,462,363.8,427,352.7,412,376.5),(396.8,368.6,446.8,364.3,427,358.2,414,373)),((145,373,275.4,384,197,361.8,212.9,405.4),(155,376,262,385,194,367.9,211,399.3),(165,378.3,245.7,384.6,191.4,373.2,211,393)),
    ((277,407,399.3,391,341.4,384,334,410),(289.6,402,385,395.7,345,389.3,334.3,408.5),(312.9,398.2,369,397,343,393.6,336,402)),((432.5,393.6,569.3,382.9,502,369.6,491.4,406.8),(452,393.6,554,385,504,375,491.4,402.9),(470.7,391.4,528,386.4,504,380.7,493,396.4)))
_PL=(((912,287,1017,277.5,967,269.8,965,300),(926,286,1006.5,278.5,967,273,964,295.4),(942,284.7,997,279,966,276.4,963,290.3)),((777.5,312,937.8,301.3,870.6,283.4,848.8,318.8),(795,309.7,919,301.6,869,290,852,314.4),(822,307,899.7,302,868,295,858,310.5)),
    ((683.8,340,799.7,335.3,745.6,316.6,736,349),(699.4,339.7,780.3,335.3,745.6,322.5,739.4,344.7),(716,337.5,768,335,745.6,329.4,742.5,340.3)),((907,326,988,312,957,306.8,946,340.5),(918,328,976,317.5,952,311.6,944,334.5),(931,326.5,964,320.5,948,316,942,329)),
    ((781.6,353.8,916.6,342.8,855,334.7,838,365),(799.7,353.8,899.4,344.4,852,340.6,839.4,361),(822.2,351,882.5,345.3,856,344.4,846,357)),((605,366.6,736.3,369.4,670.6,349.7,673.8,382.5),(624.7,369.4,718.4,370.9,673.8,355,670.6,379),(640.3,368.4,706.6,370.3,677,361.3,673.8,375.3)))
_LB=nums('612,365 620,362 660,344 700,328 740,313 780,302 820,291 860,280 900,271 940,263 980,256 1015,250'); _LS=nums('560,398 600,392 650,386 700,381 750,375 800,368 850,361 900,352 950,342 1000,330 1026,321')
def fromL(p):
    """a point of the midsole in L_Lift_Profile -> the same place in R_Standard_Profile (same share of the height between seam and bead)"""
    p=np.asarray(p,float); a,b=(np.interp(p[...,0],l[:,0],l[:,1]) for l in (_LS,_LB)); t=(a-p[...,1])/(a-b); x=1109-p[...,0]; y=Y(x); o,h=PY(OUT(y)),PY(BEA(y)); return np.stack([x,o-t*(o-h)],-1)
def _podl(p): q=fromL(np.array(p,float).reshape(4,2)); return tuple(np.concatenate([q[1],q[0],q[2],q[3]]))
PODL=tuple(tuple(_podl(p) for p in k) for k in _PL)
def wall(th,z):
    """place on the wall of the midsole at height z, and the outward direction"""
    xy=ring(th); t=(z-OUT(xy[:,1])-.0022)/(BEA(xy[:,1])-OUT(xy[:,1])-.0022); o=np.array([np.interp(a,[0,.18,.40,.62,.83,1],[-3.35,-1.1,0,-.6,-2.4,-5.1]) for a in t])*.001; n=ring(th,1.)-xy; return np.c_[ring(th,o),z],np.c_[n,0*z]
TH=lambda y,sd:(lambda t:t if sd>0 else 2-t)(np.interp(-np.asarray(y,float),-_XY[(_T<=1),1],_T[_T<=1]) if sd>0 else np.interp(-np.asarray(y,float),-_XY[(_T>=1),1][::-1],(2-_T[_T>=1])[::-1]))
def lens(p,t):
    """outline of a pod: share of a side (0 heel .. 1 toe), upper and lower height (py) at the places t = 0..1 between its tips"""
    xl,yl,xr,yr,xt,yt,xb,yb=p; al,ar=(arc(TH(Y(x),1))/HALF[0] for x in (xl,xr)); f=lambda xm,ym:np.interp(t,[0,1],[yl,yr])+(ym-np.interp((xm-xl)/(xr-xl),[0,1],[yl,yr]))*(1-np.abs((t**(math.log(.5)/math.log((xm-xl)/(xr-xl))))*2-1)**1.9); return al+(ar-al)*t,f(xt,yt),f(xb,yb)
def leaf(p,sd,n=9,h=.0027):
    t=np.linspace(0,1,n); th,yt,yb=lens(p,t); th=th if sd>0 else 2-th; a,b=Z(yt),Z(yb); rows=[]; W=[]
    for k,o in ((0,0),(.30,.85),(.66,1),(1,0)): p_,n_=wall(th,b+(a-b)*k); e=-.0005+(h+.0005)*o*np.sin(np.pi*t)**.75; rows.append(p_+n_*e[:,None]); u=wall(th,b+(a-b)*k+.002)[0]-wall(th,b+(a-b)*k-.002)[0]; m=n_-u*((n_*u).sum(1)/(u*u).sum(1))[:,None]; W.append(m/np.linalg.norm(m,axis=1,keepdims=True)*(1. if o==0 else 0.)+m*np.where((t==0)|(t==1),1,0)[:,None]*(o>0))
    q=quads(4,n,False); return np.concatenate(rows),(q if sd>0 else flip(q)),np.stack([np.tile(th,4),np.repeat([0,.30,.66,1],n)],1),np.concatenate(W)
# ================================================================ lift
def lifts(y):
    """lift(y) of sal_base without its corners"""
    d=np.linspace(-.05,.05,21); w=np.cos(d/.05*np.pi/2)**2; return sum(a*SB.lift(np.asarray(y,float)+b) for a,b in zip(w,d))/w.sum()
flat=lambda y:.0061+.0033*st(-.16,.06,y)                                         # thickness of the outsole that the left shoe does not have
def rise(y,z):
    """how much higher a point of the left shoe is than the same point of the right one: the sole follows the lift, the upper tips as a whole"""
    w=st(.09,.17,z); y=np.asarray(y,float); return (lifts(y)-SB.LIFT*.12*np.clip((-.15-y)/.18,0,1.1)**1.3)*(1-w)+SB.LIFT*(.867+(np.asarray(y,float)-.045)*(1-SB.FORE)/.30)*w-flat(y)
seam=lambda y:OUT(y)+rise(y,0*np.asarray(y,float))
TOE=Pchip([87,92,100,120,150,200,250,300,350,400,460],[.97,.88,.80,.667,.533,.36,.217,.108,.038,.004,0])          # L_Lift_Profile: height of the lower edge as a part of the height of the seam
def under(y): return seam(y)*TOE(np.clip(87+(np.asarray(y,float)-TIPY)/KP,87,460))+.0068*st(.085,.168,y)
LF=cols(spaced(lambda f:1+.4*(1-st(.15,.30,f))-.35*st(.30,.38,f)*(1-st(.62,.74,f))+.45*st(.72,.85,f)+1.6*st(.90,.95,f),30))
def liftring():
    """rows from the ground up; towards the tip, where the block runs out to nothing, they close up in proportion"""
    th=LF; o=lambda *v:tab(SF,[v[0],v[1],v[1],v[2],v[2],v[3]])[0](th)*.001; rows=[]
    def add(off,f): xy=ring(th,off); a,b=seam(xy[:,1]),under(xy[:,1]); rows.append(np.c_[xy,f(a,b,np.maximum(a-b,.0015))])
    add(o(-13,-13,-12,-12),lambda a,b,h:a+.0012); add(o(-2.2,-2.0,-1.6,-1.6),lambda a,b,h:a-.0002); add(o(-1.7,-1.4,-1.0,-1.2),lambda a,b,h:a-np.minimum(.0030,.22*h)); add(o(-2.6,-2.9,-2.4,-2.2),lambda a,b,h:a-np.minimum(.0056,.40*h))
    add(o(.3,.9,.2,-1.6),lambda a,b,h:(a-np.minimum(.0056,.40*h))*.45+(b+np.minimum(.0058,.34*h))*.55); add(o(2.2,3.7,1.8,-1.4),lambda a,b,h:b+np.minimum(.0058,.34*h)); add(o(1.6,3.5,1.7,-2),lambda a,b,h:b+np.minimum(.0016,.12*h)); add(o(-3.2,.4,-1,-5),lambda a,b,h:b); r=np.concatenate(rows[::-1]); return r,len(rows),len(th)
# ================================================================ all parts of one shoe
def build(left):
    """list of parts in the foot frame of the right shoe: dict(n,v,q,a=attributes,...)"""
    P=[]; v,r,c,nm=sole(left); P.append(dict(n='sole',r=r,c=c,rows=nm,**closed(v,r,c))); u=upper(); P.append(dict(n='upper',v=u[0],q=quads(u[1],u[2]),r=u[1],c=u[2],e=u[3])); t=tongue(u); P.append(turned(dict(n='tongue',v=t[0],q=t[1],a=t[2],c=t[3]))); s=sock(t); P.append(turned(dict(n='sock',v=s[0],q=s[1],a=s[2])))
    for i,(L,m,k) in enumerate(laces(u,t)): v,q,a,ln=cord(L,m); P.append(turned(dict(n=f'lace{i}',v=v,q=q,a=a,len=ln,key=k)))
    for sd in (1,-1):
        for i,p in enumerate(PODL if left else PODR): v,q,a,w=leaf(p[1],sd); P.append(dict(n=f'pod{i}{"oi"[sd<0]}',v=v,q=q,a=a,wn=w,fl=sd<0))
    return P
def finish(v,left,side):
    """foot frame -> world"""
    w=v.copy(); w[:,2]+=rise(v[:,1],v[:,2]) if left else 0; return place(w,side)
def orient(v,q):
    """faces of a (nearly) closed form look outwards"""
    c=v-v.mean(0); t=np.concatenate([q[:,:3],q[q[:,3]>=0][:,[0,2,3]]]); return q if np.einsum('ij,ij->i',c[t[:,0]],np.cross(c[t[:,1]],c[t[:,2]])).sum()>0 else flip(q)
def turned(p): q=orient(p['v'],p['q']); p['fl']=not np.array_equal(q,p['q']); p['q']=q; return p
tris=lambda q:int((q[:,3]>=0).sum()+len(q))
# ================================================================ atlas: every part is cut into flat pieces, the pieces stand on shelves; nothing overlaps
PAD=5; DEN=(N-2*PAD)/sum(HALF); HX=HALF[0]/KP                                # texels per metre (a strip that runs round the shoe fills the width); length of a side in drawing pixels
wrap=lambda a:np.concatenate([a,a[:,:1]],1); full=lambda a,r:np.broadcast_to(a,(r,len(a)))
def grid(U,V,*A):
    """uv and attributes corner by corner, in the order of quads()"""
    r,c=U.shape; i,j=np.meshgrid(np.arange(r-1),np.arange(c-1),indexing='ij'); I=np.stack([i,i+1,i+1,i],-1).ravel(); J=np.stack([j,j,j+1,j+1],-1).ravel(); return np.stack([U[I,J],V[I,J]],1),np.stack([np.broadcast_to(a,(r,c))[I,J] for a in A],1)
def run(P,k=1.): d=np.linalg.norm(np.diff(P,axis=0),axis=2)*k; return np.concatenate([np.zeros((1,d.shape[1])),np.cumsum(d,0)])
def cut(p,left=False):
    """part -> pieces [uv in metres, attributes, density], in the order of its faces"""
    n=p['n'].rstrip('0123456789oi'); v=p['v']
    if n in('sole','lift'):
        r,c=p['r'],p['c']; th=np.append(MF if n=='sole' else LF,2.); G=wrap(v[:r*c].reshape(r,c,3)); X=(1-np.abs(1-th))*HX; w=grid(full(np.interp(th,_T,_S),r),run(G),*((X,np.arange(r)[:,None],0) if n=='sole' else (seam(G[...,1])-G[...,2],G[...,2]-under(G[...,1]),X))); i=plate(c); i=i[i>=0]; return [[*w,1.],[v[i][:,[1,0]],np.c_[v[i,:2],0*i-1.],.10 if left and n=='sole' else .42]]
    if n=='upper':
        r,c=p['r'],p['c']; th=np.append(UC,2.); G=wrap(v.reshape(r,c,3)); X=(1-np.abs(1-th))*HX; E=wrap(p['e'].reshape(r,c)); k=UR+1; a=grid(full(np.interp(th,_T,_S),k),run(G[:k])*1.06,th,E[:k],E[1]-E[:k])
        R=G[k-1:]; f=np.ones((len(R)-1,1)); f[len(ROLL):]=.12; a2=run(R); t0=ROLL.index(97)+1; ac=np.where(np.arange(len(R))[:,None]<=t0,R[...,2]-R[t0,:,2],a2-a2[t0]); return [[*a,1.],[*grid(full(run(G[k-1][:,None])[:,0],len(R)),run(R,f),X,a2,ac),1.]]
    if n=='tongue':
        m=p['c']; nc=m//2; G=v.reshape(-1,m,3); r=len(G); u=run(G[:,nc//2:nc//2+1])[:,0]; W=wrap(G); k=np.ones(m); k[nc:-1]=.12; V=run(W.transpose(1,0,2),k[:,None]).T; V=V-V[:,nc//2:nc//2+1]; hw=V[:,nc-1:nc]; q=wrap(p['a'][:,1].reshape(r,m)); ins=wrap(p['a'][:,2].reshape(r,m)); q[:,-1]=-1; ins[:,-1]=1; p['hw']=((u[-1]-u)[::-1],hw[::-1,0]); w=grid(full(u,m+1).T,V,(u[-1]-u)[:,None],q*hw,ins)
        j=np.arange(nc-1); e=u[-1]; U4=np.stack([0*j+e+.006,0*j+e+.006,0*j+e,0*j+e],1).ravel(); V4=np.stack([V[-1,j],V[-1,j+1],V[-1,j+1],V[-1,j]],1).ravel(); return [[np.concatenate([w[0],np.c_[U4,V4]]),np.concatenate([w[1],np.c_[0*U4,.02+0*U4,np.tile([1.,1.,0,0],nc-1)]]),1.]]
    if n=='sock':
        c=16; r=(len(v)-1)//c; G=wrap(v[:-1].reshape(r,c,3)); u=np.linspace(0,1,c+1)*.36; V=run(G).mean(1); w=grid(full(u,r),V[:,None]+0*G[...,0],G[...,2],np.arange(c+1)[None]*1.,0); T=np.stack([u[:-1],(u[:-1]+u[1:])/2,u[1:]],1).ravel(); Vt=np.tile([V[-1],V[-1]+.012,V[-1]],c); return [[np.concatenate([w[0],np.c_[T,Vt]]),np.concatenate([w[1],np.c_[0*T+v[-1,2],0*T,0*T]]),.45]]
    if n=='lace': r=int(p['a'][-1,1])+1; G=wrap(v.reshape(-1,r,3)); S=p['a'][::r,0]; k=len(S); return [[*grid(full(S,r+1).T,run(G.transpose(1,0,2)).T,S[:,None],np.arange(r+1)[None]*1.,p['len']),1.16]]
    if n=='pod': t=p['a'][:,0].reshape(4,-1); X=(1-np.abs(1-t))*HX; y=PY(v[:,2]).reshape(4,-1); return [[*grid(X*KP,-y*KZ,X,y,0),1.25]]
def pack(L):
    """sets every piece down on the lowest free place (high pieces first) -> uv in texels; a deeper LIFT squeezes the heights a little"""
    for uv,_,d in L: uv-=uv.min(0); uv*=DEN*d
    for k in np.arange(1,.6,-.02):
        size=[np.ceil(uv.max(0)*[1,k]).astype(int)+2*PAD for uv,_,_ in L]; sky=np.zeros(N,int); at={}
        for i in sorted(range(len(L)),key=lambda i:(size[i][0]<N*.9,-size[i][1],-size[i][0],i)): w,h=size[i]; m=np.lib.stride_tricks.sliding_window_view(sky,w).max(1); x=int(m.argmin()); at[i]=(x+PAD,m[x]+PAD); sky[x:x+w]=m[x]+h
        if sky.max()<=N: break
    print(f'atlas: {len(L)} pieces, filled to {sky.max()} of {N}, heights x {k:.2f}'); assert sky.max()<=N
    for i,p in enumerate(L): p[0][:,1]*=k; p[0]+=at[i]
def tidy(v,n,q,uv):
    """quads whose corners coincide (tips of the pods) become triangles, vertices without a face are left out"""
    c=np.where(q[:,3]>=0,4,3); s=np.concatenate([[0],np.cumsum(c)[:-1]]); keep=np.ones(len(uv),bool); q=q.copy(); f=np.flatnonzero(c==4)
    for a,b in ((0,1),(1,2),(2,3),(3,0)):
        d=f[np.linalg.norm(v[q[f,a]]-v[q[f,b]],axis=1)<1e-7]; d=d[q[d,3]>=0]; k=max(a,b); keep[s[d]+k]=False; q[d]=np.c_[np.delete(q[d],k,1),np.full(len(d),-1)]
    u=np.zeros(len(v)+1,int); u[q[q>=0]]=1; m=u[:-1]>0; u=np.cumsum(u)-1; return v[m],n[m],np.where(q>=0,u[q],-1),uv[keep]
def corners(q):
    """number of corners of each face; order that turns every face round"""
    c=np.where(q[:,3]>=0,4,3); s=np.concatenate([[0],np.cumsum(c)[:-1]]); return c,np.concatenate([np.arange(a+n-1,a-1,-1) for a,n in zip(s,c)])
# ================================================================ ambient occlusion: how much of the sky every texel sees (depth maps from many directions)
@nb.njit(cache=True)
def _depth(U,V,W,T,n,m):
    z=np.full((n,m),-1e9)
    for t in T:
        a,b,c=t; e=(U[b]-U[a])*(V[c]-V[a])-(V[b]-V[a])*(U[c]-U[a])
        if abs(e)<1e-12: continue
        for i in range(max(int(min(V[a],V[b],V[c])),0),min(int(max(V[a],V[b],V[c]))+2,n)):
            for j in range(max(int(min(U[a],U[b],U[c])),0),min(int(max(U[a],U[b],U[c]))+2,m)):
                w1=((j-U[a])*(V[c]-V[a])-(i-V[a])*(U[c]-U[a]))/e; w2=((U[b]-U[a])*(i-V[a])-(V[b]-V[a])*(j-U[a]))/e
                if w1>=-1e-6 and w2>=-1e-6 and w1+w2<=1+1e-6: d=W[a]+w1*(W[b]-W[a])+w2*(W[c]-W[a]); z[i,j]=max(z[i,j],d)
    return z
@nb.njit(cache=True,parallel=True,fastmath=True)
def _seen(P,M,u,v,d,z,lo,h,out,sm):
    n,m=z.shape
    for i in nb.prange(len(P)):
        c=M[i,0]*d[0]+M[i,1]*d[1]+M[i,2]*d[2]
        if c<=.02: continue
        x=P[i,0]+M[i,0]*.0014; y=P[i,1]+M[i,1]*.0014; w=P[i,2]+M[i,2]*.0014; a=(x*u[0]+y*u[1]+w*u[2]-lo[0])/h; b=(x*v[0]+y*v[1]+w*v[2]-lo[1])/h; e=x*d[0]+y*d[1]+w*d[2]+.0010+h*min(math.sqrt(1-min(c*c,1.))/c,4.); j=int(a); k=int(b); fa=a-j; fb=b-k; s=0.
        for g in range(4):
            jj=j+(g&1); kk=k+(g>>1)
            if jj<0 or kk<0 or jj>=m or kk>=n or z[kk,jj]<=e: s+=(fa if g&1 else 1-fa)*(fb if g>>1 else 1-fb)
        out[i]+=c*s; sm[i]+=c
def ambient(v,t,P,M,nd=110,h=.0013):
    out=np.zeros(len(P)); sm=np.zeros(len(P))
    for i in range(nd):
        z=1-(2*i+1)/nd; a=i*2.399963; r=math.sqrt(1-z*z); d=np.array([r*math.cos(a),r*math.sin(a),z]); u=np.cross(d,[0,0,1.] if abs(z)<.9 else [1.,0,0]); u/=np.linalg.norm(u); w=np.cross(d,u); U,V=v@u,v@w; lo=np.array([U.min()-2*h,V.min()-2*h]); D=_depth((U-lo[0])/h,(V-lo[1])/h,v@d,t,int((V.max()-lo[1])/h)+3,int((U.max()-lo[0])/h)+3); _seen(P,M,u,w,d,D,lo,h,out,sm)
    return (out/np.maximum(sm,1e-6)).astype(F)
# ================================================================ paint, in the frame of the right shoe: X = drawing pixels along a side from the middle of the heel, y = py of R_Standard_Profile
C={k:hx(v) for k,v in dict(mid='4a4647',low='3d3a3a',face='524e4e',strip='645e5e',leaf='5d5858',leafd='4e4a4a',light='605b5b',dark='181615',out='3a3737',outl='524d4d',upper='292625',cell='161413',knit='3f3b39',vein='4a4643',guard='4c4846',lace='373332',lacel='4a4543',laced='171514',sock='2c2725',lining='1e1c1b',rib='46423f',ribl='655f5c',groove='151312',pad='2d2a29',pipe='423e3c',edge='423e3c',lift='403b39',liftd='342f2e',bead='504a49').items()}
over=lambda c,k,m:mix(c,C[k] if isinstance(k,str) else k,m); bump=lambda x,w:np.exp(-(np.asarray(x,F)/w)**2)
@nb.njit(cache=True)
def _spread(P,r,G):
    """takes every point that is at least r away from all taken ones (G: empty grid with room for four per cell)"""
    out=[]; n0,n1,n2,_=G.shape
    for i in range(len(P)):
        a,b,c=int(P[i,0]),int(P[i,1]),int(P[i,2]); ok=True
        for u in range(max(a-1,0),min(a+2,n0)):
            for v in range(max(b-1,0),min(b+2,n1)):
                for w in range(max(c-1,0),min(c+2,n2)):
                    for j in G[u,v,w]:
                        if j>=0 and (P[j,0]-P[i,0])**2+(P[j,1]-P[i,1])**2+(P[j,2]-P[i,2])**2<r*r: ok=False
        if ok:
            for m in range(4):
                if G[a,b,c,m]<0: G[a,b,c,m]=i; out.append(i); break
    return np.array(out)
def cells(P,sx,sy,sz):
    """irregular cells of about that size, spread evenly over the surface: distance to the border of the cell (in cells), random number of the cell, how level the border runs"""
    from scipy.spatial import cKDTree
    Q=P/np.array([sx,sy,sz]); Q=Q-Q.min(0)+1; i=np.random.default_rng(7).permutation(len(Q))[:400000]; C_=Q[i]; k=_spread(C_,.80,np.full(tuple(Q.max(0).astype(int)+2)+(4,),-1,np.int64)); T=C_[k]; d,j=cKDTree(T).query(Q,2,workers=4); e=T[j[:,1]]-T[j[:,0]]; l=np.linalg.norm(e,axis=1); return ((d[:,1]**2-d[:,0]**2)/(2*l)).astype(F),(j[:,0]*.61803%1).astype(F),(1-np.abs(e[:,1])/l).astype(F)
_f=np.linspace(0,1,4001); _r=ring(_f); PXX=lambda X:np.interp(X/HX,_f,PX(_r[:,1])); XF=lambda px:TH(Y(np.clip(px,80.3,1021.7)),1)*HX
_k=int(np.argmax(_r[:,0]>.0995)); XH=lambda d:np.interp(np.asarray(d)*.0006308,_r[:_k,0],_f[:_k])*HX; PH=lambda p:np.interp(p,[287,308,317,345,387,424],[273.5,295,302,334.5,384.5,424])          # R_Standard_Heel: px from the middle, py
R_=lambda s:(lambda a:np.c_[XF(a[:,0]),a[:,1]])(nums(s)); L_=lambda s:(lambda a:np.c_[XF(a[:,0]),a[:,1]])(fromL(nums(s))); H_=lambda s:(lambda a:np.c_[XH(a[:,0]),PH(a[:,1])])(nums(s))
def HL_(s):
    """the same for L_Lift_Heel: share of the height between its seam and its bead"""
    a=nums(s); X=XH(a[:,0]); o,h=(np.interp(a[:,0],[0,50,100,114,140,154],v) for v in ([331,332,337.5,340,345,348],[269,269,269.7,270,271.5,273])); y=Y(PXX(X)); p,q=PY(OUT(y)),PY(BEA(y)); return np.c_[X,p-(o-a[:,1])/(o-h)*(p-q)]
def ink(S,L,soft=.3):
    """tapering strokes [(points, widths), ..] in one picture"""
    im=S.blank(); g=SL.ImageDraw.Draw(im)
    for p,w in L: c=curve(p,8); d=np.gradient(c,axis=0); m=np.stack([-d[:,1],d[:,0]],1); m/=np.linalg.norm(m,axis=1,keepdims=True)+1e-9; r=np.interp(np.linspace(0,1,len(c)),np.linspace(0,1,len(w)),w)[:,None]/2; g.polygon(S.pt(np.concatenate([c+m*r,(c-m*r)[::-1]])),fill=255)
    return S.done(im,soft)
FLOWR=dict(dark=['160,357 188,351 227,337 255,328 302,323 340,325','405,344 380,352 350,362 320,372 290,382 260,395 225,405','365,411 400,398 430,383 462,370 492,359'],light=['140,362 159,363 188,363 220,369 249,377.5 268,384','260,404 290,390 320,380 350,374 365,367 385,356 410,348','232,340 262,331.5 300,327 340,329','498,357.5 530,367.5 560,377.5 588,386'])
FLOWL=dict(dark=['798.8,323 855,322 892.5,326 917.5,334.7 942.5,341 970.6,338.8','683,341 711,352 748.8,359.7 780,364.4 798.8,367.5','580,369 598.8,375.3 630,382 658,385','717.5,358 755,366 767.5,369'],light=['790,320 830,323.5 880,326 911,331','906,321 935,310.5 962,304 990,301','606.6,362 642.5,352.5 667.5,347.5','745.6,375.3 767.5,370.6 783,370'])
FRONT=dict(light=['538,403.4 572,390 602,380','590,400 617,388 648,384.5','631,408.6 655,400 693,391','686,413.8 714,405 755,400','755,406 810,401 865,391.5 914,379 958,360 990,337'],dark=['545,405 577,392.5 604,383','614,412 645,401.7 672,393','700,415 730,407 770,403'])
HEELR=dict(dark=['135,328 117,325.5 87,331 44,345'],light=['114,374 87,360 57,349.5 33,346','130,318.5 96,319.5 50,321.5 0,322.5'],soft=['60,341 30,342 0,342','45,364 20,361.5 0,361','100,349 70,340 33,343'])
HEELL=dict(dark=['143,284 130,279.6 112,277 92,279 74,284.8 56,291.6 42,295.5'],light=['137,346.5 120,331 100,319.5 82,309 62,301 42,298','146,282 130,278 104,275.5 60,274.5 0,274.5'],soft=['55,318.5 30,314 0,313','80,281 50,287 30,290.5','96,322 70,326 0,325'])
def ribs():
    """fine diagonal ribs of the front half"""
    d=[]; l=[]; low=lambda x:np.interp(x,[534,541,557,567,583,597,625,655,707,755,800,843,883,900,930,960,985,1000],[337,340,346.5,353,361,367,373,377,384.5,385.5,382,376,366,360,347,331,317,305]); sl=lambda x:np.interp(x,[540,600,700,800,900,960,990],[.25,.29,.37,.44,.62,.85,1.]); x=541.
    while x<992:
        t=np.linspace(0,130,80); a=x+t; b=low(x)-sl(x)*t+.0006*t*t; k=b>PY(TOP(Y(np.minimum(a,1012))))+11
        if k.sum()>7: q=np.c_[XF(a[k]),b[k]][::max(1,k.sum()//9)]; d.append((q,[.5,2.3,2.4,.6])); l.append((q+[0,2.5],[.3,2,2,.3]))
        x+=5.7*math.hypot(1,sl(x))/max(sl(x)+(low(x+4)-low(x-4))/8,.18)
    return d,l
_sheets={}
def sheet(left):
    """line work of the midsole of one shoe"""
    if left in _sheets: return _sheets[left]
    S=Sheet(-4,262,HX+4,424,3); D=[]; G=[]; E=[]; leafs=lows=pods=rings=0; t=np.linspace(0,1,25); w=[.5,1.9,2.1,1.9,.5]
    for p in (PODL if left else PODR):
        for i,q in enumerate(p):
            f,a,b=lens(q,t); f=f*HX; D+=[(np.c_[f,a],w),(np.c_[f,b],[.6,2.3,2.6,2.3,.6])]; E+=[(np.c_[f,a+2.3][2:-2],[0,1.6,2,1.6,0]),(np.c_[f,b+2.4][2:-2],[0,1.4,1.7,1.4,0])]; o=np.concatenate([np.c_[f,a],np.c_[f,b][::-1]]); m=S.poly(o,.4,False)
            if i==2: leafs=np.maximum(leafs,m); lows=np.maximum(lows,S.poly(np.concatenate([np.c_[f,a*.45+b*.55],np.c_[f,b][::-1]]),1.6,False))
            if i==1: pods=np.maximum(pods,m)
            if i==0: rings=np.maximum(rings,m)
    fl=FLOWL if left else FLOWR; T=L_ if left else R_; he,H=(HEELL,HL_) if left else (HEELR,H_); D+=[(T(s),[.4,2.6,2.8,.4]) for s in fl['dark']]+[(R_(s),[.3,1.5,.3]) for s in FRONT['dark']]+[(H(s),[.4,2.4,2.4,.3] if left else [2.4,2.4,.3]) for s in he['dark']]; E+=[(T(s),[.3,2.4,2.4,.3]) for s in fl['light']]+[(R_(s),[.2,2.0,.2]) for s in FRONT['light']]+[(H(s),[.4,2.8,1.6]) for s in he['light']]+[(H(s),[.2,1.1,.8]) for s in he['soft']]
    a,b=ribs(); _sheets[left]=(S,ink(S,D),ink(S,E,.5),ink(S,a),ink(S,b,.4),leafs,lows,pods,rings); return _sheets[left]
def hollow(c,P):
    """R_Standard_Heel: under the heel a dark crescent with a hook at both ends and a notch in the middle of the ground line"""
    x=np.abs(P[:,0]); z=P[:,2]; h=st(.066,.105,P[:,1]); u=np.minimum(x/.057,1); w=h*(1-st(.0555,.0570,x)); t=.0122-.0012*u*u-z; s=.0046+.0064*np.clip((u-.15)/.85,0,1)**2.2-z            # t, s: metres below the upper and the lower line of the crescent
    c=c*(1-.20*w*st(-.0010,.0020,t)*(1-.6*st(-.0003,.0010,s)*u*u))[:,None]; c=over(c,'dark',.16*w*bump(t,.0005)); c=over(c,'dark',.80*w*bump(s,.0004)); c=over(c,'dark',.95*h*(1-st(.0021,.0030,np.hypot(x-.0572,(z-.0114)*1.6))))
    c=over(c,'dark',.92*h*(1-st(-.0003,.0006,x-.0033-.0050*np.clip(1-z/.0026,0,1)**2))*(1-st(.0062,.0070,z+x*.5))); return over(c,'dark',.6*h*bump(x-.0885+(z-.0070)*.7,.0007)*(1-st(.0028,.0036,np.abs(z-.0070))))
def midsole(P,X,y,row,nm,left):
    """wall, rail and thin outsole; pods: the same with row=None"""
    S,D,E,rd,rl,leafs,lows,pods,rings=sheet(left); px=PXX(X); py=P[:,1]; wall=row is None; rp,bp,tp,op=(PY(f(py)) for f in (RAI,BEA,lambda y:TOP(y)+BUMP(X/HX),OUT)); at=lambda a:S.at(a,X,y)
    c=np.broadcast_to(C['mid'],P.shape).copy(); front=st(585,650,px); lf,pd,rg=at(leafs),at(pods),at(rings); c=over(c,'low',.65*(1-front)*(1-rg)); c=over(c,'low',.5*front*st(3,12,y-bp)); c=over(c,'mid',.6*pd); c=over(c,'leaf',.9*lf); c=over(c,'leafd',.8*lf*at(lows))
    c=over(c,'light',.60*at(E)); c=over(c,'dark',.80*at(D))
    up=st(-.6,.6,rp-y); bead=st(-.4,.8,y-rp)*(1-st(-.8,.4,y-bp))*(1-front*.7); c=over(c,'light',.8*bead); c=over(c,'dark',.80*bump(y-bp,1.25+.75*(1-st(90,190,X)))*(1-front)); c=over(c,'face',up)
    wl=np.interp(px,[520,600,700,900,1000],[0,6,11,11,6]); c=over(c,'light',.85*up*st(515,600,px)*(1-st(wl-1.5,wl+1.5,rp-y))); c=over(c,'light',.50*up*at(rl)); c=over(c,'dark',.82*up*at(rd)); c=over(c,'strip',up*(1-st(7.5,10.,y-tp))); c=over(c,'dark',.85*bump(y-rp,1.15+.35*front))
    if wall: return c
    k=nm.index('m0'); under=1-st(k-1.5,k-1.05,row); c=over(c,'out' if not left else 'dark',under)
    if not left:
        c=over(c,'outl',.8*st(30,110,X)*bump(row-(k-2.15),.33)*st(1.6,2.2,row)); c=over(c,'dark',.9*bump(row-(k-1.),.42))
        for x in (272,363,455,555,660,733,842,904,953): c=over(c,'dark',.85*np.exp(-((px-x)/7.)**4)*st(.6,1.0,row)*(1-st(2.4,2.9,row)))
        c=over(c,'dark',.35*(1-st(.2,1.1,row))*(1-st(.10,.13,py))*(1-st(-.115,-.165,py))); m=row<2.9; c[m]=hollow(c[m],P[m])
    return c
KW,KH=.0060,.0022                                                               # one hole of the mesh of the upper: length along the shoe, height of a row
@nb.njit(cache=True,parallel=True,fastmath=True)
def _knit(t,v,T,h):
    """net of wavy threads. Rows of holes lie one above the other, every other row moved by half a hole; a hole pushes the thread above it up and the thread below it down, so the threads touch between the holes. T[k] = place along row k in holes, at t = 0..2 -> distance to the nearest thread, its chance, distance to the next thread above and below (in rows)"""
    o=np.empty((len(t),4),np.float32); K,M=T.shape
    for a in nb.prange(len(t)):
        x=min(max(t[a],0.),2.)/2*(M-1); j=min(int(x),M-2); f=x-j; q=v[a]/h; k0=int(math.floor(q)); up=9.; dn=9.; hu=0.; hd=0.; b0=0.
        for k in range(k0-3,k0+3):
            m=min(max(k,0),K-1); u=T[m,j]*(1-f)+T[m,j+1]*f+.5*(k&1); i=int(math.floor(u))
            if u<i+.36*(SL._h(i,k,3,11)-.5): i-=1
            elif u>=i+1+.36*(SL._h(i+1,k,3,11)-.5): i+=1
            l=i+.36*(SL._h(i,k,3,11)-.5); r=i+1+.36*(SL._h(i+1,k,3,11)-.5); b=math.sin(math.pi*(u-l)/(r-l))*(.35+.65*SL._h(i,k,4,13))
            if k>k0-3:
                e=q-(k+.50*(b0-b)); c=SL._h(i,k,9,17)
                if e<=0 and -e<up: up=-e; hu=c
                if e>0 and e<dn: dn=e; hd=c
            b0=b
        o[a,0]=min(up,dn); o[a,1]=hu if up<dn else hd; o[a,2]=up; o[a,3]=dn
    return o
_T2=None
def knit(t,v,T=None):
    """fine knitted mesh: light threads, dark holes below them; t = place round the shoe, v = metres above the rail"""
    global _T2
    if T is None and _T2 is None:
        th=np.linspace(0,2,401); D,L=column(th); b=L[:,0]-.0061; _T2=[]                # every row has a whole number of holes between the middle of both sides, there they stand in good order
        for z in (np.arange(72)+.5)*KH: p=np.stack([[np.interp(-a,-l,d[:,k]) for k in range(3)] for a,l,d in zip(np.maximum(b-z,0),L,D)]); d=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]); l=d[300]-d[100]; _T2.append((d-d[100])/l*round(l/KW))
        _T2=np.array(_T2)
    d,h,up,dn=_knit(np.ascontiguousarray(t,float),np.ascontiguousarray(v,float),_T2 if T is None else T,KH).T; c=over(np.broadcast_to(C['upper'],(len(d),3)),'cell',st(.06,.24,up)*(1-st(.40,1.,up))*st(.45,.95,up+dn)); return over(c,'knit',np.clip(.1+h,0,1)*(1-st(.08,.27,d)))
def crackle(P,a,b,c_,col='upper'):
    """coarser irregular leather of the heel"""
    d,h,_=cells(P,a,b,c_); c=over(np.broadcast_to(C[col],P.shape),'cell',.48*st(.08,.32,d)); return over(c,'vein',np.clip(.22+1.15*SL.noise(P,330.,11),0,1)*(1-st(.02,.11,d)))*(.94+.12*h)[:,None]
GUARD='431,107 440,98 458,87 470,84 480,86 500,97 511,103 530,101 553,110 572,124 560,131 545,135 535,133 503,120 480,124 465,125 450,118'
def guards():
    """grey eyelet pieces of the lacing in a picture of (px along the shoe, px below the edge): the piece of the two upper eyelets is traced in the profile drawing, the four lower ones share a band with a tab round each hole"""
    from scipy.interpolate import LinearNDInterpolator as Li
    th=np.linspace(.30,.90,90); e=np.linspace(0,.05,36); Q=np.concatenate([skin(th,np.full(90,x))[0] for x in e]); f=Li(np.c_[PX(Q[:,1]),PY(Q[:,2])],np.repeat(e,90)); S=Sheet(400,-6,830,110,4); a=nums(GUARD); d=f(a); G=np.c_[a[:,0],np.where(np.isnan(d),-.0005,d)/KP]
    T=[(566,-3),(570,24)]; k=.001/KP
    for c,m in EYE[2:]: T+=[(c-20,.60*m*k),(c-10,m*k+13),(c+3,m*k+19),(c+15,m*k+12),(c+25,.60*m*k)]
    T=curve(T+[(790,18),(806,-3)],6); return S,S.poly(G,.5),S.poly(T,.6,False),np.maximum(ink(S,[(np.r_[G,G[:1]],[1.6,1.6])],.4),.7*ink(S,[(T[::3],[.4,1.6,1.6,.4])],.4))
FOLDS=[('745,312 775,298 813,279 860,254 920,236 953,232',(4,13,15,12,5)),('800,322 830,307 880,285 926,266 962,257',(3,10,12,9,3)),('700,300 740,280 790,257 830,243',(2,8,9,3))]
CT=np.array([[0,.785],[.016,.753],[.030,.690],[.043,.612],[.058,.55],[.075,.50],[.087,.445],[.106,.365],[.122,.345],[.146,.31],[.169,.24],[.187,.165],[.205,.105],[.222,.062],[.250,.015],[.27,-.05]])           # upper edge of the ribbed counter: metres from the seam of the heel, share of the height of the upper
RIB=np.array([[0,0,5],[.01,5.1,4.95],[.02,10.4,4.9],[.035,18.5,4.8],[.05,25.8,4.7],[.06,30.4,4.53],[.07,34.6,4.35],[.08,38.6,4.29],[.09,41.9,4.24],[.1,44.6,4.18],[.12,49.4,4.13],[.14,53.8,4.06],[.16,57.4,3.9],[.18,61,3.7],[.2,64.8,3.58],[.22,68.7,3.5],[.25,75,3.4],[.3,86.5,3.3]])          # its ribs, measured in both drawings: metres from the seam, how high the rib that starts at the rail has climbed, distance of the ribs (mm)
_g=None
def skinpaint(P,t_,e,dr):
    global _g
    if _g is None: _g=(guards(),eyelets(),(lambda S:(S,ink(S,[(nums(s),w) for s,w in FOLDS],3.)))(Sheet(640,200,1030,350,2)))
    (S,g1,g2,go),ey,(Sf,fo)=_g; X=(1-np.abs(1-t_))*HX; px,py=PX(P[:,1]),PY(P[:,2]); s=X*KP; t=dr/np.maximum(dr+e,1e-4); c=knit(t_,dr); h=s<.10; c[h]=mix(c[h],crackle(P[h],.0056,.0056,.0046),1-st(.055,.095,s[h])); c=over(c,'knit',.38*Sf.at(fo,px,py))
    b=np.interp(s,CT[:,0],CT[:,1]); m=(1-st(-.012,.012,t-b))*(1-st(.245,.262,s)); c=over(c,'cell',.50*bump(t-b-.02,.035)*(1-st(.22,.26,s)))
    ph=(P[:,2]-.0862-np.interp(s,RIB[:,0],RIB[:,1])*.001)/(np.interp(s,RIB[:,0],RIB[:,2])*.001); i=np.floor(ph); f=ph-i; k=np.broadcast_to(C['rib'],P.shape)*(.93+.14*SL.noise(P,1300.,9))[:,None]; k=over(k,'ribl',.85*bump(f-.76,.12)); dot=st(.30,.62,SL.noise(np.c_[s*330,i*7.3,0*s],1.,3)); k=over(k,'groove',(1-st(.10,.21,np.minimum(f,1-f)))*(.55+.45*dot)); c=mix(c,k,m)
    c=over(c,'groove',.95*(1-st(.0006,.0015,s))*(t<b+.13)*(1-st(b,b+.13,t))); c=over(c,'ribl',.35*bump(s-.0028,.0009)*m)
    d=e/KP; a1,a2,a3=(S.at(x,px,d) for x in (g1,g2,go)); c=over(c,'guard',.50*a2); c=over(c,'guard',.95*a1); c=over(c,'dark',.45*a3)
    q=np.min([np.sqrt(((P-k.astype(F))**2).sum(1)) for sd in (1,-1) for k in ey[sd][1]],0); c=over(c,'guard',.45*(1-st(.0086,.0116,q))); c=over(c,'dark',.92*(1-st(.0056,.0074,q)))
    return over(over(c,'dark',.60*(1-st(.0004,.0026,dr))),'dark',.88*(1-st(.0004,.0024,e))*np.interp(X,[0,40,100],[.28,.55,1]))
def collar(P,X,a,ac):
    """rolled collar: soft leather, on top a piping that is broad at the heel (R_Standard_Heel); a = metres above the groove, ac = metres below the top (negative, outside) or behind it (inside)"""
    f=X/HX; heel=1-st(.20,.28,f); w=np.interp(X,[0,60,140,220],[.0075,.0072,.0062,.0075]); c=np.broadcast_to(C['pad'],P.shape).copy(); m=f<.30; c[m]=mix(c[m],crackle(P[m],.0056,.0056,.0050,'pad'),.65*heel[m]); band=st(-w-.0006,-w+.0006,ac); pipe=np.maximum(band*np.interp(X,[60,150],[1,.45]),1-heel)*(1-.80*st(.43,.50,f)); c=over(c,'pipe',.88*pipe); c=over(c,'strip',.42*pipe*bump(ac+w*.30,w*.30)); c=over(c,'dark',.75*heel*np.interp(X,[60,150],[1,.4])*bump(ac+w+.0007,.0008)); c=over(c,'dark',.88*(1-st(.0004,.0020,a))*np.interp(X,[0,40,100],[.28,.55,1]))
    return over(c*(.97+.06*SL.noise(P,1100.,4))[:,None],'lining',st(.0040,.0240,ac)*(1-st(.42,.47,f))+st(.0015,.0045,ac)*st(.42,.47,f))
def tonguepaint(top,x,ins,hw):
    """padded, knitted like the upper, with a smooth border; top = metres from the upper end, x = metres from the middle line, hw = half its width at the places top"""
    d=np.minimum(top,np.interp(top,*hw)-np.abs(x)); c=knit(x/.12+1,top+.02,np.tile(np.array([-.12,0,.12])/KW,(4,1))); c=over(c,'edge',1-st(.0050,.0060,d)); c=over(c,'strip',.35*bump(d-.0030,.0014)); c=over(c,'dark',.7*bump(d-.0061,.0007)); return over(c,'lining',st(.3,.7,ins))
def lacepaint(P,s,j,ln):
    w=np.interp(j,range(7),[-1,-.62,.62,1,.62,-.62,-1]); top=(j<3.02); c=np.broadcast_to(C['lace'],P.shape); c=over(c,'lacel',.8*bump(w+.12,.55)*top)
    for k in (-.55,-.27,0,.27,.55): c=over(c,'laced',.42*bump(w-k,.055)*top)
    c=c*(1+.035*np.sin(s*2*np.pi/.0024+4*np.abs(w)))[:,None]; c=over(c,'laced',.55*st(.70,1.,np.abs(w))); c=over(c,'laced',.35*~top); return over(c,'laced',.85*(1-st(.0035,.0105,np.minimum(s,ln-s))))
def sockpaint(P,z,j): c=np.broadcast_to(C['sock'],P.shape)*(1+.09*np.cos(j*2*np.pi*3))[:,None]; return over(c,'dark',.75*(1-st(.135,.195,z)))
def liftpaint(P,a,b,X):
    """matte block: lip under the seam (light above, dark below), mould line, dark band on the ground, which fades where the sole rolls up to the toe (000, 315 and 270 show a plain block there)"""
    a,b=a/KZ,b/KZ; h=np.maximum(a+b,1.); zone=np.minimum(34.,.42*h); k=np.minimum(9.,.2*h); q=np.minimum(10.5,.22*h); g=SL.noise(P,900.,5)*.6+SL.noise(P,1900.,6)*.4
    c=over(np.broadcast_to(C['lift'],P.shape),'liftd',.50*(1-st(zone-2,zone+1,a))); c=over(c,'dark',.32*(1-st(k,k+15,a))); c=over(c,'light',.32*bump(a-zone-1,.9)); c=c*(.94+.12*g+.04*bump(SL.noise(P,340.,7)-.5,.035))[:,None]
    c=over(c,'liftd',1-st(k-.6,k+.6,a)); c=over(c,'bead',.55*bump(a-2.8,2.2)); c=over(c,'dark',.75*bump(a,1.3)); c=over(c,'dark',.97*bump(a-k-.8,2.3)); e=1-st(.0015,.0080,under(P[:,1]))*st(-.06,-.12,P[:,1]); c=over(c,'light',.25*e*bump(b-q-8,1.3)*st(.35,.6,SL.noise(P,500.,8))); c=over(c,'liftd',.85*e*(1-st(q-.6,q+.6,b))); return over(c,'dark',.90*e*bump(b-q,1.))
def bottom(P,left,lift):
    """what stands on the ground; the part that rolls up to the toe is seen from the front: there it has the colour of the wall and is lighter, because it only gets light from below"""
    y=P[:,1]; px=PX(y); toe=st(-.125,-.185,y); heel=st(.085,.125,y); g=.96+.08*SL.noise(P*[1,1,0],700.,8); c=np.broadcast_to(C['liftd' if lift else 'out'],P.shape)*((.82+.12*heel)*g)[:,None]
    if not lift:
        for x in (320,363,410,455,505,555,610,660,700,733,790,842,875,904,953): c=over(c,'dark',.6*(1-.8*st(800,900,px))*bump(px-x-10*np.cos(P[:,0]*22),2.4))
        c=hollow(over(c,'dark',.5*(1-toe)*bump(P[:,0]-MID(y),.0020)),P)
    return mix(c,C['lift' if lift else 'out']*((1.08+.34*st(-.32,-.20,y) if lift else 1.02+.10*st(-.32,-.20,y))*g)[:,None],toe)
# ================================================================ all together
def roll(p,n):
    """where the sole rolls up to the toe there is no edge between wall and underside: seen from the front the block stays one dark piece"""
    if p['n'] not in('sole','lift'): return n
    r,c=p['r'],p['c']; u=np.arange(r*c,r*c+c); w=st(.002,.012,p['w'][u,2])[:,None]; a=n[:c]*.72+n[u]*.28; a/=np.linalg.norm(a,axis=1,keepdims=True); n=n.copy()
    for i in (np.arange(c),u): n[i]=n[i]*(1-w)+a*w; n[i]/=np.linalg.norm(n[i],axis=1,keepdims=True)
    return n
def shoe(left):
    P=build(left)
    if left: v,r,c=liftring(); P.append(dict(n='lift',r=r,c=c,**closed(v,r,c)))
    for p in P: p['w']=p['v']+(np.c_[0*p['v'][:,:2],rise(p['v'][:,1],p['v'][:,2])] if left and p['n']!='lift' else 0); n=normals(p['w'].astype(float),p['q'].astype(np.int64)); k=np.linalg.norm(p['wn'],axis=1)>0 if 'wn' in p else np.zeros(len(n),bool); n[k]=p['wn'][k] if k.any() else n[k]; p['nw']=roll(p,n)
    return P
def make(save=True):
    """builds everything; save=False writes nothing (to try another LIFT) -> arrays of shoes.npz, picture (rows bottom up)"""
    t0=time.time(); S={'R':shoe(False),'L':shoe(True)}; pieces=[]; own=[]
    for w in 'RL':
        for p in S[w]:
            raw=flip(p['q']) if p.get('fl') else p['q']; p['cuts']=cut(p,w=='L'); i=raw[raw>=0]; a=0
            for uv,at,d in p['cuts']: j=i[a:a+len(uv)]; a+=len(uv); pieces.append([uv,at,d]); own.append((w,p,j))
    pack(pieces); pos,att,pw,nw=(np.zeros((N,N,3),F) for _ in range(4)); pid=np.full((N,N),-1,np.int32); pid2=pid.copy()
    for i,((uv,at,_),(w,p,j)) in enumerate(zip(pieces,own)):
        q=[]; a=0; F4=len(j)//4*4 if p['n'].startswith(('lace','pod')) else None; cn=corners(flip(p['q']) if p.get('fl') else p['q'])[0]; k0=sum(len(x[1][2]) for x in zip(pieces[:i],own[:i]) if x[1][1] is p); s=np.concatenate([[0],np.cumsum(cn)]); f0,f1=np.searchsorted(s,k0),np.searchsorted(s,k0+len(j)); cn=cn[f0:f1]; s=s[f0:f1]-k0; q=np.stack([s,s+1,s+2,np.where(cn==4,s+3,-1)],1)
        SL._raster(p['v'][j].astype(float),at.astype(float),q,uv.astype(float),pos,att,pid,i,N); SL._raster(p['w'][j].astype(float),p['nw'][j].astype(float),q,uv.astype(float),pw,nw,pid2,i,N)
    print('raster',round(time.time()-t0,1)); img=np.zeros((N,N,3),F); ao=np.ones((N,N),F)
    for w in 'RL':
        v=np.concatenate([p['w'] for p in S[w]]); b=np.cumsum([0]+[len(p['w']) for p in S[w]]); t=np.concatenate([np.where(p['q']>=0,p['q']+o,-1) for p,o in zip(S[w],b)]); t=np.concatenate([t[:,:3],t[t[:,3]>=0][:,[0,2,3]]]).astype(np.int64); m=np.isin(pid,[i for i,o in enumerate(own) if o[0]==w]); n=nw[m]; ao[m]=ambient(v.astype(float),t,pw[m],n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9))
    del pw,nw,pid2; print('ambient occlusion',round(time.time()-t0,1))
    for i,((uv,at,_),(w,p,j)) in enumerate(zip(pieces,own)):
        m=pid==i; P=pos[m].astype(F); A=att[m].astype(F); n=p['n'].rstrip('0123456789oi'); left=w=='L'; o=ao[m]
        if at[0,-1]==-1 and n in('sole','lift'): c=bottom(P,left,n=='lift'); o=np.maximum(o,.6)
        elif n=='sole': c=midsole(P,A[:,0],PY(P[:,2]),A[:,1],p['rows'],left)
        elif n=='pod': c=midsole(P,A[:,0],A[:,1],None,None,left)
        elif n=='lift': c=liftpaint(P,*A.T)
        elif n=='upper': c=skinpaint(P,A[:,0],A[:,1],A[:,2]) if p['cuts'][0][0] is uv else collar(P,A[:,0],A[:,1],A[:,2])
        elif n=='tongue': c=tonguepaint(*A.T,p['hw'])
        elif n=='lace': c=lacepaint(P,A[:,0],A[:,1],A[:,2])
        else: c=sockpaint(P,A[:,0],A[:,1])
        img[m]=c*(.44+.56*st(.02,.80,o))[:,None]
    img=SL.spread(img,pid>=0); print('painted',round(time.time()-t0,1)); out={}
    for name,w,side,sel in (('shoeR','R',-1,lambda n:True),('shoeL','L',1,lambda n:n!='lift'),('liftL','L',1,lambda n:n=='lift')):
        V=[];Q=[];U=[];M=[];b=0
        for p in S[w]:
            if not sel(p['n']): continue
            uv=np.concatenate([x[0] for x in p['cuts']])/N; raw=flip(p['q']) if p.get('fl') else p['q']; uv=uv[corners(raw)[1]] if bool(p.get('fl'))!=(side<0) else uv; q=flip(p['q']) if side<0 else p['q']; V.append(place(p['w'],side)); M.append(place(p['w']+p['nw'],side)-V[-1]); Q.append(np.where(q>=0,q+b,-1)); U.append(uv); b+=len(p['w'])
        v,n,q,uv=tidy(*map(np.concatenate,(V,M,Q,U))); out[name+'_v']=v.astype(F); out[name+'_q']=q.astype(np.int32); out[name+'_uv']=uv.astype(F); out[name+'_n']=(n/np.linalg.norm(n,axis=1,keepdims=True)).astype(F); print(name,len(out[name+'_v']),'vertices',tris(out[name+'_q']),'triangles, lowest z',round(float(out[name+'_v'][:,2].min()),5))
    if save: SL.save(img,'Salem_Shoes.png'); np.savez(B('shoes.npz'),**out)
    print('shoes' if save else 'nothing saved',round(time.time()-t0,1),'s'); return out,img
if __name__=='__main__':
    make()
