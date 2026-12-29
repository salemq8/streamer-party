"""ride_view.py "drive:0 drive:0:1 cheer:1.5" "front q left right qb back race" out.png [k=v ...]: Salem at the wheel of his kart as the game poses him (sal_ride.py), painted, without Blender or Unity.
A pose is clip:phase[:steer[:gas]]; views: front q q2 left right qb qb2 back top up lap race menu close finish or eYAW_PITCH (0 = in front of him, 90 = from his right), hands = both hands on the rim close up (rows: steer -1, 0, 1).
h=440 height of a cell, wide=, size=1.5 metres in the picture, at=x,y,z centre, car=0 without the car, wheel=0 without the steering wheel, hide="x>.2" leaves out the parts of the car for which this is true (x left, y back, z up, name n), cut=.9 the same for everything higher than that,
ik=0 hands as in the clip, wob=9 shaken by a hit (with face=Blink:1,Open:.75,BrowUp:.8), face=Smile:.45, skip=part,part, set="k=v;k=v" tries other numbers than CAR, old=1 the Salem he replaces, with the standard numbers. Pictures without a drive letter go to Tests/salem2/ride"""
import numpy as np, numba as nb, math, os, sys, json
from PIL import Image, ImageDraw
import sal_pose as PO, sal_ride as SR
from sal_base import HERE
from sal_ride import SRC, B
from sal_lib import normals
OUT=os.environ.get('RIDE','E:/PogoCat/Tests/salem2/ride/'); OLD=os.path.join(HERE,'..','Salem'); lin=lambda c:np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4); srgb=lambda c:np.where(c<=.0031308,c*12.92,1.055*np.maximum(c,1e-9)**(1/2.4)-.055); hexc=lambda h:lin(np.array([int(h[i:i+2],16)/255 for i in (0,2,4)]))
@nb.njit(cache=True,nogil=True)
def _ras(S,Nn,Uv,Cc,Tt,t0,t1,t2,t3,L,F,W,Hh,two):
    """S: (triangles,3,4) screen x, y, nearness (larger = nearer), 1/w. Nearest surface wins; shading like the toon shader of the game, light from the camera's upper left"""
    zb=np.full((Hh,W),-1e9); im=np.zeros((Hh,W,3)); pid=np.full((Hh,W),-1)
    for k in range(len(S)):
        ax,ay,bx,by,cx,cy=S[k,0,0],S[k,0,1],S[k,1,0],S[k,1,1],S[k,2,0],S[k,2,1]; e=(bx-ax)*(cy-ay)-(by-ay)*(cx-ax)
        if S[k,0,3]<=0 or S[k,1,3]<=0 or S[k,2,3]<=0 or (e>=-1e-12 and not (two[k] and e>1e-12)): continue
        x0=max(int(math.ceil(min(ax,bx,cx)-.5)),0); x1=min(int(math.floor(max(ax,bx,cx)-.5)),W-1); y0=max(int(math.ceil(min(ay,by,cy)-.5)),0); y1=min(int(math.floor(max(ay,by,cy)-.5)),Hh-1); t=Tt[k]
        for yy in range(y0,y1+1):
            for xx in range(x0,x1+1):
                X=xx+.5; Y=yy+.5; w1=((X-ax)*(cy-ay)-(Y-ay)*(cx-ax))/e; w2=((bx-ax)*(Y-ay)-(by-ay)*(X-ax))/e; w0=1-w1-w2
                if w0<0 or w1<0 or w2<0: continue
                z=w0*S[k,0,2]+w1*S[k,1,2]+w2*S[k,2,2]
                if z<=zb[yy,xx]: continue
                zb[yy,xx]=z; pid[yy,xx]=k; q0=w0*S[k,0,3]; q1=w1*S[k,1,3]; q2=w2*S[k,2,3]; q=q0+q1+q2; w0=q0/q; w1=q1/q; w2=q2/q
                nx=w0*Nn[k,0,0]+w1*Nn[k,1,0]+w2*Nn[k,2,0]; ny=w0*Nn[k,0,1]+w1*Nn[k,1,1]+w2*Nn[k,2,1]; nz=w0*Nn[k,0,2]+w1*Nn[k,1,2]+w2*Nn[k,2,2]; l=1/max(math.sqrt(nx*nx+ny*ny+nz*nz),1e-9)*(1 if e<0 else -1); nx*=l; ny*=l; nz*=l
                nl=nx*L[0]+ny*L[1]+nz*L[2]; s=min(max((nl+.55)/1.165,0.),1.); lit=s*s*(3-2*s); up=nz*.5+.5; nv=abs(nx*F[0]+ny*F[1]+nz*F[2]); fr=(1-min(nv,1.))**3.2*.55*(.35+.65*up)*(.4+.6*lit)
                if t<4:
                    tx=t0 if t==0 else t1 if t==1 else t2 if t==2 else t3; th,tw=tx.shape[:2]; u=w0*Uv[k,0,0]+w1*Uv[k,1,0]+w2*Uv[k,2,0]; v=w0*Uv[k,0,1]+w1*Uv[k,1,1]+w2*Uv[k,2,1]; fx=u*tw-.5; fy=v*th-.5; ix=int(math.floor(fx)); iy=int(math.floor(fy)); fx-=ix; fy-=iy; ia=min(max(ix,0),tw-1); ib=min(max(ix+1,0),tw-1); ja=min(max(iy,0),th-1); jb=min(max(iy+1,0),th-1)
                for d in range(3):
                    a=w0*Cc[k,0,d]+w1*Cc[k,1,d]+w2*Cc[k,2,d]
                    if t<4: a*=(tx[ja,ia,d]*(1-fx)+tx[ja,ib,d]*fx)*(1-fy)+(tx[jb,ia,d]*(1-fx)+tx[jb,ib,d]*fx)*fy
                    amb=(.36,.37,.40)[d]*(1-up)+(.50,.53,.58)[d]*up; im[yy,xx,d]=a*(amb+(.60,.57,.50)[d]*lit+(.10,.08,.12)[d]*(1-lit))+fr*(.5,.48,.45)[d]*(a+(1-a)*.18)
    return zb,im,pid
def tex(p): return lin(np.asarray(Image.open(p).convert('RGB'))[::-1]/255.).astype(np.float32)
_U={}; WHITE=np.ones((4,4,3),np.float32)
def textures():
    if 'tex' not in _U: _U['tex']=[tex(os.path.join(OLD,'textures',n)) for n in ('Salem_Color.png','Salem_Eyes.png')]+[WHITE]*2 if _U.get('old') else [tex(os.path.join(SRC,'textures',f'Salem_{n}.png')) for n in ('Body','Head','Eyes','Shoes')]
    return _U['tex']
def tris(v,q,luv=None,col=None,t=4,two=False):
    """faces -> (corner places, normals, uv, colours, texture, both sides)"""
    nr=normals(v,q); c4=q[:,3]>=0; L=np.concatenate([[0],np.cumsum(np.where(c4,4,3))])[:-1]; out=[]; col=np.ones((len(v),3)) if col is None else col
    for a,b,c,m in ((0,1,2,np.ones(len(q),bool)),(0,2,3,c4)):
        ix=q[m][:,[a,b,c]]; n=len(ix); uu=np.stack([luv[L[m]+a],luv[L[m]+b],luv[L[m]+c]],1) if luv is not None else np.zeros((n,3,2)); out.append((v[ix],nr[ix],uu,col[ix],np.full(n,t),np.full(n,two)))
    return [np.concatenate([o[k] for o in out]) for k in range(6)]
# ---------------------------------------------------------------- the Salem he replaces, for a comparison: same bones, other lengths, other hands
def old_model():
    d=np.load(os.path.join(OLD,'build','model.npz')); PO.setup(json.loads(str(d['bones']))); SR._D=[(g,n,i,d[f'{i}_v'].astype(float),d[f'{i}_q'].astype(np.int64),d[f'{i}_w'].astype(float)) for i,(g,n,_) in enumerate(json.loads(str(d['names'])))]; _U.update(old=True,D=d,UV=np.load(os.path.join(OLD,'build','uv.npz')))
def old_uv(i,n):
    """as in ../Salem/salem_build.py"""
    U,D=_U['UV'],_U['D']
    if f'{i}_luv' in U.files: return U[f'{i}_luv']
    u=D[f'{i}_uv'].astype(float); q=D[f'{i}_q']; u=u*[.296,.072]+[.004,.924] if n=='mouth' else u*0+[.34,.96] if n[:4]=='lash' else u*0+[.39,.96] if n[:4]=='brow' else (u-.5)*[.34,.70]+[.25 if n=='eyeL' else .75,.5]; return u[q[q>=0]]
def old_pose(t):
    """clip Drive of ../Human/drive.py with the hands of ../Human"""
    import hand as HA, hands as HS
    p=PO.Pose(); c=SR.STD; b=math.sin(2*t); p.turn('pelvis',x=-5); p.turn('spine',x=7+.4*b); p.turn('chest',x=9+.7*b); p.turn('neck',x=-5); p.turn('head',x=-5-.6*b,y=.8*math.sin(t),z=1.2*math.sin(t+.5)); sh=HS.shape('grip')
    def fingers(S_,_):
        sg=1 if S_=='.L' else -1; H=p.D['hand'+S_]; R=PO.REST[S_]; Y,Z=R[:,1],R[:,2]
        for i,n in enumerate(HA.NAMES):
            Q=H@PO.ax(Z,sg*sh['spread']*(i-1.5)); l=PO.ax(Z,sg*HA.FING[n][1]*.55)@Y
            for k in range(3): Q=Q@PO.ax(l,sh['curl'][i][k]-HA.REST[k]); p.D[f'{n}{k+1}{S_}']=Q
        Q=H; j=HA.joints('thumb'); loc=lambda v:R@PO.A_(v[0],v[1]*sg,v[2])
        for k in range(3): r=loc(j[k+1]-j[k]); Q=PO.diff(Q@r,H@loc(sh['thumb'][k]))@Q; p.D[f'thumb{k+1}{S_}']=Q
    p.fingers=fingers; import sal_seat as SEAT
    for S_,a in SEAT.atwheel(p,c).items(): p.arm(S_,**a)
    return p
# ---------------------------------------------------------------- what is drawn
def figure(r,face='Smile:.45',skip=()):
    """his meshes in the kart, ready to draw"""
    if not _U.get('old') and 'D' not in _U: _U.update(D=np.load(B('model.npz')),UV=np.load(B('uv.npz')))
    D=_U['D']; F=[x.split(':') for x in face.split(',') if x]; files=_U.setdefault('files',set(D.files)); out=[]
    for g,n,i,v,q,w in SR.model():
        if n in skip or g in skip: continue
        v0=v
        for f,k in F:
            if f'{i}_s_{f}' in files: v=v+(_U.setdefault((i,f),D[f'{i}_s_{f}'].astype(float))-v0)*float(k)
        if _U.get('old'): out.append(tris(r.skin(v,w),q,_U.setdefault((i,'l'),old_uv(i,n)),t=1 if g=='Eyes' else 0)); continue
        out.append(tris(r.skin(v,w),q,_U.setdefault((i,'l'),_U['UV'][f'{i}_luv']),t={'Body':0,'Head':1,'Eyes':2}.get(g,3)))
    return out
def tri4(t): return np.concatenate([t,np.full((len(t),1),-1)],1)
def steer(r,c):
    """Kart_Steer where the game has it"""
    d=np.load(OUT+'steer.npz'); v=((d['v']*(c['rim']/SR.STD['rim'])@SR.M.T)@r.W.T+r.hub)@SR.M; return [tris(v,tri4(d['t']),col=lin(d['c']),two=True)]
PAINT={'Paint':'3E8FE0','Accent':'FFC63D','Chrome':'DBE0F0','Trim':'FFFFFF','Brake':'FFFFFF','WheelF':'FFFFFF','WheelR':'FFFFFF'}; AXLE=((.54,-.60,.235),(.55,.56,.280))      # KartVisual.Build(), KartCar of Salem
def car(hide='',wheels=True):
    """[(name, v, t, colours)] of his kart: the bodywork, and the four wheels standing straight"""
    if 'car' not in _U: d=np.load(OUT+'car.npz'); N=sorted({k[:-2] for k in d.files}); _U['car']=[(n.split('_')[1],d[n+'_v'],d[n+'_t'],lin(np.clip(d[n+'_c'],0,1))*hexc(PAINT[n.split('_')[1]])) for n in N]
    out=[]
    for n,v,t,c in _U['car']:
        ax=AXLE[n[-1]=='R']; P=[v] if n[:5]!='Wheel' else [v*[s,s,1]+[s*ax[0],ax[1],ax[2]] for s in (1,-1)] if wheels else []      # the outer side of a wheel is +x here, the ones on the right are turned round
        for u in P:
            k=np.ones(len(t),bool)
            if hide: x,y,z=u[t].mean(1).T; k=~(eval(hide,dict(x=x,y=y,z=z,n=n,np=np))|np.zeros(len(t),bool))
            out.append((n,u,t[k],c))
    return out
def cartris(hide=''): return [tris(v,tri4(t),col=c,two=True) for n,v,t,c in car(hide) if len(t)]
# ---------------------------------------------------------------- cameras
VIEW=dict(front=(0,8),q=(35,12),q2=(-35,12),left=(-90,4),right=(90,4),qb=(145,14),qb2=(-145,14),back=(180,8),top=(180,80),up=(180,40),lap=(20,50),lap2=(-20,50))        # yaw (0 = in front of him, 90 = from his right), height
EYE=dict(race=((0,4.75,2.05),(0,-3.4,.75),64),menu=((-.55,-3.3,1.45),(0,0,.80),26),close=((-1.0,-2.6,1.3),(0,.05,.86),26),finish=None)
def camera(v,at,size,w,h):
    """-> function giving screen places, view direction (towards the camera), up"""
    if v in EYE:
        if v=='finish': y=2.55+.25; f=np.array([math.sin(y),math.cos(y)]); s=1.05; e=(f[0]*3.7+f[1]*-s,f[1]*3.7+f[0]*s,1.55); a=(e,(f[1]*-s,f[0]*s,.95),52)      # KartRace.Cam(): the camera that comes round when he has finished
        else: a=EYE[v]
        e,t=(np.array(x,float) for x in a[:2]); f=t-e; f/=np.linalg.norm(f); fov=a[2]; k=h/2/math.tan(math.radians(fov)/2)
        if v=='race': k*=3.4                                                     # the middle of the screen, enlarged
        if v=='finish': k*=2.3
        r=np.cross(f,[0,0,1.]); r/=np.linalg.norm(r); u=np.cross(r,f); c=np.array([0,.1,.80])-e; o=np.array([c@r/(c@f)*k,c@u/(c@f)*k]) if v in('race','finish') else np.zeros(2)
        def P(p): q=p-e; z=q@f; return np.stack([w/2+k*(q@r)/z-o[0],h/2-k*(q@u)/z+o[1],1/z,1/z],-1)
        return P,-f,u,r
    y,p=VIEW[v] if v in VIEW else (float(x) for x in v[1:].split('_')); y,p=math.radians(y),math.radians(p); d=np.array([-math.sin(y)*math.cos(p),-math.cos(y)*math.cos(p),math.sin(p)]); u=np.array([0,0,1.])-d*d[2]; u/=np.linalg.norm(u); r=np.cross(u,d); k=h/size; c=np.array(at,float)
    def P(q): q=q-c; return np.stack([w/2+k*(q@r),h/2-k*(q@u),q@d,np.ones(q.shape[:-1])],-1)
    return P,d,u,r
def shot(T,v,w,h,at=(0,.05,.80),size=1.25,ss=2,bg=(1,.98,.955),ao=True):
    V,Nn,Uv,Cc,Tt,Tw=(np.concatenate([t[k] for t in T]) for k in range(6)); P,d,u,r=camera(v,at,size,w*ss,h*ss); L=d*.62-r*.42+u*.66; L/=np.linalg.norm(L); zb,im,pid=_ras(P(V),Nn,Uv.astype(np.float64),Cc.astype(np.float64),Tt.astype(np.int64),*textures(),L,d,w*ss,h*ss,Tw); im=srgb(np.clip(im,0,1)); hole=pid<0
    if ao and v not in EYE:                                                      # a little shade where something stands close in front: shows what touches and what gapes
        from scipy.ndimage import gaussian_filter
        z=np.where(hole,-.5,zb); k=h*ss/size; g=gaussian_filter(np.maximum(z,-.5),k*.014); im*=(1-np.clip((g-z-.004)/.05,0,1)*.45*(~hole))[...,None]
    im[hole]=bg; return Image.fromarray((np.clip(im,0,1)*255+.5).astype(np.uint8)).resize((w,h),Image.BOX)
def sheet(rows,out,labels=None):
    """rows of pictures -> one file"""
    W,Hh=rows[0][0].size; o=Image.new('RGB',(W*max(len(r) for r in rows),Hh*len(rows)),'white'); d=ImageDraw.Draw(o)
    for j,r in enumerate(rows):
        for i,m in enumerate(r): o.paste(m,(i*W,j*Hh)); d.text((i*W+5,j*Hh+4),labels[j][i] if labels else '',fill=(200,0,0))
    o.save(out); print(out,o.size)
def tell(r): return ' '.join('%s[%s]'%(k,' '.join('%s %s'%(a,'/'.join('%.0f'%x for x in b) if isinstance(b,tuple) else '%.2f'%b if a=='reach' else '%.0f'%b) for a,b in i.items())) for k,i in r.info.items())
def hands(c,h,views='e0_10 e-60_15 e60_15 e180_55 e180_85',steers=(-1,0,1),only=True):
    """both hands on the rim close up"""
    rows=[]; lab=[]
    for st in steers:
        r=SR.seated('drive',0,c,steer=st); T=figure(r,skip=[n for g,n,*_ in SR.model() if g=='Head' or g=='Eyes' or n in('hoodie','hood','hem','pocket','trousers')] if only else [])+steer(r,c); a=[]; b=[]
        for S_ in ('.L','.R'):
            w=r.world('hand'+S_)@SR.M; f=(r.D['hand'+S_]@PO.unit(r.at['lowerarm'+S_]-r.at['upperarm'+S_]))@SR.M; a+=[shot(T,v,h,h,tuple(w+f*.05),.30,3) for v in views.split()]; b+=[f'steer {st} hand {S_[1]} {v}' for v in views.split()]
        rows.append(a); lab.append(b); print('steer',st,tell(r))
    return rows,lab
if __name__=='__main__':
    A=[a for a in sys.argv[1:] if '=' not in a or a.split('=')[0] not in 'h wide size at car wheel hide cut ik face skip set old ss ao'.split()]; K=dict(a.split('=',1) for a in sys.argv[1:] if a not in A); poses,views,out=A[0].split(),A[1].split(),A[2]; h=int(K.get('h',440)); old=K.get('old')=='1'; c=dict(SR.STD if old else SR.CAR)
    if old: old_model()
    for x in K.get('set','').split(';'):
        if x.strip(): k,_,v=x.partition('='); c[k.strip()]=eval(v)
    if not old: SR.CAR.update(c)                                                 # the clips read them too
    out=out if ':' in out else OUT+out
    if views==['hands']: rows,lab=hands(c,h,**({'steers':[float(x) for x in A[3].split()]} if len(A)>3 else {})); sheet(rows,out,lab); sys.exit()
    size=float(K.get('size',1.25)); at=tuple(float(x) for x in K['at'].split(',')) if 'at' in K else (0,.05,.80); w=int(h*float(K.get('wide',1.0))); rows=[]; lab=[]; hide=' | '.join('(%s)'%x for x in (K.get('hide',''),f"z>{K['cut']}" if 'cut' in K else '') if x); extra=cartris(hide) if K.get('car','1')=='1' else []
    for p in poses:
        n,t,s,g=(p.split(':')+['0','0','0'])[:4]; ch=n=='cheer'; ik=float(K.get('ik',0 if ch else 1)); r=SR.Rig(old_pose(float(t))).sit(c,steer=float(s),accel=float(g),ik=ik) if old else SR.seated(n,float(t),c,steer=float(s),ik=ik,accel=float(g),wob=float(K.get('wob',0))); T=figure(r,K.get('face','Happy:.9,Smile:1,Open:.75' if ch else 'Smile:.45'),K.get('skip','').split(','))+(steer(r,c) if K.get('wheel','1')=='1' else [])+extra
        rows.append([shot(T,v,w,h,at,size,int(K.get('ss',2)),ao=K.get('ao','1')=='1') for v in views]); lab.append([p+' '+v for v in views]); print(p,'grip error %.1f mm'%(r.err*1000),tell(r))
    sheet(rows,out,lab)
