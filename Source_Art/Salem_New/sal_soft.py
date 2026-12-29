"""Software renderer (no Blender, no GPU): shows meshes from any side, lit roughly like the toon shader of the game.
part = dict(v=(n,3), q=(m,4) with -1 for triangles, optional: uv=(loops,2) per corner, tex=texture as linear floats (rows bottom up), c=(n,3) linear colours per vertex, n=(n,3) normals)"""
import numpy as np, numba as nb, math, os
from PIL import Image
from sal_lib import normals
lin=lambda c:np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4); srgb=lambda c:np.where(c<=.0031308,c*12.92,1.055*np.maximum(c,1e-9)**(1/2.4)-.055)
def texture(p): return lin(np.asarray(Image.open(p).convert('RGB'))[::-1]/255.).astype(np.float32)
hexc=lambda h:lin(np.array([int(h[i:i+2],16)/255 for i in (0,2,4)]))
WHITE=np.ones((4,4,3),np.float32)
@nb.njit(cache=True)
def _raster(XY,Zz,Nn,Uv,Cc,Tt,Pt,W,Hh,t0,t1,t2,t3,t4,Ld,Vd,rim):
    zb=np.full((Hh,W),1e9); im=np.zeros((Hh,W,3)); pid=np.full((Hh,W),-1)
    for k in range(len(XY)):
        ax,ay=XY[k,0]; bx,by=XY[k,1]; cx,cy=XY[k,2]; e=(bx-ax)*(cy-ay)-(by-ay)*(cx-ax)
        if e>=-1e-12: continue
        x0=max(int(math.ceil(min(ax,bx,cx)-.5)),0); x1=min(int(math.floor(max(ax,bx,cx)-.5)),W-1); y0=max(int(math.ceil(min(ay,by,cy)-.5)),0); y1=min(int(math.floor(max(ay,by,cy)-.5)),Hh-1); t=Tt[k]; tx=t0 if t==0 else t1 if t==1 else t2 if t==2 else t3 if t==3 else t4; th,tw=tx.shape[:2]
        for yy in range(y0,y1+1):
            for xx in range(x0,x1+1):
                X=xx+.5; Y=yy+.5; w1=((X-ax)*(cy-ay)-(Y-ay)*(cx-ax))/e; w2=((bx-ax)*(Y-ay)-(by-ay)*(X-ax))/e; w0=1-w1-w2
                if w0<0 or w1<0 or w2<0: continue
                z=w0*Zz[k,0]+w1*Zz[k,1]+w2*Zz[k,2]
                if z>=zb[yy,xx]: continue
                zb[yy,xx]=z; pid[yy,xx]=Pt[k]; u=w0*Uv[k,0,0]+w1*Uv[k,1,0]+w2*Uv[k,2,0]; v=w0*Uv[k,0,1]+w1*Uv[k,1,1]+w2*Uv[k,2,1]; fx=u*tw-.5; fy=v*th-.5; ix=int(math.floor(fx)); iy=int(math.floor(fy)); fx-=ix; fy-=iy; ia=min(max(ix,0),tw-1); ib=min(max(ix+1,0),tw-1); ja=min(max(iy,0),th-1); jb=min(max(iy+1,0),th-1)
                nx=w0*Nn[k,0,0]+w1*Nn[k,1,0]+w2*Nn[k,2,0]; ny=w0*Nn[k,0,1]+w1*Nn[k,1,1]+w2*Nn[k,2,1]; nz=w0*Nn[k,0,2]+w1*Nn[k,1,2]+w2*Nn[k,2,2]; l=1/max(math.sqrt(nx*nx+ny*ny+nz*nz),1e-9); nx*=l; ny*=l; nz*=l; nl=nx*Ld[0]+ny*Ld[1]+nz*Ld[2]; s=min(max((nl+.55)/(.55*1.9+.12),0.),1.); lit=s*s*(3-2*s); up=nz*.5+.5; nv=abs(nx*Vd[0]+ny*Vd[1]+nz*Vd[2]); fr=(1-min(nv,1.))**3.2*rim*(.35+.65*up)*(.4+.6*lit)
                for d in range(3):
                    a=((tx[ja,ia,d]*(1-fx)+tx[ja,ib,d]*fx)*(1-fy)+(tx[jb,ia,d]*(1-fx)+tx[jb,ib,d]*fx)*fy)*(w0*Cc[k,0,d]+w1*Cc[k,1,d]+w2*Cc[k,2,d]); amb=(.36,.37,.40)[d]*(1-up)+(.50,.53,.58)[d]*up; im[yy,xx,d]=a*(amb+(.60,.57,.50)[d]*lit+(.10,.08,.12)[d]*(1-lit))+fr*(.5,.48,.45)[d]*(a+(1-a)*.18)
    return zb,im,pid
class Scene:
    def __init__(s,parts):
        tex=[]; T=[]; s.parts=parts
        for i,p in enumerate(parts):
            v=np.asarray(p['v'],float); q=np.asarray(p['q'],np.int64); nr=np.asarray(p['n'],float) if p.get('n') is not None else normals(v,q); c4=q[:,3]>=0; L=np.concatenate([[0],np.cumsum(np.where(c4,4,3))])[:-1]; t=4
            if p.get('tex') is not None:
                j=[k for k,x in enumerate(tex) if x is p['tex']]; t=j[0] if j else len(tex); tex.append(p['tex']) if not j else None
            lu=p.get('uv') if p.get('tex') is not None else None; col=np.asarray(p['c'],float) if p.get('c') is not None else np.ones((len(v),3)); col=np.broadcast_to(col,(len(v),3))
            for a,b,c,m in ((0,1,2,np.ones(len(q),bool)),(0,2,3,c4)):
                f=q[m]; ix=f[:,[a,b,c]]; uu=np.stack([lu[L[m]+a],lu[L[m]+b],lu[L[m]+c]],1) if lu is not None else np.zeros((len(ix),3,2)); T.append((v[ix],nr[ix],uu,col[ix],np.full(len(ix),t),np.full(len(ix),i)))
        assert len(tex)<=4,'at most four textures'; s.V,s.N,s.U,s.C,s.T,s.P=(np.concatenate([t[k] for t in T]) for k in range(6)); s.tex=[np.ascontiguousarray(x,np.float32) for x in tex]+[WHITE]*(5-len(tex))
    def shot(s,angle,W,H,centre,ppm,elev=0.,up=None,ss=2,ink=0,bg=(1,.98,.955),rim=.55,persp=0.):
        """angle: 0 front, 90 his right side, 180 back, 270 his left side; elev: camera above him (degrees); W x H pixels round `centre` with ppm pixels per metre; persp: distance of the camera in metres (0 = parallel)"""
        an,el=math.radians(angle),math.radians(elev); d=np.array([-math.sin(an)*math.cos(el),-math.cos(an)*math.cos(el),math.sin(el)]); u=np.array([0,0,1.]) if abs(elev)<89 else np.array([-math.sin(an),-math.cos(an),0.])*(-1 if elev>0 else 1); u=u-d*(u@d); u/=np.linalg.norm(u); r=np.cross(u,d); z=ppm*ss; p=s.V-np.asarray(centre,float); X,Y,Zz=p@r,p@u,-(p@d)
        if persp: k=persp/(persp+Zz); X,Y=X*k,Y*k
        XY=np.stack([X*z+W*ss/2,H*ss/2-Y*z],-1); l=d*.62-r*.42+np.array([0,0,1.])*.66; l/=np.linalg.norm(l); zb,im,pid=_raster(XY,Zz,s.N,s.U.astype(np.float64),s.C.astype(np.float64),s.T,s.P,W*ss,H*ss,*s.tex,l,d,rim); im=srgb(np.clip(im,0,1)); b=pid<0; im[b]=bg
        if ink:
            from scipy.ndimage import minimum_filter
            zf=np.where(b,9.,zb); k=max(3,int(ink*ss)|1); im[(zf-minimum_filter(zf,size=k))>.02]*=.15
        s.pid=pid; return Image.fromarray((np.clip(im,0,1)*255+.5).astype(np.uint8)).resize((W,H),Image.BOX)
def rows(ims,cols=1,gap=6):
    """list of pictures -> one sheet"""
    W=max(i.width for i in ims)+gap; H=max(i.height for i in ims)+gap; n=(len(ims)+cols-1)//cols; o=Image.new('RGB',(W*cols,H*n),'white'); [o.paste(i,((k%cols)*W,(k//cols)*H)) for k,i in enumerate(ims)]; return o
