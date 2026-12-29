"""Salem, step 3: eyes, lashes, brows and mouth as clean patches lying on the finished head mesh, with their expression targets -> build/face.npz
Traced from ref/Salem/Details/Smile.png and Laugh.png (pixels U,V of those pictures; 1.588 of them are one pixel of the turnaround). His RIGHT side is the left of the picture; it is traced and mirrored."""
import numpy as np, os
from scipy.ndimage import gaussian_filter, map_coordinates, minimum_filter
from sal_base import *
import sal_head as HD
MID,ZF=308.5,1.588; out={}; names=[]
A=lambda *p:np.array(p,float)
# ---- depth maps of the front of the head, one for each expression that moves it
Q0=np.load(B('quad_head.npz')); HV=Q0['v'].astype(float); q=Q0['q']; T0=np.concatenate([q[:,:3],q[q[:,3]>=0][:,[0,2,3]]]); GX,GZ,GH=-.25,1.22,.0010; NX,NZ=501,460
def depth(v):
    D=np.full((NZ,NX),.12); t=v[T0]; t=t[t[:,:,1].min(1)<.06]; g=np.stack([(t[:,:,0]-GX)/GH,(t[:,:,2]-GZ)/GH],-1)
    for (a,b,c),y in zip(g,t[:,:,1]):
        x0,z0=np.maximum(np.ceil(np.minimum(np.minimum(a,b),c)-1e-6).astype(int),0); x1,z1=np.minimum(np.floor(np.maximum(np.maximum(a,b),c)+1e-6).astype(int),(NX-1,NZ-1)); e=(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
        if x1<x0 or z1<z0 or abs(e)<1e-9: continue
        X,Z=np.meshgrid(np.arange(x0,x1+1),np.arange(z0,z1+1)); w1=((X-a[0])*(c[1]-a[1])-(Z-a[1])*(c[0]-a[0]))/e; w2=((b[0]-a[0])*(Z-a[1])-(b[1]-a[1])*(X-a[0]))/e; m=(w1>-1e-6)&(w2>-1e-6)&(w1+w2<1+1e-6); d=D[z0:z1+1,x0:x1+1]; d[m]=np.minimum(d[m],(y[0]+(y[1]-y[0])*w1+(y[2]-y[0])*w2)[m])
    return D
DM={k:depth(v) for k,v in dict(Basis=HV,**HD.expr(HV,0)).items()}; SM={k:gaussian_filter(np.minimum(d,gaussian_filter(d,2.)),1.8) for k,d in DM.items()}; FL={k:gaussian_filter(minimum_filter(d,size=13),7.) for k,d in DM.items()}
def surf(x,z,off=0,shape='Basis',flat=0):
    """points on the head at (x,z), lifted by off along the smoothed normal; flat: on a calmer surface just above it"""
    d=(FL if flat else SM)[shape if shape in SM else 'Basis']; s=lambda a,b:map_coordinates(d,[(np.ravel(b)-GZ)/GH,(np.ravel(a)-GX)/GH],order=1,mode='nearest'); x=np.ravel(np.asarray(x,float)); z=np.ravel(np.asarray(z,float)); y=s(x,z); e=.007
    n=np.stack([(s(x+e,z)-s(x-e,z))/(2*e),-np.ones(len(x)),(s(x,z+e)-s(x,z-e))/(2*e)],-1); n/=np.linalg.norm(n,axis=1,keepdims=True); return np.stack([x,y,z],-1)+n*np.broadcast_to(np.ravel(np.asarray(off,float)),x.shape)[:,None]
def spot(P):
    """picture pixel -> x (his left +), height in metres, undoing the camera that looks down 4 degrees"""
    P=np.asarray(P,float); x=(P[...,0]-MID)/ZF*S; up=426.8-(P[...,1]-236)/ZF; h=up+3.
    for _ in range(3): y=map_coordinates(SM['Basis'],[(np.ravel(h*S)-GZ)/GH,(np.ravel(x)-GX)/GH],order=1,mode='nearest').reshape(h.shape)/S; h=(up-1-.07*y)/.9976
    return x,h*S
def poly(pts,n=600):
    """smooth curve through the traced points, evenly spaced"""
    c=spline([(*p,0) for p in pts],24)[:,:2]; L=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(c,axis=0),axis=1))]); u=np.linspace(0,L[-1],n); return np.stack([np.interp(u,L,c[:,0]),np.interp(u,L,c[:,1])],1)
def at(c,t): t=np.clip(np.asarray(t,float),0,1)*(len(c)-1); i=np.minimum(t.astype(int),len(c)-2); f=(t-i)[...,None]; return c[i]*(1-f)+c[i+1]*f
near=lambda c,p:np.argmin(((c-np.asarray(p,float))**2).sum(1))/(len(c)-1)
def columns(A_,B_,match,n):
    """n matching points on two curves, from pairs of points that belong together"""
    ta=np.maximum.accumulate([near(A_,a) for a,_ in match]); tb=np.maximum.accumulate([near(B_,b) for _,b in match]); ta[0]=tb[0]=0; ta[-1]=tb[-1]=1; m=(at(A_,ta)+at(B_,tb))/2; L=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(m,axis=0),axis=1)+.5*np.abs(np.diff(ta))*30)]); u=np.linspace(0,1,n); u=.65*(.5-.5*np.cos(np.pi*u))+.35*u; s=L/L[-1]; return at(A_,np.interp(u,s,ta)),at(B_,np.interp(u,s,tb)),u
def grid(n,m): return np.array([[j*n+i,j*n+i+1,(j+1)*n+i+1,(j+1)*n+i] for j in range(m-1) for i in range(n-1)])
def shellq(n,m): g=grid(n,m); o=n*m; e=(m-1)*n; return np.concatenate([g,g[:,::-1]+o,[[e+i,e+i+1,o+e+i+1,o+e+i] for i in range(n-1)],[[i+1,i,o+i,o+i+1] for i in range(n-1)]])
def put(name,v,q,uv,c,**t):
    """keeps every patch wound towards the viewer"""
    q=np.asarray(q); f=q[q[:,3]>=0] if (q[:,3]>=0).any() else q; k=len(f)//2 if 'lash' in name or 'brow' in name else len(f); n=np.cross(v[f[:k,1]]-v[f[:k,0]],v[f[:k,2]]-v[f[:k,0]]); 
    if n[:,1].sum()>0: q=np.where(q[:,3:]>=0,q[:,::-1],q[:,[0,2,1,3]])
    names.append(name); out[name+'_v']=v.astype(F); out[name+'_q']=q.astype(np.int32); out[name+'_uv']=uv.astype(F); out[name+'_c']=c
    for k,x in t.items(): out[f'{name}_{k}']=x.astype(F)
# ---------------------------------------------------------------- traced outlines (Smile.png)
EYE=poly([(234,219),(236,226),(241,232),(248,235.5),(256,236.6),(265,236.4),(272,234.8),(279,230.2),(284.5,222.5),(287.6,213),(288,202),(285.5,191),(280,182.5),(272,176.5),(262,174.5),(251,176.5),(243,181.5),(236.5,189.5),(233,199),(232.4,209),(234,219)],1200)
LASHO=poly([(235.4,222),(231.8,213),(231,203),(232.8,193),(237.3,184),(244,176.8),(252,172.6),(262,171),(271,172.8),(279.6,178.9),(285.6,189),(288.6,201),(288.9,209)]); LASHI=poly([(235.4,222),(233.9,213.5),(234.8,205),(238.6,196),(244.6,188.4),(252,183),(260,180.2),(268,179.6),(274.5,181.6),(280.6,186.8),(285,195),(287.6,203),(288.9,209)])
LM=[((235.4,222),(235.4,222)),((231.8,213),(233.9,213.5)),((232.8,193),(238.6,196)),((237.3,184),(244.6,188.4)),((244,176.8),(252,183)),((252,172.6),(256,181.4)),((262,171),(264,179.7)),((271,172.8),(270,180)),((279.6,178.9),(276.5,182.8)),((285.6,189),(282.4,189.5)),((288.6,201),(286.6,199.5)),((288.9,209),(288.9,209))]
BROWU=poly([(231,167.5),(231.8,158),(236,150.8),(243,145),(252,141.3),(262,139.5),(271,139.2),(279,141.2),(285,146),(287.4,152)]); BROWL=poly([(231,167.5),(233.3,170.2),(238.5,168.6),(247,164.8),(258,161.6),(270,160.2),(280,159.7),(285,157.3),(287.4,152)])
BM=[((231,167.5),(231,167.5)),((231.8,158),(235,170)),((236,150.8),(240,168)),((243,145),(247,164.8)),((252,141.3),(255,162.3)),((262,139.5),(263.5,160.9)),((271,139.2),(272,160.1)),((279,141.2),(279.5,159.8)),((285,146),(284.5,157.7)),((287.4,152),(287.4,152))]
# closed eyes: resting lids (middle line) and the happy arc of Laugh.png (outer and inner edge, moved into the place of this eye)
SHUT=poly([(232.5,212),(239,219),(248,223.5),(259,225.5),(270,224.5),(280,220),(288,212.5)],300); LA=lambda p:[(260.3+(x-208.5)*1.0+(y-193)*.09,205+(y-193)*1.0-(x-208.5)*.0) for x,y in p]
ARCO=poly(LA([(177.8,207),(180,198.5),(187,188),(197,181),(208,178.4),(220,181),(231,189),(238,199),(239.4,207.5)])); ARCI=poly(LA([(177.8,207),(186,200),(196,195),(208,193),(219,194.6),(229,200.2),(239.4,207.5)])); AM=[((LA([(177.8,207)])[0]),)*2,(LA([(187,188)])[0],LA([(191,197.3)])[0]),(LA([(208,178.4)])[0],LA([(208,193)])[0]),(LA([(231,189)])[0],LA([(226,198.2)])[0]),((LA([(239.4,207.5)])[0]),)*2]
MU=poly([(279.8,255.4),(284,257.6),(290,259.9),(299,261.2),(308.5,261.6),(318,261.2),(327,259.9),(333,257.6),(337.2,255.4)]); ML=poly([(279.8,258.3),(284,261.6),(290,265),(299,267.4),(308.5,268.2),(318,267.4),(327,265),(333,261.6),(337.2,258.3)])
OU=poly([(271,256),(278,257.6),(291,260.2),(308.5,261.4),(326,260.2),(339,257.6),(346,256)]); OL=poly([(268.5,257),(269.5,270),(275,283),(284.5,293.5),(297,300.2),(308.5,302),(320,300.2),(332.5,293.5),(342,283),(347.5,270),(348.5,257)])
SU=poly([(275,253),(283,259),(294,262.2),(308.5,263.2),(323,262.2),(334,259),(342,253)]); SL=poly([(275,254.8),(282.5,262),(294,266.6),(308.5,268.2),(323,266.6),(334.5,262),(342,254.8)])
# ---------------------------------------------------------------- eyes: half of the eye texture = TILE picture pixels round the middle of the iris (left half his left eye, right half his right eye)
IRIS=A(269,208.3); TILE=120.; C0=A(260,206); NR,NA=8,44; th=np.linspace(0,1,NA,endpoint=False); b=at(EYE,th); rr=np.linspace(0,1,NR+1)[1:]; P=np.concatenate([C0[None]]+[C0+(b-C0)*k for k in rr]); rad=np.concatenate([[0]]+[np.full(NA,k) for k in rr]); eq=np.array([[0,1+(j+1)%NA,1+j,-1] for j in range(NA)]+[[1+i*NA+j,1+i*NA+(j+1)%NA,1+(i+1)*NA+(j+1)%NA,1+(i+1)*NA+j] for i in range(NR-1) for j in range(NA)])
dome=.0024+.0030*(1-rad**2); PL=np.interp(P[:,0],[231,288.5],[.02,.98]); LAY=np.linspace(0,1,6); LH=np.array([.0044,.0060,.0066,.0062,.0044,.0006]); LO_,LI_,lu=columns(LASHO,LASHI,LM,40); nl=len(lu); AO_,AI_,_=columns(ARCO,ARCI,AM,40)
def line(L,th0):
    """closed lid: band of half thickness th0 round the line L, pointed ends"""
    c=at(L,lu*.98+.01); d=at(L,lu*.98+.02)-at(L,lu*.98); n=np.stack([d[:,1],-d[:,0]],1); n/=np.linalg.norm(n,axis=1,keepdims=True); n*=np.where(n[:,1:]>0,-1,1); t=th0*np.interp(lu,[0,.06,.18,.5,.82,.94,1],[.12,.55,.85,1,.85,.55,.12])[:,None]; return c+n*t,c-n*t
def shell(O,I,m3,hk=1.,**k):
    V=[]
    for side in (0,1):
        for w,h in zip(LAY,LH): V.append(m3(I+(O-I)*w,h*hk*np.clip(np.linalg.norm(O-I,axis=1)/5.,.35,1) if side==0 else -.0030,**k))
    return np.concatenate(V)
import sal_soft as SO
hx_=lambda h:SO.hexc(h); full=lambda n,h:np.broadcast_to(hx_(h),(n,3)).copy()
IR=((P-IRIS)/[19.,26.]); ir=np.linalg.norm(IR,axis=1); ec=np.where((ir<1)[:,None],hx_('2A150C'),hx_('FDF6F0')); hl=np.linalg.norm(P-A(269.3,193.3),axis=1)<7.4; ec=np.where(hl[:,None],hx_('FFFFFF'),ec)
for s,N in ((1,'L'),(-1,'R')):
    def m3(p,off,shape='Basis',s=s):
        x,z=spot(p); v=surf(-s*x,z,off,shape); e=450.5*S; w=surf(-s*x,e+(z-e)*.55,off,shape); k=.6*(np.abs(z-e)<26*S); v[:,1]=v[:,1]*(1-k)+np.minimum(w[:,1],v[:,1]+.0035)*k; return v            # the eye stands a little more upright than the cheek below it
    uv=np.stack([(.5-s*(P[:,0]-IRIS[0])/TILE)*.5+(0 if s==1 else .5),.5-(P[:,1]-IRIS[1])/TILE],1); dn=lambda L:at(L,PL)+(P-C0)*[0,.02]; arc=lambda:(at(ARCO,PL)+at(ARCI,PL))/2+(P-C0)*[0,.02]
    put('eye'+N,m3(P,dome),eq,uv,ec,Blink=m3(dn(SHUT),-.0060),Happy=m3(arc(),-.0060,'Happy'),Smile=m3(P+np.stack([0*rad,-3.*st(214,236,P[:,1])],1),dome,'Smile'),BrowUp=m3(P,dome,'BrowUp'))
    put('lash'+N,shell(LO_,LI_,m3),shellq(nl,len(LAY)),np.zeros((2*nl*len(LAY),2)),full(2*nl*len(LAY),'170B07'),Blink=shell(*line(SHUT,3.6),m3,1.1),Happy=shell(AO_,AI_,m3,1.2,shape='Happy'),Smile=shell(LO_,LI_,m3,shape='Smile'),BrowUp=shell(LO_,LI_,m3,shape='BrowUp'))
    U,L_,bu=columns(BROWU,BROWL,BM,34); nb=len(bu); rw=np.linspace(0,1,7); prof=np.sqrt(np.maximum(0,1-np.abs(2*rw-1)**2.6))
    def brow(f=None,**k):
        V=[]
        for side in (0,1):
            for w,h in zip(rw,prof): p=U+(L_-U)*w; p=p if f is None else f(p); V.append(m3(p,.0008+.0044*h*np.clip(np.linalg.norm(U-L_,axis=1)/14,.12,1) if side==0 else -.0030,**k))
        return np.concatenate(V)
    p0=np.concatenate([U+(L_-U)*w for w in rw]); buv=np.stack([(p0[:,0]-229)/60.5,(172-p0[:,1])/34.5],1); lift_=lambda a,b_:(lambda p:p-np.stack([0*p[...,0],a+b_*np.sin(np.pi*np.clip((p[...,0]-231)/57,0,1))],-1))
    put('brow'+N,brow(),shellq(nb,7),np.concatenate([buv,buv]),full(2*nb*7,'483733'),Happy=brow(lift_(3.5,2.5),shape='Happy'),Smile=brow(lift_(1.,1.),shape='Smile'),BrowUp=brow(lift_(6.5,3.),shape='BrowUp'))
# ---------------------------------------------------------------- mouth: one patch with a margin of skin (painted like the skin under it): the line and the lower lip at rest, inside and tongue when he laughs
MC=poly([(277.2,254.4),(280.6,257),(285.6,259.8),(291.1,261.3),(298.4,262.4),(308.5,262.8),(318.6,262.4),(325.9,261.3),(331.4,259.8),(336.4,257),(339.8,254.4)]); MR=np.array([-4.2,-2.4,-1.35,-.45,.45,1.35,2.5,3.8,5.2,7.2]); nu,nr=35,len(MR); uq=np.linspace(-1,1,nu); uq=.5+.5*np.sign(uq)*np.sin(np.abs(uq)*np.pi/2)**.98; fan=np.sqrt(np.clip(1-np.abs(2*uq-1)**6,0,1))
def mouth(C,shape='Basis',k=1.,off=.0010,rim=-.0012):
    V=[]
    for r in MR: p=at(C,uq)+np.stack([0*uq,r*(.35+.65*fan)*k],1); x,z=spot(p); e=np.interp(r,[-4.2,-2.4,2.5,3.8,5.2,7.2],[0,1,1,.80,.58,0])*np.interp(np.minimum(uq,1-uq),[0,.012,.05,.12],[0,.45,.8,1]); V.append(surf(x,z,rim+(off-rim)*e,shape))
    return np.concatenate(V)
GW=np.linspace(0,1,9)
def gape(open_,shape='Basis'):
    """inside of the laughing mouth: nothing but a thread under the line at rest, wide open with the tongue in Laugh.png"""
    V=[]
    for w in GW:
        a=at(OU,uq); xw=(a[:,0]-MID)/(OU[-1,0]-MID); bot=256+36.5*np.sqrt(np.maximum(0,1-np.abs(xw)**2.15)); c=at(MC,.06+.88*uq); p=np.stack([a[:,0],a[:,1]*(1-w)+np.maximum(bot,a[:,1]+.2)*w],1) if open_ else c+np.stack([0*uq,0*uq+.3*(w-.5)],1); x,z=spot(p); V.append(surf(x,z,.0018+.0008*np.abs(2*uq-1)**6 if open_ else .0008,shape))
    return np.concatenate(V)
MS=poly([(273.6,253.2),(277.6,256.2),(283.4,259.4),(294,262.2),(308.5,263.4),(323,262.2),(333.6,259.4),(339.4,256.2),(343.4,253.2)]); muv=np.stack([np.tile(uq,nr),1-np.repeat(np.arange(nr)/(nr-1.),nu)],1); r_=np.repeat(MR,nu)[:,None]; mc=np.where(np.abs(r_)<1.4,hx_('8A3426'),np.where((r_>0)&(r_<5),hx_('F68A58'),hx_('FEB27D'))); put('mouth',mouth(MC),grid(nu,nr),muv,mc,Smile=mouth(MS,'Smile',1.05),Open=mouth(MC,'Basis',1.,-.0220,-.0220),Happy=mouth(MC,'Happy'))
guv=np.stack([np.tile(uq,len(GW)),1-np.repeat(GW,nu)],1); put('gape',gape(False),grid(nu,len(GW)),guv,np.where(np.repeat(GW,nu)[:,None]<.55,hx_('7E2A2A'),hx_('E8705E')),Smile=gape(False,'Smile'),Open=gape(True,'Open'),Happy=gape(False,'Happy')); out['mouth_line']=MC; out['mouth_rows']=MR; out['mouth_u']=uq; out['mouth_fan']=fan
out['names']=np.array(names); np.savez(B('face.npz'),**out); print('face',{n:len(out[n+'_v']) for n in names})
