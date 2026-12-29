"""Salem, step 1c: the visible hair: broad overlapping tiles on the smooth volume of sal_hairvol.py, laid out on the flat disc seen from above -> build/hair.npz
Disc: degrees from the zenith round the middle CM; front at the bottom (y<0), his left at the right (x>0). Every tile runs from its root to its tip; per station its lower (outer) and its upper (inner) edge. The upper edge lies under the tile above it, the lower edge is a round step."""
import numpy as np, sys
from scipy.ndimage import map_coordinates
from sal_base import *
from sal_hairvol import CM, G_, chartdir
Z=np.load(B('hairvol.npz')); fld=lambda n:(lambda x,y:map_coordinates(Z[n],[np.atleast_1d(np.asarray(y,float))+116,np.atleast_1d(np.asarray(x,float))+116],order=1,mode='nearest')); ENV0,BEY,HEAD=fld('env'),fld('beyond'),fld('head'); GAP=4.2
def ENV(x,y):
    """outer radius; over the forehead the hair curls back to the skin between 64 and 76 degrees, as the side views show"""
    x,y=np.atleast_1d(np.asarray(x,float)),np.atleast_1d(np.asarray(y,float)); e=ENV0(x,y); p=np.hypot(x,y); az=np.degrees(np.arctan2(np.abs(x),-y)); w=st(76.5,64,p); f=st(80,50,az); k=1-(1-w)*f; return np.where(k<1,np.minimum(e,HEAD(x,y)+GAP+np.maximum(e-HEAD(x,y)-GAP,0)*k),e)
def base(x,y):
    """radius the tiles are laid on"""
    return np.maximum(HEAD(x,y),ENV(x,y)-GAP-.9*np.maximum(0,BEY(x,y)-3))
# name: stations root -> tip: lower edge x,y | upper edge x,y ; lay = height of the layer, tip = extra height at the free end, ends 'rt': r root sinks, t free round tip
# soft = (at the root, at the tip): how much of the step at the lower edge is left (1 = all of it); tone = where light, middle and dark band meet (part of the width); ridge = a second gleam (place, width, strength)
T={}
def tile(name,st,lay=0.,tip=2.,ends='rt',high=4.2,loaf=False,**k): T[name]=dict(loaf=loaf,B=np.array([s[:2] for s in st],float),A=np.array([s[2:4] for s in st],float),lay=lay,tip=tip,ends=ends,high=high,**k)
# lowest row: the sides and the nape
tile('R8',[(-87,-24,-77,-21),(-90,-6,-76,-4),(-91,14,-75,13),(-90,32,-72.5,29),(-85.5,49,-67,43),(-78,62,-60,54),(-71,70,-55,60)],2.2,1.,tone=(.72,.95),soft=(1.1,.42,.35,.9),line=(.1,.1),fade=.40)
tile('L8',[(87,-24,77,-21),(90,-6,76,-4),(91,14,75,13),(90,32,72.5,29),(85.5,49,67,43),(78,62,60,54),(71,70,55,60)],2.2,1.,tone=(.72,.95),soft=(1.1,.42,.35,.9),line=(.1,.1),fade=.40)
tile('R7',[(-75,4,-60,5),(-77,20,-56.5,20),(-73.5,40,-51,34),(-65.5,59,-44,46),(-54,75,-35.5,56),(-42,85,-26.5,64),(-33,86,-22,70)],1.8,1.4,tone=(.45,.72),tone1=(.84,.985,.40,.78),soft=(1,.38,.35,.95),line=(1,0,.45,.8),dip=2.0)
tile('L7',[(75,4,60,5),(77,20,56.5,20),(73.5,40,51,34),(65.5,59,44,46),(54,75,35.5,56),(42,85,26.5,64),(33,86,22,70)],1.8,1.4,tone=(.45,.72),tone1=(.84,.985,.40,.78),soft=(1,.38,.35,.95),line=(1,0,.45,.8),dip=2.4)
tile('B9',[(-29,79,-31,54),(-21,87.5,-22,50),(-10,91,-10,48),(1,92,1,48),(12,91,12,48),(22,87.5,23,50),(30,79,32,54)],3.0,0,'tt',tone=(.86,.985),soft=(.40,.40),line=(0,0))
# second row: the long locks over the ears, the forelock
tile('E',[(-2,-62,-4,-52),(-14,-65.6,-14,-50),(-26,-67.4,-25,-47),(-40,-64.0,-34,-42),(-53,-55.8,-43,-34),(-65,-41,-48,-22),(-74,-17,-51,-7),(-76.5,3,-51,8),(-72,18,-49,20),(-66,27,-51,27)],0.8,2.4,tone=(.50,.72),dip=2.1)
tile('L6',[(47,-52,44,-49),(56,-45.8,47,-38),(65.5,-37,50.5,-26),(72.5,-24,52,-12),(76.5,-9,52,-1),(77,6,51,10),(72.5,20,50.5,20),(67,29,50,27)],2.9,2.4,tone=(.44,.68),keep=.45,fade=.20,dip=1.6)
tile('G',[(29,-57,25,-49),(20,-65,16.5,-53),(12,-70.2,8,-56),(3,-74.3,-1,-60),(-6.5,-76,-9,-64),(-14,-75.2,-15,-67)],1.2,.6,tone=(-.2,.55),shade=1,high=3.2,soft=(.0,1,.30,.75),line=(0,1,.35,.7),flat=(.9,.35))
# third row
tile('R5',[(-56,6,-42,0),(-55.5,23,-37,13),(-51.5,39,-30,25),(-44,53,-23,35),(-34,62.5,-17,43),(-27,64,-17,51)],-2.0,1.6,dip=1.4)
tile('R4',[(-47,-10,-22,-17),(-46,6,-15,-5),(-42,20,-9,6),(-33.5,32,-5,16),(-23,38.5,-2,25),(-16,38,-5,31)],0.2,2.2,tone=(.50,.74),dip=1.4)
tile('D',[(20,-64,18,-54),(4,-66.5,3,-52),(-12,-67.5,-9,-50),(-25,-66.3,-16,-44),(-36.5,-61,-22,-35),(-45,-50,-26,-25),(-50.5,-36,-29,-17),(-53,-21,-33,-9),(-51,-9,-39,-4)],-.1,1.4,tone=(.34,.52),ridge=(.70,.07,.55))
# top: the fan that grows out of the parting over his left brow
tile('B3',[(-28,52,-26,35),(-19,63.5,-17,27),(-6.5,69,-6,23),(6.5,69.5,6,22.5),(19,64.5,18,25),(28,54,27,33)],.4,0,'tt',4.6,True,tone=(.46,.72))
tile('L4',[(60,-8,30,-3),(62,9,27,5),(59.5,27,23,14),(51.5,43,18.5,22),(41,54,15,27.5),(32,57,12.5,31)],-2.4,0.8,tone=(.42,.68),high=3.6,dip=1.0)

tile('Q',[(48,-53,46,-40),(41,-60,35,-38),(31.5,-65.2,22,-31),(20.5,-67.2,12,-26),(8,-64.8,3.5,-23.5),(-5,-61.0,-6,-22),(-17,-56.6,-14,-21.5),(-26,-48,-20.5,-22),(-31.3,-38,-26,-24.5)],-0.9,2.0,tone=(.46,.70),keep=.8,fade=.12,line=(0,1,.36,.58))
tile('A',[(56,2,49,2),(54.5,-15,43,-9),(51,-31,36,-16),(44.5,-41.5,28,-20),(36,-46,20,-23),(26,-44,13,-25),(15,-38,6,-26),(5,-32,-1,-25.5),(-5,-28,-7,-24)],0.4,1.2,'rt',4.4,True,tone=(.42,.64),keep=.45,fade=.15)
# the crown: seen only from above, fills the hollow between the locks round it
tile('M',[(23,29,28,10),(11,29,21,4),(-2,25.5,14.5,-3),(-10,16,8.5,-10),(-15.5,5,1.5,-14),(-21,-6,-6,-17),(-26.5,-17,-14,-22.5),(-29.5,-24,-20,-27)],-.8,.6,tone=(.46,.72),high=3.8,dip=1.4)
tile('A1',[(55,14,44,30),(51,-1,36,20),(44,-13,27,12),(34,-21.5,17,6),(22,-27,7,0),(9,-29.5,-2,-6),(-3,-29,-9,-12),(-12,-25,-14,-16.5)],1.0,1.6,'rt',4.6,True,tone=(.42,.66),keep=.4,fade=.18)
CC=np.array([0,.07,.18,.33,.50,.66,.79,.89,.96,1.,.985]); HC=np.array([-4.5,-2.7,-1.0,.6,2.2,3.7,4.2,3.5,1.7,-1.4,None],object); HL=np.array([-5.,1.2,3.2,4.,4.2,4.2,4.0,3.3,1.6,-1.4,None],object); NS,NCr=40,len(CC)       # height across a tile; HL: a loaf, free on both sides
def prof(p,u): return np.ones(np.shape(u)) if p is None else p[0]+(p[1]-p[0])*(st(p[2],p[3],u) if len(p)>2 else u)
def patch(k):
    """-> grid of points (px): NS stations x NCr places across (0 upper edge .. lower edge, the last row runs underneath)"""
    m=len(k['A']); a,b=[spline(np.c_[X,np.zeros(m)],16)[:,:2] for X in (k['A'],k['B'])]; M=(a+b)/2; s=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(M,axis=0),axis=1))]); w=np.linalg.norm(b-a,axis=1)/2; e0,e1=k['ends']; L=s[-1]; ext1=.55*w[-1] if w[-1]>6.5 else .25*w[-1]; ext0=.55*w[0] if e0=='t' else 0
    u=np.linspace(0,1,NS); u=.72*(.5-.5*np.cos(u*np.pi))+.28*u if e0=='t' else 1-(.62*(1-np.sin(u*np.pi/2))+.38*(1-u)); q=-ext0+u*(L+ext0+ext1); I=lambda X:np.stack([np.interp(q,s,X[:,i]) for i in range(2)],1); T0=(M[1]-M[0])/np.linalg.norm(M[1]-M[0]); T1=(M[-1]-M[-3])/np.linalg.norm(M[-1]-M[-3]); C=I(M)+np.minimum(q,0)[:,None]*T0+np.maximum(q-L,0)[:,None]*T1; W=(I(b)-I(a))/2; ww=np.linalg.norm(W,axis=1)
    f=np.ones(NS); d=(q[-1]-q)/np.maximum(1.15*ww,1e-6); f=np.minimum(f,np.sqrt(np.clip(1-np.clip(1-d,0,1)**2.3,0,1)))
    if e0=='t': d=(q-q[0])/np.maximum(1.15*ww,1e-6); f=np.minimum(f,np.sqrt(np.clip(1-np.clip(1-d,0,1)**2.3,0,1)))
    f=np.maximum(f,.04); rt=np.ones(NS) if e0=='t' else k.get('keep',0)+(1-k.get('keep',0))*st(-.02,.30,u); so=prof(k.get('soft'),u); tp=k['tip']*(st(.62,1.,u)+(st(.38,0,u) if e0=='t' else 0)); P=[]
    for c,h in zip(CC,HL if k['loaf'] else HC):
        xy=C+W*f[:,None]*(2*c-1); r=base(xy[:,0],xy[:,1])
        if h is None: r=np.minimum(r-6,HEAD(xy[:,0],xy[:,1])-1.5)
        else: h=h-(0 if k['loaf'] else k.get('dip',1.)*float(st(.80,.45,c))*(c>0)); r=r-(4.5 if c else 6.5)+((h+4.5)*k['high']/4.2+k['lay']*(c>.05)+tp*(c>.05))*np.minimum(f**.8,1)*rt*so-2.2*np.maximum((e0=='r')*st(.05,0,u),st(.975,1,u))      # both ends close below the body under the tiles
        P.append(chartdir(xy[:,0],xy[:,1])*r[:,None]+CM)
    return np.stack(P,1),u
def grid(n,m): return np.array([[i*m+j,i*m+j+1,(i+1)*m+j+1,(i+1)*m+j] for i in range(n-1) for j in range(m-1)])
NA,NR_=60,15; MD=5.
def mass():
    """the smooth body under the tiles, seen only where they leave a gap"""
    A_=np.arange(NA)*2*np.pi/NA; rim=[]
    for a in A_: p=np.arange(20,112.); rim.append(p[np.argmax(BEY(np.sin(a)*p,-np.cos(a)*p)>.5)])
    rim=np.array(rim)-3.; rim=(np.roll(rim,1)+np.roll(rim,-1)+2*rim)/4; V=[CM+[0,0,ENV(0,0)[0]-GAP-MD]]; PO=[0.]; AZ=[0.]
    for i in range(1,NR_+1): t=rim*min(i/(NR_-1.),1.); x,y=np.sin(A_)*t,-np.cos(A_)*t; r=ENV(x,y)-GAP-MD-(0 if i<NR_-1 else 1.5); r=r if i<NR_ else np.minimum(r-6,HEAD(x,y)-2); V+=list(chartdir(x,y)*r[:,None]+CM); PO+=(t+(3 if i==NR_ else 0)).tolist(); AZ+=np.degrees(A_).tolist()
    q=[[0,1+(j+1)%NA,1+j,-1] for j in range(NA)]+[[1+i*NA+j,1+i*NA+(j+1)%NA,1+(i+1)*NA+(j+1)%NA,1+(i+1)*NA+j] for i in range(NR_-1) for j in range(NA)]; return np.array(V),np.array(q),np.array(PO),np.array(AZ)
def outward(v,q):
    a=v[q[:,1]]-v[q[:,0]]; b=v[q[:,2]]-v[q[:,0]]; n=(np.cross(a,b)*(v[q[:,0]]-CM)).sum()
    return q if n>0 else np.where(q[:,3:]>=0,q[:,::-1],q[:,[0,2,1,3]])
if __name__=='__main__':
    from sal_lib import normals
    V=[];Q=[];I=[];U=[];Cc=[];US=[];o=0
    for i,(n,k) in enumerate(T.items()): p,u=patch(k); US.append(u); p=p.reshape(-1,3); V.append(p); Q.append(outward(p,grid(NS,NCr))+o); I.append(np.full(len(p),i)); U.append(np.repeat(u,NCr)); Cc.append(np.tile(np.append(CC[:-1],1.06),NS)); o+=len(p)
    v,q,i,u,c=[np.concatenate(x) for x in (V,Q,I,U,Cc)]; mv,mq,po,az=mass(); mq=outward(mv,mq); nl=normals(v,q); nd=v-CM; nd/=np.linalg.norm(nd,axis=1,keepdims=True); fl=np.concatenate([np.repeat(prof(k.get('flat',(.30,.30)),uu),NCr) for k,uu in zip(T.values(),US)])[:,None]; nl=nl*(1-fl)+nd*fl; nl/=np.linalg.norm(nl,axis=1,keepdims=True)
    np.savez(B('hair.npz'),v=(v*S).astype(F),q=q,lock=i,u=u,c=c,n=nl.astype(F),names=np.array(list(T)),shape=np.array([NS,NCr]),mass_v=(mv*S).astype(F),mass_q=mq,mass_po=po,mass_az=az); print('tiles',len(T),'vertices',len(v),'faces',len(q),'mass',len(mq))
