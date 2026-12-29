"""Salem, step 1a: the head (skin, jaw with beard, ears, neck) and the smooth cap of hair the locks lie on, as distance fields.
All numbers here are drawing pixels: x from the middle (his left +), y from the body axis (270: u-333, 090: 378-u, front -), h above the ground (577-v in both side views). The front view is drawn from a little above: what sits 60 px in front of the axis appears 8 px lower there."""
import numpy as np, math
from scipy.ndimage import gaussian_filter1d, map_coordinates
from sal_base import *
YC=8.                                                                           # the axis the sections are given around
class Polar:
    """closed sections given as (x,y) points from the front to the back, one row per height; symmetrical"""
    def __init__(s,rows,sm=(1.6,1.6),k=181):
        th=np.linspace(0,np.pi,k); R=[]; H=[r[0] for r in rows]
        for h,p in rows:
            p=np.array(p,float); t=np.arctan2(p[:,0],-(p[:,1]-YC)); r=np.hypot(p[:,0],p[:,1]-YC); t[0]=0; t[-1]=np.pi; T=np.concatenate([-t[3:0:-1],t,2*np.pi-t[-2:-5:-1]]); Rr=np.concatenate([r[3:0:-1],r,r[-2:-5:-1]]); R.append(Pchip(T,Rr)(th))
        s.h=np.arange(H[0],H[-1]+.25,.5); s.R=Pchip(H,np.array(R))(s.h); ext=np.concatenate([s.R[:,12:0:-1],s.R,s.R[:,-2:-14:-1]],1); s.R=gaussian_filter1d(gaussian_filter1d(ext,sm[0]/2+1e-6,axis=1)[:,12:-12],sm[1]*2,axis=0,mode='nearest')
        gh=np.gradient(s.R,.5,axis=0); gt=np.gradient(s.R,th,axis=1); s.k=1/np.sqrt(1+gh**2+(gt/np.maximum(s.R,3))**2); s.n=k
    def at(s,T,x,y,h):
        i=np.clip((h-s.h[0])*2,0,len(s.h)-1); j=np.arctan2(np.abs(x),-(y-YC))/np.pi*(s.n-1); return map_coordinates(T,[i.ravel(),j.ravel()],order=1,mode='nearest').reshape(x.shape)
    def r(s,x,y,h): return s.at(s.R,x,y,h)
    def __call__(s,x,y,h):
        d=(np.hypot(x,y-YC)-s.at(s.R,x,y,h))*s.at(s.k,x,y,h); return np.maximum(d,np.maximum(s.h[0]-h,h-s.h[-1]))
SKIN=Polar([(381.5,[(0,-35),(8,-33.5),(13,-29),(14,-22),(10,-13),(0,-10)]),
 (385,[(0,-47.5),(12,-45.5),(22,-39.5),(29.5,-28.5),(30,-15),(20,-2),(0,3)]),
 (392.4,[(0,-61.5),(14,-59.5),(26,-53),(37,-41),(45,-26),(48,-9),(43,6),(24,18),(0,20)]),
 (403,[(0,-67.5),(8,-67),(14,-65.2),(19,-63),(27,-60.8),(41,-55.5),(51.5,-42.5),(57,-24),(57.5,-6),(55,8),(38,24),(0,32)]),
 (416,[(0,-68),(8,-67.3),(14,-65),(19,-62.2),(27,-60.4),(41,-57.5),(52.5,-49),(60,-33),(62.8,-12),(62,6),(52,27),(30,42),(0,48)]),
 (430,[(0,-65),(14,-62.2),(26,-57),(38,-52.6),(50.5,-46),(59,-33),(63.2,-13.5),(64,8),(57,32),(38,52),(0,62)]),
 (445,[(0,-62),(14,-58.8),(26,-53),(38,-46.8),(49.5,-37),(57.8,-24),(62.6,-7),(64.5,10),(60,38),(42,60),(0,72)]),
 (455,[(0,-60.5),(14,-56.2),(26,-48.8),(38,-41.2),(49,-31),(57,-18.5),(62,-3),(64.5,10),(61,38),(43,62),(0,74)]),
 (472,[(0,-60),(14,-56.4),(26,-49.8),(40,-40.2),(51,-27.5),(59,-9),(62.5,8),(60,38),(42,60),(0,72)]),
 (487,[(0,-57.5),(14,-55),(26,-49.8),(40,-39.5),(51,-24.5),(58,-5),(60.5,10),(57,36),(40,56),(0,66)]),
 (499,[(0,-53),(14,-51),(26,-46.5),(40,-35.5),(50,-19),(55.5,0),(56.5,12),(53,34),(37,50),(0,58)]),
 (515,[(0,-42),(22,-37),(36,-26),(45,-8),(48,10),(45,28),(30,40),(0,45)]),
 (528,[(0,-24),(15,-20),(25,-8),(28,8),(25,22),(15,30),(0,33)]),
 (535,[(0,-6),(8,-3),(13,8),(8,18),(0,21)])])
CAP=Polar([(397,[(0,-6),(22,-4),(34,4),(37,16),(33,30),(18,39),(0,41.5)]),
 (404,[(0,-10),(28,-8),(42,2),(45,16),(40,34),(22,46),(0,49)]),
 (413,[(0,-14),(34,-12),(49,0),(52,17),(46,38),(26,54),(0,58.5)]),
 (422,[(0,-20),(38,-16),(54,-2),(57,17),(51,42),(29,61),(0,67)]),
 (437,[(0,-30),(42,-24),(60.5,-6),(64,17),(58,47),(35,72),(0,80)]),
 (448,[(0,-36),(46,-30),(66,-9),(69.5,17),(63.5,50),(38,78),(0,87)]),
 (455,[(0,-39),(48,-32),(69,-9),(73,17),(66,52),(39.5,82),(0,93)]),
 (461,[(0,-42),(49,-34),(70,-10),(75,17),(68,53),(41,84.5),(0,96)]),
 (470,[(0,-44),(50,-35),(72,-10),(77,17),(69.5,53.5),(41.5,85.5),(0,96.5)]),
 (478,[(0,-46),(50,-36),(72.5,-10),(76.5,17),(69.5,53),(41.5,84.5),(0,94)]),
 (494,[(0,-50),(48,-38),(69,-11),(73.5,17),(66,50.5),(39.5,77),(0,85)]),
 (509,[(0,-54),(42,-40),(63,-12),(67,15),(60,45),(35.5,68),(0,75)]),
 (523,[(0,-55),(37,-43),(56,-14),(59,12),(52,40),(31,60),(0,66)]),
 (535,[(0,-50),(31,-39),(46,-14),(49,10),(43,34),(25.5,50),(0,55)]),
 (545,[(0,-38),(22,-29),(33,-11),(35.5,8),(31,25),(18.5,37),(0,41)]),
 (552,[(0,-15),(11,-10),(17,-1),(18.5,8),(16,18),(9.5,25),(0,27.5)])],(2.4,2.4))
# ---------------------------------------------------------------- where hair grows
TEMPLE=Pchip([415,427,437,447,465,478,482,485,491,497,503,508],[-20,-15.5,-13,-12,-12,-14.5,-16,-12,-18,-24.5,-32,-40])                 # front edge of sideburn and temple (270 and 090, brought 6 px forward because the front view draws the sideburn wider), with the little step at h 484
NAPE=Pchip([10,20,24,30,40,60],[421,414,410,404,398,396])                       # lower edge behind the ear
TOPL=Pchip([0,20,40,52,60],[511,510,508,500,488])                               # upper edge of the forehead, under the fringe
def hairy(x,y,h):
    """pixels from the hairline, >0 where hair grows (the beard not counted)"""
    ax=np.abs(x); side=y-TEMPLE(np.clip(h,415,508)); top=np.where(y<-4,h-TOPL(np.clip(ax,0,60)),-99); front=np.maximum(side,top); low=np.where(y>4,h-NAPE(np.clip(y,10,60)),h-420.); return np.minimum(front,low)
BEARD=Pchip([0,8,14,20,27,34,42,50,58,66,72,78,90,120],[399.5,400,402,404,405.5,405,406,409,413.5,417.5,424,437,452,470])               # upper edge of the beard over the angle from the front (degrees)
def polar(x,y): return np.degrees(np.arctan2(np.abs(x),-(y-YC)))
def beardy(x,y,h):
    """pixels below the upper edge of the beard, >0 inside it"""
    a=polar(x,y); return np.minimum(np.minimum(BEARD(np.clip(a,0,120))-h,h-370),(18-y)*1.0)
# ---------------------------------------------------------------- ear: an egg standing off the head, a soft bowl in it
EARC=(69.8,20.0,430.6); EARR=(7.0,18.4,21.4); EARM=rot('z',-27)@rot('y',7)@rot('x',-8)
def earspace(p): return (p-V(*EARC))@EARM                                        # x outwards through the ear, y to the back, z up
def earf(q):
    y=q[...,1]/(1+.13*np.clip(q[...,2]/21,-1.2,1.2)); g=np.stack([q[...,0],y,q[...,2]],-1); return smax(ell(g,(0,0,0),EARR),-ell(g,(8.6,-1.0,1.0),(6.4,11.8,15.0)),4.)
def neck(p): return cone(p,(0,3,355),(0,9,404),35.5,32.)
def bald(p):
    """skin, nose, mouth, chin, beard and cap without ears and neck; p in px, x already on his left side"""
    x,y,h=p[...,0],p[...,1],p[...,2]; d0=SKIN(x,y,h).astype(F); d=d0
    d=smin(d,ell(p,(0,-59.5,434.),(11.5,12.8,8.6)),9.)                           # button nose
    d=smin(d,ell(p,(0,-59.,417.),(16.5,12.4,8.6)),6.)                                # upper lip and mouth
    d=smin(d,ell(p,(0,-58.,401.5),(16,9.6,7.5)),7.)                                   # chin
    d=smax(d,-ell(p,(0,-77.6,409.0),(15,6.5,2.0)),4.)                             # dip under the lower lip
    b=np.clip(beardy(x,y,h)/3.,0,1); d=d-1.1*b*b*(3-2*b)                          # the beard lies on the skin
    k=np.maximum(0,hairy(x,y,h)); k=k*k/(k+1.2); cap=smax(CAP(x,y,h).astype(F),(d0-k*1.3-.2).astype(F),2.); return smin(d,cap,1.5)
def head(P):
    p=P.astype(F)/S; p[...,0]=np.abs(p[...,0]); d=smin(bald(p),earf(earspace(p)),2.2); return smin(d,neck(p),5.)*S
def region(v):
    """0 skin, 1 hair, 2 beard for points on the head (metres)"""
    p=np.asarray(v,float)/S; x,y,h=p.T; e=np.stack([earf(earspace((p*[1,1,1]*np.stack([np.sign(x),1+0*x,1+0*x],1)).astype(F))),0*x],1)[:,0]; r=np.where(hairy(x,y,h)>0,1,np.where((beardy(x,y,h)>0),2,0)); return np.where(e<.9,0,r)
SHAPES=('Blink','Happy','Smile','Open','BrowUp')
def expr(v,give=1.):
    """how the skin of the head moves with each expression -> displaced vertices (metres). Behind the open mouth it gives way (gap), so that it never comes through while the mouth opens; give=0: without that, for the parts that lie on it"""
    v=np.asarray(v,float); p=v/S; x,y,h=p.T; ax=np.abs(x); sg=np.sign(x); front=st(6,-22,y); ch=np.exp(-((ax-43)/14.)**2-((h-423)/11.)**2)*front; d=lambda k:np.stack([sg*ch*.6*k,-ch*1.3*k,ch*2.6*k],1)
    jaw=(1-st(396,424,h))*(1-st(-34,2,y))*st(372,384,h); u=np.minimum(ax/25.,1); top=414.2+3.4*u*u; gap=st(0,5,np.minimum(top+2.5-h,(h-top+22*np.sqrt(1-u**2.15))*.8-4.5))*(y<-20); jw=np.stack([0*jaw,.6*jaw+2.*give*gap,-3.4*jaw],1); br=np.exp(-((h-487)/15.)**2)*st(58,46,ax)*front; bu=np.stack([0*br,-.1*br,2.2*br],1); return {'Happy':v+(d(1.)+bu*.6)*S,'Smile':v+d(.55)*S,'Open':v+jw*S,'BrowUp':v+bu*S}
if __name__=='__main__':
    v,t=sculpt('head',head,(-.29,-.27,1.14),(.29,.33,1.78),.0034); np.savez(B('raw_head.npz'),v=v,t=t[:,::-1])
