"""Salem, step 1b: hoodie (body with the upper sleeves), hood, two rolls on every sleeve, hem band, kangaroo pocket, joggers.
Numbers are pixels of the turnaround drawings: x his left +, y from the axis (front -), h above the ground; 1 px = S metres.
Soft forms are distance fields (hoodie, trousers -> quad.sh), everything with a clean edge is a grid of its own -> build/body.npz"""
import numpy as np, sys
from sal_base import *
from scipy.interpolate import CubicSpline
IP=lambda x,a,b:np.interp(x,a,b).astype(F)
# ---------------------------------------------------------------- body of the hoodie
TOR=Loft([(226,88,-65,52),(229,93.5,-70.5,56.5),(233,96.8,-74,60),(240,98.2,-76,63.5),(250,97,-77,66),(258,94,-77,66),(267,89.5,-76.5,64.5),(281,82,-75.5,60.5),(296,75.5,-74,57),(315,71,-72,53),(331,69.5,-67.5,50.5),(345,68,-61,49),(357,63,-54,47.5),(368,55,-46,45),(380,45,-36.5,41),(392,36,-29,36)],2.45)
CREASE=228.                                                                     # where the cloth folds over the hem band, at his side
def sag(y): return IP(y,[-78,-40,0,40,60],[-6,-3.5,0,4.5,7])                      # the lower edge hangs lower in front than behind
def torso(p): q=p.copy(); q[...,2]-=sag(p[...,1])*st(305,240,p[...,2]).astype(F); return TOR(q)
SLO=Pchip([-40,-32,-25,-13,0,10,20,30,38,46],[4,11,17.5,25.6,30,31.6,32,31.6,30.4,29]); SLI=Pchip([-40,-32,-22,-10,0,10,20,30,38,46],[6,18,28,32,33,33.4,33.4,33,31.6,30]); OV=1.06      # radius on the outer side (measured on the hanging arm in 000 and 180) and on the side of the armpit
def armpx(p,side=1): return armspace(p*F(S),side)/F(S)
def sleeve(q): x=q[...,0]; c=np.clip(x,-40,46); rr=np.hypot(q[...,1]/OV,q[...,2]); k=.5+.5*q[...,2]/np.maximum(rr,1e-3); return np.maximum((rr-(SLI(c)*(1-k)+SLO(c)*k).astype(F))*.92,np.maximum(-36-x,x-45))
def hoodie(p,arms=True):
    a=ab(p); d=torso(p)
    if arms: q=armpx(a); s=sleeve(q); k=11*np.clip(1-(q[...,0]+4)/34,.22,1)*np.where(q[...,2]>0,1,np.clip(1+q[...,2]/26,.25,1)); d=smin(d,s,k.astype(F)); d=smax(d,-cone(a,(76,-66,338),(70,-78,296),4.5,1.5),8.); d=smax(d,-cone(a,(76,56,332),(70,66,292),4.5,1.5),8.)
    hole=(np.hypot(p[...,0]/47.,p[...,1]/49.)-1)*47; return smax(d,-np.maximum(hole,346-p[...,2]),1.5)
# ---------------------------------------------------------------- hood: stations from the front (his left half), rows from the edge under the hood over the outside to the inside
HOOD=np.array([ # under            contact           lower bulge       outermost         fold behind       rim              top              inside           deep inside
 [(0,-44,352),   (0,-51,354.5),    (0,-52,357.5),    (0,-51,361.5),    (0,-49,364.2),    (0,-46.8,366),   (0,-43.8,366.4), (0,-38,361),     (0,-35,344)],
 [(13,-41,357),  (15,-47.5,359),   (15.5,-49,362.5), (15.5,-47.5,367), (15.7,-45,371.3), (15.8,-42.3,374.8),(15.4,-38.8,376),(12.5,-33.5,371),(11,-31,352)],
 [(28,-32,363),  (31,-37.5,365.5), (32,-38.2,369),   (32,-37,374),     (31.6,-34.6,379.8),(30.8,-32,384.2),(29,-28.6,386),(24.5,-24.5,381.5),(21,-23,362)],
 [(42,-19,370),  (46,-23,372),     (48,-23.8,375.5), (48.2,-22.6,381), (47,-20.6,387.2), (45,-18.2,392),  (42,-14.8,394), (35.5,-12,390.5),(32,-11,371)],
 [(53,-7,375),   (57.5,-9.5,377),  (60.5,-9.8,380.5),(61,-9,386),      (59.3,-7,392.4),  (56,-4.6,396.8), (51.5,-2,398.4),(43.5,0,394.5),  (38,1,375)],
 [(60,5,377),    (65,5,379.5),     (69,5,383),       (70,5,388),       (67.3,6,394.8),   (63,8.5,399),    (57,11.5,400.3),(47.5,13,396.5), (41,13,377)],
 [(60,20,373),   (66,22,375.5),    (70.6,24,380),    (72,24.5,387),    (69,25.5,395),    (64.5,27,400.4), (57.5,28,402.4),(47.5,27.5,398.5),(41,26,379)],
 [(56,33,362),   (62,38,364),      (68,43,372),      (70,44.5,383),    (66.5,44,393),    (61.5,44,400.6), (53.5,42.5,404),(43.5,39,400),   (37,36,380)],
 [(47,40,351),   (53,47.5,353.5),  (60,56.5,361.5),  (61.5,59.5,375),  (57.3,56.5,387),  (54,56.5,397.6), (44.5,52,405),  (35.5,46,401),   (31,41,381)],
 [(33,43,340),   (37,51.5,342),    (41.5,64,350),    (43,70,366),      (39.3,65,381.4),  (38,66,394.6),   (31,57,405.6),  (25,49.5,401.4), (22,44,382)],
 [(16,44,332),   (18,52.5,334.5),  (20.5,67,342.5),  (21,75,361),      (19.5,68.6,378.6),(19,70,392.8),   (15.5,60,406),  (12.5,51.5,401.8),(11,45,382)],
 [(0,44,330),    (0,52.5,332),     (0,68,340.5),     (0,76.5,360),     (0,69.6,378),     (0,71,392.2),    (0,61,406.2),   (0,52,402),      (0,45.5,382)]],float)
NECKIN=((34,351),(8,343))                                                       # two rows more (radius, height) lead from the inside of the hood into the neck: no gap beside it, also when the head turns or leans
def hood(n=72,m=17):
    """-> vertices (px) row by row, columns run from the front over his left side to the back and on"""
    c=np.concatenate([HOOD,(HOOD*[-1,1,1])[-2:0:-1],HOOD[:1]]); t=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(c[:,3,:],axis=0),axis=1))]); T=np.linspace(0,t[-1],n,endpoint=False); a=CubicSpline(t,c,axis=0,bc_type='periodic')(T); r=np.arange(9.); R=np.concatenate([[0,.55],np.linspace(1,7,m-4),[7.5,8]]); v=CubicSpline(r,a,axis=1)(R).transpose(1,0,2); c=np.array([0,4.]); d=v[-1,:,:2]-c; d/=np.linalg.norm(d,axis=1)[:,None]
    v=np.concatenate([v,[np.column_stack([c+d*w,np.minimum(v[-1,:,2]-6,h)]) for w,h in NECKIN]]); return v.reshape(-1,3),n,len(v)
# ---------------------------------------------------------------- the two rolls of each sleeve and the way inside to the forearm (arm frame): along the arm, half thickness, half width / half thickness
ROLL=[(x+3.4*(x>27),r,o) for x,r,o in [(26.6,26.5,1.05),(27.7,30.6,1.05),(27.9,33.4,1.05),(30.0,36.0,1.055),(33.6,38.2,1.06),(38.4,39.3,1.06),(43.6,39.5,1.06),(48.4,38.7,1.055),(52.4,36.9,1.05),(55.4,34.2,1.045),(57.1,31.4,1.04),(57.6,30.0,1.04),(58.3,31.4,1.035),(60.4,34.4,1.03),(63.8,37.0,1.03),(68.2,38.7,1.025),(73.2,39.1,1.02),(77.8,38.2,1.02),(81.6,36.2,1.02),(84.3,33.4,1.02),(85.5,30.6,1.03),(85.6,28.4,1.05),(84,26.9,1.08),(79,26.2,1.09),(68,25.6,1.09),(64,18,1.05),(63,8,1.0)]]      # the last two close the sleeve round the forearm, also when the elbow is bent
def rolls(n=44):
    t=np.linspace(0,2*np.pi,n,endpoint=False); v=np.concatenate([np.stack([np.full(n,x)+1.6*np.sin(t+.7)*(x<84),r*o*np.sin(t),r*np.cos(t)],1) for x,r,o in ROLL]); return v,n,len(ROLL)
# ---------------------------------------------------------------- hem band
HEM=[(4.5,.930),(1.2,.952),(-1.0,.974),(-3.6,.992),(-7.5,1.),(-11,.992),(-13.8,.968),(-15,.935),(-14.2,.895),(-7,.875)]; HB=(95.8,-73.2,58.6)
def oval(n,hw,yf,yb,e=2.45):
    """evenly spaced points round the outline, from the front over his left side"""
    pw=lambda c:np.sign(c)*np.abs(c)**(2/e); g=np.linspace(0,2*np.pi,2881); x,y=pw(np.sin(g))*hw,(yf+yb)/2-(yb-yf)/2*pw(np.cos(g)); L=np.concatenate([[0],np.cumsum(np.hypot(np.diff(x),np.diff(y)))]); t=np.linspace(0,L[-1],n,endpoint=False); return np.stack([np.interp(t,L,x),np.interp(t,L,y)],1)
def hem(n=72):
    o=oval(n,*HB); c=np.array([0,(HB[1]+HB[2])/2]); v=[]
    for dh,k in HEM: q=c+(o-c)*k; v.append(np.column_stack([q,CREASE+sag(o[:,1])+dh]))
    return np.concatenate(v),n,len(HEM)
# ---------------------------------------------------------------- kangaroo pocket: a cushion on the front, (s across -1..1, t down 0..1)
PK=Pchip([0,.12,.35,.65,.88,1.],[49.5,53.,58.8,66.2,69.6,66.])                  # half width at every height
def pocket(nu=25,nv=13):
    s=np.sin(np.linspace(-1,1,nu)*np.pi/2)**1; s=np.sign(s)*np.abs(s)**.92; t=(1-np.cos(np.linspace(0,np.pi,nv)))/2; T,U=np.meshgrid(t,s,indexing='ij'); x=U*PK(T); top=273.5-3.6*(1-U**2); bot=CREASE+sag(np.full(U.shape,-72.))-1.5+3.5*np.abs(U)**3; h=top+(bot-top)*T
    lo,hi=np.full(x.shape,-100.),np.full(x.shape,-10.)
    for _ in range(26): mid=(lo+hi)/2; d=torso(np.stack([x,mid,h],-1).astype(F)); lo=np.where(d>0,mid,lo); hi=np.where(d>0,hi,mid)
    y=(lo+hi)/2; e=np.minimum(np.minimum((1-np.abs(U))*PK(T),T*(top-bot)),(1-T)*(top-bot)*.8+0); off=-1.6+6.2*np.sqrt(np.clip(1-(1-np.clip(e/6.5,0,1))**2,0,1))+3.4*np.sin(np.pi*np.clip(T*1.02,0,1))*np.clip(1-U**2,0,1)
    return np.stack([x,y-off,h],-1).reshape(-1,3),nu,nv
# ---------------------------------------------------------------- joggers
def leg_(R): return Loft([(h,(o-i)/2,f,b,(o+i)/2) for h,o,i,f,b in R],2.3)      # height, outer edge, inner edge, front, back
LEGR=leg_([(56,75,29,-24,34),(60,80.6,25,-28,38.4),(63.5,83.4,21.5,-30.6,42),(68,85,19,-31.6,44.2),(73,83.8,19,-29.4,43),(76.2,81,19.6,-26.4,40.4),(80,86.2,15.4,-30.4,43.4),(87,90.6,12.4,-35,46.6),(95,91,10.6,-37.4,48.2),(101.5,88.2,9.8,-35.8,47),(104.6,86.8,9,-34.8,46),(108.5,90,6.8,-36.6,48),(116,93.4,4.2,-39,47.6),(125,95.8,2.4,-43,45.6),(140,97.6,.4,-48.8,43.6),(155,98.2,-.8,-52.8,43),(172,97.6,-1.2,-56,44.2),(186,95.6,-.6,-57.6,44.6),(198,90.4,1,-53,41),(207,86,3,-50.5,39.6),(236,80,6,-48,38)])
LEGL=leg_([(78,76,29,-24,32),(82,81.4,23.6,-28,36.4),(85.5,85,17.6,-31.4,40.4),(90,87.4,12.6,-34.4,42.8),(95,86.4,11.4,-33.8,42),(98.6,83,11.8,-31,39),(102.6,88.8,7.8,-37,42.4),(110,92.8,4.2,-41.8,44.4),(118.5,91.8,4.4,-41.6,42.6),(123,89,4.8,-40,40),(127.5,92,2.4,-44.6,42.6),(136,94.4,.8,-49,43.8),(148,95.8,-.6,-51.4,42.4),(168,96.8,-1.2,-55.4,43),(186,95.6,-.6,-57.6,44.6),(198,90.4,1,-53,41),(207,86,3,-50.5,39.6),(236,80,6,-48,38)])
HIP=Loft([(146,52,-36,32),(156,78,-49,41),(168,93,-56,44.6),(185,96,-60.6,47.2),(196,94.4,-63.6,49),(204,90.8,-64.8,50.2),(212,87.4,-64.6,50.2),(222,85,-63.6,49.6),(236,83,-62.6,48.8)],2.46)
KNEER,KNEEL=104.6,123.                                                          # height of the upper crease: the left leg is bunched up by what the extra sole lifts
def lower(h):
    """height in the plain (right) leg that belongs to a height in the raised left one"""
    return np.interp(h,[78,82,98.6,123,190,300],[56,60,76.2,104.6,190,300]).astype(F)
def raised(h): return np.interp(h,[56,60,76.2,104.6,190,300],[78,82,98.6,123,190,300])
def trousers(p):
    x,y,h=p[...,0],p[...,1],p[...,2]; q=p.copy(); q[...,2]=h+.055*(np.abs(x)-50)*st(150,110,h)          # the creases fall towards the inner side
    cut=lambda b:b-.05*y-h; a=smax(LEGL(q,1),cut(82.),3.); b=smax(LEGR(q,-1),cut(60.),3.); a=np.maximum(a,-x-6); b=np.maximum(b,x-6); d=smin(a,b,2.5); d=smin(d,HIP(p),8.)
    d=smax(d,-cone(p,(0,-70,196),(0,-58,146),1.6,2.6),6.); return smax(d,-cone(p,(0,62,212),(0,50,148),1.6,3.),7.)
# ----------------------------------------------------------------
def grid(n,m,close): i,j=np.meshgrid(np.arange(m-1),np.arange(n if close else n-1),indexing='ij'); i,j=i.ravel(),j.ravel(); k=(j+1)%n; return np.stack([i*n+j,i*n+k,(i+1)*n+k,(i+1)*n+j],1)
px=lambda f:(lambda P:f(P.astype(F)/F(S))*F(S))
if __name__=='__main__':
    o={}
    for name,f,close in (('hood',hood,1),('rolls',rolls,1),('hem',hem,1),('pocket',pocket,0)): v,n,m=f(); o[name+'_v'],o[name+'_q'],o[name+'_n']=v*S,grid(n,m,close),np.array([n,m]); print(name,len(v),'vertices')
    np.savez(B('body.npz'),**o)
    for name,f,lo,hi in (('hoodie',hoodie,(-150,-90,214),(150,82,400)),('trousers',trousers,(-108,-80,50),(108,66,240))):
        if len(sys.argv)<2 or name in sys.argv[1:]: v,t=sculpt(name,px(f),np.array(lo)*S,np.array(hi)*S,.0052); np.savez(B(f'raw_{name}.npz'),v=v,t=t[:,::-1])
