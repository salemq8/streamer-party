"""Salem, step 4b: textures/Salem_Head.png (2048). Every texel knows its place on the head. The markings are traced in pixels of Details/Smile.png (front) and of the two side views; nothing of the drawings is copied into the texture."""
from sal_lib import *
from sal_lib import _raster
import sal_head as HD, sal_uvhead as UH, sal_hair as HA
from sal_base import S,Pchip
from scipy.spatial import cKDTree
from scipy.ndimage import binary_erosion
Q=np.load(B('quad_head.npz')); HR=np.load(B('hair.npz')); UV=np.load(B('uv_head.npz')); MID,ZF=308.5,1.588; K=lambda n:np.load(B(n)).astype(F)/255
pos=np.zeros((N,N,3)); nor=np.zeros((N,N,3)); pid=np.full((N,N),-1,np.int64); v=Q['v'].astype(float); q=Q['q'].astype(np.int64); nv=normals(v,q); _raster(v,nv,q,(UV['head']*N).astype(np.float64),pos,nor,pid,0,N); cov=pid>=0
P=(pos[cov]/S).astype(F); NR=nor[cov]; NR=(NR/np.maximum(np.linalg.norm(NR,axis=1,keepdims=True),1e-6)).astype(F); x,y,h=P.T; ax=np.abs(x); sg=np.where(x<0,-1,1).astype(F); row,col=np.nonzero(cov); Es=HD.earspace(np.stack([ax,y,h],1).astype(F)); earf=HD.earf(Es).astype(F); isl=row>UH.HEADH+1; earm=st(.45,-.45,earf-HD.bald(np.stack([ax,y,h],1).astype(F))-.75*np.exp(-((y-27.6)**2+(h-449.4)**2)/5.)).astype(F); ear=earm>.5; ang=np.degrees(np.arctan2(ax,-(y-HD.YC))).astype(F); Pm=pos[cov]; img=np.zeros((N,N,3),F)
AO=gaussian_filter(spread(K('ao_Head.npy'),binary_erosion(cov,iterations=2)),1.2)[cov] if os.path.exists(B('ao_Head.npy')) and not os.environ.get('AOOFF') else np.ones(len(P),F)
U=(MID-ax*ZF).astype(F); V=(236+(426.8-(.9976*h+.07*y+1))*ZF).astype(F); SU=(333+y).astype(F); SV=(577-h).astype(F)                       # the same texel in Smile.png (always on his right half) and in the side view
n1=noise(P,.35,1)-.5; n2=noise(P,.12,2)-.5; front=st(.05,.35,-NR[:,1])*(1-earm)
SKIN,LITE,SHD,NECK,NDK,DEEP=[hx(c) for c in ('FEB27D','FFB986','EF9862','DB804B','CC6E39','C2602C')]
C=np.broadcast_to(SKIN,P.shape).copy(); C=mix(C,LITE,front*st(1,.2,np.hypot((U-309)/48,(V-172)/30))*.5); C=mix(C,hx('FCA56E'),front*st(1,.2,np.hypot((U-243)/26,(V-250)/16))*.45)
# ---------------------------------------------------------------- the edge of the beard: traced in front (with its teeth) and from the side, joined over the angle round the head
EF=np.array([(214.9,228),(214.9,234.7),(215.4,242.4),(216.3,249.1),(218.6,254.7),(222.1,260.4),(223.6,257.8),(225.8,261.9),(229.1,268),(231.7,266.3),(232.4,267.1),(233.9,265.3),(235.2,268),(238.6,271.6),(240.6,273.6),(241.3,272.7),(245.6,276.4),(247.8,272.8),(249.2,274),(251.9,276.9),(254.3,278.7),(255.9,276.3),(258.6,278.2),(262.7,281.8),(264.3,277.4),(266.9,280),(268,274.7),(270.2,278),(272.4,282.4),(274.7,283.3),(276.9,287.4),(279.1,286.9),(283,290.8),(286.6,292.2),(287.8,289.4),(291.9,292.4),(294.9,294.4),(296.1,291.9),(300,294.9),(301.9,292.7),(303.6,293.8),(305.2,293.2),(308.5,288)],float)
ES=np.array([(-49.3,403.1),(-44.9,400.9),(-38.8,403.9),(-37.7,402.6),(-33.2,405.6),(-29.9,407),(-28.2,405.9),(-22.4,410.9),(-20.4,409.6),(-15.8,416.1),(-14.3,415.3),(-11,422),(-8.8,424.2),(-7.1,430.3),(-5.4,438.1),(-4.3,447),(-3.6,456)])
TH=np.radians(np.linspace(0,125,1000))
def onhead(h,want,side):
    """angle at which the head is `want` px wide (seen from the front) or lies at y=want (seen from the side), at height h"""
    r=HD.SKIN.r(np.sin(TH),HD.YC-np.cos(TH),np.full(len(TH),h)); g=(HD.YC-r*np.cos(TH)) if side else r*np.sin(TH); g=np.maximum.accumulate(g); return np.degrees(np.interp(want,g,TH))
def front2head(p):
    out=[]
    for u_,v_ in p:
        X=abs(MID-u_)/ZF; up=426.8-(v_-236)/ZF; H_=up
        for _ in range(8): t=np.radians(onhead(H_,X,False)); r=float(HD.SKIN.r(np.sin(np.array([t])),HD.YC-np.cos(np.array([t])),np.array([H_]))[0]); H_=(up-1-.07*(HD.YC-r*np.cos(t)))/.9976
        out.append((np.degrees(t),H_))
    return np.array(out)
ef=front2head(EF); es=np.array([(onhead(b,a,True),b) for a,b in ES]); pk=26                    # 26: the peak where the arc round the mouth meets the beard
ef[:pk+1,0]+=np.interp(ef[:pk+1,1],[404,410,417,434],[4.5,8.5,10.5,11.6]); ef[pk+1:,0]+=np.interp(ef[pk+1:,0],[0,10,18.5],[0,1.6,4.6]); KA=1.19      # both drawings meet half way; 1.19 px of arc per degree
if os.environ.get('SHOW'): print('front',ef.round(1).tolist()); print('side',es.round(1).tolist())
G=Sheet(-6,360,140,520,8); poly_=[(ef[0,0]*KA,520.)]+[(a*KA,b) for a,b in ef]+[(-6,ef[-1,1]-1.2),(-6,360),(140,360),(140,520)]; bw=G.at(G.poly(poly_,.22,False),ang*KA,h)
he=np.maximum.accumulate(ef[::-1,0]); eh=gaussian_filter1d=None
from scipy.ndimage import gaussian_filter1d
aa=np.linspace(0,ef[0,0],400); hh=gaussian_filter1d(np.interp(aa,he,ef[::-1,1]),14,mode='nearest'); below=np.interp(ang,aa,hh)-h                          # px below the (calm) upper edge
BACK=lambda t:np.interp(t,[380,385.3,389.2,395.9,400.3,405.9,411.4,415.9,422.6,430.3,439,446,452],[-40,-34,-22,-11,-5.4,-2.1,.1,.7,1.2,2.9,5.7,9.,14.])       # where the jaw ends against the neck and the ear (270)
sk=np.minimum(HD.SKIN(x,y,h),HD.ell(np.stack([x,y,h],1),(0,-58,402),(16,9.6,7.5))); nk=HD.neck(np.stack([ax,y,h],1).astype(F)); neck=st(-1.0,.6,sk-nk)*(h<404)*(1-earm); back=(y-BACK(h)); hm=HD.hairy(x,y,h).astype(F); low=st(436,430,h)*(y<14); hair=(st(-.45,.45,hm+.35*n1)*(1-earm)*(1-low*st(-.35,.35,back))).astype(F)      # low: beside the lobe the sideburn ends where the beard ends, not in a step
# ---------------------------------------------------------------- skin: shade under the jaw, behind it, under the hair
beh=st(-1.5,1.5,back)*(1-earm)*st(452,444,h); C=mix(C,hx('EE965F'),beh*.9); C=mix(C,hx('DF8049'),beh*st(7,16,back+.4*(418-h))*st(424,410,h)*.8)
C=mix(C,NECK,neck); C=mix(C,NDK,neck*st(6,-6,y+22)*.35)
lk=HR['v'][HR['q'][HR['q'][:,3]>=0]]/S; w=np.array([(a,b) for a in (.12,.37,.63,.88) for b in (.12,.37,.63,.88)]); D=np.concatenate([lk[:,0]*(1-a)*(1-b)+lk[:,1]*a*(1-b)+lk[:,2]*a*b+lk[:,3]*(1-a)*b for a,b in w]); D=D[(D[:,1]<20)&(D[:,2]<520)]
m=np.flatnonzero((~ear)&(h>478)&(h<520)&(y<4)); d=np.full(len(P),99.,F); T_=cKDTree(D); d[m]=np.minimum(T_.query(P[m]+np.array([0,-1.5,4.2],F),workers=6)[0],T_.query(P[m]+np.array([0,-.8,1.6],F),workers=6)[0]); C=mix(C,SHD,st(3.6,2.6,d+.5*n2)*.92); C=mix(C,hx('E0824A'),st(1.9,.9,T_.query(P,workers=6,distance_upper_bound=6.)[0].clip(0,99))*(h>478)*(~ear)*.8)
C=mix(C,SHD,st(3.4,.4,-hm)*(h>440)*(1-earm)*.45)                                 # and a soft one along the temple
# ---------------------------------------------------------------- traced marks of the face
G1=Sheet(196,120,312,322,6); fr=front*(ax<62)
def lay(a,c,k=1.,g=None):
    global C; C=mix(C,hx(c),G1.at(a,U,V)*k*(fr if g is None else g))
lay(G1.stroke([(296,233.5),(303,236.8),(309,237.8)],[1,3.2,4.2],2.0),'EC955F',.35)                                   # a breath of shade under the nose
lay(G1.stroke([(232.5,218),(238.5,229.5),(248,235.4),(258,236.8),(268,236.6),(277,234.4)],[.6,1.8,2.2,2.2,1.8,.6],.6),'F0935A',.16)                      # rim under the eye
MO=[(307.2,246.6),(306.4,245.4),(304.7,244.6),(302,244.3),(300.6,244.6),(299.7,243.2),(298.2,244.4),(296.8,243.2),(294.8,244.7),(292.2,243.6),(290,245.6),(286.4,246.2),(283.6,245.2),(281,246.7),(276.5,247.8),(273.4,248.9),(271.1,250.7),(268.8,254.4),(267.5,258),(266.6,262.1),(266.5,266.2),(267.2,270.3),(268.4,268),(269,263.5),(270.4,259),(272.4,256.4),(274,255.6),(275.6,255.3),(277,254.2),(279.3,253.2),(283.8,252.8),(286,252.4),(289.3,252.4),(292,252.9),(294,252.2),(296.5,252.5),(299,251.4),(301.1,251.4),(303.4,250.3),(305.6,249.6),(307,248.2)]
mo=G1.poly(MO,.28,False); fade=np.interp(V,[254,262,271],[1,.55,.12]); lay(mo,'8A664C',.96,fr*fade)
for a in ([(303,245.4),(301.4,248),(299.6,250.6)],[(299.4,244.2),(297,247.6),(294.4,251.6)],[(295.6,244.6),(292.6,248.6),(289.8,252)],[(291.6,244.6),(288.4,248.8),(285,252)],[(286.6,246.6),(283.4,249.8),(280,252.6)],[(281.8,247),(278.8,250),(275.4,254.4)],[(276.6,248.4),(273.8,251.4),(271,256.6)],[(272.4,250.4),(269.8,254.6),(268.4,259.6)]): lay(G1.stroke(a,[.4,1.5,.5],.25)*mo,'6B4836',.45,fr*fade)
for a in ([(301.2,245),(299,248.2),(297,251)],[(297.4,244.6),(294.6,248.6),(292,252)],[(293.4,244.6),(290.4,248.8),(287.4,251.8)],[(284.6,246.4),(281.4,249.6),(278,253)],[(279,247.8),(276.2,250.8),(273.2,255)]): lay(G1.stroke(a,[.3,1.1,.4],.25)*mo,'A27A5C',.4,fr*fade)
sp=G1.poly([(301.4,273.8),(305,274),(308.5,273.9),(312,274),(312,278),(311,280.4),(308.7,282),(306.6,280.2),(304.2,279.6),(303,277)],.55,False); lay(sp,'9A6C4C',.88); lay(G1.stroke([(305.4,274.6),(306.4,277.4),(307,280)],[.6,1.3,.4],.25)*sp,'7E5439',.6); lay(G1.stroke([(308.6,274.6),(308.6,278),(308.6,281.4)],[.8,1.8,.5],.25)*sp,'7E5439',.6)
# ---------------------------------------------------------------- beard
inb=bw*(1-st(-.35,.35,back))*(1-earm)*(1-neck); sd=st(30,62,ang); dn=below+1.2*n2; tone=mix(mix(hx('624639'),hx('664A3D'),sd),mix(hx('3F2C25'),hx('4C362C'),sd),st(5.5,9.5,dn-4*sd)); tone=mix(tone,mix(hx('624A40'),hx('54423C'),st(432,452,h)),st(58,68,ang)*st(414,428,h))
fl=np.stack([.35*sg*np.ones(len(P)),-.2*np.ones(len(P)),-np.ones(len(P))],1).astype(F); fl-=NR*(fl*NR).sum(1,keepdims=True); fl/=np.maximum(np.linalg.norm(fl,axis=1,keepdims=True),1e-6); S1=strokes(P,fl,1.25,.55,12); S2=strokes(P,fl,.55,1.1,12,2); tone=tone*(1+.030*np.clip(S1,-1.6,1.6)+.024*np.clip(S2,-1.6,1.6))[:,None]
C=mix(C,tone,inb); C=mix(C,hx('231612'),np.exp(-((back+.8)/1.0)**2)*bw*(h<449)*(1-earm)*(1-neck)*.80); C=mix(C,hx('2A1B16'),st(3.2,.8,sk)*0*inb)
# ---------------------------------------------------------------- hair on the scalp: smooth, a little lighter towards the top, long soft gleams on the sides
hc=mix(hx('443230'),hx('4C3A36'),st(445,470,h)); hc=mix(hc,hx('5A4642'),st(470,520,h)*.55); hc=mix(hc,hx('4F3C37'),st(24,0,y)*st(480,440,h)*.8); V2=Sheet(255,60,430,190,6)
gl=np.maximum(V2.poly([(324,88),(345,89),(365,87),(385,90),(402,99),(412,113),(416,130),(409,130),(402,117),(389,106),(371,101),(350,99),(334,97)],1.0),.65*V2.poly([(330,101),(352,104),(374,107),(392,116),(402,131),(396,131),(385,119),(370,112),(350,109)],1.2)); sidev=st(.30,.60,np.abs(NR[:,0])); hc=mix(hc,hx('5E4843'),V2.at(gl,SU,SV)*sidev*.75)
fh=np.stack([.15*sg*st(20,60,y),.9*np.ones(len(P)),-.35-.6*st(10,70,y)],1).astype(F); fh-=NR*(fh*NR).sum(1,keepdims=True); fh/=np.maximum(np.linalg.norm(fh,axis=1,keepdims=True),1e-6); H1=strokes(P,fh,.8,.8,14,4); H2=strokes(P,fh,.3,1.8,14,5); hc=hc*(1+.018*np.clip(H1,-1.6,1.6)+.022*np.clip(H2,-1.6,1.6))[:,None]
blend=st(452,438,h)*st(8,0,y); hc=mix(hc,tone,blend); C=mix(C,hc,hair); C=mix(C,hx('2B1D19'),np.exp(-((hm-.4)/.75)**2)*(1-earm)*(y>8)*(h<455)*.75)
# ---------------------------------------------------------------- ears, traced from the left side view
E=Sheet(330,120,378,176,14); C=mix(C,SKIN,earm); C=mix(C,hx('231612'),np.exp(-((back+.8)/1.0)**2)*low*hair*.80); C=mix(C,hx('2B1D19'),np.exp(-((earf-1.6)/.8)**2)*hair*.7); SV=SV-2.4; out=st(-.05,.30,NR[:,0]*sg)*ear
bowl=E.poly([(342.4,152),(343.2,147.6),(345,143.4),(348,139.6),(352,137),(356,136.4),(360.2,137.4),(363.2,140.4),(364.4,145),(363.6,149.6),(360,152.6),(355,153),(349,152.4)],.45); C=mix(C,hx('F0A06B'),E.at(bowl,SU,SV)*out*.80)
C=mix(C,hx('E38A55'),E.at(E.stroke([(342.8,151.6),(344.2,146),(347.4,141),(352,138),(356.6,137.4),(361,139.4),(363.6,143.6)],[1,4.2,5.4,5.6,5.2,4,1],.9),SU,SV)*E.at(bowl,SU,SV)*out*.85)
C=mix(C,hx('F0915B'),E.at(E.stroke([(338.6,163),(345,166.6),(353,165.4),(360.6,160),(366,152),(369,143)],[1,4,5,4.4,3,1],1.2),SU,SV)*ear*.60); C=mix(C,SHD,ear*st(.12,-.42,NR[:,0]*sg)*.85); C=mix(C,hx('DF8049'),ear*st(-3.5,0,earf-HD.bald(np.stack([ax,y,h],1).astype(F)))*st(421,415,h)*.75); C=mix(C,hx('B65A2C'),st(1.0,.2,HD.earspace(np.stack([ax,y,h],1).astype(F))[:,0]*0+9)*0)
C=C*(1-(1-st(.10,.80,AO))*np.where(ear,.35,.42))[:,None]; img[cov]=C; cl=cov.copy()
# ---------------------------------------------------------------- the tiles of hair: a light band along the upper edge, a middle tone, a dark band below, with crisp curved borders and a thin dark line at the lower edge and the tip, as in the drawings
T=UV['tiles']; names=[str(n) for n in HR['names']]; AOh=gaussian_filter(spread(K('ao_Head.npy'),K('ao_Head.npy')>0),1.) if os.path.exists(B('ao_Head.npy')) and not os.environ.get('AOOFF') else None
TONE=dict(Q=(.44,.68),E=(.56,.78),L6=(.56,.78),G=(.50,.74),B9=(.86,.97),B3=(.46,.72),D=(.50,.72),R7=(.58,.80),L7=(.58,.80),R8=(.62,.86),L8=(.62,.86),L2=(.50,.74),A1=(.50,.74),A=(.42,.70),R4=(.50,.74)); LT,MD,DK,LN,CAPC=[hx(c) for c in ('765A54','5C4642','483733','2A1C19','473734')]
for i,n in enumerate(names):
    x0,y0,x1,y1=T[i]; a,b=int(np.floor(x0))-3,int(np.ceil(x1))+3; c,d_=int(np.floor(y0))-3,int(np.ceil(y1))+3; X,Y=np.meshgrid(np.arange(a,b)+.5,np.arange(c,d_)+.5); u=np.clip((X-x0)/(x1-x0),0,1); cc=np.clip(((y1-Y)/(y1-y0)-.02)/.96,0,1)*1.06
    r=np.random.default_rng(100+i); p1,p2,p3=r.uniform(0,6.28,3); K_=HA.T[n]; t1,t2=K_.get('tone',(.56,.78)); t3=K_.get('tone1'); t1,t2=(t1,t2) if t3 is None else (t1+(t3[0]-t1)*st(t3[2],t3[3],u),t2+(t3[1]-t2)*st(t3[2],t3[3],u)); so=st(.45,1.,HA.prof(K_.get('soft'),u))*HA.prof(K_.get('line'),u); two=HA.T[n]['ends']=='tt'; root=st(K_['fade']+.12,K_['fade']-.12,u) if 'fade' in K_ else 0*u if two else st(.40,.06,u); tp=st(.80,1.,u); tl=st(.20,0,u) if two and 'fade' not in K_ else 0*u
    b1=t1-.16*(tp+tl)-.13*root+.030*np.sin(u*5+p1)+.010*np.sin(u*13+p2); b2=t2-.10*(tp+tl)-.05*root+.026*np.sin(u*4+p3); LT_,MD_,DK_=(hx('513D38'),hx('4B3A36'),hx('463532')) if K_.get('shade') else (LT,MD,DK); col=mix(LT_,mix(LT_,MD_,.55),st(min(.25,.6*b1.mean()),b1.mean(),cc)*.8); col=mix(col,MD_,st(b1-.012,b1+.012,cc)); col=mix(col,DK_,st(b2-.012,b2+.012,cc))
    s1=st(.55,1,1-np.abs(cc-(b1+.085+.02*np.sin(u*6+p2)))/.026)*st(.25,.45,u)*st(.10,.30,1-u); col=mix(col,hx('654C46'),s1*.55); q3=np.stack([(cc*9).ravel(),(u*7).ravel(),np.full(cc.size,i*5.3)],1); col=col*(1+.05*(noise(q3,1.,i)-.5).reshape(cc.shape))[...,None]
    col=mix(col,CAPC,root*.80*(1-.6*st(.6,.9,cc))); edge=st(.955,.985,cc)*st(1.03,1.0,cc)*(1-.75*st(.25,.02,u)*(not two)); rd=K_.get('ridge'); col=col if rd is None else mix(col,MD,np.exp(-((cc-rd[0]-.03*np.sin(u*4+1))/rd[1])**2)*st(.15,.35,u)*st(1.,.75,u)*rd[2]); col=mix(col,CAPC,st(t2,1.,cc)*(1-so)*('soft' in K_)); col=mix(col,LN,edge*.88*so); col=mix(col,LN,st(.975,.995,u)*.75*so*st(1.03,1.0,cc)); col=mix(col,LN,st(.025,.005,u)*.6*two*so*st(1.03,1.0,cc)); col=mix(col,hx('4B3A35'),st(1.0,1.02,cc)*.9); col=mix(col,LN,st(1.035,1.058,cc)*.9*(.3+.7*so))
    if AOh is not None: ao=AOh[np.clip(np.arange(c,d_),0,N-1)[:,None],np.clip(np.arange(a,b),0,N-1)[None]]; col=col*(1-(1-st(.10,.75,ao))*.38)[...,None]
    ys,xs=np.clip(np.arange(c,d_),0,N-1),np.clip(np.arange(a,b),0,N-1); img[np.ix_(ys,xs)]=col; cl[np.ix_(ys,xs)]=True
# ---------------------------------------------------------------- the mass of hair under the locks, seen only between them
pm=np.zeros((N,N,3)); nm=np.zeros((N,N,3)); im=np.full((N,N),-1,np.int64); mv=HR['mass_v'].astype(float); mq=HR['mass_q'].astype(np.int64); _raster(mv,normals(mv,mq),mq,(UV['mass']*N).astype(np.float64),pm,nm,im,0,N); mk=im>=0; pp=(pm[mk]/S).astype(F); c=np.broadcast_to(hx('4A3733'),pp.shape).copy(); c=mix(c,hx('57433E'),st(525,552,pp[:,2])*.7); c=c*(1+.07*(noise(pp,.12,8)-.5))[:,None]; img[mk]=c; cl|=mk
# ---------------------------------------------------------------- tiles of brows, mouth and lashes
def tile(n,f):
    a,b,w_,h_=UH.TILES[n]; X,Y=np.meshgrid((np.arange(-3,w_+3)+.5)/w_,(np.arange(-3,h_+3)+.5)/h_); img[b-3:b+h_+3,a-3:a+w_+3]=np.clip(f(np.clip(X,0,1).astype(F),np.clip(Y,0,1).astype(F)),0,1); cl[b-3:b+h_+3,a-3:a+w_+3]=True
def brow(X,Y): c=mix(hx('4A3A37'),hx('43332F'),st(.75,.25,Y)); return mix(c,hx('57463F'),st(.18,.0,np.abs(Y-(.72+.16*np.sin(X*3.1)-.10)))*st(.2,.5,X)*st(1,.8,X)*.30)
FC=np.load(B('face.npz')); ML_,MR_,MU_,MF_=[FC['mouth_'+k] for k in ('line','rows','u','fan')]
def mouth(X,Y):                                                                 # X along the patch, Y 1 = upper row: every texel knows its place in Smile.png
    t=X; r=np.interp((1-Y)*(len(MR_)-1),np.arange(len(MR_)),MR_); k=.35+.65*np.sqrt(np.clip(1-np.abs(2*t-1)**6,0,1)); i=t*(len(ML_)-1); u_=np.interp(i,np.arange(len(ML_)),ML_[:,0]); v_=np.interp(i,np.arange(len(ML_)),ML_[:,1])+r*k; a=np.abs(u_-MID)/ZF; up=426.8-(v_-236)/ZF; H_=up.copy()
    for _ in range(5): R_=HD.SKIN.r(a*0+1e-3+a,np.full(a.shape,-60.),H_); Yy=HD.YC-np.sqrt(np.maximum(R_**2-a**2,1)); H_=(up-1-.07*Yy)/.9976
    an=np.degrees(np.arctan2((u_-MID)/ZF,-(Yy-HD.YC))); uu=(UH.ang2u(an)+.5)*(N-2*UH.PADX)+UH.PADX; vv=8+UH.h2v(np.clip(H_,340,556))*(UH.HEADH-16); full=spread(img,cov); c=np.stack([map_coordinates(full[...,z],[vv-.5,uu-.5],order=1,mode='nearest') for z in range(3)],-1)
    e=np.maximum(0,np.abs(u_-MID)-26.6); w=1.18+.22*st(12,26,np.abs(u_-MID)); d=np.hypot(e,r*k); lip=st(5.6,3.2,r)*st(.6,1.4,r)*st(24,15,np.abs(u_-MID)); c=mix(c,hx('F5824F'),lip*.92); lc=mix(hx('A64737'),hx('5E1A10'),st(12,25,np.abs(u_-MID))); return mix(c,lc,st(w+.32,w-.32,d))
def gape(X,Y):                                                                  # inside of the open mouth and the tongue
    x_=2*X-1; r=np.sqrt(np.maximum(1e-4,1-np.abs(x_)**2.15)); y_=(1-Y)*r*41; xp=x_*40; c=mix(hx('6E2222'),hx('8A302E'),st(4,24,y_)); t=np.hypot(xp/29.,(y_-43.)/25.5); c=mix(c,hx('E56C5B'),st(1.03,.97,t)); c=mix(c,hx('F08A76'),st(.92,.45,np.hypot((xp+1)/25.,(y_-31.)/9.))*.55); rim=np.minimum(np.minimum(y_,r*41-y_),(1-np.abs(x_))*30); return mix(c,hx('54160F'),st(2.3,1.1,rim))
tile('gape',gape); tile('brow',brow); tile('mouth',mouth); tile('lash',lambda X,Y:np.broadcast_to(hx('170C08'),X.shape+(3,)).copy()); save(spread(img,cl),'Salem_Head.png')
