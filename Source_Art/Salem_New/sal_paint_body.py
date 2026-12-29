"""Salem, step 6c: textures/Salem_Body.png (hoodie, hood, sleeve rolls, hem, pocket, joggers, hands, watch).
Folds and the feather are traced in pixels of the turnaround views 000, 180, 270, 090. The drawings show hanging arms, so every texel also knows where it is in that pose and in which pixel of every view it lands.
Lines where two pieces of cloth meet are not traced: they follow the model itself (distance to the piece that lies on top)."""
from sal_lib import *; from sal_lib import _raster
import sal_base as SB, sal_body as BD, sal_hand as SH, sal_pose as PS, look as LK
from sal_base import S,WR
from scipy.spatial import cKDTree
from scipy.ndimage import binary_erosion
D=np.load(B('model.npz')); UV=np.load(B('uv.npz')); names=json.loads(str(D['names'])); ID={n:i for i,(g,n,_) in enumerate(names) if g=='Body'}; TWIN=('handR','rollsR'); IDS=[i for n,i in ID.items() if n not in TWIN]
PS.setup(json.loads(str(D['bones']))); PO=PS.Pose(); PS.drawn(PO); neutral={i:PO.skin(D[f'{i}_v'].astype(float),D[f'{i}_w']) for i in ID.values()}
def rast(vs,extra=None):
    pos=np.zeros((N,N,3)); nor=np.zeros((N,N,3)); pid=np.full((N,N),-1,np.int64)
    for i in IDS: q=D[f'{i}_q'].astype(np.int64); _raster(vs[i],normals(vs[i],q) if extra is None else extra[i],q,(UV[f'{i}_luv']*N).astype(np.float64),pos,nor,pid,i,N)
    cov=pid>=0; n=nor[cov]; return pos[cov].astype(F),(n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-6)).astype(F) if extra is None else n.astype(F),pid[cov],cov
P,NR,I,cov=rast({i:D[f'{i}_v'].astype(float) for i in IDS}); Pn,Nn,_,_=rast(neutral); is_=lambda *n:np.isin(I,[ID[k] for k in n])
ao=spread(np.load(B('ao_Body.npy')).astype(F)/255,binary_erosion(cov,iterations=2)); AO=gaussian_filter(ao,1.6)[cov]; C=np.zeros_like(P); big=noise(P,9,5)-.5; fine=noise(P,240,6)-.5; X,Y,H_=(P/S).T
class Paint(Sheet):
    """a sheet that collects coloured shapes, later ones on top"""
    def __init__(s,*a,**k): super().__init__(*a,**k); s.c=np.zeros((s.h,s.w,3),F); s.a=np.zeros((s.h,s.w),F)
    def lay(s,m,col,k): m=np.clip(m*k,0,1); s.c=s.c*(1-m[...,None])+hx(col)*m[...,None]; s.a=s.a*(1-m)+m
    def P(s,pts,col,k=1.,soft=.5,smooth=True): s.lay(s.poly(pts,soft,smooth),col,k)
    def L(s,pts,w,col,k=1.,soft=.4): s.lay(s.stroke(pts,w,soft),col,k)
    def on(s,C,u,v,w): a=s.at(s.a,u,v)*w; return C*(1-a[:,None])+np.stack([s.at(s.c[...,i],u,v) for i in range(3)],1)*w[:,None]
sheet=lambda:Paint(150,170,480,540,4); KEY=dict(F='000',B='180',L='270',R='090')
def pixel(view,p):
    a,u0,v0,k,el=LK.ANG[view]; an,e=math.radians(a),math.radians(el); d=np.array([-math.sin(an)*math.cos(e),-math.cos(an)*math.cos(e),math.sin(e)]); up=np.array([0,0,1.])-d*d[2]; up/=np.linalg.norm(up); return (u0+(p@np.array([math.cos(an),-math.sin(an),0]))*k/S).astype(F),(v0-k*(((p-np.array([0,0,453*S]))@up)/S+453)).astype(F)
U={k:pixel(v,Pn) for k,v in KEY.items()}; f=np.stack([-Nn[:,1],Nn[:,1],Nn[:,0],-Nn[:,0]]); f=np.maximum(f,0)**3; f/=f.sum(0)+1e-6; W=dict(zip('FBLR',[st(.18,.82,x) for x in f])); Wh=dict(zip('FBLR',[st(.05,.42,x) for x in f[:2]]+[st(.18,.82,x) for x in f[2:]]))
sg=np.where(P[:,0]<0,-1,1).astype(F); q=SB.armspace(np.stack([np.abs(P[:,0]),P[:,1],P[:,2]],1),1)/F(S)
mir=lambda c:(lambda pts:[(c-a,b) for a,b in pts]); same=lambda p:p
def dist(curve,pts,m): o=np.full(len(m),99.,F); k=np.flatnonzero(m); o[k]=cKDTree(curve).query(pts[k],workers=5,distance_upper_bound=40.)[0].clip(0,99); return o
def ring(v,close=True,n=10): v=np.asarray(v,float)/S; w=np.roll(v,-1,0) if close else v[1:]; v=v if close else v[:-1]; t=np.arange(n)[None,:,None]/n; return (v[:,None]*(1-t)+w[:,None]*t).reshape(-1,3)
# ================================================================ hoodie
BASE,SHD,DK,LN,LT=('7AB6C6','5F99A9','4F8896','3F7583','94C6D1')
BO=np.load(B('body.npz')); nh,mh=BO['hood_n']; HV=BO['hood_v'].reshape(mh,nh,3); np_,mp=BO['pocket_n']; PV=BO['pocket_v'].reshape(mp,np_,3); hd,ho,he,pk=is_('hood'),is_('hoodie'),is_('hem'),is_('pocket'); ro=is_('rollsL'); cl=hd|ho|he|pk|ro
C[cl]=hx(BASE)*(1+.018*big[cl]+.010*fine[cl])[:,None]; C[cl]=mix(C[cl],hx('83BDCB'),st(.2,.95,Nn[cl][:,2])*.55)
T={k:sheet() for k in 'FBLR'}
for x in (same,mir(654.5)):                                                        # front: where the sleeve meets the body, with the fold that runs out into the sleeve
    t=T['F']; t.P(x([(253.5,225),(256.6,234),(258.9,246),(258.9,258),(257,270),(253.5,284),(248.5,297),(243,310),(236.5,324),(230,344),(221,346),(228,322),(235,300),(239.5,285),(242.5,276.5),(238,268.5),(232,261),(240,266),(247,268.6),(250.8,264),(252.4,254),(253.0,241)]),SHD,.97)
    t.L(x([(255.8,239),(257,252),(255.8,266),(252.2,281),(247.2,295),(241.8,309),(235.5,323),(229.8,339)]),[.5,2.4,3.6,4,4,3.6,3,1.6],DK,.95); t.L(x([(236,263.5),(243,270.3),(249.6,279)]),[.4,1.5,2.4],DK,.75)
t=T['F']; t.P([(230,333),(233,343),(239,350),(250,353.5),(262,354.5),(290,360),(327,362),(364,360),(392,354.5),(404,353),(415,349.5),(421,342),(424,333),(432,333),(432,380),(222,380),(222,333)],SHD,.95)
FEATHER=[(330.5,312.5),(328.5,311.1),(327.5,309.0),(326.3,300.5),(320.5,296.4),(316.5,290.4),(315.9,288.5),(316.5,287.6),(318.5,288.6),(319.7,288.5),(314.5,282.9),(312.5,279.4),(311.3,275.5),(310.8,267.5),(311.3,262.5),(312.5,260.1),(313.5,260.1),(315.5,262.1),(316.8,262.5),(315.0,258.5),(314.5,253.5),(316.4,245.5),(319.4,238.5),(320.5,236.4),(322.5,235.9),(324.5,230.8),(327.5,227.0),(331.6,223.5),(334.5,222.4),(336.5,223.9),(338.5,226.8),(340.6,231.5),(341.6,236.5),(343.5,238.3),(345.6,244.5),(346.7,250.5),(346.9,257.5),(346.5,259.8),(344.2,263.5),(344.5,264.0),(345.5,263.8),(347.5,262.6),(347.8,263.5),(347.9,273.5),(346.8,278.5),(345.6,281.5),(340.6,287.5),(340.2,288.5),(343.6,287.5),(343.7,288.5),(342.5,291.5),(339.5,295.8),(333.8,300.5),(333.5,308.5),(332.5,311.2)]
fe=Paint(300,215,360,320,16); fe.P(FEATHER,'FDF4ED',1.,.16,False); fe.L([(332.2,232),(330.8,250),(329.9,268),(329.6,286),(330.2,301),(330.6,309)],[.3,.8,1.1,1.2,1.2,.5],'F2D9C8',.85,.25)
for x_ in (same,mir(654.5)):                                                       # back
    t=T['B']; t.P(x_([(242,220),(245.6,233),(247.6,246),(247.2,260),(245.6,274),(242,289),(236.5,303),(229,317),(221,331),(214,331),(222,312),(230,298),(236,288),(240,279),(240,270),(236,264),(228,258),(236,262),(241,265),(242.6,258),(244,246),(243.6,233)]) if x_ is same else [(633-a,b) for a,b in [(242,220),(245.6,233),(247.6,246),(247.2,260),(245.6,274),(242,289),(236.5,303),(229,317),(221,331),(214,331),(222,312),(230,298),(236,288),(240,279),(240,270),(236,264),(228,258),(236,262),(241,265),(242.6,258),(244,246),(243.6,233)]],SHD,.96)
    l=[(245.6,238),(247,250),(246.4,264),(243.8,278),(239.6,292),(233.6,305),(226.6,318),(220.4,331)]; t.L(l if x_ is same else [(633-a,b) for a,b in l],[.5,2.4,3.6,4,4,3.6,2.8,1.4],DK,.95)
t=T['B']; t.P([(253,337.8),(268,333),(285,329.3),(305,327),(320,326.8),(340,328.4),(360,332.5),(378,337.6),(392,340.8),(370,339.4),(345,338.4),(316,338.8),(290,338.4),(270,337.6)],SHD,.95); t.P([(217,332),(222,341),(240,344.6),(258,343.2),(285,341.4),(316,340.6),(350,341.2),(380,342),(398,341.4),(409,338),(415,331),(424,331),(424,360),(210,360),(210,332)],SHD,.95)
for k,x in (('L',same),('R',mir(711))):                                            # sides: the shade of the hanging arm (weak: he also lifts it), belly and seat
    t=T[k]; t.P(x([(301,230),(297.5,244),(297,262),(296,280),(298,295),(302,308),(303,322),(300,334),(330,340),(330,235)]),SHD,.26,7); t.P(x([(366,222),(372,234),(376,250),(377,270),(374,290),(370,302),(365,316),(361,332),(335,340),(335,235)]),SHD,.26,7); t.P(x([(250,328),(262,331),(280,331.5),(300,333),(330,333),(360,331),(380,329),(392,324),(402,318),(402,352),(250,352)]),SHD,.95)
t=T['F']
for x in (same,mir(654.5)): t.P(x([(250,201),(262,203.5),(275,208),(290,213.6),(303,218.6),(312,221.2),(320,223.8),(309,224.4),(296,222.6),(283,218.4),(270,212),(256,206)]),SHD,.95,.35); t.L(x([(253,203.4),(270,209.8),(285,215.8),(300,220.8),(318,223.8)]),[.8,2.2,2.8,2.4,.5],'4B8594',.9,.3)
for k in 'LRFB': C[ho]=T[k].on(C[ho],U[k][0][ho],U[k][1][ho],Wh[k][ho])
na=np.stack([NR[:,0]*sg*math.cos(math.radians(SB.ARM))-NR[:,2]*math.sin(math.radians(SB.ARM)),NR[:,1],NR[:,0]*sg*math.sin(math.radians(SB.ARM))+NR[:,2]*math.cos(math.radians(SB.ARM))],1)
top=st(.62,.86,na[:,2])*st(-46,-22,q[:,0])*st(.0,.35,-na[:,0]*0+1)*ho; C=mix(C,hx(LT),top*.62)                                              # light along the ridge of the shoulder
C[ho]=fe.on(C[ho],*[a[ho] for a in U['F']],(st(.15,.4,-Nn[ho][:,1])).astype(F))
# ---- the piece on top draws its line on the one below
cn=ring(HV[2]); az=np.abs(np.degrees(np.arctan2(X,-(Y-6)))); d=dist(cn,P/S,ho|hd); frontfade=st(8,19,np.abs(X))*(Y<0)+(Y>=0); bk=st(70,140,az)                                                  # hood on the body
C=mix(C,hx(SHD),ho*st(3.2+8.*bk,1.4+5.8*bk,d)*frontfade*(.55+.45*bk)*.95); C=mix(C,hx('3B7584'),ho*st(2.3,1.0,d)*frontfade*.92)
rr=np.zeros(len(P),F); g=UV['hood_h']; y0,y1=UV['hood_rect'][1],UV['hood_rect'][3]; row,col=np.nonzero(cov); rr[hd]=np.interp((row[hd]+.5-y0)/(y1-y0),g,np.concatenate([[0,.55],np.linspace(1,7,mh-6),[7.5,8,9,10]]))
t=sheet()
for x in (same,mir(654.5)): t.P(x([(250,199),(262,201.5),(275,206),(290,211.6),(303,216.8),(312,220),(320,223.6),(309,226),(296,225),(283,221),(270,215),(256,209),(249,204)]),'5D97A7',.95,.35)
C[hd]=t.on(C[hd],U['F'][0][hd],U['F'][1][hd],(W['F']*(rr<5)*(rr>.5))[hd])
t=sheet(); t.P([(261,191.5),(275,194.5),(295,196.6),(316,197.2),(340,196.6),(358,194),(371,191.3),(360,199),(348,205),(333,210.6),(316,212.6),(300,211),(284,206),(271,199)],'5DA0B0',.96); t.P([(262,182),(285,179),(316,178.5),(345,179),(370,182),(374,189.5),(350,186.4),(316,184.6),(285,186),(258,189.6),(252,197),(248,200),(247,192),(253,185)],LT,.45)
C[hd]=t.on(C[hd],U['B'][0][hd],U['B'][1][hd],(W['B']*(rr<6.4))[hd])
for k,x in (('L',same),('R',mir(711))):
    t=sheet(); t.P(x([(310,190),(322,183),(335,178.5),(355,177),(375,178.5),(392,183),(403,190),(406,198.5),(398,196),(388,190.5),(372,185.6),(355,183.4),(338,184),(322,188.5),(312,194)]),LT,.72); t.P(x([(376,190),(390,194.8),(404,199.6),(404,201.6),(390,198.6)]),SHD,.7)
    C[hd]=t.on(C[hd],U[k][0][hd],U[k][1][hd],(W[k]*(rr<6.6))[hd])
lo=np.interp(az,[0,14,30,55,75,100,130,155,180],[1.7,2.15,2.4,2.5,2.45,2.65,2.8,2.65,2.6]); C=mix(C,hx(SHD),hd*st(lo+.30,lo-.02,rr)*(.25+.75*st(6,17,np.abs(X)+(Y>0)*99))*.96); C=mix(C,hx('4F8896'),hd*st(1.5,1.1,rr)*frontfade*.7); C=mix(C,hx('3B7584'),hd*st(2.0,.8,d)*frontfade*.92); C=mix(C,hx('4D8796'),hd*st(6.35,6.9,rr)*.95)
fl=hd*(Y<20)*st(5.1,5.7,rr)*st(6.5,6.1,rr); C=mix(C,hx(LT),fl*st(60,30,np.abs(X))*.35)
# ---- pocket: light upper edge, dark openings at the sides, shade below
x0,y0_,x1,y1_=UV['pocket_rect']; ph=np.zeros(len(P),F); pu=np.zeros(len(P),F); ph[pk]=np.interp((row[pk]+.5-y0_)/(y1_-y0_),UV['pocket_h'],(1-np.cos(np.linspace(0,np.pi,mp)))/2); s_=np.sin(np.linspace(-1,1,np_)*np.pi/2); s_=np.sign(s_)*np.abs(s_)**.92; pu[pk]=np.interp((col[pk]+.5-x0)/(x1-x0)*(np_-1),np.arange(np_),s_); hw=BD.PK(np.clip(ph,0,1)).astype(F); ed=(1-np.abs(pu))*hw; hi=273.5-228.
op=1.1+7.0*np.sin(np.pi*np.clip(.04+ph*.93,0,1))**.8; wv=.0
C=mix(C,hx('619CAC'),pk*st(.795,.835,ph+.02*np.cos(pu*3))); C=mix(C,hx('91C5D1'),pk*st(.150,.115,ph)*st(.0,1.4,ed-op)); C=mix(C,hx('8FC3CF'),pk*st(op+3.4,op+2.4,ed)*st(op-.2,op+.4,ed)*st(.66,.45,ph)*.8); C=mix(C,hx('528D9B'),pk*st(op+.55,op-.35,ed)*.97); C=mix(C,hx('447E8C'),pk*np.maximum(st(1.7,.7,ed),np.maximum(st(2.0,.9,ph*hi),st(2.4,1.0,(1-ph)*hi)))*.9)
pb=np.concatenate([ring(PV[0],False),ring(PV[-1],False),ring(PV[:,0],False),ring(PV[:,-1],False)]); d=dist(pb,P/S,ho&(Y<-40)); C=mix(C,hx('447E8C'),ho*st(2.2,.9,d)*.85); C=mix(C,hx(SHD),ho*st(6,2,d)*(np.abs(X)>40)*st(276,262,H_)*.35)
# ---- hem band and the crease above it
cr=H_-(BD.CREASE+BD.sag(Y)); C=mix(C,hx('447E8C'),ho*st(2.6,.9,cr)*.9); x0,y0_,x1,y1_=UV['hem_rect']; hv=np.zeros(len(P),F); hv[he]=(row[he]+.5-y0_)/(y1_-y0_); out=np.interp(hv,UV['hem_h'],np.arange(len(UV['hem_h'])))
sd=st(62,80,az)*st(122,104,az); C[he]=mix(C[he],hx('74B2C2'),np.full(int(he.sum()),.8,F)); C=mix(C,hx('5F9AAA'),he*np.maximum(st(3.4,2.4,out)*.95,sd*.75)); C=mix(C,hx('447E8C'),he*np.maximum(st(1.9,.9,out),st(5.9,6.7,out))*.92)
# ---- sleeve rolls: a light upper edge, the round light field, shade below and on the side of the body, dark creases
x0,y0_,x1,y1_=UV['rollsL_rect']; an=np.zeros(len(P),F); al=np.zeros(len(P),F); an[ro]=(col[ro]+.5-x0)/(x1-x0)*360; RX=np.array([r[0] for r in BD.ROLL]); rx=np.interp((row+.5-y0_)/(y1_-y0_),UV['rollsL_h'],np.arange(len(RX))); al[ro]=np.interp(rx[ro],np.arange(len(RX)),RX); an=(an+180)%360-180      # 0 the outer side, + to the back, - to the front, 180 the side of the body
def field(a0,a1,r,lb,lf):
    """rounded field: along the arm a0..a1, round the arm -lf..lb degrees (px on a radius of 38)"""
    u_=np.where(an>0,an/lb,-an/lf)*72; k=np.hypot(np.maximum(u_-(72-r),0),np.maximum(np.maximum(a0+r-al,al-(a1-r)),0))-r; return st(.7,-.7,k)
C[ro]=mix(mix(np.broadcast_to(hx('619BAB'),C[ro].shape),hx('568F9E'),st(114,138,np.abs(an[ro]))*.7),hx('74AFBF'),st(148,166,np.abs(an[ro]))); CI=min(range(6,16),key=lambda k:BD.ROLL[k][1]); CRE=BD.ROLL[CI][0]; first=ro&(rx<CI); NR_=len(BD.ROLL)-2
for m,a0,a1,b0 in ((first,24.,51.2,1),(ro&(rx>=CI),CRE-3,78.,0)):
    slant=2.0*np.cos(np.radians(an))                                                # a little more light on the outer side
    al_=al; al=al-slant; fld=field(a0-8,a1,8.5,104.,112.); C=mix(C,hx('7BB6C5'),m*fld); lit=field(a0-8,a0+(10. if b0 else 9.6),5.,88.,96.); C=mix(C,hx('92C4D0'),m*lit*.82); al=al_
C=mix(C,hx('3F7886'),ro*st(1.5,.5,np.abs(rx-CI))*.95); C=mix(C,hx('3F7886'),ro*st(NR_-5.8,NR_-4.6,rx)*.9); C=mix(C,hx('33616D'),ro*st(NR_-3.6,NR_-1.8,rx)*.8)
sl=ho&(q[:,0]>10)&(np.hypot(q[:,1],q[:,2])<44)&(np.abs(X)>55); C=mix(C,hx(SHD),sl*st(15.,29.,q[:,0])*.35)
# ================================================================ joggers
TB,TS,TD,TL,TH=('766563','665753','574844','453733','7F6E6B'); tr=is_('trousers'); C[tr]=hx(TB)*(1+.035*big[tr]+.022*fine[tr])[:,None]; C[tr]=mix(C[tr],hx('7E6D6A'),st(.0,.7,Nn[tr][:,2])*.5); T={k:sheet() for k in 'FBLR'}
t=T['F']; t.P([(222,360),(327,360),(327,440),(325.5,455),(321.5,474),(313,491.5),(311.5,497),(303,497),(293,494.5),(288,490.5),(297,488),(304,482),(309.5,472),(313.5,460),(316,445),(317,430),(316.5,418),(309,421),(302,427.5),(307.5,419),(313,408),(301,399.5),(287,395),(268,390),(250,384.5),(236,379),(224,374)],TS,.95)
t.P([(327,360),(430,360),(428,376),(418,381),(405,387.5),(388,392.5),(372,396),(358,399),(351,403.5),(341.5,409.5),(344.5,418),(349,428),(343.5,423.5),(338.5,420.5),(337.5,432),(338,446),(339.5,460),(342,470),(348,478),(356,481),(368,482),(384,481),(398,479),(410,478),(420,473),(419,481),(411,486.5),(400,484.5),(390,483.5),(375,485),(362,489),(350,492.5),(341,492.5),(334.5,483),(330.5,470),(330,455),(328,438)],TS,.95)
t.L([(324.6,386),(324.8,396),(326.6,403.6)],[1,1.2,1.4],TD,.8); t.L([(339,386),(338.6,395),(334.6,401.5),(329,404.8)],[.5,.9,1.1,.6],TD,.7); t.L([(305,400),(316,404),(327,405.6),(340,403.4),(353,399)],[.4,2.2,2.9,2.2,.4],TD,.85); t.L([(327,404),(327.2,420),(327,436),(327,450)],[2.4,3.4,3.8,4.4],TL,.95)
t.P([(246,469),(253,472.6),(264,475),(280,477),(292,479),(297,482),(288,485),(273,486.4),(260,484.6),(251,479)],TS,.92); t.P([(234,491),(250,495),(270,496.8),(292,495.4),(313,495),(314,505),(305,511),(290,506),(270,503),(255,504),(246,508),(238,502)],TS,.95); t.P([(420,443),(410,452),(398,458),(385,463),(370,468),(357,472.6),(366,474),(380,472.6),(395,470.6),(410,468),(419,466),(416,461),(418,452)],TS,1.)
t.P([(304,508),(308,521),(298,525),(280,522),(262,520.5),(246,522),(246,519),(262,516.4),(280,517.4),(289,516),(292.5,511),(291,507)],TS,.85); t.P([(339,490),(352,492),(364,489),(358.5,496),(357.6,501),(361,505.4),(370,504.4),(380,502.8),(392,501),(412,500.6),(411,507),(392,506),(378,508),(362,512),(346,513),(339,505),(337.5,498)],TS,.85)
t=T['B']; t.P([(216,358),(418,358),(414,370),(407,372),(390,375.5),(372,380),(356,385),(343,388.5),(336,391.5),(318,394),(300,394),(285,391),(293,389.5),(283,386.5),(268,383),(250,379.5),(235,375.5),(224,371)],TS,.95)
t.P([(317,391),(310,394),(300,395.5),(297,399),(289,406),(281,412),(275,416.5),(286,413),(296,409.5),(304,407.5),(305,415),(303.5,425),(299,435),(293,441),(283,445.5),(272,446.5),(260,444),(248,441),(238,440.5),(246,446.5),(258,451),(272,454),(290,455.5),(305,457.5),(309,459.5),(314,447),(317,430),(318,410)],TS,.95)
t.P([(317,391),(325,394),(335,398),(343,405),(350,413),(339,407.5),(329,404),(328.5,415),(328,428),(329.5,440),(333,452),(339,463),(348,470),(358,473.5),(372,473.5),(385,471),(396,465),(404,456),(408,446),(410,462),(405,472),(398,477),(386,481),(366,483.5),(350,481),(340,475),(345,482),(355,488),(370,490.4),(388,489),(400,485),(406,477),(404,489),(392,492.4),(370,495),(350,494.4),(333,491),(331,483),(326,466),(321.5,447),(319,425),(317,408)],TS,.95)
t.L([(317,391),(317.8,402),(318.2,415),(318.4,430),(318.4,454)],[1.5,3.2,3.4,3.8,4.4],TL,.92); t.L([(317,393),(305,399),(296,405.4)],[1.8,1.8,.4],TD,.85); t.L([(318,393),(330,398),(341,404.6)],[1.8,1.6,.4],TD,.85); t.L([(316.5,366),(316.5,391)],[1,1.4],TD,.8); t.L([(321,374),(320.6,384),(318,391)],[.5,1.3,.9],TD,.7)
t.P([(219,466),(235,466),(252,465.4),(270,466.4),(288,468.4),(297,466),(300,460),(312,460),(312,470),(306,479),(300,482),(288,477.5),(272,473.5),(255,471.5),(240,472.5),(230,476),(221,474)],TS,.95); t.P([(222,482),(230,487),(238,486.4),(252,485.4),(268,486),(285,488),(292,482),(302,480.6),(306,488),(301,497),(290,498),(275,494),(258,491),(240,491),(226,492)],TS,.85)
t.P([(328,498),(342,502),(356,504),(370,504.4),(385,503),(400,499.4),(411,496),(409,503),(401,508),(386,509),(368,511),(350,513),(340,512.4),(332,507)],TS,.95); t.P([(337,513),(345,516.4),(350,519),(362,518),(385,516),(404,514),(404,520),(380,522),(362,524),(352,527),(340,524)],TS,.8)
UH_=[(262,352),(386,349),(385,362.6),(368,363.6),(340,365),(310,365.6),(280,366.6),(266,367)]
t=T['L']; t.P(UH_,TS,.95); t.P([(349,441),(357,442),(366,440),(374,435),(375,444),(369,452),(362,447.6),(355,444)],TS,.8); t.P([(364,400),(367,410),(371,417),(374,408),(372,400)],TS,.45,1.); t.P([(299,444),(310,442.4),(322,442.4),(335,446),(348,451),(358,457),(367,463.6),(355,461.4),(342,456.6),(328,453),(312,449.6)],TS,.92)
t.P([(280,443),(290,447),(300,452),(312,452.6),(325,454.6),(340,458),(352,462),(362,468),(368,475),(360,469.6),(350,465),(338,461.6),(322,459.4),(308,459),(296,461),(288,457)],'5F504C',.95); t.P([(290,469),(302,468.4),(316,469.4),(330,472),(345,476),(356,479.4),(368,480),(364,486),(345,484),(330,480),(312,477.4),(296,480),(290,474)],TS,.85)
t=T['R']; t.P([(711-a,b) for a,b in UH_],TS,.95); t.P([(329,383),(338,388),(337,396),(330,403),(328,393)],TS,.45,1.); t.P([(331,435),(341,440),(346,448),(353,458),(345,457.4),(337,452),(330,449)],TS,.45,1.); t.P([(353,461.6),(366,464.4),(380,465),(394,463.6),(405,461),(413,458.6),(410,466),(402,471.6),(388,474.4),(374,472.6),(362,468)],TS,.9)
t.P([(329,471),(340,475),(352,480),(366,484),(382,486.4),(398,485.4),(416,481),(412,489),(403,494),(390,493.4),(375,494.6),(358,495.4),(342,493),(334,487)],TS,.95); t.P([(334,503),(345,508.6),(356,509.8),(372,508),(388,505),(407,503),(405,510),(388,511),(372,514),(355,517),(337,516)],TS,.8)
for k in 'FBLR': C[tr]=T[k].on(C[tr],U[k][0][tr],U[k][1][tr],W[k][tr])
ins=-np.sign(X)*Nn[:,0]; C=mix(C,hx(TS),tr*st(150,140,H_)*st(.15,.6,ins)*.9); C=mix(C,hx(TL),tr*st(151,146,H_)*np.maximum(st(5.2,2.6,np.abs(X)),st(.80,.97,ins)*st(24,12,np.abs(X))*.75)*.92)      # the slit between the legs: their inner sides lie in the shade, dark where they meet
lh=np.where(X>0,BD.lower(H_+.055*(np.abs(X)-50)*st(150,110,H_)),H_+.055*(np.abs(X)-50)*st(150,110,H_)); k=tr&(H_<150)                 # creases of the model: the cuff and, weaker, the bulge above it
C=mix(C,hx(TS),k*st(6.5,1.5,lh-76.2)*(lh>76.2)*.75); C=mix(C,hx(TL),k*st(1.7,.6,np.abs(lh-76.4))*.88); C=mix(C,hx(TD),k*st(1.5,.5,np.abs(lh-104.8))*st(.25,-.2,np.abs(Nn[:,1])*(X>0)*0)*.0); C=mix(C,hx(TL),k*st(61.8,60.3,lh)*.8)
bh=BD.CREASE+BD.sag(Y)-15; C=mix(C,hx('4A3D39'),tr*st(4.2,1.6,bh-H_)*.85)                                                                                                            # directly under the hem
# ================================================================ hands: painted by sal_hand.py in the frame of the hand
hn=is_('handL'); C[hn]=np.concatenate([SH.paint(a,b) for a,b in zip(np.array_split((q[hn]*S-[WR,0,0]).astype(float),6),np.array_split(na[hn].astype(float),6))])*(1+.015*big[hn])[:,None]
al2=q[:,0]; C=mix(C,hx('E27F47'),hn*st(BD.ROLL[-5][0]+7,BD.ROLL[-5][0]+1.5,al2)*.8)                                                                                                    # shade right under the sleeve
# ================================================================ watch: its own colours
wt=is_('watch_band','watch_dial'); _,VC,_,_=rast({i:D[f'{i}_v'].astype(float) for i in IDS},{i:(D[f'{i}_c'].astype(float) if f'{i}_c' in D else np.zeros((len(D[f'{i}_v']),3))) for i in IDS}); C[wt]=VC[wt]
# ================================================================ soft shade from the bake, never blacker than the drawing's own shadow
pit=ho*np.exp(-(((np.abs(P[:,0])-.250)/.085)**2+(P[:,1]/.13)**2+((P[:,2]-1.005)/.095)**2)); AO=AO*(1-pit)+np.maximum(gaussian_filter(ao,14)[cov],.62)*pit      # under the arm the shade must not jump: that cloth is stretched when he waves
lo=np.where(cl,.66,np.where(tr,.62,np.where(hn,.74,1.))).astype(F); C=C*(lo+(1-lo)*st(.12,.80,AO))[:,None]
img=np.zeros((N,N,3),F); img[cov]=C; save(spread(img,cov),'Salem_Body.png')
