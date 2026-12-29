"""ride_clear.py [drive|cheer|fade|hit|grip|seat ...] [steps]: what touches what when Salem sits in his kart, over a whole clip, steering from -1 to 1 (the wheel turns by h.turn, his head by steer * 26 degrees) and as far as the body leans in a drift (1.15).
Millimetres of the car; negative = inside. drive / cheer / fade: hands, forearms, watch and sleeve rolls against head, hair, hood, trunk, legs, steering wheel and car, bend and twist of the wrists, reach of the arms (fade: while one clip goes over into the other; hit: another kart has struck him, so his hands let go of the rim and stay where the clip has them while the wheel is turned and he is shaken by 9 degrees). grip: the rim in both fists. seat: shoes, legs and back in the car."""
import sys, math, numpy as np
from scipy.spatial import cKDTree
import sal_ride as SR, sal_pose as PO
from sal_lib import normals
FAR=.06; FIN=('index','middle','ring','pinky','thumb'); W=lambda w,names:sum(w[:,PO.BL.index(n)] for n in names)
class Body:
    """a closed surface as points with normals, no two neighbours farther apart than step; every point has the name of its place (inside and outside are only right for the whole surface, so it is never cut in pieces)"""
    def __init__(s,parts,step=.005):
        P,N,T=[],[],[]
        for v,q,tag in parts:
            q=np.asarray(q); t=np.concatenate([q[:,:3],q[q[:,3]>=0][:,[0,2,3]]]) if q.shape[1]==4 else q; nr=normals(v,np.concatenate([t,np.full((len(t),1),-1)],1)); tag=np.broadcast_to(np.asarray(tag,object),len(v)); c=v[t]; k=np.clip(np.ceil(np.linalg.norm(c-np.roll(c,1,1),axis=2).max(1)/step),1,60).astype(int); u=np.unique(t); P.append(v[u]); N.append(nr[u]); T.append(tag[u])
            for n in np.unique(k[k>1]): i,j=np.meshgrid(np.arange(n+1),np.arange(n+1),indexing='ij'); o=i+j<=n; w=np.stack([i[o],j[o],n-i[o]-j[o]],1)/n; f=t[k==n]; P.append(np.einsum('kc,fcd->fkd',w,v[f]).reshape(-1,3)); N.append(np.einsum('kc,fcd->fkd',w,nr[f]).reshape(-1,3)); T.append(tag[f[:,w.argmax(1)]].ravel())
        P,N,T=map(np.concatenate,(P,N,T)); N=N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-9); g=np.floor(P/(step*.7)).astype(np.int64)+4000; a=abs(N).argmax(1); i=np.unique(((g[:,0]*8000+g[:,1])*8000+g[:,2])*6+a*2+(N[np.arange(len(N)),a]>0),return_index=True)[1]          # long thin triangles give far too many: one point per small cell and side is enough
        s.p,s.n,s.tag=P[i],N[i],T[i]; s.t=cKDTree(s.p); s.lo,s.hi=s.p.min(0),s.p.max(0)
    def gap(s,p):
        """signed distance of points (negative inside) and the nearest point of the surface; farther than FAR is not looked for"""
        o=np.full(len(p),FAR); j=np.full(len(p),-1); k=np.nonzero(((p>s.lo-FAR)&(p<s.hi+FAR)).all(1))[0]
        if len(k): d,i=s.t.query(p[k],distance_upper_bound=FAR); m=np.isfinite(d); k,d,i=k[m],d[m],i[m]; h=((p[k]-s.p[i])*s.n[i]).sum(1); o[k]=np.where(h<-.5*d,-d,d); j[k]=i          # really inside: the nearest skin is straight above it. At a sharp edge or where two parts run into each other the side is not to be trusted
        return o,j
def touch(a,b):
    """two bodies, looked at from both sides -> (place on a, place on b): (millimetres, where)"""
    o={}
    for x,y,turn in ((a,b,False),(b,a,True)):
        g,j=y.gap(x.p); k=np.nonzero(j>=0)[0]
        if not len(k): continue
        ta,tb=x.tag[k],y.tag[j[k]]; key=np.array([(t+'|'+u) if not turn else (u+'|'+t) for t,u in zip(ta,tb)],object)
        for n in set(key): m=k[key==n]; i=m[g[m].argmin()]; n=tuple(n.split('|')); o[n]=min(o.get(n,(1e9,)),(g[i]*1000,tuple(x.p[i].round(3).tolist())))
    return o
def figure(r,step=.005):
    """name -> Body"""
    A={}; add=lambda k,x,q,t:A.setdefault(k,[]).append((x,q,t))
    for g,n,i,v,q,w in SR.model():
        x=r.skin(v,w); S=n[-1]; pick=lambda *a:np.select([c for c,_ in a[:-1]],[np.full(len(v),t,object) for _,t in a[:-1]],a[-1])
        if n in('hair','mass'): add('hair',x,q,'hair')
        elif g in('Head','Eyes'): add('head',x,q,pick((W(w,['head'])<.9,'neck'),'head'))
        elif n[:4]=='hand': add(S+' arm',x,q,pick((W(w,[f+str(j)+'.'+S for f in FIN for j in(1,2,3)]+['hand.'+S])>.5,S+' hand'),S+' forearm'))
        elif n[:5]=='watch': add('L arm',x,q,'watch')
        elif n[:5]=='rolls': add(S+' rolls',x,q,S+' rolls')
        elif g in('ShoeL','LiftL','ShoeR'): k='R shoe' if g=='ShoeR' else 'L shoe'; add(k,x,q,k)
        elif n in('hood','trousers'): k='legs' if n=='trousers' else n; add(k,x,q,k)
        elif n in('hoodie','pocket'): add('hoodie',x,q,pick(*[(W(w,[b+'.'+S for b in('lowerarm','lowtwist','wrist','hand','elbow','uptwist','upperarm','deltoid')])>.35,S+' sleeve') for S in 'LR'],'trunk'))
    return {k:Body(v,step) for k,v in A.items()}
PARTS={'floor':lambda m,n:(n[:,2]>.5)&(m[:,2]<.245)&(m[:,1]<.40),'seat':lambda m,n:(m[:,1]>-.12)&(m[:,1]<.425)&(abs(m[:,0])<.258)&(m[:,2]>.19)&(m[:,2]<.80),'dash':lambda m,n:(m[:,1]<-.16)&(m[:,1]>-.44)&(m[:,2]>.52)&(abs(m[:,0])<.27),'air box':lambda m,n:(m[:,1]>.36)&(m[:,2]>.60),'mirror':lambda m,n:(abs(m[:,0])>.30)&(m[:,1]<-.15)&(m[:,2]>.55)}
_C=[]
def car():
    """everything round the cabin"""
    if not _C:
        import ride_view as RV
        o=[]
        for n,v,t,c in RV.car(wheels=False): m=v[t].mean(1); o.append((v,t[(abs(m[:,0])<.47)&(m[:,1]>-.62)&(m[:,1]<1.2)&(m[:,2]<1.05)],'bodywork'))
        K=Body(o); K.tag=np.select([f(K.p,K.n) for f in PARTS.values()],[np.full(len(K.p),k,object) for k in PARTS],'bodywork').astype(object); _C.append(K)
    return _C[0]
def wheel(r,c):
    import ride_view as RV
    d=np.load(RV.OUT+'steer.npz'); B=Body([(((d['v']*(c['rim']/SR.STD['rim'])@SR.M.T)@r.W.T+r.hub)@SR.M,d['t'],'rim')],.004); q=(B.p@SR.M.T-r.hub)@r.W; B.tag=np.where(np.hypot(q[:,0],q[:,1])<c['rim']-c['tube']-.002,'spokes','rim').astype(object); return B          # named by the place of each point: a spoke has corners at its ends only, by the corners its outer half would pass for rim
PAIRS=[(S+k,b) for S,O in('LR','RL') for k in(' arm',' rolls') for b in('head','hair','hood','hoodie','legs','wheel','car',O+' arm')]+[('hair','hood'),('head','hood'),('hair','car'),('hood','car'),('hoodie','car'),('hoodie','wheel'),('legs','wheel'),('legs','car'),('L shoe','car'),('R shoe','car'),('L shoe','R shoe')]
MADE={(S+a,S+b) for S in 'LR' for a in(' rolls',' forearm',' hand') for b in(' sleeve',' rolls')}|{('neck','hood')}|{(S+' hand','rim') for S in 'LR'}|{('watch','L sleeve')}          # lies inside each other by design; the hands on the rim: see grip
def poses(name,steps):
    """(what it is, steer, rig) over the clip and the steering; in a drift the body leans further than the wheel turns"""
    c=SR.CAR
    if name=='fade':
        for on in (True,False):
            for a in (0,2.1,4.2):
                for k in range(9): yield f"{'to' if on else 'from'} cheer {k/30:.2f}s",0,SR.fade(k/30,('drive',a,90) if on else ('cheer',a,42),('cheer',0.,42) if on else ('drive',a,90),cheer=on)
        return
    if name=='hit':
        for j in range(steps):
            for st in (-1,0,1):
                for wob in (-9,9):
                    for ik in (.5,0): yield f'phase {2*math.pi*j/steps:.2f} shaken {wob:+d} hands {ik:.1f}',st,SR.seated('drive',2*math.pi*j/steps,c,steer=st,ik=ik,wob=wob)
        return
    for j in range(steps):
        t=2*math.pi*j/steps
        for st in (-1.15,-1,-.5,0,.5,1,1.15): yield f'phase {t:.2f}',st,SR.seated(name,t,c,steer=st,wheel=-max(-1,min(1,st))*c['turn'],ik=0 if name=='cheer' else 1)
def check(name,steps=6,pairs=PAIRS,verbose=True,show=30):
    worst={}; lim={}; K=car()
    for tag,st,r in poses(name,steps):
        A={**figure(r),'wheel':wheel(r,SR.CAR),'car':K}
        for a,b in pairs:
            for k,(g,p) in touch(A[a],A[b]).items():
                if k not in MADE and (k not in worst or g<worst[k][0]): worst[k]=(g,tag,st,p)
        for S in ('.L','.R'):
            i=r.info[S]
            for k,x in (('reach',i['reach']),('bend asked',i['asked']),('twist',abs(i['twist'])),('least angle of the elbow',-i['elbow']),('hand off its place mm',r.err*1000)):
                if k not in lim or x>lim[k][0]: lim[k]=(x,tag,st,S)
    if verbose:
        print('----',name)
        for (a,b),w in sorted(worst.items(),key=lambda x:x[1][0]):
            if w[0]<show: print('%-24s %+6.1f mm  %s steer %s at %s'%(a+' - '+b,*w))
        for k,w in lim.items(): print('%-26s %.2f  %s steer %s %s'%(k,abs(w[0]),*w[1:]))
    return worst,lim
# ---------------------------------------------------------------- the rim in the closed hands
def torus(p,c,wt):
    """distance of points (kart, car axes) to the tube of the rim, angle round the tube (0 = outwards from the hub, 90 = to the driver, 180 = to the hub, -90 = ahead)"""
    q=(p@SR.M.T-SR.A_(*c['wheel']))@SR.AA(c['tilt'],SR.ID[0])@SR.AA(wt,SR.ID[2]); R=np.hypot(q[:,0],q[:,1])-c['rim']; return np.hypot(R,q[:,2])-c['tube'],np.degrees(np.arctan2(-q[:,2],R))
def grip(steers=(-1,-.5,0,.5,1),t=0.,verbose=True,c=None):
    """per hand and finger: closest place to the rim (0 = touches, below: pressed in), and which part of the tube is covered by skin that lies on it"""
    c=c or SR.CAR; out={}
    for st in steers:
        r=SR.seated('drive',t,c,steer=st)
        for g,n,i,v,q,w in SR.model():
            if n[:4]!='hand': continue
            S=n[-1]; keep=W(w,[f+str(j)+'.'+S for f in FIN for j in(1,2,3)]+['hand.'+S])>.5; x=r.skin(v,w); own=w[:,[PO.BL.index(b+'.'+S) for b in ['hand']+[f+str(j) for f in FIN for j in(1,2,3)]]].argmax(1); d,a=torus(x,c,-st*c['turn']); p=Body([(x,q[np.where(q>=0,keep[q],True).all(1)],'')],.0025).p; dp,ap=torus(p,c,-st*c['turn']); row={}
            for k,f in enumerate(('palm',)+FIN): m=((own==0) if k==0 else (own>=3*k-2)&(own<=3*k))&keep; row[f]=d[m].min()*1000; row[f+' links']=[round(d[own==3*k-2+j].min()*1000,1) for j in range(3)] if k else []
            row['covered']=len(np.unique((ap[dp<.0025]//10).astype(int)))*10; out[st,S]=row
            if verbose: print('steer %+.1f %s'%(st,S),'  '.join('%s %+.1f'%(f,row[f])+(' (%s)'%'/'.join('%+.1f'%x for x in row[f+' links']) if row[f+' links'] else '') for f in ('palm',)+FIN),' skin on %d of 360 degrees of the tube'%row['covered'])
    return out
def seat(c=None,t=0.,steers=(0,1)):
    """shoes, legs and back: where they are in the kart and what they touch"""
    c=c or SR.CAR; o={}
    for st in steers:
        r=SR.seated('drive',t,c,steer=st); A={**figure(r),'wheel':wheel(r,c),'car':car()}
        for a,b in PAIRS:
            if a[2:]!='arm' or b=='legs':
                for k,(g,p) in touch(A[a],A[b]).items():
                    if k not in MADE and (k not in o or g<o[k][0]): o[k]=(g,st,p)
        if st==0:
            for g,n,i,v,q,w in SR.model():
                if n in('shoeR','liftL','shoeL','trousers','hoodie','hood','hair'): x=r.skin(v,w); print('%-9s x %+.3f %+.3f  y %+.3f %+.3f  z %.3f %.3f'%(n,*[f(x[:,k]) for k in range(3) for f in(np.min,np.max)]))
            for S in 'LR': i=r.info['leg.'+S]; print('leg',S,'reach %.2f knee %.0f'%(i['reach'],i['knee']),'joints hip %s knee %s ankle %s'%tuple((r.world(b+'.'+S)@SR.M).round(3) for b in('upperleg','lowerleg','foot')))
    [print('%-22s %+6.1f mm  steer %s at %s'%(a+' - '+b,*w)) for (a,b),w in sorted(o.items(),key=lambda x:x[1][0])]
if __name__=='__main__':
    n=[a for a in sys.argv[1:] if not a.isdigit()] or ['drive','cheer','fade','hit','grip','seat']; k=[int(a) for a in sys.argv[1:] if a.isdigit()]; SR.model()
    for a in n: grip() if a=='grip' else seat() if a=='seat' else check(a,k[0] if k else 6)
