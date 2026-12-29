"""Salem, step 5: joins the parts, removes faces nobody can see, skin weights and expression offsets -> build/model.npz
Groups (one mesh each in the game): Body, Head, Eyes, ShoeL, ShoeR, LiftL. The two shoes and the extra sole stay meshes of their own; the extra sole hangs on the left foot only."""
import numpy as np, os, json, math
from scipy.spatial import cKDTree
from sal_lib import normals
import sal_base as SB, sal_body as BD, sal_rig as RG, sal_hand as SH
from sal_base import B,S,WR
F=np.float32; st=RG.st; R=RG.Rig(); Z,I,arm2w,smooth,one,mirrorw=R.Z,R.I,R.arm2w,R.smooth,R.one,R.mirror; P=[]; ex=lambda n:os.path.exists(B(n))
def flip(q): r=q[:,::-1].copy(); t=q[:,3]<0; r[t]=np.concatenate([q[t][:,[2,1,0]],q[t][:,3:]],1); return r
def cull(v,q,hide):
    """drops the faces whose corners are all hidden; also returns which faces stay"""
    k=~np.where(q>=0,hide[q],True).all(1); q=q[k]; u=np.unique(q[q>=0]); m=np.full(len(v)+1,-1); m[u]=np.arange(len(u)); return u,np.where(q>=0,m[q],-1),k
def add(group,part,v,q,w,uv=None,sh=None,keep=None,c=None): P.append((group,part,np.asarray(v,float),np.asarray(q),uv,w,sh or {},keep,c))
def quad(n): d=np.load(B(f'quad_{n}.npz')); return d['v'].astype(float),d['q']
# ---------------------------------------------------------------- hoodie
tor=lambda P_:BD.hoodie(P_.astype(F)/F(S),False)*F(S); slv=lambda q:BD.sleeve(q.astype(F)/F(S))*F(S)
def web(w,v):
    """cloth under the arm. A corner that hangs half on the body and half on the arm would be pinched when the arm goes up: it takes the bone that turns half as far. The side of the body below follows it a little, so that the sleeve runs down to the waist (Details/Celebrate.png)"""
    d=SB.SH[2]-v[:,2]; k0=np.interp(d,[.085,.125,.150,.175,.205,.240,.280,.330],[1,.92,.66,.45,.28,.155,.06,0])*(1-st(.045,.150,np.abs(v[:,1]+.008)))
    for n,sd in (('.L',1),('.R',-1)):
        T=[I['chest'],I['spine']]; U=[I[b+n] for b in ('upperarm','uptwist','elbow')]; c,u=w[:,T].sum(1),w[:,U].sum(1); m=np.minimum(c,u); w[:,T]*=(1-m/np.maximum(c,1e-9))[:,None]; w[:,U]*=(1-m/np.maximum(u,1e-9))[:,None]; D_=I['deltoid'+n]; w[:,D_]+=2*m
        k=k0*st(.100,.205,v[:,0]*sd); c=w[:,T].sum(1); w[:,T]*=(1-k)[:,None]; w[:,D_]+=c*k
    return w
def cuff(w,v):
    """the cuff sits on the shoe: its lower edge follows the foot, so that it stays closed when the leg above it leans"""
    z=np.where(v[:,0]>0,BD.lower(v[:,2]/S)*S,v[:,2]); k=.80*(1-st(.205,.285,z))
    for n,m in (('.L',v[:,0]>0),('.R',v[:,0]<=0)): a=k*m*w[:,I['lowerleg'+n]]; w[:,I['lowerleg'+n]]-=a; w[:,I['foot'+n]]+=a
    return w
v,q=quad('hoodie'); w=smooth(web(R.top(v,tor,slv,tor),v),q,7); k=np.exp(-(np.linalg.norm((np.column_stack([np.abs(v[:,0]),v[:,1],v[:,2]])-[.235,0,1.010])/[.075,.120,.085],axis=1)**2))[:,None]; w=w*(1-k)+smooth(w,q,14)*k; vs,ws=v,w      # softest where the cloth bends most
p=v/S; a=np.abs(p); aq=SB.armspace(np.column_stack([np.abs(v[:,0]),v[:,1],v[:,2]]).astype(F),1)/S
hide=(p[:,2]<BD.CREASE+BD.sag(p[:,1])+.6)&(np.hypot(p[:,0]/90,(p[:,1]+8)/66)<.985)|((aq[:,0]>38)&(np.hypot(aq[:,1],aq[:,2])<40)&(tor(v.astype(F)).astype(float)>.007)&((aq[:,2]>-8)|(aq[:,0]>64)))|((np.hypot(p[:,0]/45.5,p[:,1]/47.5)<1)&(p[:,2]>344)); u,q,_=cull(v,q,hide); add('Body','hoodie',v[u],q,w[u])
tr=cKDTree(vs)
def near(v,k=6): d,j=tr.query(v,k=k); m=1/np.maximum(d,1e-4); m/=m.sum(1,keepdims=True); return (ws[j]*m[...,None]).sum(1)      # bands, pocket and hood move with the cloth they are sewn to
D=np.load(B('body.npz')); h=D['hood_v']; t=np.clip((h[:,2]/S-352)/45,0,1); wh=near(np.column_stack([h[:,0]*.92,h[:,1]*.92,np.minimum(h[:,2],1.150)])); wh*=(1-.22*t)[:,None]; wh[:,I['neck']]+=.22*t; add('Body','hood',h,D['hood_q'],smooth(wh,D['hood_q'],8))
v=D['hem_v']; add('Body','hem',v,D['hem_q'],smooth(near(np.maximum(v,[-9,-9,.742])),D['hem_q'],3)); v=D['pocket_v']; add('Body','pocket',v,D['pocket_q'],smooth(near(v),D['pocket_q'],2))
rv,rq=D['rolls_v'],D['rolls_q']; rw=Z(rv); R.along(rw,rv[:,0],'.L',np.ones(len(rv)))
for s in (1,-1): add('Body','rolls'+'LR'[s<0],arm2w(rv,s),rq if s>0 else flip(rq),rw if s>0 else mirrorw(rw))
v,q=quad('trousers'); w=smooth(cuff(R.legs(v),v),q,4); hide=v[:,2]/S>BD.CREASE+BD.sag(v[:,1]/S)-6.5; u,q,_=cull(v,q,hide); add('Body','trousers',v[u],q,w[u])
# ---------------------------------------------------------------- forearms with hands, watch on his left wrist
if ex('hand.npz'):
    D=np.load(B('hand.npz')); v=D['v'].astype(float)+[WR,0,0]; q=D['q']; w=smooth(R.skin_arm(v),q,1); hide=v[:,0]<.222; u,q,_=cull(v,q,hide); v,w=v[u],w[u]
    c_=np.array([v[[k for k in r if k>=0]].mean(0) for r in q])-[WR,0,0]; nz=normals(v,q)[:,2]; nz=np.array([nz[[k for k in r if k>=0]].mean() for r in q]); w16=SH.weights(c_); fid=np.stack([w16[:,0]]+[w16[:,1+3*j:4+3*j].sum(1) for j in range(5)]).argmax(0); LN_=SH.gaps()[0]; HREG=np.where(nz>-.12,0,1)      # pieces for the unwrapping: back and palm of the hand, back and front of every finger
    for j in range(5): m_=fid==j+1; HREG[m_]=2+2*j+(np.abs(SH.ring_of(c_[m_],LN_[j])[2])>90)
    for s in (1,-1): add('Body','hand'+'LR'[s<0],arm2w(v,s),q if s>0 else flip(q),w if s>0 else mirrorw(w))
if ex('watch.npz'):
    D=np.load(B('watch.npz'))
    for n in ('band','dial'):
        v=D[n+'_v'].astype(float); w=Z(v); R.along(w,np.full(len(v),float(D['band_v'][:,0].mean())),'.L',np.ones(len(v))); add('Body','watch_'+n,arm2w(v,1),D[n+'_q'],w,c=D[n+'_c'])
# ---------------------------------------------------------------- shoes: stiff, one mesh each; the extra sole is a third mesh on the left foot
if ex('shoes.npz'):
    D=np.load(B('shoes.npz'))
    for n,g,b in (('shoeL','ShoeL','foot.L'),('shoeR','ShoeR','foot.R'),('liftL','LiftL','foot.L')): v=D[n+'_v'].astype(float); add(g,n,v,D[n+'_q'],one(b)(v),D[n+'_uv'] if n+'_uv' in D else None)
# ---------------------------------------------------------------- head
import sal_head as HD
v,q=quad('head'); w=smooth(R.head(v),q,2); u,q,k=cull(v,q,v[:,2]<1.085); add('Head','head',v[u],q,w[u],None,{n:x[u] for n,x in HD.expr(v).items()},k)
D=np.load(B('hair.npz')); v=D['v'].astype(float); add('Head','hair',v,D['q'],one('head')(v)); v=D['mass_v'].astype(float); add('Head','mass',v,D['mass_q'],one('head')(v))
D=np.load(B('face.npz')); KEYS=('Blink','Happy','Smile','Open','BrowUp')
for n in map(str,D['names']): v=D[n+'_v'].astype(float); add('Eyes' if n[:3]=='eye' else 'Head',n,v,D[n+'_q'],one('head')(v),D[n+'_uv'],{k:D[f'{n}_{k}'] for k in KEYS if f'{n}_{k}' in D})
out={}; names=[]
for i,(g,n,v,q,uv,w,sh,keep,c) in enumerate(P):
    a=v[q[:,1]]-v[q[:,0]]; b=v[q[:,2]]-v[q[:,0]]; nr=np.cross(a,b); turned=False      # every part winds outwards
    if n[:4] in('lash','brow','mout','gape'): bad=False                                   # closed little shells, sal_face.py winds them
    elif g=='Eyes' or n[:4]=='pock': bad=nr[:,1].sum()>0
    else:
        c0=v[q[:,:3]].mean(1); ctr=v.mean(0)
        if n[:5]=='rolls': d=R.arm2w(np.array([[0,0,0],[1.,0,0]]),1 if n[-1]=='L' else -1); t_=(c0-d[0])@(d[1]-d[0]); rad=c0-d[0]-t_[:,None]*(d[1]-d[0])
        elif n in('hem','hood','watch_band'): rad=(c0-ctr)*([1,1,0] if n!='watch_band' else 1); 
        else: rad=c0-ctr
        r_=np.linalg.norm(rad,axis=1); far=r_>np.percentile(r_,55) if n in('hem','hood','rollsL','rollsR') else r_>0; bad=np.einsum('ij,ij->i',rad,nr)[far].sum()<0
    if bad: q=flip(q); turned=True
    w=R.top4(w); out.update({f'{i}_v':v,f'{i}_q':q,f'{i}_w':w.astype(F)}); names.append([g,n,sorted(sh)]); out[f'{i}_turned']=turned
    if uv is not None: out[f'{i}_uv']=uv
    if keep is not None: out[f'{i}_keep']=keep
    if c is not None: out[f'{i}_c']=c
    for k_,x in sh.items(): out[f'{i}_s_{k_}']=x
out['hand_reg']=HREG if ex('hand.npz') else np.zeros(1,int); out['names']=json.dumps(names); out['bones']=json.dumps(R.table()); np.savez(B('model.npz'),**out)
# for the baking of the shade the arms are held away from the body: a shade that belongs to the hanging arm would stay behind on hoodie and sleeve when he waves
import sal_pose as PO; PO.setup(json.loads(out['bones'])); p_=PO.Pose()
for S_,s_ in (('.L',1),('.R',-1)): p_.arm(S_,up=(s_,0,-.16),low=(s_,0,-.16),finger=(s_,0,-.16),back=(0,0,1),hand='rest',auto=0)
np.savez(B('aopose.npz'),**{str(i):p_.skin(out[f'{i}_v'],out[f'{i}_w'].astype(float)) for i in range(len(names))})
t=lambda q:int((q[:,3]>=0).sum()+len(q)); T={}
for i,(g,n,_) in enumerate(names): T[g]=T.get(g,0)+t(out[f'{i}_q'])
print('triangles',{n:t(out[f'{i}_q']) for i,(g,n,_) in enumerate(names)},'\ngroups',T,'total',sum(T.values()))
