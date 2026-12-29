"""Salem, step 6: the body atlas (blender -b --python sal_uv.py) -> build/uv.npz, one uv per face corner and part ('<i>_luv').
Hoodie, joggers and hand are cut into islands and unfolded; hood, sleeve rolls, hem band, pocket and watch are straight strips. Both arms use the same texels. Head and shoes bring their own unwrapping."""
import bpy, bmesh, numpy as np, os, json, math, sys
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); sys.dont_write_bytecode=True; B=lambda n:os.path.join(H,'build',n); D=np.load(B('model.npz')); names=json.loads(str(D['names'])); IX={n:i for i,(g,n,_) in enumerate(names)}; N=2048; S=.00327; out={}
ARM=math.radians(45); SH=np.array([.222,.006,1.141]); YT=1500                      # the islands fill the rows below YT
bpy.ops.wm.read_factory_settings(use_empty=True)
def active(o): bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active=o
def corners(q,f=lambda k:k): return np.array([f(k) for r in q.tolist() for k in r if k>=0])
def armframe(p,s): x,y,z=p[:,0]*s-SH[0],p[:,1]-SH[1],p[:,2]-SH[2]; c,k=math.cos(ARM),math.sin(ARM); return np.column_stack([x*c-z*k,y,x*k+z*c])
def regions(n,c,nr):
    """-> region of every face, and -1/+1 on both sides of a cut that runs along the hidden side of a tube (0 elsewhere)"""
    if n=='hoodie':
        r=np.where(c[:,1]<.004-.05*np.clip(c[:,2]-1.15,0,1),0,1); k=np.zeros(len(c),int)
        for i,s in ((2,1),(3,-1)): a=armframe(c,s); m=(a[:,0]>.012)&(np.hypot(a[:,1],a[:,2])<.128)&(c[:,0]*s>.18); r[m]=i; k[m&(a[:,2]<0)]=np.where(a[m&(a[:,2]<0),1]>0,1,-1)
        return r,k,[1.12,1.0,.95,.95]
    if n=='trousers':
        s=np.where(c[:,0]>0,1,0); cap=nr[:,2]<-.80; cap&=c[:,2]<.36; r=np.where(cap,2+s,s); x=np.abs(c[:,0])/S-50; k=np.where((x<0)&(np.abs(c[:,1]/S-4)<30)&(c[:,2]/S<150),np.where(c[:,1]/S>4,1,-1),0); return r,k,[.86,.86,.30,.30]
    if n=='handL':
        return D['hand_reg'].copy(),np.zeros(len(c),int),[1.2,1.1]+[1.15,1.05]*5
obs=[]
for n in ('hoodie','trousers','handL'):
    i=IX[n]; q=D[f'{i}_q']; me=bpy.data.meshes.new(n); me.from_pydata(D[f'{i}_v'].tolist(),[],[[x for x in f if x>=0] for f in q.tolist()]); o=bpy.data.objects.new(n,me); bpy.context.scene.collection.objects.link(o); me.uv_layers.new(name='UVMap'); c=np.array([p.center for p in me.polygons]); nr=np.array([p.normal[:] for p in me.polygons]); r,k,dens=regions(n,c,nr)
    bm=bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
    for _ in range(6):                                                                     # smooth the borders of the regions: a face follows the majority round it
        new=r.copy()
        for f in bm.faces:
            nb=[g.index for e in f.edges for g in e.link_faces if g is not f]; v=[r[x] for x in nb]; b=max(set(v),key=v.count) if v else r[f.index]
            if v.count(b)>=3 and b!=r[f.index]: new[f.index]=b
        r=new
    for e in bm.edges:
        f=[g.index for g in e.link_faces]; e.seam=bool(len(f)==2 and (r[f[0]]!=r[f[1]] or k[f[0]]*k[f[1]]<0))
    bm.to_mesh(me); bm.free(); active(o); bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.unwrap(method='MINIMUM_STRETCH',iterations=60,margin=0) if n!='x' else 0; bpy.ops.object.mode_set(mode='OBJECT'); me=o.data; uv=np.empty(len(me.loops)*2); me.uv_layers[0].data.foreach_get('uv',uv); uv=uv.reshape(-1,2)
    for j in range(r.max()+1):
        A=a=0; lo=[]
        for p in me.polygons:
            if r[p.index]==j: x=uv[list(p.loop_indices)]; A+=p.area; a+=.5*abs(np.dot(x[:,0],np.roll(x[:,1],1))-np.dot(x[:,1],np.roll(x[:,0],1))); lo+=list(p.loop_indices)
        if lo: uv[lo]=uv[lo]*math.sqrt(A/max(a,1e-9))*dens[j]+[3*j,0]; print(n,'region',j,'faces',int((r==j).sum()),'area',round(A,3))
    uv[:,1]*=2048/YT; me.uv_layers[0].data.foreach_set('uv',uv.astype(np.float32).ravel()); obs.append((n,o))                  # the pack square stands for 2048 x YT texels
bpy.ops.object.select_all(action='DESELECT'); [o.select_set(True) for _,o in obs]; bpy.context.view_layer.objects.active=obs[0][1]; bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='SELECT'); bpy.ops.uv.pack_islands(rotate=False,scale=True,margin_method='FRACTION',margin=.004,shape_method='CONCAVE'); bpy.ops.object.mode_set(mode='OBJECT')
for n,o in obs: me=o.data; uv=np.empty(len(me.loops)*2); me.uv_layers[0].data.foreach_get('uv',uv); uv=uv.reshape(-1,2)*[1,YT/N]; A=sum(p.area for p in me.polygons); a=sum(.5*abs(np.dot(x[:,0],np.roll(x[:,1],1))-np.dot(x[:,1],np.roll(x[:,0],1))) for x in (uv[list(p.loop_indices)] for p in me.polygons)); out[f'{IX[n]}_luv']=uv.astype(np.float32); print(n,uv.min(0).round(3),uv.max(0).round(3),'texels/m',round(math.sqrt(a/A)*N))
# the right hand is the left one mirrored: every vertex keeps its number, only the faces wind the other way
def shared(a,b):
    qa,qb=D[f'{IX[a]}_q'],D[f'{IX[b]}_q']; ua=out[f'{IX[a]}_luv']; L=[]; p=0; key={}
    for r in qa.tolist():
        r=[x for x in r if x>=0]; key[frozenset(r)]=dict(zip(r,ua[p:p+len(r)])); p+=len(r)
    out[f'{IX[b]}_luv']=np.array([key[frozenset(x for x in r if x>=0)][k] for r in qb.tolist() for k in r if k>=0],np.float32)
shared('handL','handR')
def strip(n,cols,rect,close,squeeze=None):
    """grid of rows with cols points each: u along the row, v by the length across"""
    i=IX[n]; q=D[f'{i}_q']; v=D[f'{i}_v'].reshape(-1,cols,3); h=np.concatenate([[0],np.cumsum(np.linalg.norm(np.diff(v,axis=0),axis=2).mean(1))]); h/=h[-1]
    if squeeze is not None: d=np.diff(h)*squeeze; h=np.concatenate([[0],np.cumsum(d)]); h/=h[-1]
    m=cols if close else cols-1; x0,y0,x1,y1=rect; L=[]
    for r in q.tolist():
        r=np.array([k for k in r if k>=0]); j=r%cols; j=np.where((j==0)&(j.max()>cols//2),cols,j) if close else j; L.append(np.stack([(x0+(x1-x0)*j/m)/N,(y0+(y1-y0)*h[r//cols])/N],1))
    out[f'{i}_luv']=np.concatenate(L).astype(np.float32); out[n+'_h']=h; out[n+'_rect']=np.array(rect)
D2=np.load(B('body.npz')); nh,mh=D2['hood_n']; sq=np.ones(mh-1); sq[0]=.4; sq[-5:]=.45,.45,.45,.3,.2; strip('hood',nh,(5,1507,1325,1846),1,sq)
nr_,mr=D2['rolls_n']; sq=np.ones(mr-1); sq[-3:]=.35; strip('rollsL',nr_,(1335,1507,2043,1846),1,sq); strip('rollsR',nr_,(1335,1507,2043,1846),1,sq); strip('hem',D2['hem_n'][0],(5,1855,1325,1945),1); strip('pocket',D2['pocket_n'][0],(1335,1855,1795,2043),0)
if 'watch_band' in IX:
    i=IX['watch_band']; q=D[f'{i}_q']; m=len(D[f'{i}_v'])//24; L=[]
    for r in q.tolist(): r=np.array([k for k in r if k>=0]); a,b=r%24,r//24; a=np.where((a==0)&(a.max()>12),24,a); b=np.where((b==0)&(b.max()>m//2),m,b); L.append(np.stack([(5+700*a/24)/N,(1955+80*b/m)/N],1))
    out[f'{i}_luv']=np.concatenate(L).astype(np.float32); i=IX['watch_dial']; q=D[f'{i}_q']; v=D[f'{i}_v']; nv=len(v); R=(nv-2)//24; ring=v[:R*24].reshape(R,24,3); top=v[nv-1]; pts=np.concatenate([ring.mean(1),[top]]); w=[0]; w+=list(np.cumsum([np.linalg.norm(ring[R-1]-top,axis=1).mean()]+[np.linalg.norm(ring[k]-ring[k+1],axis=1).mean() for k in range(R-2,-1,-1)])); w=np.array(w)/w[-1]; rad=np.zeros(nv); an=np.zeros(nv)
    for k in range(R): rad[k*24:(k+1)*24]=w[R-k]; an[k*24:(k+1)*24]=np.arange(24)*2*np.pi/24
    rad[nv-2]=0; rad[nv-1]=0; P=np.column_stack([1925+92*rad*np.cos(an),1949+92*rad*np.sin(an)]); P[nv-2]=[1925+95,1949+92]; out[f'{i}_luv']=np.concatenate([(P[[k for k in r if k>=0]] if nv-2 not in r else np.repeat(P[nv-2:nv-1],sum(k>=0 for k in r),0))/N for r in q.tolist()]).astype(np.float32)      # the back of the case is never seen: one texel
# parts with an unwrapping of their own
U=np.load(B('uv_head.npz')); i=IX['head']; keep=D[f'{i}_keep']; q0=np.load(B('quad_head.npz'))['q']; cnt=(q0>=0).sum(1); off=np.concatenate([[0],np.cumsum(cnt)])
def own(n,uv,q0,keep=None):
    """uv given per corner of the original faces q0; the model may have dropped or turned faces"""
    i=IX[n]; c=(q0>=0).sum(1); o=np.concatenate([[0],np.cumsum(c)]); F=[uv[o[f]:o[f+1]] for f in range(len(q0)) if keep is None or keep[f]]
    if bool(D[f'{i}_turned']): F=[f[::-1] for f in F]
    out[f'{i}_luv']=np.concatenate(F).astype(np.float32); assert len(out[f'{i}_luv'])==(D[f'{i}_q']>=0).sum(),n
own('head',U['head'],q0,keep); h=np.load(B('hair.npz')); own('hair',U['hair'],h['q']); own('mass',U['mass'],h['mass_q'])
TI=dict(brow=(6,1712,100,138),gape=(112,1712,134,138),mouth=(6,1862,240,176),lash=(2004,1170,32,32))
for n,i in IX.items():
    t=n.rstrip('LR')
    if t in TI or t=='eye':
        q=D[f'{i}_q']; uv=np.concatenate([D[f'{i}_uv'][[k for k in r if k>=0]] for r in q.tolist()]); out[f'{i}_luv']=(uv if t=='eye' else (np.array(TI[t][:2])+uv*np.array(TI[t][2:]))/N).astype(np.float32)
s=np.load(B('shoes.npz'))
for n in ('shoeL','shoeR','liftL'): own(n,s[n+'_uv'],s[n+'_q'])
np.savez(B('uv.npz'),**out); print('UV saved',[n for n in IX if f'{IX[n]}_luv' not in out])
