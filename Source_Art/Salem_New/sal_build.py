"""Salem, step 8: final meshes, skeleton, expressions, the depth of the lift and the clips -> out/Salem.blend + the FBX. export.sh runs both halves:
  py -3.12 sal_build.py                       reads the model, poses every clip with sal_pose / sal_clips (what the pictures beside the drawings show) and builds the left shoe again for the thinnest and the thickest lift -> out/bake.npz
  blender -b --python sal_build.py -- x.fbx   puts all of that into Blender. Two halves, because the pose code needs scipy, which Blender's Python does not have.
In the pose code a scale belongs to one bone only; in Blender, FBX and Unity the children inherit it. bake() therefore takes it out of the children again (neck, head, shoulders): the arms do not swim with the breath and every vertex is where sal_pose.skin puts it."""
import numpy as np, os, json, math, sys
H=os.path.dirname(os.path.abspath(__file__)); O=lambda n:os.path.join(H,'out',n); sys.path.insert(0,H); sys.dont_write_bytecode=True
GROUPS=('Body','Head','Eyes','ShoeL','ShoeR','LiftL'); SHAPES=('Blink','Happy','Smile','Open','BrowUp'); DEPTH=dict(LiftThin=.03,LiftThick=.15); TOL=.0004      # TOL: between two keys no point may be further than this from the pose (metres)
MATS=dict(Body='Body',Head='Head',Eyes='Eyes',ShoeL='Shoes',ShoeR='Shoes',LiftL='Shoes')
try: import bpy
except ImportError: bpy=None
# ================================================================ first half: numpy
def cut(v,q,uv):
    """a quad whose halves fold over each other is cut along its better diagonal: Blender, the engine and the software pictures then all show the same two triangles; corners on top of each other (where a lash runs to a point) count as one -> faces, uv per corner"""
    c=(q>=0).sum(1); s=np.cumsum(c)-c; p=v[q]; t=lambda a,b,d:np.cross(p[:,b]-p[:,a],p[:,d]-p[:,a]); co=lambda a,b:(a*b).sum(1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1e-20); A,B=co(t(0,1,2),t(0,2,3)),co(t(1,2,3),t(1,3,0)); bad=(c==4)&(np.minimum(A,B)<.1); Q=[];U=[]
    for f,n,a,b,o in zip(q,c,s,bad,A>=B):
        for k in ([[0,1,2],[0,2,3]] if o else [[1,2,3],[1,3,0]]) if b else [list(range(n))]:
            k=[x for j,x in enumerate(k) if np.abs(v[f[x]]-v[f[k[j-1]]]).max()>1e-6]
            if len(k)>2: Q.append(f[k].tolist()+[-1]*(4-len(k))); U.append(uv[a+np.array(k)])
    return np.array(Q),np.concatenate(U),int(bad.sum())
def islands(f,l):
    """number of the piece of the texture that every face lies on (corners that share vertex and uv hang together)"""
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    c=f>=0; n=c.sum(1); a=np.cumsum(n)-n; u,i=np.unique(np.column_stack([f[c],np.round(l*16384)]).astype(int),axis=0,return_inverse=True); i=i.ravel(); return connected_components(coo_matrix((np.ones(len(i)),(np.repeat(i[a],n),i)),shape=(len(u),)*2),directed=False)[1][i[a]]
def directed(n,v):
    """a vertex without a normal takes the normals of the others at the same place, or of the nearest one"""
    from scipy.spatial import cKDTree
    l=np.linalg.norm(n,axis=1); g=np.flatnonzero(l>1e-9); t=cKDTree(v[g]); n=n/np.maximum(l,1e-9)[:,None]
    for i in np.flatnonzero(l<=1e-9): m=n[g[t.query_ball_point(v[i],1e-5)]].sum(0); n[i]=m if np.linalg.norm(m)>.1 else n[g[t.query(v[i])[1]]]
    return n
def meshes(D,out):
    import sal_base as SB
    from sal_lib import normals
    UV=np.load(SB.B('uv.npz')); shoe=np.load(SB.B('shoes.npz')); names=json.loads(str(D['names']))
    for g in GROUPS:
        V,W,N,F,L,P=[],[],[],[],[],[]; S={k:[] for k in SHAPES}; o=nc=0
        for i,(gg,n,sh) in enumerate(names):
            if gg!=g: continue
            v=D[f'{i}_v'].astype(float); q=D[f'{i}_q'].astype(int); w=D[f'{i}_w'].astype(float); w=np.where(w<.001,0,w); f,l,c=cut(v,q,UV[f'{i}_luv']); nc+=c; assert (w>0).sum(1).max()<=4,n
            # normals as in the software pictures (big faces count more: flat walls stay flat, the rounding stays in the narrow rows at the edges); the shoes bring their own, whose cushions melt into the wall; the inside of the mouth is only a thread while it is closed, so its direction is taken from the open mouth
            N.append(directed(shoe[n+'_n'] if n+'_n' in shoe else normals(D[f'{i}_s_Open'] if n=='gape' else v,q),v)); assert len(N[-1])==len(v),n
            V.append(v); W.append(w/w.sum(1,keepdims=True)); F.append(np.where(f>=0,f+o,-1)); L.append(l); P+=[i]*len(v); o+=len(v)
            for k in SHAPES: S[k].append(D[f'{i}_s_{k}'] if k in sh else v)
        V,W,N,F,L=map(np.concatenate,(V,W,N,F,L)); out.update({g+'_v':V,g+'_w':W,g+'_n':N/np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-9),g+'_f':F,g+'_uv':L.astype(np.float32),g+'_part':np.array(P),g+'_isl':islands(F,L)}); assert len(L)==(F>=0).sum(),g
        for k in SHAPES:
            t=np.concatenate(S[k])
            if np.abs(t-V).max()>1e-5: out[f'{g}_s_{k}']=t
        print(f'{g:6s} {len(V):6d} vertices {int((F[:,3]>=0).sum()+len(F)):6d} triangles, {nc} folded quads cut, shapes {[k for k in SHAPES if f"{g}_s_{k}" in out]}')
def lift(D,out):
    """the left shoe and its extra sole as sal_shoe.py builds them for another depth, measured from an ankle that has moved by (depth - LIFT) * k: LIFT and the shape keys change nothing but heights"""
    import sal_base as SB, sal_shoe as SS, sal_rig as RG
    L0=SB.LIFT; k=RG.Rig().lifta/L0; names=[n for _,n,_ in json.loads(str(D['names']))]
    def at(d,sole):
        SB.LIFT=d; P=[p for p in SS.shoe(True) if (p['n']=='lift')==sole]; SB.LIFT=L0; o=np.cumsum([0]+[len(p['w']) for p in P]); v=np.concatenate([SB.place(p['w'],1) for p in P]); q=np.concatenate([np.where(p['q']>=0,p['q']+a,-1) for p,a in zip(P,o)]); return SS.tidy(v,v,q,np.zeros((int((q>=0).sum()),2)))[0]
    for g,n in (('ShoeL','shoeL'),('LiftL','liftL')):
        v0=D[f'{names.index(n)}_v'].astype(float); v=at(L0,n=='liftL'); assert v.shape==v0.shape and np.abs(v-v0).max()<1e-6,'build/model.npz and sal_shoe.py do not belong together: run sal_shoe.py and body.sh first'
        for s,d in DEPTH.items(): t=at(d,n=='liftL'); assert t.shape==v0.shape and np.abs(t-v0)[:,:2].max()<1e-6,n; out[f'{g}_s_{s}']=v0+(t-v)*[0,0,1]-[0,0,(d-L0)*k]; print(f'{g} {s}: heights change by {1000*(out[f"{g}_s_{s}"]-v0)[:,2].min():.1f} .. {1000*(out[f"{g}_s_{s}"]-v0)[:,2].max():.1f} mm against the ankle, which moves {1000*(d-L0)*k:.1f} mm')
    out['lift']=np.array([L0,k])
def clips(D,out,BN):
    import sal_pose as PO, sal_clips as CL
    from scipy.spatial.transform import Rotation as Ro
    BL=list(BN); PO.setup(BN); J={n:i for i,n in enumerate(BL)}; par=[J[BN[n][2]] if BN[n][2] else -1 for n in BL]; assert all(p<i for i,p in enumerate(par)); hd=np.array([BN[n][0] for n in BL],float); off=np.array([hd[i]-(hd[p] if p>=0 else 0) for i,p in enumerate(par)]); I=np.eye(3)
    box=np.zeros((len(BL),8,3)); W=np.concatenate([out[g+'_w'] for g in GROUPS]); V=np.concatenate([out[g+'_v'] for g in GROUPS])                      # what hangs on a bone: the corners of the box round its vertices, seen from its joint
    for j in range(len(BL)):
        m=W[:,j]>.02
        if m.any(): a,b=V[m].min(0),V[m].max(0); box[j]=np.array([[x,y,z] for x in (a[0],b[0]) for y in (a[1],b[1]) for z in (a[2],b[2])])-hd[j]
    def pose(fn,t): p=PO.Pose(); fn(p,t); return np.stack([p.d(n) for n in BL]),np.stack([p.pos(n) for n in BL]),np.array([p.scale.get(n,1.) for n in BL],float)
    def local(R,P,S):
        """space of the model -> against the parent: rotation, move out of the joint, scale (the axes are still those of the model)"""
        q=np.zeros(R.shape[:2]+(4,)); T=np.zeros(P.shape); K=np.ones(S.shape)
        for j,p in enumerate(par):
            Rp,Pp,Sp=(R[:,p],P[:,p],S[:,p]) if p>=0 else (np.tile(I,(len(R),1,1)),0*P[:,0],np.ones(len(R))); q[:,j]=Ro.from_matrix(np.einsum('fba,fbc->fac',Rp,R[:,j])).as_quat()[:,[3,0,1,2]]; T[:,j]=np.einsum('fba,fb->fa',Rp,P[:,j]-Pp)/Sp[:,None]-off[j]; K[:,j]=S[:,j]/Sp
        for f in range(1,len(q)): q[f]*=np.where((q[f]*q[f-1]).sum(1)<0,-1,1)[:,None]
        return q,T,K
    def world(q,T,K):
        R=np.zeros(q.shape[:2]+(3,3)); P=np.zeros(T.shape); S=np.ones(K.shape); r=Ro.from_quat(q.reshape(-1,4)[:,[1,2,3,0]]).as_matrix().reshape(R.shape)
        for j,p in enumerate(par): Rp,Pp,Sp=(R[:,p],P[:,p],S[:,p]) if p>=0 else (I,0,np.ones(len(q))); R[:,j]=Rp@r[:,j]; P[:,j]=Pp+np.einsum('...ab,...b->...a',np.broadcast_to(Rp,R[:,j].shape),off[j]+T[:,j])*Sp[:,None]; S[:,j]=Sp*K[:,j]
        return R,P,S
    pts=lambda R,P,S:np.einsum('fjab,jkb->fjka',R,box)*S[...,None,None]+P[:,:,None]
    between=lambda a,keys,n:np.stack([a[x]+(a[y]-a[x])*((f-x)/max(y-x,1)) for f in range(n+1) for x,y in [(max(k for k in keys if k<=f),min(k for k in keys if k>=f))]])
    foot=lambda R,P:np.column_stack([P[:,J['foot.L']]-hd[J['foot.L']],Ro.from_matrix(R[:,J['foot.L']]).as_quat(canonical=True)[:,[3,0,1,2]]]); table=[]                # where the left foot is, for the .blend, whose foot can be raised
    for name,n,fn,step in CL.CLIPS:
        R,P,S=(np.stack(x) for x in zip(*[pose(fn,2*math.pi*f/n) for f in range(n+1)])); q,T,K=local(R,P,S); full=pts(R,P,S); e0=np.abs(pts(*world(q,T,K))-full).max(); assert e0<1e-9,(name,e0); T[np.abs(T)<1e-9]=0
        for s in range(step,0,-1):                                          # the suggested step between two keys, or a smaller one
            keys=sorted(set(range(0,n+1,s))|{n}); e=np.linalg.norm(pts(*world(*(between(a,keys,n) for a in (q,T,K))))-full,axis=-1).max()
            if e<TOL: break
        out.update({f'clip_{name}_q':q,f'clip_{name}_t':T,f'clip_{name}_k':K,f'clip_{name}_f':np.array(keys),f'clip_{name}_foot':foot(R,P)}); table.append(name); print(f'clip {name:10s} {n:3d} frames {n/30:.2f} s, a key every {s} (asked: {step}), between the keys at most {e*1000:.2f} mm off; ends meet within {np.abs(full[0]-full[-1]).max()*1000:.3f} mm')
    R,P,S=(x[None] for x in pose(PO.tpose,0)); out.update({'clip_TPose_'+k:np.repeat(a,2,0) for k,a in zip(('q','t','k','foot'),(*local(R,P,S),foot(R,P)))},clip_TPose_f=np.array([0,1])); out['clips']=json.dumps(table)
def bake():
    import sal_base as SB
    D=np.load(SB.B('model.npz')); BN=json.loads(str(D['bones'])); out={'bones':json.dumps(BN),'names':str(D['names'])}; os.makedirs(O(''),exist_ok=True); meshes(D,out); lift(D,out); clips(D,out,BN); np.savez(O('bake.npz'),**out); print('BAKED',out['clips'])
if __name__=='__main__' and bpy is None: bake(); sys.exit(0)
# ================================================================ second half: Blender
from mathutils import Euler
from mathutils.bvhtree import BVHTree
FAR=.28; FINE=.45; ONFACE=('lashL','lashR','browL','browR','mouth'); LEFTOUT=('gape',)      # light version: share of the triangles; the thin pieces on the face keep more of theirs; the inside of the closed mouth is not needed in it
def mesh(name,V,F,uv,W,N,mats,BL,arm,face=None):
    """mesh object on the skeleton; F: corners, -1 = triangle; N: normals per vertex; face: number of the material of every face"""
    me=bpy.data.meshes.new(name); me.from_pydata(V.tolist(),[],[[x for x in f if x>=0] for f in F.tolist()]); assert len(me.polygons)==len(F) and len(me.loops)==len(uv),name; me.polygons.foreach_set('use_smooth',[True]*len(F)); ob=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(ob)
    me.uv_layers.new(name='UVMap').data.foreach_set('uv',np.asarray(uv,np.float32).ravel()); [me.materials.append(m) for m in mats]; me.polygons.foreach_set('material_index',face) if face is not None else 0
    if N is not None: me.normals_split_custom_set_from_vertices(N.tolist())
    weigh(ob,W,BL); ob.parent=arm; ob.modifiers.new('Armature','ARMATURE').object=arm; return ob
def weigh(ob,W,BL):
    assert np.abs(W.sum(1)-1).max()<1e-6 and (W>0).sum(1).max()<=4,ob.name+': weights'
    for j in np.flatnonzero(W.max(0)>0):
        g=ob.vertex_groups.new(name=BL[j]); w=W[:,j]
        for x in np.flatnonzero(w): g.add([int(x)],float(w[x]),'REPLACE')
def thin(V,T,P,U,ratio):
    """collapses edges until this share of the triangles is left -> vertices, triangles, the part each one belongs to (carried through as the number of its material). The cuts of the texture go last, so that no triangle has to cross one"""
    u,t=np.unique(T,return_inverse=True); me=bpy.data.meshes.new('thin'); me.from_pydata(V[u].tolist(),[],t.reshape(-1,3).tolist()); [me.materials.append(None) for _ in range(P.max()+1)]; me.polygons.foreach_set('material_index',P); ob=bpy.data.objects.new('thin',me); bpy.context.scene.collection.objects.link(ob); d=ob.modifiers.new('d','DECIMATE'); d.ratio=ratio; d.use_collapse_triangulate=True
    n=np.bincount(np.unique(np.column_stack([t.ravel(),np.round(U.reshape(-1,2)*16384)]).astype(int),axis=0)[:,0]); g=ob.vertex_groups.new(name='free'); g.add(np.flatnonzero(n<2).tolist(),1,'REPLACE'); d.vertex_group='free'; d.vertex_group_factor=1
    e=ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).data; v=np.array([x.co for x in e.vertices]); f=np.array([x.vertices for x in e.polygons]); p=np.array([x.material_index for x in e.polygons]); bpy.data.objects.remove(ob); bpy.data.meshes.remove(me); u,f=np.unique(f,return_inverse=True); return v[u],f.reshape(-1,3),p      # (without vertices that no triangle uses any more)
def far(Z,M,BL,arm):
    """everything but the eyes in one light mesh for the middle distance, three materials (Body, Head, Shoes). The parts are thinned out together, so the triangles stay where they matter for the outline. Normals, weights and places in the texture are then
    looked up on the full mesh, on the same part and every triangle on one piece of the texture only: the seams stay clean and it bends like the full figure"""
    names=[n for _,n,_ in json.loads(str(Z['names']))]; V,W,N,T,U,P,I=[],[],[],[],[],[],[]; o=i0=0; MAT=dict(Body=0,Head=1,ShoeL=2,ShoeR=2,LiftL=2); mat=np.zeros(len(names),int)
    for g,x in MAT.items():
        v,f=Z[g+'_v'],Z[g+'_f']; c=(f>=0).sum(1); s=np.cumsum(c)-c; L=lambda a,b:np.linalg.norm(v[f[:,a]]-v[f[:,b]],axis=1); w=np.where((L(0,2)<=L(1,3))[:,None],[[0,1,2,0,2,3]],[[1,2,3,1,3,0]]); w=np.where((c==3)[:,None],[[0,1,2,0,0,0]],w).reshape(-1,3); r=np.repeat(np.arange(len(f)),2); k=np.ones(len(r),bool); k[1::2]=c==4; w,r=w[k],r[k]      # quads along the shorter diagonal
        p=Z[g+'_part'][f[r,0]]; T.append(f[r[:,None],w]+o); U.append(Z[g+'_uv'][s[r][:,None]+w]); P.append(p); I.append(Z[g+'_isl'][r]+i0); V.append(v); W.append(Z[g+'_w']); N.append(Z[g+'_n']); mat[np.unique(p)]=x; o+=len(v); i0+=Z[g+'_isl'].max()+1
    V,W,N,T,U,P,I=map(np.concatenate,(V,W,N,T,U,P,I)); full=len(T); k=~np.isin(P,[names.index(n) for n in LEFTOUT]); T,U,P,I=T[k],U[k],P[k],I[k]; m=np.isin(P,[names.index(n) for n in ONFACE])
    a=thin(V,T[m],P[m],U[m],FINE); b=thin(V,T[~m],P[~m],U[~m],(FAR*full-len(a[1]))/(~m).sum()); v,f,p=np.concatenate([a[0],b[0]]),np.concatenate([a[1],b[1]+len(a[0])]),np.concatenate([a[2],b[2]])
    def tree(m): u,t=np.unique(T[m],return_inverse=True); return BVHTree.FromPolygons(V[u].tolist(),t.reshape(-1,3).tolist()),np.flatnonzero(m)
    part={i:tree(P==i) for i in np.unique(P)}; piece={i:tree(I==i) for i in np.unique(I)}; q=v[f]; n=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]); n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12); hit=np.zeros((len(f),4),int); at=np.zeros((len(f),4,3)); pick=np.zeros(len(f),int); mid=np.array([[1,1,1],[4,1,1],[1,4,1],[1,1,4]])/np.array([[3],[6],[6],[6]])
    for j in range(len(f)):
        t,no=part[p[j]]; vote={}; s=mid@q[j]
        for c in s:                                                             # which piece of the texture: the one that most of the triangle lies on, on the side of the part that looks the same way
            h=t.find_nearest(c)
            if np.dot(h[1],n[j])<.3: h=min(t.find_nearest_range(c,.03) or [h],key=lambda x:x[3]+.02*(1-np.dot(x[1],n[j])))
            i=I[no[h[2]]]; vote[i]=vote.get(i,0)+1
        pick[j]=max(vote,key=vote.get); t,no=piece[pick[j]]
        for k,c in enumerate((*q[j],s[0])): h=t.find_nearest(c); hit[j,k]=no[h[2]]; at[j,k]=h[0]      # three corners and the middle
    d=lambda a,b:(a*b).sum(-1); size=lambda X:np.linalg.norm(np.cross(X[:,1]-X[:,0],X[:,2]-X[:,0]),axis=1); fine=np.sqrt(size(np.pad(U,((0,0),(0,0),(0,1))))/np.maximum(size(V[T]),1e-12))      # fine: texture per metre
    def bary(hit,at):
        A,B,C=(V[T[hit,i]] for i in range(3)); e,g,r=B-A,C-A,at-A; D=d(e,e)*d(g,g)-d(e,g)**2; ok=D>1e-18; D=np.where(ok,D,1); y=np.where(ok,(d(g,g)*d(r,e)-d(e,g)*d(r,g))/D,0); z=np.where(ok,(d(e,e)*d(r,g)-d(e,g)*d(r,e))/D,0); w=np.clip(np.stack([1-y-z,y,z],-1),0,1); return w/w.sum(-1,keepdims=True)
    look=lambda X,hit,at:(X[hit]*bary(hit,at)[...,None]).sum(-2); uv=look(U,hit,at); hit0,at0,uv0=hit[:,3:],at[:,3:],uv[:,3:]; same=lambda uv,hit,at,j:np.linalg.norm(uv-uv0[j],axis=-1)<3*np.maximum(fine[hit],fine[hit0[j]])*np.linalg.norm(at-at0[j],axis=-1)+.002
    for j,k in np.argwhere(~same(uv[:,:3],hit[:,:3],at[:,:3],slice(None))):     # beyond a cut in its own piece: the nearest place on this side of it
        t,no=piece[pick[j]]; c=q[j,k]; h=t.find_nearest_range(c,max(.003,1.3*np.linalg.norm(c-at0[j,0]))); hit[j,k]=hit0[j,0]; at[j,k]=at0[j,0]
        if h: x=no[[x[2] for x in h]]; y=np.array([x[0] for x in h]); g=same(look(U,x,y),x,y,j); m=np.where(g,[x[3] for x in h],9).argmin(); hit[j,k],at[j,k]=(x[m],y[m]) if g[m] else (hit[j,k],at[j,k])
    hit,at=hit[:,:3],at[:,:3]; uv=look(U,hit,at); no=look(N[T],hit,at); no=np.where((d(no,n[:,None])>0)[...,None],no,n[:,None]); nr=np.zeros(v.shape); w=np.zeros((len(v),len(BL))); np.add.at(nr,f,no); nr/=np.maximum(np.linalg.norm(nr,axis=1,keepdims=True),1e-9); w[f.ravel()]=sum(W[T[hit,i]]*bary(hit,at)[...,i,None] for i in range(3)).reshape(-1,len(BL)); np.put_along_axis(w,np.argsort(-w,1)[:,4:],0,1); w=np.where(w<.001,0,w); w/=w.sum(1,keepdims=True)
    k=np.argsort(mat[p],kind='stable'); f,uv,p=f[k],uv[k],p[k]                       # Unity numbers the parts as they come in the file: first the body, then the head, then the shoes
    ob=mesh('Salem_Far',v,f,uv.reshape(-1,2),w,nr,[M['Body'],M['Head'],M['Shoes']],BL,arm,mat[p]); print(f'far mesh: {len(f)} of {full} triangles ({100*len(f)/full:.0f} %), {len(v)} vertices, materials {[m.name for m in ob.data.materials]}'); return ob
def curve(bag,n,what,i,keys,y):
    k=keys if np.ptp(y)>1e-7 else keys[[0,-1]]; y=y if len(k)==len(y) else y[[0,-1]]; c=bag.fcurves.new(f'pose.bones["{n}"].{what}',index=i,group_name=n); p=c.keyframe_points; p.add(len(k)); p.foreach_set('co',np.column_stack([k,y]).astype(np.float32).ravel()); p.foreach_set('interpolation',[1]*len(k)); p.foreach_set('handle_left_type',[4]*len(k)); p.foreach_set('handle_right_type',[4]*len(k)); c.update()      # 1 = linear, 4 = automatic handles for whoever wants to smooth them
def action(name,Z,BL,arm,loc,scl):
    """one clip as an action: only channels that change have more than their two end keys; every action holds every channel, so nothing of the last clip stays behind"""
    q,T,K,keys=(Z[f'clip_{name}_{x}'] for x in 'qtkf'); act=bpy.data.actions.new(name); act.use_fake_user=True; slot=act.slots.new('OBJECT',arm.name); bag=act.layers.new('Layer').strips.new(type='KEYFRAME').channelbag(slot,ensure=True)
    for j,n in enumerate(BL):
        R=np.array(arm.data.bones[n].matrix_local.to_3x3()); a=q[keys,j]; a=np.column_stack([a[:,0],a[:,1:]@R])                 # the axes of the model -> those of the bone
        for i in range(4): curve(bag,n,'rotation_quaternion',i,keys,a[:,i])
        if n in loc: t=T[keys,j]@R; [curve(bag,n,'location',i,keys,t[:,i]) for i in range(3)]
        if n in scl: [curve(bag,n,'scale',i,keys,K[keys,j]) for i in range(3)]
    act.use_frame_range=True; act.frame_start=0; act.frame_end=int(keys[-1]); return act
def play(arm,name): a=bpy.data.actions[name]; arm.animation_data.action=a; arm.animation_data.action_slot=a.slots[0]; bpy.context.scene.frame_set(0)
def build(fbx):
    Z=np.load(O('bake.npz')); BN=json.loads(str(Z['bones'])); BL=list(BN); CL=json.loads(str(Z['clips'])); bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene; sc.render.fps=30
    # ---------------------------------------------------------------- skeleton
    ad=bpy.data.armatures.new('SalemRig'); arm=bpy.data.objects.new('SalemRig',ad); sc.collection.objects.link(arm); bpy.context.view_layer.objects.active=arm; arm.select_set(True); bpy.ops.object.mode_set(mode='EDIT')
    for n,(a,b,p) in BN.items():
        e=ad.edit_bones.new(n); e.head=a; e.tail=b; e.use_connect=False
        if p: e.parent=ad.edit_bones[p]
    bpy.ops.object.mode_set(mode='OBJECT'); ad.display_type='STICK'; arm.show_in_front=True
    for b in arm.pose.bones: b.rotation_mode='QUATERNION'
    # ---------------------------------------------------------------- meshes with their expressions
    M={}
    for n,rough in (('Body',.85),('Head',.80),('Eyes',.50),('Shoes',.85)): m=M[n]=bpy.data.materials.new('Salem_'+n); m.use_nodes=True; t=m.node_tree; b=t.nodes['Principled BSDF']; b.inputs['Roughness'].default_value=rough; i=t.nodes.new('ShaderNodeTexImage'); i.image=bpy.data.images.load(os.path.join(H,'textures',f'Salem_{n}.png')); i.location=(-320,300); t.links.new(i.outputs['Color'],b.inputs['Base Color'])
    objs={}
    for g in GROUPS:
        ob=objs[g]=mesh('Salem_'+g,Z[g+'_v'],Z[g+'_f'],Z[g+'_uv'],Z[g+'_w'],Z[g+'_n'],[M[MATS[g]]],BL,arm); keys=[k for k in (*SHAPES,*DEPTH) if f'{g}_s_{k}' in Z]
        if keys: ob.shape_key_add(name='Basis')
        for k in keys: s=ob.shape_key_add(name=k); s.data.foreach_set('co',Z[f'{g}_s_{k}'].astype(np.float32).ravel()); s.value=0
    print('triangles',{g:sum(len(p.vertices)-2 for p in o.data.polygons) for g,o in objs.items()}); objs['Far']=far(Z,M,BL,arm)
    # ---------------------------------------------------------------- clips
    arm.animation_data_create(); has=lambda x,z:[n for j,n in enumerate(BL) if any(np.abs(Z[f'clip_{c}_{x}'][:,j]-z).max()>1e-7 for c in CL)]; loc,scl=has('t',0),has('k',1); print('bones that also move out of their joint:',loc,'and that change their size:',scl)
    for c in CL: action(c,Z,BL,arm,loc,scl)
    play(arm,'Idle' if 'Idle' in CL else CL[0]); bpy.ops.object.select_all(action='DESELECT'); arm.select_set(True); [o.select_set(True) for o in objs.values()]; bpy.context.view_layer.objects.active=arm; os.makedirs(os.path.dirname(os.path.abspath(fbx)),exist_ok=True)
    mods=[m for o in objs.values() for m in o.modifiers]; [setattr(m,'show_viewport',False) for m in mods]                     # the exporter steps through every frame of every clip: nothing needs to be bent for that
    sk=[o.data.shape_keys for o in objs.values() if o.data.shape_keys]; [setattr(k,'use_relative',False) for k in sk]        # the exporter writes the shapes all the same but no curves for them: a clip that sets LiftThin back to zero in every frame would push the extra sole into the ground
    bpy.ops.export_scene.fbx(filepath=fbx,use_selection=True,object_types={'ARMATURE','MESH'},apply_unit_scale=True,apply_scale_options='FBX_SCALE_ALL',axis_forward='-Z',axis_up='Y',bake_space_transform=False,use_mesh_modifiers=False,mesh_smooth_type='FACE',colors_type='SRGB',add_leaf_bones=False,bake_anim=True,bake_anim_use_all_actions=True,bake_anim_use_nla_strips=False,bake_anim_force_startend_keying=True,bake_anim_simplify_factor=0.0,armature_nodetype='NULL')
    [setattr(m,'show_viewport',True) for m in mods]; [setattr(k,'use_relative',True) for k in sk]; print('FBX',fbx,os.path.getsize(fbx)//1024,'KB'); return Z,BL,CL,arm,objs,loc,scl
def editable(Z,BL,CL,arm,objs,loc,scl):
    """only for out/Salem.blend, after the FBX is written: the T pose, and the depth of the extra sole as a property of the skeleton. The left foot goes up and down with it and the leg gets shorter or longer by the same share (that is what such a sole is for),
    so the knee stays as bent as it was posed; IK puts the leg on the ankle. At .09 all of this is switched off: the clips are exactly those of the FBX"""
    L0,k=map(float,Z['lift']); B=arm.data; pb=arm.pose.bones; leg=(B.bones['foot.L'].head_local-B.bones['upperleg.L'].head_local).length; NEW=dict([('foot_goal.L',('foot.L','root')),('foot_lift.L',('foot.L','foot_goal.L')),('hip_half.L',('hip.L',None)),('knee_half.L',('knee.L',None))])
    bpy.ops.object.select_all(action='DESELECT'); bpy.context.view_layer.objects.active=arm; arm.select_set(True); bpy.ops.object.mode_set(mode='EDIT'); eb=B.edit_bones
    for n,(like,p) in NEW.items(): e=eb.new(n); e.head,e.tail,e.roll=eb[like].head,eb[like].tail,eb[like].roll; e.use_deform=False; e.parent=eb[p] if p else None
    eb['lowerleg.L'].inherit_scale='NONE'; bpy.ops.object.mode_set(mode='OBJECT'); col=B.collections.new('Lift'); [col.assign(B.bones[n]) for n in NEW]; col.is_visible=False; [setattr(pb[n],'rotation_mode','QUATERNION') for n in NEW]; action('TPose',Z,BL,arm,loc,scl); R=np.array(B.bones['foot_goal.L'].matrix_local.to_3x3())
    for c in [*CL,'TPose']: a=bpy.data.actions[c]; bag=a.layers[0].strips[0].channelbag(a.slots[0]); keys=Z[f'clip_{c}_f']; g=Z[f'clip_{c}_foot'][keys]; [curve(bag,'foot_goal.L','location',i,keys,(g[:,:3]@R)[:,i]) for i in range(3)]; [curve(bag,'foot_goal.L','rotation_quaternion',i,keys,np.column_stack([g[:,3],g[:,4:]@R])[:,i]) for i in range(4)]
    arm['lift_depth']=L0; arm.id_properties_ui('lift_depth').update(min=DEPTH['LiftThin'],max=DEPTH['LiftThick'],soft_min=DEPTH['LiftThin'],soft_max=DEPTH['LiftThick'],default=L0,step=.5,precision=3,description='Depth of the extra sole under his left shoe in metres, measured under the heel. As drawn: 0.09. The left leg follows')
    def drive(what,path,text,i=-1): d=what.driver_add(path,i).driver; d.type='SCRIPTED'; v=d.variables.new(); v.name='d'; v.targets[0].id=arm; v.targets[0].data_path='["lift_depth"]'; d.expression=text; assert d.is_simple_expression,text      # simple = works without the permission to run scripts
    def tie(n,kind,to): c=pb[n].constraints.new(kind); c.target=arm; c.subtarget=to; drive(c,'influence',f'abs(d-{L0:g})>.00005'); return c
    for g in ('ShoeL','LiftL'): kb=objs[g].data.shape_keys.key_blocks; drive(kb['LiftThin'],'value',f"clamp(({L0:g}-d)/{L0-DEPTH['LiftThin']:g},0,1)"); drive(kb['LiftThick'],'value',f"clamp((d-{L0:g})/{DEPTH['LiftThick']-L0:g},0,1)")
    for i in range(3): drive(pb['foot_lift.L'],'location',f'(d-{L0:g})*{k*R[2,i]:.8f}',i)
    for n in ('upperleg.L','lowerleg.L'): drive(pb[n],'scale',f'1-(d-{L0:g})*{k/leg:.8f}',1)
    tie('lowerleg.L','IK','foot_lift.L').chain_count=2; tie('foot.L','COPY_TRANSFORMS','foot_lift.L')
    for n,a,b in (('hip','pelvis','upperleg.L'),('knee','upperleg.L','lowerleg.L')):                                     # hip and knee stand half way between their neighbours, as in sal_pose.leg
        c=pb[n+'_half.L'].constraints.new('ARMATURE'); c.use_deform_preserve_volume=True; tie(n+'.L','COPY_TRANSFORMS',n+'_half.L')
        for x in (a,b): t=c.targets.new(); t.target=arm; t.subtarget=x; t.weight=.5
    sc=bpy.context.scene; objs['Far'].hide_viewport=objs['Far'].hide_render=True; play(arm,'Idle' if 'Idle' in CL else CL[0]); sc.frame_start=0; sc.frame_end=int(arm.animation_data.action.frame_end); sc.tool_settings.use_keyframe_insert_auto=False
    for a in (a for s in bpy.data.screens for a in s.areas if a.type=='VIEW_3D'): v=a.spaces[0]; v.shading.type='MATERIAL'; r=v.region_3d; r.view_perspective='PERSP'; r.view_location=(0,0,.95); r.view_distance=4; r.view_rotation=Euler((math.radians(84),0,math.radians(18))).to_quaternion()
    [i.pack() for i in bpy.data.images if i.source=='FILE']; bpy.context.preferences.filepaths.save_version=0; bpy.ops.outliner.orphans_purge(do_recursive=True); bpy.ops.wm.save_as_mainfile(filepath=O('Salem.blend'),compress=True); print('BLEND',O('Salem.blend'),os.path.getsize(O('Salem.blend'))//1024,'KB')
if __name__=='__main__': editable(*build(sys.argv[sys.argv.index('--')+1]))
