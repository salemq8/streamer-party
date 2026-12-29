"""Salem, step 9: is the finished FBX really the figure and the movements of the pose code?      py -3.12 chk_fbx.py [x.fbx] [pics=0]
Works out every clip once more with sal_pose.skin (not with anything of sal_build.py), opens the FBX in an empty Blender (the other importer, not the brother of the exporter) and compares every vertex; then the feet on every frame of the standing clips,
the shapes LiftThin / LiftThick with the ankle moved, the light mesh, and out/Salem.blend with its property lift_depth. Numbers -> text on the screen and out/chk.json, pictures of the imported file -> E:/PogoCat/Tests/salem2/fbx/"""
import numpy as np, os, sys, json, math
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); sys.dont_write_bytecode=True; OUT='E:/PogoCat/Tests/salem2/fbx/'; TMP=OUT+'tmp/'; GROUPS=('Body','Head','Eyes','ShoeL','ShoeR','LiftL'); SEATED=('Drive','Cheer'); MM=1000
RAMP=(.03,.045,.06,.075,.0901,.105,.12,.135,.15)
WANT=dict(Body=[],Head=['Blink','Happy','Smile','Open','BrowUp'],Eyes=['Blink','Happy','Smile','BrowUp'],ShoeL=['LiftThin','LiftThick'],ShoeR=[],LiftL=['LiftThin','LiftThick'],Far=[])
try: import bpy
except ImportError: bpy=None
# ================================================================ outside Blender: what it should look like, and the sheets at the end
def reference(fbx):
    import sal_base as SB, sal_view as SV, sal_pose as PO, sal_clips as CL, sal_rig as RG; from sal_lib import normals; shoe=np.load(SB.B('shoes.npz')); UV=np.load(SB.B('uv.npz'))
    D,names=SV.load(); BN=json.loads(str(D['bones'])); out={}; parts={g:[i for i,x in enumerate(names) if x[0]==g] for g in GROUPS}; cat=lambda g,f:np.concatenate([f(i) for i in parts[g]]); clips=[]
    def tris(v,q):
        """triangles of a part; corners on top of each other count as one"""
        k=[[x for x in f if x>=0] for f in q.tolist()]; return sum(max(0,sum(np.abs(v[a]-v[b]).max()>1e-6 for a,b in zip(f,f[-1:]+f[:-1]))-2) for f in k)
    for g in GROUPS:
        out[g+'_v']=cat(g,lambda i:D[f'{i}_v']); out[g+'_w']=cat(g,lambda i:D[f'{i}_w']).astype(np.float32); out[g+'_tri']=sum(tris(D[f'{i}_v'],D[f'{i}_q'].astype(int)) for i in parts[g])
        o=np.cumsum([0]+[len(D[f'{i}_v']) for i in parts[g]]); q=[D[f'{i}_q'].astype(int) for i in parts[g]]; out[g+'_uv']=np.unique(np.concatenate([np.column_stack([x[x>=0]+a,UV[f'{i}_luv'].astype(np.float32)]) for i,x,a in zip(parts[g],q,o)]),axis=0)
        n=cat(g,lambda i:shoe[names[i][1]+'_n'] if names[i][1]+'_n' in shoe else normals(D[f'{i}_s_Open'] if names[i][1]=='gape' else D[f'{i}_v'],D[f'{i}_q'].astype(int))); out[g+'_n']=n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-9)      # (0,0,0) = undefined, at the very tip of a lash
        for k in WANT[g]:
            if k[:4]!='Lift': out[f'{g}_s_{k}']=cat(g,lambda i:D[f'{i}_s_{k}'] if k in names[i][2] else D[f'{i}_v'])
    o=0
    for i in parts['Body']: out['at_'+names[i][1]]=np.array([o,o+len(D[f'{i}_v'])]); o+=len(D[f'{i}_v'])
    for name,n,fn,_ in CL.CLIPS:
        fr=sorted({0,n}|{int(n*(k+.5)/7)+(int(n*(k+.5)/7)%3==0) for k in range(7)}); clips.append([name,n,fr])                # nine moments, those in between not on a key of the slow clips
        for f in fr:
            p=PO.Pose(); fn(p,2*math.pi*f/n)
            for g in GROUPS: out[f'{name}_{f}_{g}']=cat(g,lambda i:p.skin(D[f'{i}_v'],D[f'{i}_w'].astype(float))).astype(np.float32)
    out.update(clips=json.dumps(clips),bones=json.dumps(BN),lift=np.array([SB.LIFT,RG.Rig().lifta/SB.LIFT])); np.savez(TMP+'ref.npz',**out); return clips
def sheets():
    from PIL import Image, ImageDraw, ImageFont
    im=lambda n:Image.open(TMP+n+'.png').convert('RGB'); font=ImageFont.truetype('arial.ttf',22)
    def sheet(name,rows):
        rows=[[(im(n),t) for n,t in r] for r in rows]; W=max(sum(i.width+8 for i,_ in r) for r in rows); H_=sum(max(i.height for i,_ in r)+38 for r in rows); s=Image.new('RGB',(W,H_),'white'); d=ImageDraw.Draw(s); y=0
        for r in rows:
            x=0
            for i,t in r: s.paste(i,(x,y+30)); d.text((x+8,y+3),t,fill=(30,30,30),font=font); x+=i.width+8
            y+=max(i.height for i,_ in r)+38
        s.save(OUT+name+'.png'); print(OUT+name+'.png',s.size)
    sheet('sheet_neutral',[[(f'n_{a}',t) for a,t in ((0,'front'),(180,'back'),(270,'his left side (watch, lift)'),(90,'his right side'))]]); sheet('sheet_clips',[[(f'c_{n}',n) for n in r.split()] for r in ('Wave WaveBig ThumbsUp Celebrate Clap','Lean Idle Drive Cheer TPose')])
    sheet('sheet_far',[[(f'{k}_{a}',f'{t}, {a}') for k,t in (('n','full'),('f','Salem_Far')) for a in (0,)]+[(f'{k}_{a}',f'{t}, {a}') for k,t in (('n','full'),('f','Salem_Far')) for a in (180,)],[(f'fz_{k}_{a}',f'{t}, {a}') for a in (0,235) for k,t in (('n','full'),('f','Salem_Far'))]])
    sheet('sheet_close',[[('z_'+n,t) for n,t in (('watch','watch'),('rolls','rolls'),('hem','hem and pocket'),('hood','hood'))],[('z_'+n,t) for n,t in (('ear','ear from behind'),('hand','his right hand'),('shoeR','right shoe'),('shoeL','left shoe and lift'))]]); sheet('sheet_faces',[[('e_'+n,n) for n in ('none','Blink','Happy','Smile','Open','BrowUp')]])
    sheet('sheet_feet',[[(f'g_{c}_{a}',f'{c}, {t}') for a,t in ((0,'front'),(180,'back'),(270,'his left'),(90,'his right'))] for c in ('Idle','Wave','Lean','Celebrate')])
    sheet('sheet_blend',[[(f'b_{c}_{d}',f'{c}, lift_depth {d}') for d in (.03,.06,.09,.12,.15)] for c in ('Idle','Celebrate','Lean','Drive')])
    sheet('sheet_lift',[[(f'l_{k}_{a}',f'{t}') for k,t in (('LiftThin','LiftThin 0.03 m'),('no','as drawn 0.09 m'),('LiftThick','LiftThick 0.15 m'))] for a in (270,0,180)])
if __name__=='__main__' and bpy is None:
    import subprocess
    a=[x for x in sys.argv[1:] if '=' not in x]; opt=dict(x.split('=') for x in sys.argv[1:] if '=' in x); fbx=os.path.abspath(a[0] if a else os.path.join(H,'out','Salem.fbx')); os.makedirs(TMP,exist_ok=True); reference(fbx)
    r=subprocess.run(['C:/Program Files/Blender Foundation/Blender 5.1/blender.exe','-b','--python-exit-code','3','--python',os.path.join(H,'chk_fbx.py'),'--',fbx,opt.get('pics','1')],capture_output=True,text=True,encoding='utf-8',errors='replace'); T=r.stdout; i=T.find('CHECK '); print(T[i:] if i>=0 and r.returncode==0 else T[-3000:]+r.stderr[-3000:])
    age=lambda f:os.path.getmtime(f) if os.path.exists(f) else 9e9; late=[os.path.basename(f) for f in (*[m.__file__ for n,m in list(sys.modules.items()) if n[:4]=='sal_'],*[os.path.join(H,'build',n+'.npz') for n in ('model','uv','shoes')]) if age(f)>min(age(fbx),age(os.path.join(H,'out','bake.npz')))]
    if late: print('NOTE these are newer than the FBX, so it does not show what they say now: run export.sh again:',*late)
    if r.returncode==0 and opt.get('pics','1')=='1': sheets()
    sys.exit(r.returncode or (4 if json.load(open(os.path.join(H,'out','chk.json')))['bad'] else 0))      # 4 = the file is there but something is not as it should be
# ================================================================ inside Blender
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
FBX,PICS=sys.argv[sys.argv.index('--')+1:][:2]; Z=np.load(TMP+'ref.npz'); CLIPS=json.loads(str(Z['clips'])); BN=json.loads(str(Z['bones'])); BL=list(BN); L0,KL=Z['lift']; BAD=[]; RES={}
def note(what,ok,text): RES[what]=[bool(ok),text]; BAD.append(what) if not ok else 0; print(('ok   ' if ok else 'BAD  ')+what+': '+text,flush=True)
def opened(fbx): bpy.ops.wm.read_factory_settings(use_empty=True); bpy.context.scene.render.fps=30; bpy.ops.wm.fbx_import(filepath=fbx,anim_offset=0.); free(bpy.data.objects['SalemRig'])
def free(arm):
    """the importer glues a bone to its parent wherever it begins where the parent ends; such a bone could not move out of its joint, as ankle, neck and thumb do"""
    bpy.context.view_layer.objects.active=arm; bpy.ops.object.mode_set(mode='EDIT'); [setattr(b,'use_connect',False) for b in arm.data.edit_bones]; bpy.ops.object.mode_set(mode='OBJECT')
def faces(o): return [list(p.vertices) for p in o.data.polygons]
def verts(o):
    e=o.evaluated_get(bpy.context.evaluated_depsgraph_get()); m=e.data; a=np.empty(len(m.vertices)*3,np.float32); m.vertices.foreach_get('co',a); M=np.array(o.matrix_world); return a.reshape(-1,3).astype(float)@M[:3,:3].T+M[:3,3]
def play(arm,name): a=next(a for a in bpy.data.actions if a.name.split('|')[-1]==name); arm.animation_data.action=a; arm.animation_data.action_slot=next(s for s in a.slots if s.identifier[:2]=='OB'); return a
def rest(arm): arm.animation_data.action=None; [setattr(b,'matrix_basis',Matrix.Identity(4)) for b in arm.pose.bones]; bpy.context.view_layer.update()
def at(f): bpy.context.scene.frame_set(f)
def raise_foot(arm,d): b=arm.pose.bones['foot.L']; b.matrix=Matrix.Translation(arm.matrix_world.inverted().to_3x3()@Vector((0,0,(d-L0)*KL)))@b.matrix; bpy.context.view_layer.update()
def keys(ob,**k):
    for o in ob.values():
        if o.data.shape_keys: [setattr(s,'value',k.get(s.name,0.)) for s in o.data.shape_keys.key_blocks[1:]]
    bpy.context.view_layer.update()
def names_and_data(ob,arm):
    note('objects',sorted(o.name for o in bpy.data.objects)==sorted(['SalemRig']+['Salem_'+g for g in WANT]) and all(o.parent==arm and any(m.type=='ARMATURE' and m.object==arm for m in o.modifiers) for o in ob.values()),f'{sorted(o.name for o in bpy.data.objects)}, all meshes hang on SalemRig'); note('bones',set(BL)==set(b.name for b in arm.data.bones) and all((b.parent.name if b.parent else None)==BN[b.name][2] for b in arm.data.bones),f'{len(arm.data.bones)} bones, names and parents as in the model'); note('joints',True,f"at most {MM*max((b.head_local-Vector(BN[b.name][0])).length for b in arm.data.bones):.4f} mm from the model")
    mats={g:[m.name for m in o.data.materials] for g,o in ob.items()}; note('materials',mats['Far']==['Salem_Body','Salem_Head','Salem_Shoes'] and all(m.split('_')[0]=='Salem' and m.split('_')[1] in('Body','Head','Eyes','Shoes') for v in mats.values() for m in v),str(mats))
    first={}
    for g,o in ob.items(): i=np.empty(len(o.data.polygons),int); o.data.polygons.foreach_get('material_index',i); u,k=np.unique(i,return_index=True); first[g]=u[np.argsort(k)].tolist()
    note('order of the materials',all(v==list(range(len(mats[g]))) for g,v in first.items()),f'Unity numbers them in the order in which the faces use them: {first}')
    for g,o in ob.items():
        me=o.data; tri=sum(len(p.vertices)-2 for p in me.polygons); uv=np.empty(len(me.loops)*2,np.float32); me.uv_layers[0].data.foreach_get('uv',uv); w=np.zeros((len(me.vertices),len(BL))); G=[BL.index(v.name) for v in o.vertex_groups]
        for i,v in enumerate(me.vertices):
            for x in v.groups: w[i,G[x.group]]=x.weight
        k=[s.name for s in me.shape_keys.key_blocks[1:]] if me.shape_keys else []; n=(w>0).sum(1).max(); s=np.abs(w.sum(1)-1).max(); same='' if g=='Far' else f", {MM*np.abs(verts(o)-Z[g+'_v']).max():.4f} mm and {np.abs(w-Z[g+'_w']).max():.4f} of a weight from the model"; good=n<=4 and s<1e-4 and sorted(k)==sorted(WANT[g]) and uv.min()>=0 and uv.max()<=1 and len(me.uv_layers)==1 and (g=='Far' or len(me.vertices)==len(Z[g+'_v']) and tri==int(Z[g+'_tri']) and np.abs(w-Z[g+'_w']).max()<.002)
        for x in k:
            if x[:4]!='Lift': a=np.empty(len(me.vertices)*3,np.float32); me.shape_keys.key_blocks[x].data.foreach_get('co',a); e=np.abs(a.reshape(-1,3)-Z[f'{g}_s_{x}']).max(); good&=e<1e-5
        if g!='Far':
            li=np.empty(len(me.loops),int); me.loops.foreach_get('vertex_index',li); u=set(map(tuple,np.column_stack([li,uv.reshape(-1,2)]).tolist())); e=len(u-set(map(tuple,Z[g+'_uv'].tolist()))); cn=np.empty(len(me.loops)*3,np.float32); me.corner_normals.foreach_get('vector',cn); a=np.degrees(np.arccos(np.clip((cn.reshape(-1,3)*Z[g+'_n'][li]).sum(1),-1,1)))[np.abs(Z[g+'_n'][li]).max(1)>0]; no=sum(p.area<1e-10 for p in me.polygons); good&=e==0 and np.percentile(a,99.9)<1 and no==0; same+=f', {e} of {len(u)} places in the texture differ, normals 99.9 % within {np.percentile(a,99.9):.2f} degrees (largest {a.max():.1f}), {no} faces without area'
        note('mesh '+g,good,f'{len(me.vertices)} vertices, {tri} triangles, uv {uv.min():.3f}..{uv.max():.3f}, at most {n} bones, sum of weights off by {s:.1e}, shapes {k}{same}')
def clips(ob,arm):
    have=sorted({a.name.split('|')[-1] for a in bpy.data.actions}); note('clips',have==sorted(c[0] for c in CLIPS),str(have)); worst=0
    for name,n,fr in CLIPS:
        a=play(arm,name); bag=a.layers[0].strips[0].channelbag(arm.animation_data.action_slot); E=[]; ch={c.data_path.split('"')[1] for c in bag.fcurves if 'pose.bones' in c.data_path}; lift=[s.identifier for s in a.slots if s.identifier[:2]=='KE' and any('Lift' in c.data_path for c in a.layers[0].strips[0].channelbag(s).fcurves)]
        for f in fr: at(f); E.append((max((np.linalg.norm(verts(ob[g])-Z[f'{name}_{f}_{g}'],axis=1).max(),g) for g in GROUPS),f))
        e,f=max(E); worst=max(worst,e[0]); note('clip '+name,e[0]<.001 and tuple(a.frame_range)==(0,n) and len(ch)==64 and not lift,f'{n} frames = {n/30:.2f} s, {len(ch)} bones with curves, frames {fr}: at most {e[0]*MM:.3f} mm from the pose code ({e[1]}, frame {f}), curves of the lift shapes: {lift or "none"}')
    return worst
def feet(ob,arm):
    """every frame of the standing clips: nothing sinks, floats, slides or dips"""
    rest(arm); a,b=Z['at_trousers']; R0,S0,L_=(verts(ob[g]) for g in ('ShoeR','ShoeL','LiftL')); T0=verts(ob['Body'])[a:b]; side=T0[:,0]>0; cuff=np.where(side,T0[:,2]<T0[side][:,2].min()+.03,T0[:,2]<T0[~side][:,2].min()+.03); print(f'     rest pose: lowest point right shoe {R0[:,2].min()*MM:.3f} mm, lift {L_[:,2].min()*MM:.3f} mm, trousers left {T0[side][:,2].min()*MM:.1f} right {T0[~side][:,2].min()*MM:.1f} mm; pierced by the trousers: {pierce(ob,T0)}')
    for name,n,_ in CLIPS:
        if name in SEATED: continue
        play(arm,name); low=[9,9]; high=[-9,-9]; slide=0; tl=[9,9]; dip=0; hit=[]
        for f in range(n+1):
            at(f); r,s,l=(verts(ob[g]) for g in ('ShoeR','ShoeL','LiftL')); T=verts(ob['Body'])[a:b]
            for i,x in enumerate((r,l)): z=x[:,2].min(); low[i]=min(low[i],z); high[i]=max(high[i],z)
            slide=max(slide,*(np.hypot(*(x-y)[:,:2].T).max() for x,y in ((r,R0),(s,S0),(l,L_)))); tl=[min(tl[0],T[side][:,2].min()),min(tl[1],T[~side][:,2].min())]; dip=min(dip,(T-T0)[cuff][:,2].min())
            if f%6==0: hit.append(pierce(ob,T))
        ok=all(abs(x)<.001 for x in low+high) and slide<.001 and min(tl)>.05; note('feet '+name,ok,f'{n+1} frames: lowest point right shoe {low[0]*MM:+.3f}..{high[0]*MM:+.3f} mm, lift {low[1]*MM:+.3f}..{high[1]*MM:+.3f} mm, shoes move sideways at most {slide*MM:.3f} mm, trousers never below {tl[0]*MM:.0f} mm (left) / {tl[1]*MM:.0f} mm (right), the cuffs come down at most {-dip*MM:.1f} mm, worst piercing left {max(h[0] for h in hit)} right {max(h[1] for h in hit)}')
def pierce(ob,T):
    """(vertices of the trousers inside the material of the shoe, deepest in mm) for the left and the right shoe"""
    o=[]
    for g,s in (('ShoeL',1),('ShoeR',-1)):
        v=verts(ob[g]); t=BVHTree.FromPolygons(v.tolist(),faces(ob[g])); n=0; d=0
        for p in T[(T[:,0]*s>0)&(T[:,2]<v[:,2].max()+.01)].tolist():
            q,m,_,r=t.find_nearest(p,.04)
            if q is not None and (Vector(p)-q).dot(m)<-.0005: n+=1; d=max(d,r)
        o.append((n,round(d*MM,1)))
    return o
def lift(ob,arm):
    rest(arm); keys(ob); S0,B0=verts(ob['ShoeL']),verts(ob['LiftL']); flat=B0[:,2]<.0005; F=faces(ob['ShoeL']); dist=lambda s,b:np.array([x[3] for x in map(BVHTree.FromPolygons(s.tolist(),F).find_nearest,b.tolist())]); d0=dist(S0,B0); rim=d0<.003
    for d,k in ((.03,dict(LiftThin=1)),(.06,dict(LiftThin=.5)),(.12,dict(LiftThick=.5)),(.15,dict(LiftThick=1))):
        rest(arm); keys(ob,**k); raise_foot(arm,d); s,b=verts(ob['ShoeL']),verts(ob['LiftL']); dz=(s-S0)[:,2]; d1=dist(s,b)[rim]; y=np.round(((S0[:,0]-.18)*-math.sin(math.radians(18))+S0[:,1]*math.cos(math.radians(18)))/.002); st=max(np.ptp(dz[y==u]) for u in np.unique(y)); hz=max(np.abs((s-S0)[:,:2]).max(),np.abs((b-B0)[:,:2]).max())
        note(f'lift {d:.2f}',abs(b[:,2].min())<.001 and np.abs(b[flat][:,2]).max()<.001 and d1.max()<.0035 and hz<1e-5,f'{k}, ankle {MM*(d-L0)*KL:+.1f} mm: lowest point {b[:,2].min()*MM:+.3f} mm, the {int(flat.sum())} vertices that stood on the ground now at {b[flat][:,2].min()*MM:+.3f}..{b[flat][:,2].max()*MM:+.3f} mm; its {int(rim.sum())} upper vertices at most {d1.max()*MM:.2f} mm from the shoe (as drawn {d0[rim].max()*MM:.2f}); the shoe moves against the sideways plane {hz*MM:.3f} mm, sole and upper by heights that differ by at most {st*MM:.1f} mm of 200 (the slope of rise() in sal_shoe.py)')
    rest(arm); keys(ob)
def colours(ob,g):
    """per material: middle and three more points of every triangle, their colour in the texture, how much area each stands for"""
    me=ob[g].data; me.calc_loop_triangles(); L=np.array([t.loops for t in me.loop_triangles]); T=np.array([t.vertices for t in me.loop_triangles]); m=np.array([t.material_index for t in me.loop_triangles]); uv=np.empty(len(me.loops)*2,np.float32); me.uv_layers[0].data.foreach_get('uv',uv); return verts(ob[g])[T],uv.reshape(-1,2)[L],np.array([me.materials[i].name for i in range(len(me.materials))])[m]
def texel(name,uv,have={}):
    if name not in have: im=next(n.image for n in bpy.data.materials[name].node_tree.nodes if n.type=='TEX_IMAGE'); a=np.empty(len(im.pixels),np.float32); im.pixels.foreach_get(a); have[name]=a.reshape(im.size[1],im.size[0],-1)[...,:3]
    a=have[name]; return a[np.clip((uv[...,1]*a.shape[0]).astype(int),0,a.shape[0]-1),np.clip((uv[...,0]*a.shape[1]).astype(int),0,a.shape[1]-1)]
def painted(ob):
    """is the light mesh painted like the full one? -> share of its area whose colour is clearly another one (more than 0.2 of 1), per material"""
    P,U,M=colours(ob,'Far'); out={}; mid=np.array([[1,1,1],[4,1,1],[1,4,1],[1,1,4]])/np.array([[3],[6],[6],[6]])
    for name in np.unique(M):
        Q=[x for g in ('Body','Head','ShoeL','ShoeR','LiftL') for x in [colours(ob,g)] if x[2][0]==name]; A,B=np.concatenate([x[0] for x in Q]),np.concatenate([x[1] for x in Q]); t=BVHTree.FromPolygons(A.reshape(-1,3).tolist(),np.arange(len(A)*3).reshape(-1,3).tolist()); m=M==name; p,u=mid@P[m],mid@U[m]; n=np.cross(P[m][:,1]-P[m][:,0],P[m][:,2]-P[m][:,0]); area=np.linalg.norm(n,axis=1); n/=np.maximum(area,1e-12)[:,None]; N=np.cross(A[:,1]-A[:,0],A[:,2]-A[:,0]); N/=np.maximum(np.linalg.norm(N,axis=1),1e-12)[:,None]; far=np.zeros(p.shape[:2])
        for i in range(len(p)):
            for k in range(4):
                h=[x for x in t.find_nearest_range(p[i,k],.006) if N[x[2]]@n[i]>.3]
                if h: C=np.array([texel(name,(lambda w:(w[:,None]*B[x[2]]).sum(0))(weights(A[x[2]],np.array(x[0])))) for x in sorted(h,key=lambda x:x[3])[:4]]); far[i,k]=np.abs(C-texel(name,u[i,k])).max(1).min()
        out[name]=float((area[:,None]*(far>.2)).sum()/(4*area.sum()))
    return out
def weights(t,p): e,g,r=t[1]-t[0],t[2]-t[0],p-t[0]; a,b,c,x,y=e@e,g@g,e@g,r@e,r@g; D=a*b-c*c; w=np.array([0,(b*x-c*y)/D,(a*y-c*x)/D]) if D>1e-20 else np.zeros(3); w[0]=1-w[1]-w[2]; w=np.clip(w,0,1); return w/w.sum()
def light(ob,arm):
    G=('Body','Head','ShoeL','ShoeR','LiftL'); F=faces(ob['Far']); mi=np.array([p.material_index for p in ob['Far'].data.polygons]); full=sum(int(Z[g+'_tri']) for g in G); rest(arm); keys(ob); v=verts(ob['Far']); L=v[np.unique([x for q,m in zip(F,mi) if m==2 for x in q])]; both=lambda o:(np.concatenate([verts(ob[g]) for g in o]),[[x+a for x in f] for a,g in zip(np.cumsum([0]+[len(ob[g].data.vertices) for g in o]),o) for f in faces(ob[g])])
    paint=painted(ob); note('far',.25<=len(F)/full<=.30 and max(paint.values())<.01 and abs(L[L[:,0]>0][:,2].min())<.001 and abs(L[L[:,0]<0][:,2].min())<.001,f'{len(F)} triangles = {100*len(F)/full:.1f} % of {full}, by material {np.bincount(mi).tolist()}; lowest point left {L[L[:,0]>0][:,2].min()*MM:+.2f} right {L[L[:,0]<0][:,2].min()*MM:+.2f} mm; painted in another colour than the full mesh: {", ".join(f"{k} {100*x:.2f} %" for k,x in paint.items())} of the area')
    for name,f in (('Neutral',0),('Celebrate',12),('Lean',20),('Drive',0)):
        play(arm,name); at(f); v=verts(ob['Far']); tr=BVHTree.FromPolygons(v.tolist(),F); T=[]; w=0; e=verts(ob['Eyes']).tolist(); hid=[]
        for g in G: d=np.array([tr.find_nearest(p)[3] for p in verts(ob[g]).tolist()]); T.append(f'{g} {np.percentile(d,99)*MM:.1f}/{d.max()*MM:.1f}'); w=max(w,np.percentile(d,99))
        V,Q=both(G); fu=BVHTree.FromPolygons(V.tolist(),Q); look=np.array(arm.pose.bones['head'].matrix.to_3x3()@arm.data.bones['head'].matrix_local.to_3x3().inverted())@[0,-1,0]; hid=[sum(t.ray_cast(Vector(p)+Vector(look)*.0005,Vector(look),.05)[0] is not None for p in e) for t in (fu,tr)]; lo,hi=V.min(0)-.02,V.max(0)+.02; n=np.zeros(5,int)
        for a in range(0,360,45):                                               # looks through a grid of 9 mm from eight sides: is there a place where one is seen and the other is not, or where one looks into the back of a surface?
            a=math.radians(a); D=np.array([math.sin(a),math.cos(a),-.12]); D/=np.linalg.norm(D); X=np.array([D[1],-D[0],0])/np.hypot(D[0],D[1]); Y=np.cross(X,D); c=(lo+hi)/2; P=(c-3*D+X*np.arange(-.75,.75,.009)[:,None,None]+Y*np.arange(-1.1,1.1,.009)[None,:,None]).reshape(-1,3); DV=Vector(D)
            for p in P.tolist():
                x,y=fu.ray_cast(p,DV),tr.ray_cast(p,DV); A,B=x[0] is not None,y[0] is not None
                if A or B: n+=(A,A and not B,B and not A,A and x[1].dot(DV)>0,B and y[1].dot(DV)>0)
        note('far in '+name,w<.012 and n[1:3].sum()<.01*n[0] and n[4]<=n[3]+.002*n[0] and hid[1]<=hid[0]+8,f'full mesh from it in mm, 99 % / largest: {", ".join(T)}; outline from eight sides, {n[0]} looks: only the full one is hit {n[1]}, only the light one {n[2]}; the back of a surface is seen {n[3]} times in the full, {n[4]} times in the light one; vertices of the eyes behind the face: full {hid[0]}, light {hid[1]} of {len(e)}')
def blend(path):
    """the file for the owner: the same figure at .09, and the left foot, the shapes and the leg at every other depth"""
    bpy.ops.wm.open_mainfile(filepath=path); arm=bpy.data.objects['SalemRig']; ob={g:bpy.data.objects['Salem_'+g] for g in GROUPS}; ui=arm.id_properties_ui('lift_depth').as_dict(); im=[i for i in bpy.data.images if i.source=='FILE']; dr=[d for x in [arm.animation_data]+[o.data.shape_keys.animation_data for o in ob.values() if o.data.shape_keys] if x for d in x.drivers]; have=sorted(a.name for a in bpy.data.actions); per=0
    def depth(d): arm['lift_depth']=d; arm.update_tag(); bpy.context.view_layer.update()
    note('blend file',ui['min']==.03 and ui['max']==.15 and ui['default']==.09 and arm['lift_depth']==.09 and all(i.packed_file for i in im) and all(d.driver.is_simple_expression and d.driver.is_valid for d in dr) and have==sorted([c[0] for c in CLIPS]+['TPose']),f'{os.path.getsize(path)//1024} KB, lift_depth {ui["min"]}..{ui["max"]}, default {ui["default"]}, "{ui["description"]}"; {len(im)} textures packed; {len(dr)} drivers, all simple; actions {have}')
    E=[]
    for name,n,fr in CLIPS:
        play(arm,name)
        for f in fr: at(f); E.append((max(np.linalg.norm(verts(ob[g])-Z[f'{name}_{f}_{g}'],axis=1).max() for g in GROUPS),name,f))
    note('blend at 0.09',max(E)[0]<.001,f'at most {max(E)[0]*MM:.3f} mm from the pose code ({max(E)[1]}, frame {max(E)[2]})'); B=np.concatenate([verts(ob[g])[:0] for g in GROUPS]); a,b=Z['at_trousers']; pb=arm.pose.bones; ang=lambda:math.degrees((pb['upperleg.L'].tail-pb['upperleg.L'].head).angle(pb['lowerleg.L'].tail-pb['lowerleg.L'].head))
    for name,n,fr in CLIPS:
        if name in SEATED: continue
        play(arm,name); base={}; R={d:[] for d in RAMP}
        for f in fr[1:8:2]:
            depth(.09); at(f); base=dict(v={g:verts(ob[g]) for g in GROUPS},k=ang(),h=pierce(ob,verts(ob['Body'])[a:b])[0])
            for d in RAMP:
                depth(d); v={g:verts(ob[g]) for g in GROUPS}; R[d].append((abs(v['LiftL'][:,2].min()),np.hypot(*(v['LiftL']-base['v']['LiftL'])[:,:2].T).max(),(pb['lowerleg.L'].tail-pb['foot.L'].head).length,abs(ang()-base['k']),max(np.linalg.norm(v[g]-base['v'][g],axis=1).max() for g in ('Head','Eyes','ShoeR')),pierce(ob,v['Body'][a:b])[0][0]-base['h'][0],np.linalg.norm(v['Body']-base['v']['Body'],axis=1).max()))
        depth(.09); M={d:np.array(x).max(0) for d,x in R.items()}; m=np.array(list(M.values())).max(0); note('blend lift_depth in '+name,m[0]<.001 and m[1]<.001 and m[2]<.002 and m[3]<6 and m[4]<1e-4 and M[.0901][6]<.001,f'depths {RAMP[0]}..{RAMP[-1]}: lowest point of the lift at most {m[0]*MM:.3f} mm off the ground, moves sideways {m[1]*MM:.3f} mm; leg ends {m[2]*MM:.2f} mm from the ankle, the knee bends {m[3]:.1f} degrees more or less; head, eyes, right shoe {m[4]*MM:.4f} mm; at most {int(m[5])} vertices more of the trousers inside the shoe; when it is switched on (.0901) the body moves by {M[.0901][6]*MM:.2f} mm')
    return arm,ob,depth
# ---------------------------------------------------------------- pictures
def stage(engine='BLENDER_EEVEE'):
    sc=bpy.context.scene; w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; w.node_tree.nodes['Background'].inputs[0].default_value=(1,.985,.96,1); w.node_tree.nodes['Background'].inputs[1].default_value=.85; sc.view_settings.view_transform='Standard'; sc.render.engine=engine; sc.render.film_transparent=False
    for d,e in (((-.45,-.55,.75),2.2),((.6,.5,.4),.7)): l=bpy.data.lights.new('l','SUN'); l.energy=e; l.angle=.15; o=bpy.data.objects.new('l',l); sc.collection.objects.link(o); o.rotation_euler=Vector(d).to_track_quat('Z','Y').to_euler()
    c=bpy.data.cameras.new('c'); c.type='ORTHO'; o=bpy.data.objects.new('c',c); sc.collection.objects.link(o); sc.camera=o
    try: sc.eevee.taa_render_samples=16
    except AttributeError: pass
def shoot(name,angle,centre,size,wh,elev=4):
    sc=bpy.context.scene; o=sc.camera; a,e=math.radians(angle),math.radians(elev); d=Vector((-math.sin(a)*math.cos(e),-math.cos(a)*math.cos(e),math.sin(e))); o.location=Vector(centre)+d*6; o.rotation_euler=d.to_track_quat('Z','Y').to_euler(); o.data.ortho_scale=size; sc.render.resolution_x,sc.render.resolution_y=wh; sc.render.filepath=TMP+name+'.png'; bpy.ops.render.render(write_still=True)
def pictures(ob,arm):
    stage(); show=lambda far:[setattr(o,'hide_render',(g=='Far')!=far and g!='Eyes') for g,o in ob.items()]; body=((0,0,.95),2.0,(560,840)); play(arm,'Neutral'); at(0); show(False); [shoot(f'n_{a}',a,*body) for a in (0,90,180,270)]; [shoot(f'fz_n_{a}',a,(0,0,z),s,(560,560)) for a,z,s in ((0,1.45,.95),(235,.35,.75))]
    show(True); [shoot(f'f_{a}',a,*body) for a in (0,180)]; [shoot(f'fz_f_{a}',a,(0,0,z),s,(560,560)) for a,z,s in ((0,1.45,.95),(235,.35,.75))]; show(False)
    for n,f in (('Wave',5),('WaveBig',5),('ThumbsUp',15),('Celebrate',12),('Clap',6),('Lean',20),('Idle',60),('Drive',0),('Cheer',10)): play(arm,n); at(f); shoot('c_'+n,0,(0,0,.98),2.0,(520,680))
    for n,f in (('Idle',30),('Wave',5),('Lean',20),('Celebrate',12)): play(arm,n); at(f); [shoot(f'g_{n}_{a}',a,(0,-.04,.23),.86,(620,400),3) for a in (0,180,270,90)]      # Celebrate 12: his knees at their lowest
    for k,d in (('LiftThin',.03),('no',L0),('LiftThick',.15)):
        rest(arm); keys(ob,**({k:1} if k!='no' else {})); raise_foot(arm,d); [shoot(f'l_{k}_{a}',a,(0,-.05,.16),.86,(860,430),e) for a,e in ((270,0),(0,6),(180,6))]
    play(arm,'Neutral'); at(0); [shoot('z_'+n,a,c,z,(560,560),e) for n,a,c,z,e in (('watch',250,(.31,0,.79),.24,8),('rolls',300,(.27,0,1.02),.36,8),('hem',20,(-.06,-.1,.80),.46,-4),('hood',215,(.05,.1,1.22),.62,14),('ear',205,(.17,.03,1.34),.30,4),('hand',70,(-.30,0,.70),.30,4),('shoeR',120,(-.22,-.08,.12),.50,10),('shoeL',240,(.22,-.06,.16),.50,10))]
    for k in ('none','Blink','Happy','Smile','Open','BrowUp'): keys(ob,**{k:1}); shoot('e_'+k,0,(0,0,1.42),.62,(420,460))
    rest(arm); keys(ob)
def pictures_blend(arm,ob,depth):
    stage()
    for c,f,a in (('Idle',10,300),('Celebrate',12,330),('Lean',20,290),('Drive',0,290)):
        play(arm,c); at(f); [(depth(d),shoot(f'b_{c}_{d}',a,(0,-.04,.42) if c!='Drive' else (0,-.2,.52),.92,(500,500),5)) for d in (.03,.06,.09,.12,.15)]
    depth(.09); play(arm,'TPose'); at(0); shoot('c_TPose',0,(0,0,.98),2.6,(520,680))
if __name__=='__main__':
    print('CHECK',FBX,os.path.getsize(FBX)//1024,'KB'); opened(FBX); arm=bpy.data.objects['SalemRig']; ob={g:bpy.data.objects['Salem_'+g] for g in WANT if 'Salem_'+g in bpy.data.objects}; rest(arm); names_and_data(ob,arm); w=clips(ob,arm); feet(ob,arm); lift(ob,arm); light(ob,arm)
    if PICS=='1': pictures(ob,arm)
    b=blend(os.path.join(H,'out','Salem.blend')); pictures_blend(*b) if PICS=='1' else 0
    print('LARGEST ERROR OF ALL CLIPS',round(w*MM,3),'mm;','ALL GOOD' if not BAD else 'NOT GOOD: '+', '.join(BAD)); json.dump(dict(fbx=FBX,bad=BAD,largest_mm=w*MM,checks=RES),open(os.path.join(H,'out','chk.json'),'w'),indent=1)
