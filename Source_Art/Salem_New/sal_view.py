"""The joined model in a pose, next to the drawings: py -3.12 sal_view.py "000 270" out.png [pose=drawn|tpose|none] [zoom=2] [cols=4] [line=1] [ref=1] [box=..] [shape=Happy+Open] [flat=1]"""
import sys, json, os, numpy as np
from sal_base import *
import sal_soft as SO, sal_pose as PO, look as LK
COL={'hoodie':'7AB4C6','hood':'7AB4C6','rolls':'7AB4C6','hem':'7AB4C6','pocket':'83BACB','trousers':'756663','hand':'FBAE79','shoeL':'3A3836','shoeR':'3A3836','liftL':'2A2928','watch':'C43A35'}
def load():
    D=np.load(B('model.npz')); names=json.loads(str(D['names'])); PO.setup(json.loads(str(D['bones']))); return D,names
def posed(D,names,fn=None,shapes=(),t=0.):
    """-> list of (group, part, v, q)"""
    p=PO.Pose()
    if fn: fn(p,t)
    out=[]
    for i,(g,n,sh) in enumerate(names):
        v=D[f'{i}_v']; v=v+sum([D[f'{i}_s_{k}']-v for k in shapes if k in sh],0*v); out.append((g,n,p.skin(v,D[f'{i}_w']) if fn else v,D[f'{i}_q']))
    return p,out
def parts(D,names,L):
    import sal_uvhead as UH
    P=[]; H=lambda v,c:np.broadcast_to(SO.hexc(c),(len(v),3)).copy(); T=lambda n:os.path.join(HERE,'textures',n); tex={n:SO.texture(T(f'Salem_{n}.png')) for n in ('Head','Eyes','Body','Shoes') if os.path.exists(T(f'Salem_{n}.png'))}; U=np.load(B('uv.npz')) if os.path.exists(B('uv.npz')) else {}
    for i,(g,n,v,q) in enumerate(L):
        d=dict(v=v,q=q); k=f'{i}_luv'; mat={'ShoeL':'Shoes','ShoeR':'Shoes','LiftL':'Shoes'}.get(g,g)
        if k in U and mat in tex: d.update(uv=U[k],tex=tex[mat])
        else: d['c']=H(v,next((c for a,c in COL.items() if n.startswith(a)),{'Eyes':'FDF7F1'}.get(g,'56413D' if n in('hair','mass') else '2A2220' if n[:4] in('lash','brow') else 'F9AE78')))
        P.append(d)
    return P
if __name__=='__main__':
    A=sys.argv; O=dict(a.split('=') for a in A[3:]); D,names=load(); fn={'drawn':PO.drawn,'tpose':PO.tpose,'none':None}[O.get('pose','drawn')]; _,L=posed(D,names,fn,[x for x in O.get('shape','').split('+') if x]); sc=SO.Scene(parts(D,names,L)); z=float(O.get('zoom',2)); ims=[]
    from PIL import Image
    for v in A[1].split():
        box=tuple(map(float,O['box'].split(','))) if 'box' in O else (0,0,*Image.open(LK.REF+VIEWS[v][0]+'.png').size); m=LK.shot(sc,v,box,z)
        if O.get('line','1')=='1': a=np.asarray(m).copy(); a[LK.outline(v,box,z)]=(0,200,60); m=Image.fromarray(a)
        ims+=[LK.drawing(v,box,z),m] if O.get('ref','1')=='1' else [m]
    SO.rows(ims,int(O.get('cols',4))).save(A[2]); print(A[2])
