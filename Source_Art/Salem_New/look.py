"""look.py "views" out.png [part=head|body|all|feet] [zoom=4] [cols=2] [line=1] [ref=1] [box=u0,v0,u1,v1] [set=raw|...]
Compares the parts that exist so far with the drawings at the same scale: drawing | mine (green line = outline of the drawing). Views 000 045 .. 315."""
import sys, numpy as np, os
from PIL import Image
from scipy.ndimage import binary_erosion, zoom as nz
from sal_base import *
import sal_soft as SO
REF=os.path.join(HERE,'ref','Salem','Turnaround')+'/'
FRONT=4.                                                                        # the front view looks down a little on the head
ANG={'000':(0,326.5,581.,1.,FRONT),'045':(43,331.5,601,1.007,2.),'090':(90,378,577,1.,0.),'135':(135,322,595,1.009,5.),'180':(180,316,588,1.012,6.),'225':(225,356,588.5,1.015,5.),'270':(270,333,577,.998,0.),'315':(317,304.5,599,1.007,2.)}
BOX={'head':dict(zip(ANG,((232,8,422,232),(220,22,415,246),(268,2,462,226),(222,16,417,240),(222,8,412,232),(272,8,467,232),(252,6,442,230),(220,20,415,244)))),'all':None}
def shot(sc,view,box,z,ink=0):
    a,u0,v0,k,el=ANG[view]; w,h=int((box[2]-box[0])*z),int((box[3]-box[1])*z); ppm=k*z/S; cu,cv=(box[0]+box[2])/2,(box[1]+box[3])/2; an=math.radians(a); r=np.array([math.cos(an),-math.sin(an),0]); H0=(v0-cv)/k*S; X0=(cu-u0)/k*S
    # the tilted camera of the front view turns around the axis at eye height
    piv=np.array([0,0,453*S]); e=math.radians(el); d=np.array([-math.sin(an)*math.cos(e),-math.cos(an)*math.cos(e),math.sin(e)]); up=np.array([0,0,1.])-d*d[2]; up/=np.linalg.norm(up); c=piv+r*X0+up*(H0-453*S); return sc.shot(a,w,h,c,ppm,elev=el,ink=ink)
def drawing(view,box,z): f={k:v[0] for k,v in VIEWS.items()}[view]; return Image.open(REF+f+'.png').convert('RGB').transform((int((box[2]-box[0])*z),int((box[3]-box[1])*z)),Image.EXTENT,box,Image.BICUBIC)
def outline(view,box,z):
    f=VIEWS[view][0]; a=np.asarray(Image.open(REF+f+'.png').convert('RGB')).astype(int); bg=np.median(np.concatenate([a[:6].reshape(-1,3),a[:,:6].reshape(-1,3)]),0); m=(np.abs(a-bg).max(-1)>26); M=np.asarray(Image.fromarray((m*255).astype(np.uint8)).transform((int((box[2]-box[0])*z),int((box[3]-box[1])*z)),Image.EXTENT,box,Image.BICUBIC))>127; return M&~binary_erosion(M,iterations=2)
def parts(sel,kind='raw'):
    P=[]; ex=lambda n:os.path.exists(B(n)); H=lambda v,rgb:np.broadcast_to(SO.hexc(rgb),(len(v),3)).copy(); hexs=lambda L:np.array([SO.hexc(h) for h in L])
    if ('head' in sel or 'all' in sel) and kind=='tex':
        import sal_uvhead as UH
        tx=SO.texture(os.path.join(HERE,'textures','Salem_Head.png')); ey=SO.texture(os.path.join(HERE,'textures','Salem_Eyes.png')); U=np.load(B('uv_head.npz')); D=np.load(B('quad_head.npz')); P.append(dict(v=D['v'],q=D['q'],uv=U['head'],tex=tx)); D=np.load(B('hair.npz')); P.append(dict(v=D['v'],q=D['q'],uv=U['hair'],tex=tx,n=D['n'])); P.append(dict(v=D['mass_v'],q=D['mass_q'],uv=U['mass'],tex=tx)); D=np.load(B('face.npz')); shp=os.environ.get('SHAPE','v')
        sh=[] if shp=='v' else shp.split('+'); import sal_head as HD; h0=P[0]['v'].copy(); h_=HD.expr(h0); P[0]['v']=h0+sum([h_[k]-h0 for k in sh if k in h_],0*h0)
        for n in D['names']:
            n=str(n); t=n.rstrip('LR'); q=D[f'{n}_q']; uv=UH.corners(q); uv=D[f'{n}_uv'][uv]; a=UH.TILES.get(t); uv=uv if a is None else (np.array(a[:2])+uv*np.array(a[2:]))/2048; v0=D[f'{n}_v']; vv=v0+sum([D[f'{n}_{k}']-v0 for k in sh if f'{n}_{k}' in D],0*v0); P.append(dict(v=vv,q=q,uv=uv,tex=ey if t=='eye' else tx))
    elif 'head' in sel or 'all' in sel:
        import sal_head as HD
        n='quad_head.npz' if kind!='raw' and ex('quad_head.npz') else 'raw_head.npz'; D=np.load(B(n)); v=D['v']; q=D['q'] if 'q' in D else np.concatenate([D['t'],np.full((len(D['t']),1),-1)],1); P.append(dict(v=v,q=q,c=hexs(['F9AE78','4C3B37','4A3A33'])[HD.region(v)],n=None))
        if ex('hair.npz') and 'bald' not in sel: D=np.load(B('hair.npz')); P.append(dict(v=D['v'],q=D['q'],c=D['c'] if 'c' in D else H(D['v'],'6A524C'),n=D['n'] if 'n' in D else None))
        if ex('face.npz') and 'noface' not in sel:
            D=np.load(B('face.npz'))
            for n in D['names']: P.append(dict(v=D[f'{n}_v'],q=D[f'{n}_q'],c=D[f'{n}_c'],n=None))
    if 'body' in sel or 'all' in sel:
        for n,c in (('hoodie','7AB4C6'),('hood','7AB4C6'),('trousers','6F605C')):
            f=f'quad_{n}.npz' if kind!='raw' and ex(f'quad_{n}.npz') else f'raw_{n}.npz'
            if ex(f): D=np.load(B(f)); v=D['v']; q=D['q'] if 'q' in D else np.concatenate([D['t'],np.full((len(D['t']),1),-1)],1); P.append(dict(v=v,q=q,c=H(v,c),n=None))
    return P
if __name__=='__main__':
    A=sys.argv; O=dict(a.split('=') for a in A[3:]); views=A[1].split(); z=float(O.get('zoom',4)); sel=O.get('part','head').split('+'); sc=SO.Scene(parts(sel,O.get('set','raw'))); ims=[]
    for v in views:
        box=tuple(map(float,O['box'].split(','))) if 'box' in O else (BOX['head'][v] if 'head' in sel else (lambda s:(0,0,*s))(Image.open(REF+VIEWS[v][0]+'.png').size)); m=shot(sc,v,box,z,float(O.get('ink',0)))
        if O.get('line','1')=='1': a=np.asarray(m).copy(); a[outline(v,box,z)]=(0,200,60); m=Image.fromarray(a)
        ims+=[drawing(v,box,z),m] if O.get('ref','1')=='1' else [m]
    SO.rows(ims,int(O.get('cols',4))).save(A[2]); print(A[2])
