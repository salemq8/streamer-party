"""py hairtop.py out.png [folder with sal_*.py] : hair from above and from the angles a camera looks at him; every tile its own colour, the inside of open shells bright green (one would see through there), mass grey"""
import sys, os, numpy as np
D=sys.argv[2] if len(sys.argv)>2 else 'E:/PogoCat/Source_Art/Salem_New'; os.chdir(D); sys.path.insert(0,D); sys.dont_write_bytecode=True
from PIL import Image, ImageDraw
import sal_soft as SO
from sal_base import *
H=np.load(B('hair.npz')); names=[str(n) for n in H['names']]; v=H['v'].astype(float); q=H['q']; lock=H['lock']; mv=H['mass_v'].astype(float); mq=H['mass_q']; h=np.load(B('quad_head.npz')); print(list(h.keys()))
hv=h['v'].astype(float) if 'v' in h else h[h.files[0]].astype(float); hq=h['q'] if 'q' in h else h[h.files[1]]
if abs(hv).max()>10: hv=hv*S
rng=np.random.default_rng(3); col=[tuple(c) for c in (rng.uniform(.35,.95,(len(names),3)))]
rev=lambda q:np.where(q[:,3:]>=0,q[:,::-1],q[:,[2,1,0,3]]); P=[]
def add(vv,qq,c): P.append(dict(v=vv,q=qq,c=np.broadcast_to(np.array(c,float),(len(vv),3)).copy())); P.append(dict(v=vv,q=rev(qq),c=np.broadcast_to(np.array([0,1,0.]),(len(vv),3)).copy()))
for i,n in enumerate(names): add(v,q[lock[q[:,0]]==i],col[i])
add(mv,mq,(.45,.45,.45)); add(hv,hq,(.95,.75,.6))
sc=SO.Scene(P); C=np.array([0,.01,1.62]); ims=[]
def shot(a,e,W=620,size=.46):
    im=sc.shot(a,W,W,C if e>30 else C,W/size,elev=e,ss=1); pid=sc.pid; back=(pid%2==1)&(pid>=0); im=im.convert('RGB') if hasattr(im,'convert') else Image.fromarray(im); d=ImageDraw.Draw(im); d.text((4,4),f'{a} el {e}: inside visible {int(back.sum())} px',fill=(200,0,0))
    for i,n in enumerate(names):
        m=pid==2*i
        if m.sum()>150: ys,xs=np.nonzero(m); k=np.argmin((xs-np.median(xs))**2+(ys-np.median(ys))**2); d.text((xs[k]-6,ys[k]-6),n,fill=(0,0,0))
    return im
for a,e in ((0,88),(180,50),(90,50),(270,50),(135,8),(180,8),(90,8),(225,8)): ims.append(shot(a,e))
w=ims[0].width; s=Image.new('RGB',(w*4,w*2),'white'); [s.paste(i,((k%4)*w,(k//4)*w)) for k,i in enumerate(ims)]; s.save(sys.argv[1]); print(s.size)
# table: how much of the inside shows, per angle
tot=0
for e in (-5,5,15,30,45,60):
    r=[]
    for a in range(0,360,30): sc.shot(a,300,300,C,300/.46,elev=e,ss=1); p=sc.pid; r.append(int(((p%2==1)&(p>=0)).sum()))
    tot+=sum(r); print('elev %3d'%e,r)
print('total',tot)
