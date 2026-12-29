"""A moment of a clip beside its drawing in ref/Salem/Details at the same size.
py -3.12 posefit.py out.png "Wave=wave@0.25+Smile Celebrate=celebrate@0.5+Happy+Open" [zoom=1.5] [cols=4] [ref=1] [line=0] [ang=0] [box=x0,y0,x1,y1]   -> drawing | mine; @ = part of the clip (0..1), + = expressions; Name "-" = no drawing; ang adds to the angle of the camera; el sets its height"""
import sys, math, numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
import sal_view as SV, sal_soft as SO, sal_clips as CL, sal_pose as PO
from sal_base import S
D='ref/Salem/Details/'; DET={'Wave':(250.,608.,1.05,4.),'Celebrate':(215.,608.,1.08,4.),'Welcome':(276.,600.,1.06,4.),'Lean':(290.,607.,1.07,4.),'Look':(276.,581.,1.0,4.),'-':(250.,608.,1.05,4.)}      # x of the body axis, y of the ground, size against the front view, height of the camera
def shot(sc,n,z,size,ang=0,el=None,box=None):
    u0,v0,k,e=DET[n]; e=e if el is None else el; w,h=size
    if box: x0,y0,x1,y1=box; w,h=x1-x0,y1-y0; u0-=x0; v0-=y0
    ppm=k*z/S; a=math.radians(ang); r=np.array([math.cos(a),-math.sin(a),0]); piv=np.array([0,0,453*S]); q=math.radians(e); d=np.array([-math.sin(a)*math.cos(q),-math.cos(a)*math.cos(q),math.sin(q)]); up=np.array([0,0,1.])-d*d[2]; up/=np.linalg.norm(up); X0=(w/2-u0)/k*S; H0=(v0-h/2)/k*S
    return sc.shot(ang,int(w*z),int(h*z),piv+r*X0+up*(H0-453*S),ppm,elev=e)
def scene(D_,names,fn,t,shapes=()):
    p,L=SV.posed(D_,names,fn,shapes,t); return p,SO.Scene(SV.parts(D_,names,L))
if __name__=='__main__':
    O=dict(a.split('=') for a in sys.argv[3:]); z=float(O.get('zoom',1.5)); M,names=SV.load(); ims=[]
    for s in sys.argv[2].split():
        n,c=s.split('='); c,*sh=c.split('+'); c,_,u=c.partition('@'); p,sc=scene(M,names,getattr(CL,c),2*math.pi*float(u or 0),sh); im=Image.open(D+n+'.png').convert('RGB') if n!='-' else None; size=im.size if im else (493,642); box=tuple(map(float,O['box'].split(','))) if 'box' in O else None; m=shot(sc,n,z,size,float(O.get('ang',0)),float(O['el']) if 'el' in O else None,box); print(s,{k:tuple(np.round(v,0).astype(int)) for k,v in p.info.items()})
        if im and O.get('ref','1')=='1': im=im.transform(m.size,Image.EXTENT,box,Image.BICUBIC) if box else im.resize(m.size,Image.BICUBIC); ims.append(im)
        if im and O.get('line','0')=='1': a=np.asarray(im).astype(int); k=np.abs(a-np.median(a[:6].reshape(-1,3),0)).max(-1)>30; e=k&~binary_erosion(k,iterations=2); b=np.asarray(m).copy(); b[e]=(0,170,60); m=Image.fromarray(b)
        ims.append(m)
    SO.rows(ims,int(O.get('cols',4))).save(sys.argv[1]); print(sys.argv[1])
