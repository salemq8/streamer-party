"""hairfit.py : where the outline of the hair is outside (+) or inside (-) the outline of the drawing, px of the drawing, per view and per tile"""
import sys, numpy as np, math
from PIL import Image
from scipy.ndimage import binary_fill_holes, label
from sal_base import *
import look as L
D=np.load(B('hair.npz')); v=np.concatenate([D['v'],D['mass_v'],np.load(B('quad_head.npz'))['v']])/S; names=[str(n) for n in D['names']]+['mass','head']; lk=np.concatenate([D['lock'],np.full(len(D['mass_v']),len(names)-2),np.full(len(v)-len(D['v'])-len(D['mass_v']),len(names)-1)])
def proj(view,p):
    a,u0,v0,k,el=L.ANG[view]; an=math.radians(a); r=np.array([math.cos(an),-math.sin(an),0]); e=math.radians(el); d=np.array([-math.sin(an)*math.cos(e),-math.cos(an)*math.cos(e),math.sin(e)]); up=np.array([0,0,1.])-d*d[2]; up/=np.linalg.norm(up); return u0+k*(p@r), v0-k*(453+(p-[0,0,453])@up)
def mask(view):
    a=np.asarray(Image.open(L.REF+VIEWS[view][0]+'.png').convert('RGB')).astype(int); bg=np.median(np.concatenate([a[:6].reshape(-1,3),a[:,:6].reshape(-1,3)]),0); m=(np.abs(a-bg).max(-1)>70); l,n=label(m); return binary_fill_holes(l==np.argmax(np.bincount(l.ravel())[1:])+1)
TH=np.radians(np.arange(-112,113,3.))                                            # 0 = up, + = right of the picture
def rows(views):
    out=[]
    for vw in views:
        m=mask(vw); c0,c1=[float(x[0]) for x in proj(vw,np.array([[0,9,482.]]))]; u,w=proj(vw,v); t=np.arctan2(u-c0,-(w-c1)); r=np.hypot(u-c0,w-c1); rr=np.arange(20,170,.25)
        for th in TH:
            uu=(c0+np.sin(th)*rr).astype(int); ww=(c1-np.cos(th)*rr).astype(int); ok=(uu>=0)&(ww>=0)&(uu<m.shape[1])&(ww<m.shape[0]); h=np.where(ok,m[np.clip(ww,0,m.shape[0]-1),np.clip(uu,0,m.shape[1]-1)],False); rd=rr[np.nonzero(h)[0].max()] if h.any() else 0
            s=np.abs((t-th+np.pi)%(2*np.pi)-np.pi)<np.radians(1.6); i=np.nonzero(s)[0]; j=i[np.argmax(r[i]*np.cos(t[i]-th))]; out.append((vw,round(math.degrees(th)),rd,r[j],names[lk[j]]))
    return out
if __name__=='__main__':
    vs=(sys.argv[1] if len(sys.argv)>1 else '000 045 090 135 180 225 270 315').split(); R=rows(vs)
    for vw in vs:
        s=''; last=None
        for r in [r for r in R if r[0]==vw]:
            if r[4]!=last: s+=f' | {r[4]}@{r[1]}:'; last=r[4]
            s+=f' {r[3]-r[2]:+.0f}'
        print(vw,s)
    print(); W={'000':2.,'045':1.5,'315':1.5}
    for n in names:
        q=[(r[3]-r[2],W.get(r[0],1.),r[0]) for r in R if r[4]==n and abs(r[3]-r[2])<25]
        if q: d,w=np.array([a for a,_,_ in q]),np.array([b for _,b,_ in q]); print(f'{n:5s} mean {np.sum(d*w)/w.sum():+.1f}  n {len(q)}  ',' '.join(f'{vw}:{np.mean([a for a,_,x in q if x==vw]):+.1f}({sum(x==vw for _,_,x in q)})' for vw in vs if any(x==vw for _,_,x in q)))
