"""where the soles stand, the hair top and the middle of head and hem in every view"""
import numpy as np, glob, os
from PIL import Image
from measure import mask, R
for f in sorted(glob.glob(R+'/Turnaround/*.png'))+sorted(glob.glob(R+'/Rig/*.png')):
    m,a=mask(f); lum=a.max(-1); dark=(lum<78)&m; ys=np.flatnonzero(m.any(1)); h=a.shape[0]
    low=dark.copy(); low[:h-140]=False; cols=np.flatnonzero(low.any(0)); bot=np.array([np.flatnonzero(low[:,c]).max() for c in cols]); br=np.flatnonzero(np.diff(cols)>3); seg=np.split(np.arange(len(cols)),br+1); feet=[(cols[s[0]],cols[s[-1]],bot[s].max(),int(np.flatnonzero(low[:,cols[s]].any(1)).min())) for s in seg if len(s)>20]
    blue=(a[...,2]>a[...,0]+25)&(a[...,1]>a[...,0]+20); by=np.flatnonzero(blue.sum(1)>30); hem=by.max(); r=[(y,np.flatnonzero(blue[y]).min(),np.flatnonzero(blue[y]).max()) for y in (hem-14,)]
    hair=(lum<120)&m; hair[ys[0]+150:]=False; hx=np.flatnonzero(hair.any(0)); print(os.path.basename(f),'top',ys[0],'feet(x0,x1,bottom,top)',feet,'hem',hem,r,'hair x',hx.min(),hx.max(),'mid',(hx.min()+hx.max())/2)
