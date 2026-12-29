"""Silhouettes of the reference views: bounding boxes and widths by height. py -I measure.py"""
import numpy as np, glob, os, sys
from PIL import Image
from scipy.ndimage import label, binary_fill_holes
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'ref','Salem')
def mask(p,t=16):
    a=np.asarray(Image.open(p).convert('RGB')).astype(int); bg=np.median(np.concatenate([a[:6].reshape(-1,3),a[:,:4].reshape(-1,3)]),0); d=np.abs(a-bg).sum(-1)>t*3; l,n=label(d); s=np.bincount(l.ravel()); s[0]=0; m=l==s.argmax(); return binary_fill_holes(m),a
if __name__=='__main__':
    for f in sorted(glob.glob(R+'/Turnaround/*.png'))+sorted(glob.glob(R+'/Rig/*.png'))+sorted(glob.glob(R+'/Details/*.png'))+sorted(glob.glob(R+'/Footwear/*.png')):
        m,a=mask(f); ys=np.flatnonzero(m.any(1)); xs=np.flatnonzero(m.any(0)); print(os.path.basename(f),a.shape[1],a.shape[0],'x',xs[0],xs[-1],'y',ys[0],ys[-1],'h',ys[-1]-ys[0]+1)
    if len(sys.argv)>1:
        for n in sys.argv[1:]:
            f=glob.glob(R+f'/*/{n}*.png')[0]; m,a=mask(f); print(n)
            for y in range(0,m.shape[0],8):
                r=np.flatnonzero(np.diff(np.concatenate([[0],m[y].astype(int),[0]]))); print('  y',y,' '.join(f'{r[i]}-{r[i+1]-1}' for i in range(0,len(r),2)))
