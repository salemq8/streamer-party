"""Salem, step 4c: textures/Salem_Eyes.png, 2048 x 1024. Left half = his left eye, right half = his right eye; 120 pixels of Smile.png fill one half (see sal_face.py)."""
from sal_lib import *
W2,H2=2048,1024; X,Y=np.meshgrid((np.arange(W2)+.5)/W2,(np.arange(H2)+.5)/H2); lf=X<.5; sd=np.where(lf,1,-1); u=np.where(lf,X*2,(X-.5)*2); dx=((u-.5)*120).astype(F); dy=((.5-Y)*120).astype(F)          # pixels from the middle of the iris, to the right and down in the picture
ox=(-sd*dx).astype(F)                                                          # the same with the outer corner of the eye always on the left
el=lambda cx,cy,rx,ry,a=dx:np.hypot((a-cx)/rx,(dy-cy)/ry); e=np.broadcast_to(hx('FDF8F2'),X.shape+(3,)).copy()
arch=np.interp(ox,[-38,-35.5,-31,-25,-17,-7,3,12,19],[0,-9,-17,-23,-27.2,-29,-28,-23,-14]).astype(F)      # lower edge of the upper lashes
e=mix(e,hx('EADDD5'),st(arch+7.2,arch+5.8,dy)*.85); e=mix(e,hx('BFA79C'),st(arch+3.6,arch+1.6,dy)*.55); e=mix(e,hx('F3E6DC'),st(18,30,dy)*.5)
ir=el(0,0,19.2,26); IC=mix(hx('22120D'),hx('2C1811'),st(-18,4,dy)); IC=mix(IC,mix(hx('4A2616'),hx('5E3019'),st(6,24,dy)),st(2,9,dy+.012*dx*dx)*.95)      # red-brown light in the lower part
IC=mix(IC,hx('1E100B'),st(1.03,.97,el(.5,4.5,10.5,12.5))*.93); IC=mix(IC,hx('150A07'),st(.86,.95,ir)); e=mix(e,IC,st(1.015,.985,ir))
hl=el(-1.6,-15.2,7.2,7.6); e=mix(e,hx('FFFFFF'),st(1.05,.95,hl)); save(e,'Salem_Eyes.png')
