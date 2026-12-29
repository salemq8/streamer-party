"""Whole clips as strips: py -3.12 strip.py out.png "idle thumbsup clap" [n=6] [ang=0] [el=6] [h=560] [size=2.0] [at=.95] [face=idle:Smile,clap:Happy+Open]   -> one row per clip, n phases"""
import sys, math, numpy as np
import sal_view as SV, sal_soft as SO, sal_clips as CL, sal_pose as PO
A=sys.argv; O=dict(a.split('=',1) for a in A[3:]); D,names=SV.load(); n=int(O.get('n',6)); h=int(O.get('h',560)); F=dict(x.split(':') for x in O['face'].split(',')) if 'face' in O else {}; ims=[]
for c in A[2].split():
    for u in range(n):
        p,L=SV.posed(D,names,getattr(CL,c,None) or getattr(PO,c),[x for x in F.get(c,'Smile').split('+') if x],2*math.pi*u/n); ims.append(SO.Scene(SV.parts(D,names,L)).shot(float(O.get('ang',0)),int(h*.62),h,np.array([0,0,float(O.get('at',.95))]),h/float(O.get('size',2.0)),elev=float(O.get('el',6))))
SO.rows(ims,n).save(A[1]); print(A[1],len(ims))
