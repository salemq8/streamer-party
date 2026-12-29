"""Chosen parts of the posed model close up, painted or in plain clay (shows whether an ugly spot is form or paint).
py -3.12 clay.py out.png "celebrate@0.02 lean" "hoodie rollsR" "0 60 120" at=x,y,z size=.5 [h=520] [clay=1] [el=5] [cols=4] [shape=thumb:.L]   -> one picture per pose and angle; at = point beside the resting body, carried by the chest; with bone=hand.L: beside the joint of that bone"""
import sys, math, numpy as np
from PIL import Image
import sal_view as SV, sal_soft as SO, sal_clips as CL, sal_pose as PO
A=sys.argv; O=dict(a.split('=',1) for a in A[5:]); D,names=SV.load(); want=A[3].split(); h=int(O.get('h',520)); ims=[]
for s in A[2].split():
    c,_,u=s.partition('@'); fn=getattr(CL,c,None) or getattr(PO,c); p,L=SV.posed(D,names,fn,O.get('face','').split('+'),2*math.pi*float(u or 0)); P=SV.parts(D,names,L); keep=[d for d,(g,n,_) in zip(P,names) if n in want or 'all' in want]
    if O.get('clay','0')=='1':
        for d in keep: d.pop('uv',None); d.pop('tex',None); d['c']=np.broadcast_to(SO.hexc('9AB4BE'),(len(d['v']),3)).copy()
    sc=SO.Scene(keep); at=np.array(list(map(float,O.get('at','0,0,.93').split(',')))); b=O.get('bone','chest'); at=p.at(b,at if b=='chest' else at+PO.HD[b]) if b!='none' else at
    for a in A[4].split(): ims.append(sc.shot(float(a),h,h,at,h/float(O.get('size',.5)),elev=float(O.get('el',5))))
SO.rows(ims,int(O.get('cols',4))).save(A[1]); print(A[1],len(ims))
