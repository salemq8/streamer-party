"""Smoothness of every clip: largest step and largest change of step (jerk) of a vertex from frame to frame, the loop included; how far the soles move and where the lowest point of each shoe is.   py -3.12 chk_motion.py [clip ...]"""
import sys, math, numpy as np
import sal_view as SV, sal_clips as CL
D,names=SV.load(); P=[n for _,n,_ in names]
for n,fr,fn,_ in CL.CLIPS:
    if len(sys.argv)>1 and n not in sys.argv[1:]: continue
    X=[]; Z=[]
    for f in range(fr):
        p,L=SV.posed(D,names,fn,(),2*math.pi*f/fr); X.append(np.concatenate([v[::23] for _,k,v,_ in L])); Z.append([[v[:,2].min(),*v[v[:,2]<v[:,2].min()+.004][:,:2].mean(0)] for _,k,v,_ in L if k in('liftL','shoeR')])
    X=np.array(X); a=np.roll(X,-1,0)-X; j=np.roll(a,-1,0)-a; s=np.linalg.norm(a,axis=2); q=np.linalg.norm(j,axis=2); Z=np.array(Z); lab=np.concatenate([[k]*len(v[::23]) for _,k,v,_ in L])
    print(f'{n:10s} step {s.max()*100:.2f} cm ({lab[s.max(0).argmax()]})  change {q.max()*100:.2f} cm at frame {q.max(1).argmax()} ({lab[q.max(0).argmax()]})  soles z',np.round(Z[:,:,0].min(0)*1000,2),'..',np.round(Z[:,:,0].max(0)*1000,2),'mm  slide',np.round((Z[:,:,1:].max(0)-Z[:,:,1:].min(0)).max(1)*1000,2),'mm')
