"""inv.py clip phase x,y,z ...: points of the world given beside the resting chest, as reach() in sal_clips.py wants them"""
import sys, json, math, numpy as np, sal_pose as PO, sal_clips as CL
D=np.load('build/model.npz'); PO.setup(json.loads(str(D['bones']))); p=PO.Pose(); getattr(CL,sys.argv[1])(p,2*math.pi*float(sys.argv[2]))
for a in sys.argv[3:]: w=np.array(list(map(float,a.split(',')))); print(a,'->',np.round(PO.HD['chest']+p.d('chest').T@(w-p.pos('chest')),3))
