"""Skeleton and skin weights of the new Salem: the shared rig (../Human/rig.py) with his own feet and hands. The left ankle and knee sit higher: that shoe stands on the extra sole."""
import numpy as np, os, sys
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','Human')); import rig as RG
import sal_base as SB, sal_hand as SH
F=np.float32; W=RG.W; st=RG.st; WR=SB.WR
HIP,KNEE=(.160,-.012,.530),(.164,-.026,.318); ANK,TOE=(.004,.024,.118),(.004,-.170,.048)      # ankle and ball of the foot in the foot frame of sal_base.place
KUP=SB.LIFT*.55                                                                 # how much higher the left knee is
class Rig(RG.Rig):
    def __init__(s):
        a,t=SB.place(np.array(ANK),1),SB.place(np.array(TOE),1); super().__init__(SB,hip=HIP,knee=KNEE,ankle=tuple(a),toe=tuple(t)); B=s.BONES; up=lambda p,z:np.array(p,float)+[0,0,z]
        s.ankle=a; s.lifta,s.liftt=float(SB.lift(ANK[1])),float(SB.lift(TOE[1])); k=np.array(KNEE)
        B['upperleg.L']=(B['upperleg.L'][0],up(k,KUP),'pelvis'); B['knee.L']=(up(k,KUP),up(k,KUP-.06),'upperleg.L'); B['lowerleg.L']=(up(k,KUP),up(a,s.lifta),'upperleg.L'); B['foot.L']=(up(a,s.lifta),up(t,s.liftt),'lowerleg.L')
        for sd,n in ((1,'.L'),(-1,'.R')):
            for f in SH.NAMES+('thumb',):
                p=[s.arm2w(j+[WR,0,0],sd) for j in SH.joints(f)]
                for i in range(3): B[f'{f}{i+1}{n}']=(p[i],p[i+1],f'{f}{i}{n}' if i else 'hand'+n)
    def skin_arm(s,q):
        """bare forearm and hand of the left arm, in the arm frame"""
        w=s.Z(q); h=q-[WR,0,0]; s.along(w,q[:,0],'.L',np.ones(len(q))); hw=SH.weights(h); k=w[:,s.I['hand.L']].copy(); w[:,s.I['hand.L']]=k*hw[:,0]
        for i,b in enumerate(SH.bones()): w[:,s.I[b+'.L']]+=k*hw[:,1+i]
        return w
    def spine(s,w,v,k,hem=0):
        z=v[:,2]; a=st(.690,.850,z); b=st(.890,1.040,z); p=k*(1-a)
        if hem:                                                             # the hem in front rides up a little with the thighs
            h=hem*(1-st(.660,.780,z))*(1-st(-.16,.02,v[:,1])); l=st(-.10,.10,v[:,0]); w[:,s.I['hip.L']]+=p*h*l; w[:,s.I['hip.R']]+=p*h*(1-l); p=p*(1-h)
        w[:,s.I['pelvis']]+=p; w[:,s.I['spine']]+=k*a*(1-b); w[:,s.I['chest']]+=k*a*b
    def legs(s,v):
        """joggers; lower(): height in the plain (right) leg that belongs to a point of the raised left one"""
        import sal_body as BD
        z=np.where(v[:,0]>0,BD.lower(v[:,2]/SB.S)*SB.S,v[:,2]); return RG.Rig.trousers(s,np.column_stack([v[:,0],v[:,1],z]))
    def head(s,v):
        """head mesh with its neck: the neck column bends, the jaw and everything above it is stiff"""
        w=s.Z(v); z=v[:,2]; r=np.hypot(v[:,0],v[:,1]-.010); k=np.maximum(st(1.135,1.245,z),st(.118,.150,r)*st(1.10,1.16,z)); w[:,s.I['head']]=k; w[:,s.I['neck']]=1-k; return w
