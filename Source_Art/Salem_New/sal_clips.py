"""Salem's movements, 30 frames a second. Each function poses the figure for a phase t (0..2 pi over the clip); sal_build.py turns them into clips, posefit.py shows single moments beside ref/Salem/Details.
He waves with his RIGHT hand; the thumb goes up on the LEFT one, the one with the red watch. Both shoes stay flat on the ground in every clip: p.legs() puts the ankles back, each at its own height (the left one stands on the extra sole)."""
import math, numpy as np, sal_pose as PO
S,C,PI=math.sin,math.cos,math.pi
ease=lambda x:(lambda c:c*c*(3-2*c))(max(0.,min(1.,x))); mix=lambda a,b,k:tuple(x+(y-x)*k for x,y in zip(a,b))
def bump(u,a,b): return S(PI*max(0.,min(1.,(u-a)/(b-a))))
def body(p,lean=0.,side=0.,twist=0.,b=0.,sink=0.,head=(0,0,0),shift=(0,0),hip=0.,roll=0.):
    """lean forward, side to his left, twist to his left (degrees), breath b (-1..1), sink of the hips (metres), head (nod down, tilt to his left, turn to his left) against the world, shift of the hips (his left, backwards), hip: how much of the bend is in the hips, roll of the pelvis to his left"""
    p.loc=np.array([shift[0],shift[1],-sink+.0025*b]); h=.16+hip; k=(1-h)/2; p.turn('pelvis',x=h*lean,y=roll,z=.20*twist); p.turn('spine',x=k*lean+.4*b,y=.5*side-roll*.5,z=.35*twist); p.turn('chest',x=k*lean-1.0*b,y=.5*side-roll*.5,z=.45*twist)
    H=PO.E(x=head[0],y=head[1],z=head[2]); ch=p.d('chest'); p.D['neck']=PO.half(H@ch.T,.42)@ch; p.D['head']=H; q=1+.010*b; p.scale['chest']=q; p.scale['neck']=1/q
def swing(p,S_,g=0.,out=0.,b=0.,hand='relax'):
    """arm of the turnaround, hanging beside the hoodie: g swings it forward, out lifts it to the side (degrees)"""
    s=1 if S_=='.L' else -1; a,q=math.radians(PO.DR[0]-out),math.radians(PO.DR[1]-out*.8); f=S(math.radians(g)); p.arm(S_,up=(s*C(a),PO.DR[2]-f,-S(a)),low=(s*C(q),PO.DR[3]-f*1.25,-S(q)),finger=(s*.05,-.03-f*1.2,-1),back=(s,.0,.0),shrug=.8*b,hand=hand,auto=0)
def neutral(p,t):
    """the pose of the turnaround"""
    b=S(t); p.loc=np.array([0,0,.0015*b]); p.turn('chest',x=-.5*b); p.turn('neck',x=.3*b); p.turn('head',x=.2*b); PO.drawn(p,t); p.legs()
def idle(p,t):
    """stands as in the turnaround, breathes twice, moves his weight a little from foot to foot"""
    b=S(2*t); w=S(t); body(p,1.0+.4*b,.9*w,1.2*S(t+.7),b,.004-.002*C(2*t),(.6*b,1.4*S(t+.4),1.8*S(t+.9)),(.010*w,0),0,.5*w); swing(p,'.R',2.2*S(t+.5),2.9+.7*b,b); swing(p,'.L',-2.0*S(t+.5),2.9+.7*b,b); p.legs()
def waving(p,wx,wh,wy,ex,tilt,bend,hand='open',shrug=0,pole=(-.55,.10,-1.)):
    """right arm up, open palm to the cat; tilt: how far the forearm and the hand lean to his right (degrees)"""
    q=p.at('chest',(wx,wy,wh)); g=math.radians(tilt); h=math.radians(tilt+bend); p.arm('.R',wrist=tuple(q),pole=pole,finger=(-S(h),-.06,C(h)),back=(ex,1,.05),hand=hand,shrug=shrug)
def wave(p,t):
    """Details/Wave.png: elbow low beside him, the open hand swings beside his ear"""
    k=S(3*t); l=S(3*t-.7); b=S(2*t); body(p,1.5+.4*b,1.6+.5*k,-3,b,.004,(1.0,1.5+1.2*k,2.),(.006,0),0,.4); waving(p,-.398-.030*k,1.252-.008*k*k,-.150,0,1+9*k,9*l); swing(p,'.L',2*S(t),1.5,b); p.legs()
def wavebig(p,t):
    """Details/Welcome.png: the arm goes right up, he leans away from it and greets with his whole body"""
    k=S(3*t); l=S(3*t-.7); b=S(3*t+PI/2); body(p,1.0,8.0+1.4*k,-3,.4*b,.012,(3.0,7+2.0*k,9),(-.014+.006*k,0),0,1.0); waving(p,-.432-.034*k,1.392-.010*k*k,-.085,0,6+10*k,10*l,shrug=22,pole=(-1,-.25,-.55)); swing(p,'.L',2,4+1.5*k,b); p.legs()
UPT=np.array([0,-1.,0])*.018                                                # how far the thumb comes out of the fist for the thumb up (rest pose: the side of the index finger is -Y)
def reach(p,S_,wrist,elbow,**a):
    """arm by its wrist and by the place where the elbow is wanted, both given beside the resting chest"""
    w,e=(np.array(p.at('chest',q)) for q in (wrist,elbow)); p.arm(S_,wrist=tuple(w),pole=tuple(e-(p.pos('upperarm'+S_)+w)/2),**a)
def thumb(p,k=0.,out=0.):
    """left fist with the thumb up in front of his left side, the watch towards the cat; k moves it a little to the cat and up"""
    reach(p,'.L',(.300+out,-.240-.020*k,1.018+.018*k),(.390+out,-.038,.900),finger=(-.66,-.60,.40),back=(.68,-.72,.10),hand='thumb',shrug=1+2*k,fwd=6); p.off['thumb1.L']=tuple(p.d('hand.L')@UPT)
def thumbsup(p,t):
    """thumb up with the watch hand, two friendly nods, the other arm hangs"""
    b=S(2*t); n=max(0.,S(2*t))**1.7; body(p,1.5+1.5*n,-1.5,3,.5*b,.004+.006*n,(1.0+4.5*n,-4,3),(-.004,0)); thumb(p,.5+.5*S(2*t+.4)); swing(p,'.R',3*S(t),2.0,b); p.legs()
def celebrate(p,t):
    """Details/Celebrate.png: right fist up, left thumb up, he bounces in his knees; both shoes stay where they are"""
    a=2*t; d=.5-.5*C(a); u=1-d; k=S(t); l=S(a-.5); body(p,-1.0+2.5*d,3.0+2.0*k,2+2*k,.6*C(a),.004+.026*d,(-2.0+3.5*d,8+3*k,2+2*k),(.010*k,.004*d),0,.8*k)
    reach(p,'.R',(-.412-.012*k,-.150,1.436+.022*u-.020*d),(-.374,-.046,1.271+.015*u),finger=(-.27+.10*k,-.12,1),back=(-.10,1,.08),hand='fist',shrug=24+3*u,fwd=4); thumb(p,.5+.5*l); p.legs()
def clap(p,t):
    """hands meet at a quarter and at three quarters of the clip, where the game plays the sound"""
    d=.5+.5*C(2*t); b=C(2*t); body(p,2.0-1.5*b,1.2*S(t),1.5*S(t),.3*b,.006+.004*(1-d),(1.0+1.8*b,3*S(t),2*S(t)))
    for S_,s in (('.L',1),('.R',-1)):
        lo=0 if s>0 else .014; q=p.at('chest',(s*(.050+.105*d),-.318+.030*d,1.040+.010*d-lo)); p.arm(S_,wrist=tuple(q),pole=(s*1.,.45,-.75),finger=(-s*(.10-.32*d),-.62,.78),back=(s*1,-.10-.40*d,.16),hand='clap',shrug=3,fwd=10)
    p.legs()
def lean(p,t):
    """Details/Lean.png: bends down to the cat, hands on his knees, looks up at it"""
    b=S(t); body(p,41+.8*b,11,6,b,.040,(17+.6*b,4+1.5*S(t),3),(.018,.100),.12,1); p.off['neck']=(.012,-.006,-.042)
    for S_,s in (('.L',1),('.R',-1)):
        L=s>0; w=(.243,-.162,.612) if L else (-.186,-.166,.624); p.arm(S_,wrist=w,pole=(s*1.,.55,.10),finger=(s*.05,-.20 if L else -.06,-1),back=(s*(.12 if L else .35),-1,.20),hand='knee',shrug=8 if L else -9,fwd=14,auto=0)
    p.legs()
try: import sal_seat as SEAT; CAR=(('Drive',90,SEAT.drive,3),('Cheer',42,SEAT.cheer,1))
except ImportError: CAR=()
CLIPS=(('Neutral',90,neutral,3),('Idle',120,idle,3),('Wave',60,wave,2),('WaveBig',60,wavebig,2),('Clap',24,clap,1),('ThumbsUp',60,thumbsup,2),('Celebrate',48,celebrate,2),('Lean',90,lean,3))+CAR
