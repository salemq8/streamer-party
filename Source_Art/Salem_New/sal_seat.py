"""Salem in his kart: the clips 'Drive' (90 frames) and 'Cheer' (42 frames), 30 frames a second, t runs 0..2 pi and loops. sal_clips.py imports this file at its end, so sal_clips may only be imported inside functions here.
The numbers of the seat, the wheel and the grip are in sal_ride.py (CAR), the twin of KartDriverRig: the clip already sits the way the game will seat him, so nothing jumps when the game takes over the hands or lets go of them."""
import math, numpy as np, sal_pose as PO, sal_ride as SR
import sal_hand as SH
S,C,PI=math.sin,math.cos,math.pi
GRIP=dict(curl=[[30.1,24.6,18.9],[40.3,27.1,17.4],[37.6,15.7,10.7],[26.3,12.0,8.0]],spread=-10.,thumb=[SH.az(-58.3,-53.5),SH.az(-72.3,-56.2),SH.az(-86.5,-54.4)])      # his hand round the rim of the kart: the game holds it straight across the fingers, SH's 'grip' is for a tube that lies slanted in the hand. Fitted so that every finger lies on the rubber at any lock (ride_clear.py grip)
def atwheel(p,c,wt=0.):
    """both hands round the rim, as the game puts them -> arguments for p.arm(). The breath makes the chest one percent larger, the hands must not swim with it"""
    o=np.array(c['seat'])/c['size']-SR.M@p.pos('pelvis'); m=p.pos('chest'); k=p.scale.get('chest',1); out={}
    for S_,sd in (('.L',-1),('.R',1)): w,f,b=SR.hold(c,sd,wt); q=c['pole']; w=(w/c['size']-o)@SR.M; out[S_]=dict(wrist=tuple(m+(w-m)/k),pole=tuple(np.array([sd*q[0],q[1],q[2]])@SR.M),finger=tuple(f@SR.M),back=tuple(b@SR.M))
    return out
def pedals(p,c):
    """both feet where the game puts them"""
    o=np.array(c['seat'])/c['size']-SR.M@p.pos('pelvis')
    for S_,sd in (('.L',-1),('.R',1)): q=c['kneepole']; p.leg(S_,(SR.ankle(c,sd)/c['size']-o)@SR.M,np.array([sd*q[0],q[1],q[2]])@SR.M,SR.M.T@SR.footturn(c,sd)@SR.M)
def sitting(p,c,b=0.,pel=-3.,sp=6.,ch=6.,hd=(-1.,0,0),side=0.,tw=0.,sink=0.,air=.010):
    """hips tipped back into the seat, the back above them; the degrees the game adds to the spine (lean) are already in here, so that arms and head are right in the car, and are taken out again at the end (release). hd: head against the world: nod down, tilt to his left, turn to his left. air: how much the chest grows with a breath (the game measures his arms without it, so at the wheel it must stay small: the hands would swim on the rim)"""
    p.loc=np.array([0,0,-sink]); p.turn('pelvis',x=pel); p.turn('spine',x=sp+c['lean']+.35*b,y=.5*side,z=.5*tw); p.turn('chest',x=ch-.8*b,y=.5*side,z=.5*tw); H=PO.E(x=hd[0],y=hd[1],z=hd[2]); q=p.d('chest'); p.D['neck']=PO.half(H@q.T,.42)@q; p.D['head']=H; k=1+air*b; p.scale['chest']=k; p.scale['neck']=1/k
def release(p,c):
    X=PO.E(x=-c['lean'])
    for n in PO.BL:
        m=n
        while m and m!='spine': m=PO.PA[m]
        if m: p.D[n]=X@p.d(n)
def drive(p,t):
    """at the wheel: relaxed and in a good mood, both hands round the rim, small breaths, the weight goes slowly from one side to the other and back, the head looks ahead"""
    c=SR.CAR; b=S(2*t); sitting(p,c,b,hd=(-1.2-.9*b,1.6*S(t+.2),3.6*S(t+.5)),side=2.6*S(t+1),tw=2.*S(t),air=.003)
    for S_,a in atwheel(p,c).items(): p.arm(S_,hand=GRIP,**a)
    pedals(p,c); release(p,c)
def cheer(p,t):
    """Details/Celebrate.png, still in the seat: right fist up, left thumb up with the red watch, he bounces twice"""
    import sal_clips as CL
    c=SR.CAR; a=2*t; d=.5-.5*C(a); u=1-d; k=S(t); l=S(a-.5); sitting(p,c,.6*C(a),sp=3+2*d,ch=0+2*d,hd=(-3+3.5*d,9+3*k,2+2*k),side=3+2*k,tw=2+2*k)
    q=p.at('chest',(-.412-.012*k,-.150,1.434+.030*u-.026*d)); p.arm('.R',wrist=tuple(q),pole=(-1,-.6,-.5),finger=(-.12+.10*k,-.10,1),back=(-.10,1,.08),hand='fist',shrug=24+3*u,fwd=4); CL.thumb(p,.5+.5*l); pedals(p,c); release(p,c)
