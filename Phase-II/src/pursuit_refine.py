"""CL. Resolve close contacts for the recorded FP64 sequence of controls.
Complex ball integration of the exact polynomial-velocity, quadratic-heading arc.
This does not certify the decisions of an exact-real feedback controller.
"""
from pursuit import *
from flint import ctx,arb,acb,acb_poly
from math import factorial
def number(x):return arb(float(x))
def envelope(pos,initial,omega,yaw,accel,beta,step,tip,order=32):
    I=acb(0,1)
    D=acb_poly([0,I*omega,I*beta/2])
    E=u=acb_poly([1])
    for j in range(1,order+1):
        u=u*D*(arb(1)/j);E=E+u
    # Uniform remainder for exp(i times a real phase) via the integral remainder.
    phase=abs(omega)*step+abs(beta)*step**2/2
    speed=abs(initial)+step*abs(accel)
    maxrate=abs(omega)+step*abs(beta)
    err=(step*speed*phase**(order+1)/factorial(order+1)).upper()
    guard=arb(0,err)
    polynomial=(E*acb_poly([initial,accel])).integral()*(I*yaw).exp()
    def read(t,reach=tip):
        v=initial+accel*t
        w=omega+beta*t
        psi=yaw+omega*t+beta*t*t/2
        turn=(I*psi).exp()
        centre=pos+polynomial(t)+acb(guard,guard)
        point=centre+reach*turn
        velocity=turn*(v+I*reach*w)
        return point,velocity
    end=(read(step,arb(0))[0],initial+accel*step,omega+beta*step,yaw+omega*step+beta*step**2/2)
    return read,end,speed+tip*maxrate,abs(accel)+maxrate*speed+tip*(abs(beta)+maxrate**2)
def refine(x,menu,horizon=4.,bits=160):
    ctx.prec=bits
    raw,trace=pursuit(x,menu,horizon,device=False,trace=True)
    frame=trace[0,0];used=int(np.isfinite(frame[:,0]).sum())-1
    h=number(x[22]);rad=number(x[15]);L=number(x[14])
    p=(acb(0),number(x[18]),arb(0),arb(0))
    q=(acb(L+rad+number(x[16]),number(x[17])),number(x[19]),arb(0),number(x[30]))
    count=0;best=1.e10;closest=None
    result=dict(precision=bits,original=int(raw[0,0,0]),ambiguous=int(raw[0,0,12]))
    def check(i,left,right,depth):
        nonlocal count,best,closest
        count+=1
        t=(left+right)/2.;u=number(t)
        a,b=s1(u);c,d=s2(u);r=a-c
        gap=abs(r)-rad
        if float(gap.upper())<best:
            best=float(gap.upper());closest=float(i*x[22]+t)
        if gap<0:
            result.update(time_s=float(i*x[22]+t),distance_minus_radius=str(gap),half_width=float(gap.rad()))
            return 1
        half=number((right-left)/2.)
        # f=distance^2-radius^2, f''=2 |v|^2+2 r.a >= -2 |r| A
        slope=2*abs((r.conjugate()*(b-d)).real)
        bound=abs(r)**2-rad**2-slope*half-(abs(r)+half*(v1+v2))*(g1+g2)*half**2
        if bound>0:return 0
        if depth<1:return -1
        x1=check(i,left,t,depth-1)
        if x1==1:return 1
        x2=check(i,t,right,depth-1)
        if x2==1:return 1
        return min(x1,x2)
    pending=False
    for i in range(used):
        s1,p,v1,g1=envelope(*p,number(frame[i,11]),number(frame[i,12]),h,L)
        s2,q,v2,g2=envelope(*q,number(frame[i,13]),number(frame[i,14]),h,arb(0))
        r=check(i,0.,float(h),36)
        if r==1:break
        pending|=r<0
    result.update(checked=count,steps=used,answer=1 if r==1 else -1 if pending or used*x[22]<horizon else 0,
        sampled_gap=best,at=closest)
    return result
def sample():
    a=design(**sector(raw_points(13,8751)),h=.25,lag=.75,law=1,rule=0,slowdown=.30,reverse=1.5)[6106]
    m=actions(angles=(0.,-7.5,7.5,-27.,27.),throttle=(1.,.56))[17]
    w=refine(a,m);assert w['answer']==1 and w['ambiguous']
    straight=design(entry=1.,evade=1.,gap=np.array([1.,1.]),phi=0.,prey_params={'speed':.66})
    straight[:,16]=4.*(straight[:,0]-straight[:,7])+np.array([-1.e-9,1.e-9])
    controls=[refine(x,actions([0.])[0]) for x in straight]
    assert [v['answer'] for v in controls]==[1,0]
    put(CL/'exception.json',dict(suite=1,index=6106,action=17,exception=w,controls=controls))
    print(w)
if __name__=='__main__':sample()
