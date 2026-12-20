"""CL1. Independent trajectory propagation, controller search, contact and invariant audits."""
from pursuit import *
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize_scalar
from math import factorial
def derivative(n,w,b):
    return factorial(n)*sum(w**(n-2*j)*(b/2)**j/(factorial(n-2*j)*factorial(j)) for j in range(n//2+1))
def quadrature_bound(x,horizon):
    # Bounds on displacement in exact arithmetic given the actual control sequence,
    # conditional on the rate limits. Sum inequalities on 4-node Gauss intervals.
    y=np.asarray(x).reshape(-1,32)
    step=y[:,22]/np.ceil(y[:,22]/.125)
    bound=0.
    for j in [0,7]:
        v,a,d,_,w,b,_=y[:,j:j+7].T
        scale=v*derivative(8,w,b)+8*np.maximum(a,d)*derivative(7,w,b)
        bound=bound+horizon*step**8*scale*factorial(4)**4/(9*factorial(8)**3)
    return float(bound.max())
NODES,WEIGHTS=leggauss(16)
def motion(loc,v,w,psi,ctrl,delta):
    a,b=ctrl
    t=np.expand_dims(delta,axis=-1)*((NODES+1)/2)
    theta=psi[...,None]+w[...,None]*t+b[...,None]*t*t/2
    vel=(v[...,None]+a[...,None]*t)*np.exp(1j*theta)
    z=loc+np.sum(vel*WEIGHTS,axis=-1)*delta*.5
    return z,np.maximum(0.,v+delta*a),w+delta*b,psi+w*delta+.5*b*delta**2
def command(r,state,goal,pace,m,h,law):
    # No quadratic formula here. The maximal admissible positive command
    # is computed by interval bisection on dimensionless force inequalities.
    _,v,w,theta=state
    V,A,D,B,W,Y,P=m
    diff=np.angle(np.exp(1j*(goal-theta)))
    maximum=np.minimum(W,B*np.where(law==2,.90,1.)/np.maximum(v,1.e-10))
    demand=np.sign(diff)*np.minimum(np.minimum(r*np.abs(diff),np.sqrt(2.*Y*np.abs(diff))),maximum)
    nxt=np.minimum(np.maximum(demand,w-h*Y),w+h*Y)
    upper=np.maximum(abs(nxt),abs(w))
    tighten=.95*Y*h*np.sqrt(np.maximum(0.,1.-(upper*v/B)**2))
    nxt=np.where(law==2,np.clip(nxt,w-tighten,w+tighten),nxt)
    b=(nxt-w)/h
    upper=np.maximum(abs(w),abs(nxt))
    sign=np.sign(pace*V-v)
    lo=np.zeros_like(v);hi=np.minimum(abs(pace*V-v)/h,np.where(sign>=0.,A,D))
    for _ in range(48):
        mid=(lo+hi)/2.
        vmax=v+h*mid*(sign>=0.)
        t=mid/np.where(sign>=0.,A,D)
        side=vmax*upper/B
        capacity=np.where(law==1,np.maximum(t,side),np.sqrt(t*t+side*side+np.where(law==2,(b/Y)**2,0.)))
        valid=(capacity<=1.+4.e-16)&((sign<=0)|(vmax*mid<=P))&((law!=2)|(side<=.9+4.e-16))
        hi=np.where(valid,hi,mid);lo=np.where(valid,mid,lo)
    # Reject a possible false sliver of horizontal force where all of the
    # shared budget is consumed by steering to the precision of the control law.
    nonprop=(upper*v/B)**2+np.where(law==2,(b/Y)**2,0.)
    return sign*np.where((law!=1)&(nonprop>1.-1.e-12),0.,lo),b
def numerical(y,cmd,horizon):
    q=np.repeat(y,len(cmd),axis=0)
    c=np.tile(cmd,(len(y),1))
    step=q[0,22];steps=int(round(horizon/step))
    lag=int(q[0,23]);L=q[:,14];gain=q[:,25];law=q[:,27]
    assert (q[:,23]==lag).all()
    zeros=np.zeros(len(q));x=(zeros+0j,q[:,18],zeros,zeros)
    target=(L+q[:,15]+q[:,16]+1j*q[:,17],q[:,19],zeros,q[:,30])
    origin=np.angle(target[0]);history=[];past=[]
    for j in range(steps):
        past.append(target)
        if j<lag:goal=origin+c[:,0];pace=c[:,1]
        else:
            loc,speed,_,theta=past[j-lag]
            ahead=np.minimum(q[:,24],np.maximum(abs(loc-x[0])-L,0.)/np.maximum(.5,x[1]))
            extrap=np.where(q[:,26]==0,0.,step*lag+np.where(q[:,26]==2,ahead,q[:,24]))
            goal=np.angle(loc+np.exp(1j*theta)*speed*extrap-x[0])
            pace=1.-q[:,31]*np.minimum(1.,abs(np.angle(np.exp(1j*(goal-x[3]))))/1.57)
        p=command(gain,x,goal,pace,q[:,:7].T,step,law)
        a=command(gain,target,q[:,20]*c[:,2]*np.where(step*j<q[:,21],1.,-1.),q[:,28],q[:,7:14].T,step,law)
        history.append((x,target,p,a))
        x=motion(*x,p,step);target=motion(*target,a,step)
    history.append((x,target,(zeros,zeros),(zeros,zeros)))
    return history
def closest_check(history,q,h):
    # Upper/lower reject based on 8-point sampling with a Lipschitz guard.
    # Independently minimize squared separation in suspect slices, retaining endpoints.
    n=len(q);best=np.full(n,1.e30)
    lipschitz=q[:,0]+q[:,7]+q[:,14]*q[:,4]
    total=0
    for states in history[:-1]:
        a,b,c,d=states
        def distance(u,ix=None):
            def got(s,m):
                if ix is None:return motion(*s,m,u)
                return motion(*(r[ix] for r in s),[r[ix] for r in m],u)
            p=got(a,c);t=got(b,d)
            L=q[ix,14] if ix is not None else q[:,14]
            return abs(p[0]+L*np.exp(1j*p[3])-t[0])
        window=np.array([distance(j*h/8) for j in range(9)])
        min_dist=window.min(0);best=np.minimum(best,min_dist)
        check=np.flatnonzero((best>q[:,15])&(min_dist-lipschitz*h/16<=q[:,15]))
        for k in check:
            for j in range(8):
                if min(window[j,k],window[j+1,k])-lipschitz[k]*h/16>q[k,15]:continue
                v=minimize_scalar(lambda t:distance(t,int(k)),bounds=(j*h/8,(j+1)*h/8),method='bounded',options={'xatol':1.e-11})
                best[k]=min(best[k],v.fun);total+=1
    return best<=q[:,15],total
def audit_kinematics(x,m,out,trace,horizon=4.):
    v=np.repeat(x,len(m),0);a=out.reshape(-1,len(OUTPUTS));raw=trace.reshape(len(v),-1,len(LOG))
    h=x[0,22]
    history=numerical(x,m,horizon)
    fields=[];err=motionerr=0.;steps=0;work=0.
    for j,(p,q,u,b) in enumerate(history):
        r=raw[:,j];visible=np.isfinite(r[:,0]);steps+=visible.sum()
        def flat(s):return [s[0].real,s[0].imag,np.angle(np.exp(1j*s[3])),s[1],s[2]]
        y=np.stack(flat(p)+flat(q),1)
        if not visible.any():continue
        motionerr=max(motionerr,float(np.max(abs(y[visible]-r[visible,1:11]))))
        if j+1<len(history):
            onward=visible&np.isfinite(raw[:,j+1,0])
            if onward.any():err=max(err,float(np.max(abs(np.stack([*u,*b],1)[onward]-r[onward,11:15]))))
    # Net translational and rotational work have known endpoint differences.
    final=raw[np.arange(len(raw)),np.isfinite(raw[:,:,0]).sum(1)-1]
    work=max(float(abs((final[:,4]**2-v[:,18]**2)/2-a[:,4]+a[:,5]).max()),
             float(abs((final[:,5]**2)/2-a[:,6]+a[:,7]).max()))
    hit,brackets=closest_check(history,v,h)
    matches=int(np.sum((hit==a[:,0])|(a[:,12]==1)))
    return dict(paths=len(hit),matches=matches,brackets=brackets,states=int(steps),command=err,propagation=motionerr,
                work=work,error_bound=quadrature_bound(x,horizon),unclear=int(a[:,12].sum()))
if __name__=='__main__':
    m=actions()
    for law in range(3):
        x=design(**sector(raw_points(5)),law=law)
        a,b=pursuit(x,m,device=False,trace=True)
        print(audit_kinematics(x,m,a,b),flush=True)
