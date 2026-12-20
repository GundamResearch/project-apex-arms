"""BP. Eligibility of a tooth site on a three-link chain.
The arm and jaw pose feasibility are distinct. These are sagittal certificates.
"""
from traits_io import *
from functools import lru_cache
import numpy as np,pandas as pd
BP=OUT/'bite'
DATA=get(T/'jaw_facts.json')
LM=np.array([DATA[k] for k in ('base','middle','end')])[:,[0,2]]
SH=np.array(DATA['shoulder'])[[0,2]]
DENT=np.array(DATA['dental_xz'])
Q=LM-SH
TEETH=DENT-LM[-1]
BENDS=np.deg2rad([[20,20,20],[35,35,35],[50,55,50]])
SETS={k['n']:np.array(k['indices']) for k in DATA['subsets']}
def rad(z):return np.arctan2(z[...,1],z[...,0])
def angle(v):return (v+np.pi)%(2*np.pi)-np.pi
def phase(t):return np.stack([np.cos(t),np.sin(t)],-1)
D=np.diff(LM,axis=0)
D0,D1=np.linalg.norm(D,axis=1)
R0,R1=rad(D)
THETA=R1-R0
def limits(bends,nl=1.,depth=1.,teeth=TEETH):
    """Min attained at a corner when |theta|+|phi| < pi, theta range contains
    both signs and the possible dental directions lie within a half circle.
    For general input, use independent cosine minima as conservative envelope.
    """
    a,b=nl*D0,nl*D1
    u=teeth*np.array([1.,depth]);c=np.linalg.norm(u,axis=1)
    theta=THETA;phi=rad(u)-R1
    t=abs(theta)+bends[1];p=abs(phi)+bends[2]
    coarse=np.sqrt(np.maximum(0.,a*a+b*b+c*c+2*a*b*np.cos(min(t,np.pi))+2*b*c*np.cos(np.minimum(p,np.pi))+2*a*c*np.cos(np.minimum(t+p,np.pi))))
    assert np.max(t+p)<np.pi
    # With theta fixed, |a + b e^it + c e^i(t+f)|^2 is a shifted cosine.
    # The phase shift t - arg(a+b e^it) lies between 0 and t, so it has
    # no minimum in this open interval. Likewise at fixed phi.
    pts=[]
    for v in (theta-bends[1],theta+bends[1]):
        for w in (phi-bends[2],phi+bends[2]):
            pts.append(np.abs(a+b*np.exp(1j*v)+c*np.exp(1j*(v+w))))
    mins=np.min(pts,axis=0)
    assert np.min(mins-coarse)>-1.e-10
    ix=np.argmin(mins)
    return dict(rmin=float(mins[ix]),idx=int(ix),rmax=float(a+b+c.max()),loose=float(coarse.min()),bound=np.rad2deg(max(t+p)))
def envelope():
    return pd.DataFrame([dict(level=j,neck=s,depth=w,**limits(k,s,w)) for j,k in enumerate(BENDS) for s in (.85,1.,1.15) for w in (.88,1.,1.12)])
def solve(gap,drop,nl,depth,bends,teeth,candidates):
    """Try each dental apex and middle bend. Solve either orientation branch exactly."""
    x,y,a,h=np.broadcast_arrays(gap-Q[0,0],-drop-Q[0,1],nl,depth)
    radius2=x*x+y*y;target=np.arctan2(y,x)
    ok=np.zeros(x.shape,bool)
    witness=np.zeros(x.shape+(4,))
    for q in teeth:
        c0,c1=TEETH[q];v=c1*h
        c=np.hypot(c0,v);phi=np.arctan2(v,c0)-R1
        for bend in candidates:
            j=THETA+bend;z=D0+D1*np.exp(1j*j)
            t=abs(z)*a;u=np.angle(z)
            w=(radius2-t*t-c*c)/(2.*t*c)
            for side in (-1.,1.):
                rel=side*np.arccos(np.clip(w,-1.,1.))
                az=target-u-np.arctan2(c*np.sin(rel),t+c*w)
                delta=angle(az-R0)
                dd=angle(u+rel-j-phi)
                good=(abs(w)<=1.)&(abs(delta)<=bends[0])&(abs(dd)<=bends[2])
                use=good&~ok
                witness[use,0]=q;witness[use,1]=delta[use];witness[use,2]=bend;witness[use,3]=dd[use]
                ok|=good
    return ok,witness
def forward(w,nl,depth):
    i,t,a,b=w.T
    v=TEETH[i.astype(int)]*np.column_stack([np.ones(len(depth)),depth])
    return Q[0]+D0*nl[:,None]*phase(t+R0)+D1*nl[:,None]*phase(t+a+R1)+np.linalg.norm(v,axis=1)[:,None]*phase(t+a+b+rad(v))
if __name__=='__main__':
    print('base',Q[0],'segments',D0,D1,np.degrees([R0,R1,THETA]))
    v=envelope();print(v.query("neck==1 & depth==1").round(5))
