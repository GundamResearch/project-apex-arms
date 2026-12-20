"""Find likely active constraints of the four-command transition. No proof from optimization."""
import numpy as np
from size_scout import needed,basis,command,fl
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from functools import lru_cache
from io_apex import *
from axis_confusion import points
OUT0=OUT/'object/allocation/axis_choice/apposition/size/threshold'
GUESS=np.array([19.9,12.0875,8.4875,5.9,307.5,322.25,325.25,336.75,45.88,58.25,69.7,189.])
@lru_cache(maxsize=1)
def init():
    p,v,u,w=needed()
    g=np.cross(fl(p.e),fl(p.b)+points()[13278]/1.e6)
    F=np.array([0.,float(p.y),float(p.z)])
    return v,float(p.o[1]),g,F,fl(p.tissue),u,w
def evaluate(z,ang=60,jpts=None,arm=1):
    v,o,g,F,G,u,w=init()
    d,q,s,e=z[:4],z[4:8],z[8:11],z[-1]
    l=np.r_[30.,s-1];h=np.r_[s+1,80.]
    t=np.deg2rad(np.arange(ang)*(360/ang))
    a=command(d[:,None],q[:,None],.1*np.cos(t),.1*np.sin(t))
    a=a.reshape(-1,3)
    b=v[1]-(a@v)*a[:,1]
    c=np.cross(a,v)[:,1]
    def theta(m):
        r=(np.repeat(m,ang)*3/(4*np.pi*950*.49))**(1/3)
        h=-r/(1+(.7*np.tan(np.deg2rad(2)))**2)**.5-o-v[1]
        return 2*np.arctan(h/(c+np.sqrt(np.maximum(0,c*c-(2*b+h)*h))))
    low,high=theta(l),theta(h)
    M=Rotation.from_rotvec(high[:,None]*a).as_matrix()
    load=(M@g)@F+(M@G)[:,2]*arm
    K=Rotation.from_rotvec(low[:,None]*a).as_matrix()
    gap=[];ids=[]
    for i in range(4):
        r=range(len(u)) if jpts is None else jpts[i]
        delta=u[r]@K[ang*i:ang*(i+1)].transpose(0,2,1)-w[r]
        vv=np.einsum('ijk,ijk->ij',delta,delta)*1e6
        r0=np.argsort(vv.min(0))[:16]
        gap.append(np.sqrt(vv.min(1)));ids.append(r0)
    a=np.stack([60-np.rad2deg(low),e-abs(load),np.concatenate(gap)-10],axis=1).reshape(4,ang,3)
    return a.min(1),np.argmin(a,1)*(360/ang),ids
def solve(guess=GUESS,arm=1,reserve=(0,0,0)):
    z=guess.copy()
    for n in [18,72,180]:
        _,_,pts=evaluate(z,n,arm=arm)
        def con(x):return (evaluate(x,n,pts,arm=arm)[0]-reserve).ravel()
        opt=minimize(lambda p:p[-1],z,method='SLSQP',bounds=[(4.,19.9)]*4+[(296.,360.)]*4+[(43.,48.),(55.,62.),(67.,72.),(160.,240.)],constraints=[dict(type='ineq',fun=con)],options=dict(maxiter=120,eps=1.e-6,ftol=1.e-10))
        z=opt.x
    report,pick,_=evaluate(z,360,arm=arm)
    return dict(inputs=z.tolist(),slack=report.tolist(),direction=pick.tolist(),success=bool(opt.success),iters=opt.nit,reserve=list(reserve),arm=arm)
def run():
    OUT0.mkdir(exist_ok=True)
    rows=[]
    for digits in [0,.02,.01,.005,.002,.001]:
        a=solve(reserve=np.array([1.,0.,.25])*digits)
        print(digits,np.array(a['inputs']).round(7),np.array(a['slack']).min(0).round(7),np.array(a['direction']).astype('i').tolist(),flush=True)
        rows.append(a)
    put(OUT0/'proposals.json',rows)
if __name__=='__main__':run()
