"""CN. Continuous-axis diagnostic for two required loads.
This search can exhibit an escape, never prove a negative.
"""
from motor_cover import *
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import differential_evolution
from time import perf_counter
CN=BZ/'repertoire'
@lru_cache
def ref(shift=0):
    b=build_parcel(100,shift)
    V,J,U,C=position(b,0.)
    W=condition(b)[4:]
    return V,J,U,C,W
def assess_c(tilt,azi,kg,limit=60.,ratio=.70,gamma=2.,mu=1.,extra=1.,shift=0,vid=13278,cert=False):
    V,J,U,C,W=ref(shift)
    O=J[0];pt=V[2][vid];x=pt-O;
    if vid==13278:assert np.linalg.norm(pt-J[2]-hand()[0][796,:3])<1.e-12
    tilt,azi=np.broadcast_arrays(tilt,azi);shape=tilt.shape;d,p=np.deg2rad(tilt.ravel()),np.deg2rad(azi.ravel())
    u=-U[0];v=EZ-EZ.dot(u)*u;v/=np.linalg.norm(v);w=np.cross(u,v)
    A=np.cos(d)[:,None]*u+np.sin(d)[:,None]*(np.cos(p)[:,None]*v+np.sin(p)[:,None]*w)
    a=np.deg2rad(gamma);n=np.array([0,np.cos(a),-np.sin(a)])
    r=(3*kg/(4*np.pi*950*ratio**2))**(1/3)
    target=-r/np.hypot(1,ratio*np.tan(a))
    z=(A@x)*A[:,1];b=x[1]-z;c=np.cross(A,x)[:,1]
    q=(target-O[1]-z)/np.hypot(b,c)
    angle=(np.arctan2(c,b)-np.arccos(q.clip(-1,1)))%(2*np.pi)
    M=Rotation.from_rotvec(A*angle[:,None])
    Y=J[1];e=M.apply(U[1])
    gravity=np.sum((C[1:]-Y)*W[1:,None],axis=0)*9.80665
    tau=np.cross(e,M.apply(pt-Y))
    own=np.cross(e,M.apply(gravity))@EZ
    Fz=kg*9.80665/2
    Fy=Fz*(n[1]-mu*n[2])/(mu*n[1]+n[2])*extra
    F=np.array([0,Fy,Fz])
    T=tau@F+own
    out=dict(delta=tilt.ravel(),psi=azi.ravel(),stop=np.rad2deg(angle),extra=np.maximum(0.,abs(q)-1.),t=T,gravity=own,dy=tau[:,1],dz=tau[:,2])
    for j in (0,2):
        x0=J[j]
        g=np.sum((C[j:]-x0)*W[j:,None],axis=0)*9.80665
        E=-A if j==0 else M.apply(U[j])
        L=np.cross(M.apply(pt-x0),F)+np.cross(M.apply(g),EZ)
        out['t'+str(j)]=(L*E).sum(1)
        if j==0:out['norm']=np.linalg.norm(L,axis=1)
    out['peak']=np.maximum.reduce([out['stop']/limit,abs(T)/TO[1],abs(out['t0'])/TO[0],abs(out['t2'])/TO[2],np.full(len(T),F@n/650.)])+out['extra']*10.
    if cert:
        o=M.inv().apply(n)
        out['hull']=((V[2]-pt)@o.T).max(0)
    return {k:v.reshape(shape) for k,v in out.items()}
def sample(shift=0,mu=1.,limit=60.,gamma=2.,extra=1.,full=True,lo=40.,hi=80.):
    def metric(d):
        a=assess_c(d[0],d[1],lo,limit,mu=mu,gamma=gamma,extra=extra,shift=shift)
        b=assess_c(d[0],d[1],hi,limit,mu=mu,gamma=gamma,extra=extra,shift=shift)
        return np.maximum(a['peak'],b['peak'])
    br=[(0,20.),(0.,360.)] if full else [(-20.,20.),(320.,320.)]
    p=differential_evolution(metric,br,vectorized=True,updating='deferred',seed=567921,polish=False,tol=1.e-10)
    out=dict(shift=shift,mu=mu,limit=limit,gamma=gamma,extraF=extra,free=full,lo=lo,hi=hi,peak=p.fun,d=p.x[0],phi=p.x[1])
    for nm,k in [('small_',lo),('large_',hi)]:
        a=assess_c(*p.x,k,limit,mu=mu,gamma=gamma,extra=extra,shift=shift,cert=True)
        out.update({nm+i:v.item() for i,v in a.items()})
    return out
if __name__=='__main__':
    CN.mkdir(parents=True,exist_ok=True)
    arr=[sample(**spec,full=full) for spec in [{},dict(mu=1.25),dict(limit=70.),dict(gamma=0.),dict(extra=1.025),dict(shift=-20),dict(shift=20)] for full in [False,True]]
    dump(CN/'points.csv',arr)
    print(pd.DataFrame(arr)[['shift','mu','limit','gamma','extraF','free','peak','d','phi','small_stop','large_t','small_hull','large_hull','large_norm']].round(5).to_string(index=False))
