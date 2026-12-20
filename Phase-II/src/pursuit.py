"""CL. Two moving bodies and a finite steering library. Exploratory planar projection."""
import anatomy as an
from io_apex import *
from moments import cpu,gpu,cp,sync,ptr,ct,model,Meter
from scipy.stats import qmc
from functools import lru_cache
import numpy as np
from time import perf_counter
CL=OUT/'encounter'
G=9.80665
BODY='speed accel brake lateral omega yaw power'.split()
INPUTS=[p+x for p in ('h_','q_') for x in BODY]+('nose target gap offset v0h v0q phi reverse h lag_steps lead gain law_pursuit coupling prey_pace swivel heading slowdown').split()
OUTPUTS='contact min_lower min_upper witness positive negative rotation_in rotation_out translation yaw power refine ambiguous'.split()
LOG='time x y psi v omega prey_x prey_y prey_psi prey_v prey_omega a b prey_a prey_b distance'.split()
COMMAND='pre_aim throttle sign refine'.split()
def code():
    return '\n'.join((ROOT/'src'/k).read_text(encoding='utf8') for k in ['types.h','pursuit.h'])
@lru_cache(maxsize=4)
def compiled(device=True,vector=True):
    src=code()
    if device:return gpu(src,['pursue'])[0]
    f=cpu(src,vector).pursue
    f.restype=None
    return f
def pursuit(x,menu,horizon=4.,device=True,trace=False,simd=True):
    d=np.ascontiguousarray(np.atleast_2d(x),dtype='d')
    m=np.ascontiguousarray(np.atleast_2d(menu),dtype='d')
    assert d.shape[1]==len(INPUTS)==32 and m.shape[1]==4 and np.isfinite(d).all() and np.isfinite(m).all()
    steps=int(round(horizon/d[0,22]))
    assert 0.<d[0,22]<=.25 and steps>0
    assert np.allclose(d[:,22]*steps,horizon,atol=1.e-12,rtol=0.) and np.all(d[:,23]==np.round(d[:,23]))
    assert ((d[:,:14]>0.).all() and (d[:,18:20]>=0.).all() and (d[:,18]<=d[:,0]+1.e-12).all()
            and (d[:,19]<=d[:,7]+1.e-12).all() and (d[:,14:17]>=0.).all())
    assert (np.abs(m[:,2])==1.).all() and (m[:,1]>=0.).all() and (m[:,1]<=1.).all()
    n=len(d)*len(m);assert 0<n<2**31
    shape=(len(d),len(m),len(OUTPUTS));frame=(len(d),len(m),steps+1,len(LOG)) if trace else (1,)
    f=compiled(device,simd)
    if device:
        a=cp.asarray(d);b=cp.asarray(m);out=cp.empty(shape,'d');detail=cp.full(frame,np.nan,dtype='d')
        f(((n+127)//128,),(128,),(a,b,np.int32(len(m)),np.int32(steps),out,np.int32(trace),detail,np.int32(n)))
        out=out.get();detail=detail.get()
    else:
        out=np.empty(shape);detail=np.full(frame,np.nan)
        f(ptr(d),ptr(m),ct.c_int(len(m)),ct.c_int(steps),ptr(out),ct.c_int(trace),ptr(detail),ct.c_int(n))
    assert np.isfinite(out).all() and (out[:,:,1]<=out[:,:,2]).all() and np.max(out[:,:,8:11])<=1.+1.e-10
    np.testing.assert_array_equal(out[:,:,2]<=d[:,None,15],out[:,:,0]>0)
    assert ((out[:,:,12]!=0)|(out[:,:,0]>0)|(out[:,:,1]>d[:,None,15])).all()
    return (out,detail) if trace else out
def hunter(g=None,v=1.,yaw=1.,reach=1.,force=1.,power=1.,risk=1.):
    if g is None:g=an.G0
    g=np.asarray(g).reshape(-1,an.NG)
    z=an.tensor(g)
    scale=np.exp(g[:,0]/3.)
    # An adopted dimensionless propulsion transfer. No physiological fit.
    torque=.78*z['w']+.22*np.exp(2*g[:,11])*z['F']/an.MT
    drive=torque*an.H0/z['hip']
    medial=force*drive
    # Relative lever and muscle envelope. Angular acceleration = moment / yaw inertia.
    moment=.45*G*.521755*scale*z['kg']*medial
    a=moment/z['yaw']*yaw
    nose=reach*((an.REF['head_x']+(np.exp(g[:,13])-1.)*an.SPAN)*scale-z['cx'])
    V=np.sqrt(G*z['hip'])*v*risk
    W=.58*np.sqrt(G/z['hip'])*np.sqrt(an.base_swing()/(z['swing']/np.maximum(.01,z['kg']/an.M0*scale**2)))
    return np.stack([V,.18*G*medial,.27*G*medial,.27*G*medial,W,a,
              power*8.*(z['muscle']/z['kg'])/.5],1),nose,z
def targets(m,f=.56,defense=.24,speed=1.,force=1.,yaw=1.,height=1.,radius=1.):
    # No direct measurement of these prey. The selected proxy for speed
    # uses the same exponents as animal.h. The size scale is changed separately.
    m,f,defense,speed,force,yaw,height,radius=np.broadcast_arrays(m,f,defense,speed,force,yaw,height,radius)
    m=np.atleast_1d(m)
    bulk=(1.-.235*defense)*(.64+.79*f)*(m/1000.)**(-.132)
    Q=speed*np.sqrt(G*an.H0)*bulk
    H=height*1.84*(m/1000.)**(1./3.)
    scale=force*bulk
    moment=.47*G*.19*H*scale
    alpha=yaw*moment/(.23*H*H)
    br=radius*.65*(m/1000.)**(1./3.)
    return np.stack([Q,.235*G*scale,.295*G*scale,.32*G*scale,.68*np.sqrt(G/H),alpha,10.*scale],1),br
def design(g=None,m=1000.,f=.56,defense=.24,gap=1.5,offset=0.,entry=.82,evade=.45,phi=65.,reverse=100.,
         h=.125,lag=.5,lead=.65,gain=3.,rule=1,law=0,pace=1.,heading=0.,slowdown=0.,hunter_params=None,prey_params=None):
    if hunter_params is None:hunter_params={}
    if prey_params is None:prey_params={}
    p,nose,v=hunter(g,**hunter_params);q,r=targets(m,f,defense,**prey_params)
    step=np.asarray(lag)/h
    assert np.max(abs(step-np.rint(step)))<1.e-12
    arrays=[*p.T,*q.T,nose,r,gap,offset,entry*p[:,0],evade*q[:,0],np.deg2rad(phi),reverse,h,np.rint(step),
            lead,gain,rule,law,pace,0.,np.deg2rad(heading),slowdown]
    out=np.stack(np.broadcast_arrays(*arrays),1)
    assert out.shape[1]==32
    return out
def actions(angles=(0.,-15.,15.,-45.,45.),throttle=(1.,),level=3):
    return np.array([[np.deg2rad(a),t,d,level] for t in throttle for a in angles for d in [1.,-1.]],'d')
def raw_points(log2size=12,seed=91038,randomised=True):return qmc.Sobol(d=11,scramble=randomised,seed=seed).random_base2(log2size)
def sector(u):
    return dict(m=800.*(4500./800.)**u[:,0],f=.36+.38*u[:,1],defense=.12+.42*u[:,2],
         gap=.2+4.8*u[:,3],offset=1.6*(u[:,4]-.5),entry=.57+.43*u[:,5],evade=.12+.72*u[:,6],
         phi=20.+72.*u[:,7],heading=30.*(u[:,8]-.5),
         prey_params=dict(force=.72+.56*u[:,9],speed=.8+.4*u[:,10]))
def sets(a):return a[...,0].astype('u1').reshape(len(a),-1,2)
def flags(s):
    plus=np.any(s[:,:,0],1);minus=np.any(s[:,:,1],1)
    both=plus&minus;either=plus|minus
    intersection=np.any(s[:,:,0]&s[:,:,1],1)
    result=np.stack([~either,either&~both,intersection,both&~intersection],-1)
    assert (result.sum(1)==1).all()
    return result
if __name__=='__main__':
    print(design()[0],flush=True)
    x=design(**sector(raw_points(11)));m=actions(throttle=(1.,.56))
    for dev in [False,True]:
        start=perf_counter()
        v=pursuit(x,m,device=dev)
        print(dev,flags(sets(v)).sum(0),v[...,12].sum(),v[...,8:11].max(),perf_counter()-start,flush=True)
        if not dev:r=v
        else:
            print('errors',abs(r-v).max((0,1)))
            print('registers',compiled().num_regs)
