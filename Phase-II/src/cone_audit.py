"""BZ2b. Separate direct rotations, trigonometric perturbations and coefficient checks."""
import axis_cone as m
from axis_cone import *
import random
from scipy.spatial.transform import Rotation
from steer_arm import turnvector,geom,Shift
def direct(c,a,j):
    b=Shift(step=c['step'],increase=c['extra'],gap=c['gap'])
    z=b if c['slope'] is None else Shift(step=c['step'],increase=c['extra'],gap=c['gap'],fraction=c['slope'])
    O,p,q,_,u,v,w,_=geom()
    x=bones()[2][0][j]-O-p-q
    # Independent axis-angle multiplication on vectors in the world frame.
    s,e,t,tilt,psi=np.broadcast_arrays(*a.T)
    h=turnvector(0.,0.)
    forv=np.array([0.,0.,1.]);g=forv-h[2]*h;g/=np.linalg.norm(g)
    k=np.cross(h,g)
    axis=np.cos(tilt)[:,None]*h+np.sin(tilt)[:,None]*(np.cos(psi)[:,None]*g+np.sin(psi)[:,None]*k)
    R=lambda z,f:Rotation.from_rotvec(z[:,None]*f)
    res=R(s,axis).apply(z.lengths[0]*p+R(e,v).apply(z.lengths[1]*q+z.delta+R(t,w).apply(x)))
    return (O+res)[:,1]
def check():
    rng=np.random.default_rng(240913)
    index=get(BZ/'cover.json')
    g=[row for row in index['rows'] if row['nodes']>0]
    maxy=maxh=maxdx=0.;tries=0
    for cell in range(1024):
        z=g[rng.integers(len(g))]
        c={key:z[key] for key in case_shape()}
        low,hi=np.deg2rad(np.asarray(domain(c,z['low']),'d').T)
        dx=(hi-low)*rng.uniform(.001,.40,5)*10**rng.uniform(-3.,0.)
        pos=rng.uniform(low+dx,hi-dx)
        h=[val(v) for v in dx]
        F=field(*links(c),*tuple(val(v) for v in pos))
        upper=worst([F[0]]+[(w*d,mul(d,x)) for (w,x),d in zip(F[1:],h)],independent=True)
        p,q,axes=links(c)
        D=A(scale_bound()[2]).sqrt()/U0+val('1e-12')
        H=curvature(norm(p)+norm(q)+D,norm(q)+D,D,min(A(1),rad(z['low'])))
        remainder=float((sum(h[i]*sum(w*e for w,e in zip(r,h)) for i,r in enumerate(H))/2).upper())
        j=int(rng.choice([z['point'] or 0,int(rng.integers(len(vertices())))]))
        val0=np.array([float(y.mid()) for y in dot_at(F,j)])
        steps=np.eye(5)*1.e-5
        u=direct(c,np.vstack([pos,pos+steps,pos-steps]),j)
        maxy=max(maxy,abs(val0[0]-u[0]))
        maxdx=max(maxdx,max(abs(val0[1:]-(u[1:6]-u[6:])/2.e-5)))
        draws=rng.uniform(-1.,1.,(32,5))*dx
        t=direct(c,pos+draws,j)
        dif=abs(t-val0[0]-draws@val0[1:]).max()
        assert dif<=remainder+1.e-13 and t.max()<=float(upper.upper())+remainder+1.e-13
        maxh=max(maxh,(dif-1.e-13)/max(1.e-30,remainder))
        tries+=len(t)
    assert maxy<1.e-12 and maxdx<1.e-9 and 0<maxh<1
    v=next(x for x in index['rows'] if x['high'] is None)
    c={key:v[key] for key in case_shape()}
    allaxes,tr=proof(c,180.,independent=True)
    ref=BZ/'sphere.bin'
    ref.write_bytes(zlib.compress(tr,9));a,b=proof(c,180.,trace=zlib.decompress(ref.read_bytes()))
    assert a==allaxes and b==tr
    try:
        proof(case_shape(),6.106,limit=3500)
    except ArithmeticError:
        control='refused'
    else:raise AssertionError
    r=dict(seed=240913,cells=cell+1,perturbations=tries,value_error=maxy,derivative_error=maxdx,
           largest_fraction=maxh,full_sphere=c|allaxes,sha=sha(ref),above_boundary_control=control)
    print(r,flush=True);put(BZ/'checks.json',r)
if __name__=='__main__':check()
