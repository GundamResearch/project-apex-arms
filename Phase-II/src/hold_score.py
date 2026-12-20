"""BW4b. Archive every sampled state and independent checks for a fixed contact line."""
from hold import *
def oscillator(a,p,side):
    n,w,tr=p
    m=a['kg'];d=a['offset'];I=a['inertia'];g=G0;f=a['squeeze']
    gamma=m*g*d/I;omega=np.sqrt(abs(gamma))
    am=side*np.deg2rad(1.)
    k=np.sin(abs(am)*.5)
    period=4.*ellipk(k*k)/omega
    def ode(t,q):return q[1],gamma*np.sin(q[0])
    def bound(t,q):
        return min(np.rad2deg(q[0])-a['above_min'],a['above_max']-np.rad2deg(q[0]),30.-abs(np.rad2deg(q[0])))
    bound.terminal=True
    sol=solve_ivp(ode,[0.,2.*period],[am,0.],method='DOP853',atol=2.e-14,rtol=2.e-13,events=bound,dense_output=True)
    assert sol.success
    t=np.linspace(0.,sol.t[-1],1001);x,v=sol.sol(t);s=np.sin(x);c=np.cos(x)
    acc=gamma*s
    dE=.5*I*v*v+m*g*d*(c-np.cos(am))
    fx=m*.5*d*(c*acc-s*v*v)
    fz=m*.5*(g+d*(-s*acc-c*v*v))
    force=np.stack([fx,np.full_like(t,f),fz],axis=1)
    contact=np.stack([n[2]*s,np.full_like(t,n[1]),n[2]*c],axis=1)
    fn=np.einsum('ij,ij->i',force,contact)
    ratio=np.linalg.norm(force-fn[:,None]*contact,axis=1)/fn
    tor=force@tr.T+w
    effort=np.maximum((abs(tor)/TO).max(1),fn/650.)
    residual=(I-m*d*d)*acc-2.*d*(s*fz-c*fx)
    assert abs(residual).max()<1.e-12 and abs(dE).max()<1.e-10
    # Independent solution for both signs. Negative stiffness corresponds to a stable
    # pendulum started at pi-|am| from its downwards equilibrium.
    down=0. if d<0. else np.pi
    p0=np.sin(.5*abs(down-abs(am)))**2
    arg=ellipk(p0)+omega*t
    guess=2*np.arcsin(np.sqrt(p0)*ellipj(arg,p0)[0])
    err=float(np.max(abs(x-side*(guess if d<0 else down-guess))))
    assert err<1.e-9
    mask=(fn<=0.)|(effort>1.)|(ratio>1.)
    nout=mask.argmax() if mask.any() else len(mask)
    assert nout>5
    if d<0.:
        assert not mask.any() and sol.status==0
    t=t[:nout]
    trace=pd.DataFrame(dict(step=a['step'],sign=a['sign'],side=side,t=t,pitch=np.rad2deg(x[:nout]),
        velocity=v[:nout],reaction_x=fx[:nout],reaction_y=f,reaction_z=fz[:nout],normal=fn[:nout],
        friction=ratio[:nout],effort=effort[:nout],energy_drift=dE[:nout],moment_check=residual[:nout]))
    trace[['shoulder','elbow','wrist']]=tor[:nout]
    stat=dict(step=a['step'],sign=a['sign'],side=side,restoring=d<0.,period=period if d<0. else None,
        until=t[-1],termination='force warning' if mask.any() else '2 cycles' if d<0 else 'angle limit',
        final_pitch=np.rad2deg(x[nout-1]),mu_max=ratio[:nout].max(),effort_max=effort[:nout].max(),energy_check=abs(dE).max(),
        analytic_error=err,moment_check=abs(residual).max(),n_valid=nout)
    return stat,trace
def approach(a,p):
    n,w,tr=p
    t=np.linspace(0.,1.,121)
    s=np.r_[.5-.5*np.cos(np.pi*t),t[1:]*0.+1.]
    l=np.r_[t*0.,t[1:]]
    angle=np.deg2rad(a['theta1'])*s
    b=Shift(step=a['step'])
    T,_,G=populate(b,np.c_[angle,angle*0.,angle*0.])
    q=T[:,2,:,:3]@arm.bones()[2][0][VID]+T[:,2,:,3]
    g=G@condition(b)[4:]
    y=np.stack([t*0.+v for v in (0.,a['squeeze'],G0*a['kg']/2.)],axis=1)
    forces=l[:,None]*y[:1]
    tor=forces@tr.T+g
    assert (abs(tor)<TO).all()
    assert np.max(abs(g[-1]-w))<1.e-12
    stand=(1.-l)*G0*a['kg']
    assert abs(2.*forces[:,2]+stand-G0*a['kg']).max()<1.e-10
    C=np.array([a['x'],0.,a['z']])
    vec=q-C
    gap=np.linalg.norm(vec/[.7,1.,.7],axis=1)-a['b']
    assert gap[:120].min()>1.e-6 and np.max(abs(gap[120:]))<1.e-12
    table=pd.DataFrame(dict(step=a['step'],sign=a['sign'],progress=np.arange(len(s))/120.,shoulder_deg=np.rad2deg(angle),fraction=l,
        stand=stand,object_x=C[0],object_z=C[2],point_radial_gap=gap,object_y=0.,radius=a['b']))
    table[['x','y','z']]=q
    table[['shoulder','elbow','wrist']]=tor
    table[['fx','fy','fz']]=forces
    return table
def run():
    before=perf_counter()
    scenes=[];moves=[];traj=[];checks=[]
    with Meter(.3) as meter:
        for ex in EXAMPLES:
            for sign in [-1,1]:
                meter.active=str(ex[0])+'_'+str(sign)
                a,p=scene(*ex,sign)
                scenes.append(a)
                moves.append(approach(a,p))
                for side in [-1,1]:
                    r,q=oscillator(a,p,side)
                    traj.append(q);checks.append(r)
    save=pd.DataFrame(checks)
    print(save.round(6).to_string(index=False))
    save.to_csv(PATH/'pitch.csv',index=False)
    pd.concat(traj).to_csv(PATH/'motion.csv',index=False)
    pd.concat(moves).to_csv(PATH/'approach.csv',index=False)
    put(PATH/'scenes.json',dict(scenes=scenes,runtime=perf_counter()-before,stats=meter.stats()))
if __name__=='__main__':run()
