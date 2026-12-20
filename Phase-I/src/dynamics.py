"""Reduced task dynamics on top of the measured-in-simulation 21-body load and energy transfer.
All environmental constants and transfer coefficients are hypotheses, not dinosaur observations.
"""
from transfer import *
from scipy.integrate import quad
import moocore
METRICS=['M5_N','start_s','brake_m','pivot_s','lateral_mps2','margin','positive_work','reach_m','foot_kPa']
DIRECTIONS=np.array([1,-1,-1,-1,1,1,-1,1,-1])
SCENARIOS={
    'level':dict(mu=.65,grade=0.,side=0.,bearing=1300.,muscle=1.,gap=.26),
    'wet_grade':dict(mu=.38,grade=.08,side=0.,bearing=1050.,muscle=1.,gap=.26),
    'soft':dict(mu=.50,grade=0.,side=0.,bearing=570.,muscle=1.,gap=.26),
    'crossfall':dict(mu=.48,grade=0.,side=9.,bearing=1100.,muscle=1.,gap=.26),
    'fatigue':dict(mu=.62,grade=0.,side=0.,bearing=1200.,muscle=.80,gap=.26),
    'wide_gape':dict(mu=.65,grade=0.,side=0.,bearing=1300.,muscle=1.,gap=.35)}
SCEN_LABEL=['水平硬地','湿滑坡面','软弱地基','侧坡 9°','肌力降两成','开口 35 cm']
def constants(a,q,peak,costs,scene=None,unc=None):
    """All returned forces are accelerations where divided by mass. Uncertainties are common draws."""
    if scene is None:scene=SCENARIOS['level']
    unc={} if unc is None else unc
    md=unc.get('mass',1.)
    power=unc.get('power',1.)
    tissue=unc.get('tissue',1.)*scene['muscle']
    stress=unc.get('stress',1.)
    lim=100.*unc.get('allow',1.)
    mu=np.maximum(.08,scene['mu']*unc.get('mu',1.))
    grade=np.arctan(scene['grade']);angle=np.radians(scene['side'])
    gap=scene['gap']*unc.get('gape',1.)
    cos=np.cos(grade)*np.cos(angle); gs=g*np.sin(grade); cross=g*np.sin(angle)
    # Same mass reconstruction factor on demands, not force-generating areas (conservative perturbation).
    M=q['mass']*md
    foot=q['foot_kpa']*md*unc.get('contact',1.)*cos
    h=np.minimum(1.,scene['bearing']/np.maximum(foot,1.))
    cost=(costs[0]+unc.get('work_share',.35)*(costs[1]-costs[0]))*(1+1.30*(1.-h))
    # Extra bearing losses enter longitudinal traction and positive work. No soil constitutive law.
    traction=np.sqrt(np.maximum(0.,(mu*g*cos*h)**2-cross**2))
    lat=np.maximum(0.,np.minimum(mu*g*cos*h,q['lat']*cos)-cross)
    # Equivalent external yaw couple, opposed contacts. A finite shortening velocity limits an ideal bang-bang pivot.
    f1=q['hip_force']*tissue*unc.get('hip',1.)/M;f2=q['distal_force']*tissue*unc.get('distal',1.)/M
    sat=np.minimum(.63*f1,.69*f2)
    tau=np.minimum(sat,.50*traction)*.455*a[0]*q['shape']['wy'][2]*M
    alpha=tau/(q['yaw']*md)
    vmax=3.6/np.sqrt(q['leg'])
    # alpha(w) = alpha0/(1+w/Omega); solve half-angle under acceleration then reverse.
    om=np.sqrt(np.maximum(1.e-16,0.5*np.pi*alpha))
    for _ in range(6):
        om-=((.5*om**2+om**3/(3*vmax))-np.pi/4*alpha)/(om+om**2/vmax)
    turn=2*(om+.5*om*om/vmax)/np.maximum(alpha,1e-12)
    area=q['shape']['muscle_ratio']
    # Short-duration effective active fraction and W/kg limit are design assumptions.
    active_mass=(.45*U[2]*area[2]+U[3]*area[3]+U[5]*area[5]+U[6]*area[6]+U[7]*area[7])*a[0]**3
    maxpower=84.*.60*active_mass/M*power*tissue # W/kg of body
    # Normalized S4 force profile. The static weight floor is varied in the robustness analysis.
    sigma=peak*md*stress*(1+.28*(1-h))
    qmin=unc.get('static_part',.46)
    def demand(v):return sigma*(qmin+(1-qmin)*(v/q['vstar'])**2)
    cap=lim/demand(4.)
    # Strength of the same left M5 at a common opening, no fast-angle expansion here.
    theta=2*np.arcsin(np.clip(gap/(2*q['out5']),0,.95))
    strain=.290*q['arm']*theta/(.3741111*q['lf'])
    muscle_force=q['torque']/q['out5']*tissue*unc.get('adductor',1.)*np.maximum(.45,1.-1.85*(strain-.18)**2)
    # Explicitly bound by cranial bending, crown reserve, and the external share borne by neck.
    skull=q['bite']*q['cranium_margin']*unc.get('skull',1.)
    tooth=q['bite']*q['crown_margin']*unc.get('tooth',1.)
    reaction=.08*unc.get('reaction',1.)
    arm=1.30*a[3]*a[0]+q['out5']
    gravity=(q['neck_need']-.08*q['bite']*arm)*md
    neck_limit=np.maximum(0.,(q['neck_torque']*tissue*unc.get('neck',1.)-gravity)/(arm*reaction))
    bite=np.minimum(np.minimum(skull,tooth),np.minimum(neck_limit,muscle_force))
    drive=np.minimum(f1,f2)
    brake=np.minimum(1.09*f2,1.18*f1)
    xrear=g*cos*(q['cx']+q['rear'])/q['cz']
    xfront=g*cos*(q['front']-q['cx'])/q['cz']
    startcap=np.minimum(traction,xrear)
    brakecap=np.minimum(traction,xfront)
    # Skeletal load reserve uses the Euclidean combination of propulsive and support demands.
    fc=12.*a[0]*(.50*a[8]+.35*a[9]+.15*a[10])
    return dict(bite=bite,strain=strain,lat=lat,turn=turn,margin=cap,cost=cost,reach=q['reach'],foot=foot,alpha=alpha,om=om,
       drive=drive,brake=brake,startcap=startcap,brakecap=brakecap,velcut=fc,power=maxpower,gravity=gs,
       sigma=sigma,qmin=qmin,limit=lim,vstar=q['vstar'],neck_limit=neck_limit,head_limit=np.minimum(skull,tooth),yr=vmax)
def dynamics_at(v,c):
    # Available force and work are separate limits. Cost ramps from 40% at rest to 100% at v=4.
    sigma=c['sigma']*(c['qmin']+(1-c['qmin'])*(v/c['vstar'])**2)
    reserve=np.sqrt(np.maximum(0.,1-(sigma/c['limit'])**2))
    force=c['drive']/(1+v/c['velcut'])*reserve
    power=c['power']/np.maximum(v,.01)-c['cost']*(.40+.60*(v/4.)**2)
    a=np.minimum(np.minimum(force,power),c['startcap'])-c['gravity']
    b=np.minimum(c['brake']*reserve,c['brakecap'])-c['gravity']
    return a,b
def integrate(c,intervals=128):
    """Midpoint rules in velocity. Failed cases use finite sentinels and are explicitly flagged."""
    A0,B0=dynamics_at(4.,c)
    dv=4./intervals;t=0.;d=0.
    for i in range(intervals):
        v=(i+.5)*dv
        a,b=dynamics_at(v,c)
        t=t+dv/np.maximum(a,1e-8)
        d=d+v*dv/np.maximum(b,1e-8)
    t=np.where(A0>0.,t,1e6)
    d=np.where(B0>0.,d,1e6)
    return t,d
def quantify(c,intervals=128):
    start,stop=integrate(c,intervals)
    y=np.stack([c['bite'],start,stop,c['turn'],c['lat'],c['margin'],c['cost'],c['reach'],c['foot']])
    ok=(start<1e6)&(stop<1e6)&(c['lat']>0.)&(c['margin']>=1.)&(c['strain']<=.36)&(c['bite']>0.)
    return y,ok
def ratios(y,base=None):
    if base is None:base=y[:,[0]]
    return np.maximum(y/np.maximum(base,1e-12),1e-12)**DIRECTIONS[:,None]
def nd(x):return np.asarray(moocore.is_nondominated(x.T,maximise=True,keep_weakly=False))
def ids():
    pool=np.load(RES/'qualified/pool.npz')
    X=np.ascontiguousarray(np.column_stack([X0,pool['A']]),dtype='f8')
    tag=np.array(['Stan']+[f'{a}-{b:07d}' for a,b in zip(pool['source'],pool['ids'])])
    return X,tag
def inputs():
    A,names=ids()
    q=evaluate(A,detail=True)
    t=np.load(RES/'transfer.npz')
    return A,names,q,t['peak'].max(1),t['cost'].T
def choose(names,valid,front,R,floor,geo,A):
    rows=[]
    # Same 16 ODE test slots per run. No information from the holdout tests is used.
    for src in np.unique([s[:3] for s in names[1:]]):
        ids=np.flatnonzero(np.char.startswith(names,src)&valid)
        supported=ids[front[ids]]
        if len(supported)<14:supported=ids[nd(R[:,ids])]
        picked=[]
        def add(i,kind):
            i=int(i)
            if i not in picked and len(picked)<16:
                picked.append(i)
                rows.append(dict(run=src,tag=names[i],index=i,reason=kind,global_front=front[i],floor=floor[i],geom=geo[i]))
        order=np.argsort(-(floor[supported]+.05*np.log(geo[supported])),kind='stable')
        for i in supported[order[:6]]:add(i,'balanced')
        for k in (0,1,2,3,5,6):add(supported[np.argmax(R[k,supported])],METRICS[k])
        # Nearest feasible and two uniformly sampled eligible designs guard against winner-only transfer.
        dist=np.linalg.norm((A[:,ids]-X0[:,None])/(HIGH-LOW)[:,None],axis=0)
        add(ids[np.argmin(dist)],'near')
        rng=np.random.default_rng(4860+sum(map(ord,src)))
        for i in rng.choice(ids,3,replace=False):add(i,'random')
        for i in supported[order[:45]]:
            if len(picked)==16:break
            add(i,'balance_fill')
        assert len(picked)==16
    return rows
def validate(c,valid):
    rng=np.random.default_rng(7128)
    idx=np.r_[0,rng.choice(np.flatnonzero(valid),48,replace=False)]
    C={k:(v[idx] if np.ndim(v) else v) for k,v in c.items()}
    t,d=integrate(C)
    t1,d1=integrate(C,1024)
    ans=[]
    for j,i in enumerate(idx):
        q={k:(v[j] if np.ndim(v) else v) for k,v in C.items()}
        t2=quad(lambda v:1./float(dynamics_at(v,q)[0]),0.,4.,epsabs=1e-9,limit=128)[0]
        d2=quad(lambda v:v/float(dynamics_at(v,q)[1]),0.,4.,epsabs=1e-9,limit=128)[0]
        pivot=2*quad(lambda w:(1+w/q['yr'])/q['alpha'],0.,q['om'])[0]
        err_angle=2*quad(lambda w:w*(1+w/q['yr'])/q['alpha'],0.,q['om'])[0]-np.pi/2
        ans.append(dict(index=i,t128=t[j],t1024=t1[j],tquad=t2,d128=d[j],d1024=d1[j],dquad=d2,turn=q['turn'],turnquad=pivot,angle_residual=err_angle))
    table(RES/'integration_check.csv',ans)
    return dict(n=len(ans),max_start_rel_128=max(abs(y['t128']/y['tquad']-1) for y in ans),
        max_brake_rel_128=max(abs(y['d128']/y['dquad']-1) for y in ans),max_start_rel_1024=max(abs(y['t1024']/y['tquad']-1)for y in ans),
        max_brake_rel_1024=max(abs(y['d1024']/y['dquad']-1)for y in ans),max_pivot_angle=max(abs(y['angle_residual']) for y in ans))
def main():
    timestamp=time.perf_counter()
    A,names,q,peak,costs=inputs()
    c=constants(A,q,peak,costs)
    y,valid=quantify(c,1024)
    assert valid[0] and np.isfinite(y).all()
    R=ratios(y);floor=R.min(0);geo=np.exp(np.log(R).mean(0))
    strict=valid&(floor>=1)&(R.max(0)>=1.05)
    relaxed=valid&(floor>=.95)&(R.max(0)>=1.05)
    front=np.zeros(len(names),bool)
    summary=[]
    for src in ['F','O']+list(np.unique([t[:3] for t in names[1:]])):
        member=np.char.startswith(names,src);subset=np.flatnonzero(member&valid)
        if len(src)==1:front[subset]=nd(R[:,subset])
        best=subset[np.argmax(floor[subset])]
        summary.append(dict(arm=src,entered=member.sum(),valid=len(subset),strict=strict[subset].sum(),within5=relaxed[subset].sum(),
            front=front[subset].sum(),strict_front=(strict[subset]&front[subset]).sum(),best_floor=floor[best],best_id=names[best],best_geo=geo[subset].max()))
    picks=choose(names,valid,front,R,floor,geo,A)
    table(RES/'ode_selection.csv',picks);table(RES/'dynamics_groups.csv',summary)
    np.savez_compressed(RES/'dynamic.npz',names=names,Y=y,R=R,feasible=valid,front=front,strict=strict,relaxed=relaxed,floor=floor,geomean=geo,metrics=METRICS)
    # CSV for direct review; IDs join to the search history and to ODE configuration files.
    rows=[dict(tag=n,feasible=bool(valid[i]),front=bool(front[i]),strict=bool(strict[i]),mass=q['mass'][i],length=q['length'][i],
          **{k:y[j,i] for j,k in enumerate(METRICS)},floor=floor[i],geomean=geo[i]) for i,n in enumerate(names)]
    table(RES/'dynamic.csv',rows)
    print('baseline',rows[0]);print('groups',summary[:2],flush=True)
    check=validate(c,valid)
    assert check['max_pivot_angle']<1e-8 and check['max_start_rel_1024']<1e-3 and check['max_brake_rel_1024']<1e-3
    writej(RES/'dynamics.json',dict(time_s=time.perf_counter()-timestamp,groups=summary,baseline=rows[0],valid=valid[1:].sum(),strict=strict[1:].sum(),
        integration=check,scenarios=SCENARIOS,ODE_selected=len(picks),n_cycles=2,velocity_bins=1024))
    print('integration',check)
    checkpoint('dynamic',total=len(names)-1,strict=int(strict.sum()),selected=len(picks))
if __name__=='__main__':main()