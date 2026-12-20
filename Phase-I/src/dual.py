"""Preselected structures under a second load-coordinate convention, and a post hoc robust family.
No controller search. Training is restricted to S4 frames up to cycle 2.
"""
from transfer import *
from scipy.optimize import brentq,minimize_scalar
from fullbody import group_jobs
OUT=RES/'dual'
MODES=('published','local')
@lru_cache(5)
def loadset(mode='published',code='4',period='train',direction=0.):
    """Loads are Fz, Mx, My, in N and N m; direction rotates only the bending vector."""
    z=np.load(RES/f'axes/{code}_loads.npz')
    part=dict(train=slice(None,TRAIN_N),late=slice(TRAIN_N,None),all=slice(None))[period]
    a=np.deg2rad(direction)
    mat=np.array([[1,0,0],[0,np.cos(a),np.sin(a)],[0,-np.sin(a),np.cos(a)]])
    return [np.ascontiguousarray(z[mode+'_'+b][part] @ mat) for b in BONES]
def coef(D):
    """x,y multipliers of bitmap pitch. Canonical order is R thigh, shank, tarsus then L."""
    D=np.asarray(D)
    area=D[:,0]*D[:,1]
    return np.tile(np.c_[1/area,1/(area*D[:,1]),1/(area*D[:,0])],(2,1))
def eval_direct(D,loads,find=False):
    val=[];records=[]
    for j,(key,L) in enumerate(zip(BONES,loads)):
        sec=REFS[key]
        pts=np.array(sec['xy'])*D[j%3]
        da=sec['pixel_area']*np.prod(D[j%3])
        sig=independent_section(pts,da,L)
        z=np.max(abs(sig),axis=1)*1.e-6
        if find:records.append(z)
        val.append(z.max())
    return np.stack(records,1) if find else np.array(val)
def refine(cloud):
    """Minimize peak normal stress with a bounded thickness/width allocation.
    Approximate minimax via a grid and monotone bisection; refine k and area independently.
    The global budget is an assumed whole-bone proxy, not extracted from a measured cross section.
    """
    ratios=np.unique(np.r_[np.linspace(.76,1.34,291),1.])
    aspect=np.unique(np.r_[np.linspace(.69,1.46,321),1.])
    area,Kgrid=np.meshgrid(ratios,aspect,indexing='ij')
    ar=area.ravel();k0=Kgrid.ravel()
    scales0=np.stack([1/ar,np.sqrt(k0)/ar**1.5,1/(np.sqrt(k0)*ar**1.5)],1)
    vals=support(np.repeat(scales0[:,None],6,axis=1),cloud)
    joint=np.maximum(vals[:,:3],vals[:,3:]).reshape(len(ratios),len(aspect),3)
    np.savez_compressed(OUT/'training_grid.npz',area=ratios,aspect=aspect,stress_MPa=joint)
    min_stress=joint.min(axis=1);which=joint.argmin(axis=1)
    assert (np.diff(min_stress,axis=0)<0).all()
    budget=K[5:8].copy()
    def amount(threshold):
        return np.array([np.interp(threshold,vals[::-1],ratios[::-1]) for vals in min_stress.T])
    root=brentq(lambda p:budget@(amount(p)-1.),40,210)
    initial=amount(root)
    sets=[np.concatenate([cloud[i],cloud[i+3]]) for i in range(3)]
    def explicit(i,u,k):
        return np.abs(sets[i]@np.array([1/u,np.sqrt(k)/u**1.5,1/(np.sqrt(k)*u**1.5)])).max()
    ncall=[0,0,0]
    def fit(i,u):
        close=which[np.abs(ratios-u).argmin(),i]
        bounds=(aspect[max(0,close-4)],aspect[min(len(aspect)-1,close+4)])
        res=minimize_scalar(lambda k:explicit(i,u,k),bounds=bounds,method='bounded',options=dict(xatol=1.e-10))
        ncall[i]+=res.nfev+2
        return min([(explicit(i,k0,u0),u0) for k0,u0 in [(u,bounds[0]),(u,bounds[1])]]+[(res.fun,res.x)])
    def required(i,cap):
        f=lambda u:fit(i,u)[0]-cap
        if f(.76)<0:return .76
        if f(1.34)>0:return 1.34
        return brentq(f,.76,1.34,xtol=1.e-11)
    def req(p):return np.array([required(i,p) for i in range(3)])
    obj=brentq(lambda p:budget@(req(p)-1.),root-.2,root+.2,xtol=1.e-10)
    ua=req(obj);k=np.array([fit(i,u)[1] for i,u in enumerate(ua)])
    single=np.array([fit(i,1.)[1] for i in range(3)])
    def xy(u,k):return np.c_[np.sqrt(u*k),np.sqrt(u/k)]
    result={'dual_aspect':xy(1.,single),'dual_exchange':xy(ua,k)}
    info=dict(k_count=len(aspect),area_count=len(ratios),grid_per_pair=len(ar),extra_pair_checks=ncall,
              interpolated=root,refined=obj,initial_area=initial,refined_area=ua,aspect=k)
    assert abs(budget@(ua-1.))<1.e-6
    return result,info
def plan():
    OUT.mkdir(exist_ok=True);start=time.perf_counter()
    base=readj(RES/'structure/design.json')['cases']
    shapes={n:np.array(base[n]['scale_xy']) for n in ['control','aspect','exchange']}
    clouds=[support_cloud(load=loadset(m))[0] for m in MODES]
    joined=[np.concatenate(arr) for arr in zip(*clouds)]
    extra,info=refine(joined)
    shapes.update(extra)
    meta={}
    for n,D in shapes.items():
        area=np.prod(D,axis=1);diff=K[5:8]*(area-1)
        assert abs(diff.sum())<.00001 and (P[5:8]-diff>0.).all()
        meta[n]=dict(scale_xy=D,area=area,aspect=D[:,0]/D[:,1],mineral_delta_kg=diff,passive_adjusted=P[5:8]-diff)
        print(n,'area',area.round(4),'shape',(D[:,0]/D[:,1]).round(4),flush=True)
    # Save selection before testing the later windows.
    writej(OUT/'selection.json',dict(optimization=info,cases=meta,elapsed_s=time.perf_counter()-start))
    checkpoint('structure-dual-plan',summary=info)
    return shapes
def verify(shapes):
    comp=[];stress={}
    for mode in MODES:
        for code in ['4','5']:
            loads=loadset(mode,code,'all')
            for tag,D in shapes.items():
                S=eval_direct(D,loads,True)
                stress[tag+'_'+mode+'_'+code]=S
                for period,y in [('train',S[:TRAIN_N]),('late',S[TRAIN_N:]),('all',S)] if code=='4' else [('all',S)]:
                    idx,j=np.unravel_index(y.argmax(),y.shape)
                    t=(idx+(TRAIN_N if period=='late' else 0)+1)*.0001
                    comp.append(dict(tag=tag,mode=mode,code=code,window=period,peak_MPa=y.max(),limiting=BONES[j],time_s=t,**dict(zip(BONES,y.max(0)))))
                    if period=='all':print(tag,mode,code,round(y.max(),6),BONES[j],flush=True)
    table(OUT/'peaks.csv',comp)
    np.savez_compressed(OUT/'stress.npz',**stress)
    assert abs(next(r['peak_MPa'] for r in comp if r['tag']=='dual_exchange' and r['mode']=='local' and r['code']=='4' and r['window']=='train')-readj(OUT/'selection.json')['optimization']['refined'])<1.e-5 or max(r['peak_MPa'] for r in comp if r['tag']=='dual_exchange' and r['window']=='train')<readj(OUT/'selection.json')['optimization']['refined']+.000001
def check_solver(shapes):
    jobs=[];group={}
    tasks=[('two',0.,{}),('ten',10.,{}),('observe',10.,dict(threshold=400.)),
        ('fast',0.,dict(code='5',threshold=100.)),('mu065',0.,dict(traction=.65)),('weaker',0.,dict(strength=.97)),
        ('halfdt',0.,dict(scale_dt=.5)),('eightdt',0.,dict(scale_dt=.8)),('longdt',0.,dict(scale_dt=1.25))]
    for mode in MODES:
        for case,D in shapes.items():
            for name,secs,opts in tasks:
                # Diagnostic threshold changes termination only; the 100 MPa test remains separate.
                kwargs=dict(solver=mode,**opts)
                if case!='control':kwargs.update(by_section=D.tolist())
                tag=case+'_'+mode+'_'+name;group[tag]=dict(case=case,mode=mode,test=name)
                jobs.append((X0.copy(),tag,OUT/'ode',secs,50 if name in ('observe','ten','two') else 0,kwargs))
    t=time.perf_counter()
    with Meter('dual_ode',.2) as mon:
        mon.stage='two_axes'
        rs=group_jobs(jobs,OUT/'running.csv',16)
    rows=[dict(**group[r['tag']],**r) for r in rs]
    table(OUT/'tests.csv',rows,keys=list(dict.fromkeys(k for d in rows for k in d)))
    pk=readtab(OUT/'peaks.csv')
    ref=np.load(OUT/'ode/control_published_observe/trace.npz')
    checks=[]
    for r in rows:
        if r['test']!='observe':continue
        goal=next(x for x in pk if x['tag']==r['case'] and x['mode']==r['mode'] and x['window']=='all' and x['code']=='4')
        traj=np.load(OUT/'ode'/r['tag']/'trace.npz')
        checks.append(dict(tag=r['tag'],reported=r['peak_MPa'],direct=float(goal['peak_MPa']),
           abs_MPa=abs(float(goal['peak_MPa'])-r['peak_MPa']),position_quaternion_velocity_max=np.max(abs(traj['states']-ref['states'])),
           GRF_max=np.max(abs(traj['grf']-ref['grf'])),route_samples=r['route_samples']))
    table(OUT/'solver_check.csv',checks)
    assert max(r['abs_MPa'] for r in checks)<1e-6
    assert max(r['position_quaternion_velocity_max'] for r in checks)<1e-10
    assert max(r['route_samples'] for r in checks)==0
    summary=dict(runs=len(rows),seconds=time.perf_counter()-t,steps=int(sum(r['steps'] for r in rows)),
                 max_abs_MPa=max(r['abs_MPa'] for r in checks),ten=[r['tag'] for r in rows if r['test']=='ten' and r['pass']])
    writej(OUT/'runs.json',summary);checkpoint('dual-ode',**summary);print(summary)
if __name__=='__main__':
    if '--reuse' in sys.argv:shapes={k:np.asarray(r['scale_xy']) for k,r in readj(OUT/'selection.json')['cases'].items()}
    else:
        with Meter('dual_design') as mon:
            mon.stage='minimax';shapes=plan()
            mon.stage='direct';verify(shapes)
    if '--plan' not in sys.argv:check_solver(shapes)
