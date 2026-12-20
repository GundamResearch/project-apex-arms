"""Nested structural experiment. No body-inertia or actuator changes.
Selection uses only the first two 100 MPa-template cycles. Tests use a separately observed solver.
"""
from transfer import *
from ode import run
from scipy.optimize import brentq
from concurrent.futures import ThreadPoolExecutor
OUTDIR=RES/'structure'
def select():
    OUTDIR.mkdir(exist_ok=True)
    V,info=support_cloud()
    # For each shaft pair, area is constant locally. All 1025 aspect choices are enumerated.
    k=np.sort(np.unique(np.r_[np.linspace(.69,1.46,1024),1.]))
    a=np.c_[np.ones(len(k)),np.sqrt(k),1/np.sqrt(k)]
    peak=support(np.repeat(a[:,None],6,axis=1),V)
    pair=np.maximum(peak[:,:3],peak[:,3:])
    best=k[pair.argmin(0)]
    indiv=pair.min(0)
    b=k.searchsorted(1.)
    # Alternative conservative family: penalize any increase of a pure bending contribution.
    # This compares the trajectory optimum with an off-axis robustness choice.
    pure=[]
    for j in range(3):
        d=np.vstack([V[j],V[j+3]])
        pure.append(np.maximum(np.abs(d[:,1]).max()*np.sqrt(k),np.abs(d[:,2]).max()/np.sqrt(k)))
    constrained=pair.copy()
    for j,p in enumerate(pure):constrained[p>1.05*p[b],j]=1e10
    conservative=k[constrained.argmin(0)]
    # Second group: exchange bone and passive tissue between the three pairs, preserving
    # both whole-body sums AND segment total masses but holding inertial moments fixed.
    # Only the three mineral allocations change. Area and aspect are solved by exact support.
    ratios=np.linspace(.76,1.34,151)
    aspect=np.sort(np.unique(np.r_[np.linspace(.69,1.46,192),1.,best]))
    area,Kgrid=np.meshgrid(ratios,aspect,indexing='ij')
    ar=area.ravel();k0=Kgrid.ravel()
    scales=np.stack([1/ar,np.sqrt(k0)/ar**1.5,1/(np.sqrt(k0)*ar**1.5)],1)
    full=support(np.repeat(scales[:,None],6,axis=1),V)
    joint=np.maximum(full[:,:3],full[:,3:]).reshape(len(ratios),len(aspect),3)
    min_stress=joint.min(axis=1);which=joint.argmin(axis=1)
    # For a peak cap, each site's minimum area can be found by monotone inversion.
    # A bisection shares the finite volume between the sites.
    budget=K[5:8]
    def amount(threshold):
        return np.array([np.interp(threshold,vals[::-1],ratios[::-1]) for vals in min_stress.T])
    root=brentq(lambda p:budget@(amount(p)-1.),40,175)
    optimal_area=amount(root)
    ka=np.array([aspect[which[abs(ratios-z).argmin(),i]] for i,z in enumerate(optimal_area)])
    assert abs(budget@(optimal_area-1))<1e-7
    assert np.all(P[5:8]-budget*(optimal_area-1)>0)
    allcases={'control':np.ones((3,2)),'aspect':np.c_[np.sqrt(best),1./np.sqrt(best)],
        'off_axis':np.c_[np.sqrt(conservative),1./np.sqrt(conservative)],
        'exchange':np.c_[np.sqrt(ka*optimal_area),np.sqrt(optimal_area/ka)]}
    def coeff(D):
        area=D[:,0]*D[:,1]
        return np.tile(np.c_[1/area,1/(area*D[:,1]),1/(area*D[:,0])],(2,1))
    query=np.stack([coeff(D) for D in allcases.values()])
    train=support(query,V,False)
    val,_=support_cloud(window='late')
    late=support(query,val,False)
    fast,_=support_cloud(code='5',window='all')
    fast_y=support(query,fast,False)
    planned={}
    for i,(name,Q) in enumerate(allcases.items()):
        delta=(np.prod(Q,axis=1)-1)*budget
        planned[name]=dict(scale_xy=Q,area=np.prod(Q,1),aspect=Q[:,0]/Q[:,1],mineral_delta_pair_kg=delta,
            passive_after_pair_kg=P[5:8]-delta,train_peak_MPa=train[i],late_mpa=late[i],fast_mpa=fast_y[i])
    table(OUTDIR/'grid.csv',[dict(aspect=kv,thigh=v[0],shank=v[1],tarsus=v[2]) for kv,v in zip(k,pair)])
    np.savez_compressed(OUTDIR/'exchange_grid.npz',ratios=ratios,aspect=aspect,peak_pair=joint)
    writej(OUTDIR/'design.json',dict(n_aspect=len(k),n_grid_per_pair=len(ar),minmax_interpolated=root,cases=planned))
    for n,z in planned.items():print(n,'k',z['aspect'].round(3),'A',z['area'].round(3),'train',z['train_peak_MPa'].max(),'late',z['late_mpa'].max(),'fast',z['fast_mpa'].max(),flush=True)
    return planned
def test(plans):
    runs=[]
    for name,z in plans.items():
        # nominal long test, plus alternative integrator steps, lower ground friction, altered drive,
        # a fast-gait challenge and a diagnostic no-early-threshold long run.
        for test,seconds,opts in [('two',0.,{}),('ten',10.,{}),('fine',0.,dict(scale_dt=.5)),('fine08',0.,dict(scale_dt=.8)),
                                  ('coarse',0.,dict(scale_dt=1.25)),('slip',0.,dict(traction=.65)),('weak',0.,dict(strength=.97)),
                                  ('fast',0.,dict(code='5',threshold=100.)),('observe',10.,dict(threshold=200.))]:
            runs.append((name,test,seconds,opts))
    def job(arg):
        name,test,seconds,opts=arg;tag=name+'_'+test
        if name!='control':opts.update(by_section=np.asarray(plans[name]['scale_xy']))
        save=OUTDIR/'ode'
        p=save/tag/'meta.json'
        if p.exists():v=readj(p)['summary']
        else:
            v=run(X0.copy(),tag,save,seconds=seconds,trace=50 if test in ('two','ten','observe') else 0,**opts)
        print(tag,round(v['time_s'],5),round(v['peak_MPa'],4),v['pass'],flush=True)
        return dict(case=name,test=test,**v)
    with Meter('section') as m:
        m.stage='36-ode'
        with ThreadPoolExecutor(16) as ex:
            rows=[]
            for v in ex.map(job,runs):
                rows.append(v);table(OUTDIR/'tests.csv',rows)
        checkpoint('section',tests=len(rows),steps=sum(r['steps'] for r in rows))
if __name__=='__main__':
    plans=select()
    if '--only-select' not in sys.argv:test(plans)