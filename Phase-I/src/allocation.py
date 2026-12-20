"""Supplementary trade curve. Short S4 training drives an equal-total-mineral, capped-envelope experiment.
Allow uniform scaling of each paired shaft; do not alter muscle or body mass at this step.
No optimization on late or fast histories. Evaluated as a mechanical thought experiment.
"""
from ring_trials import *
FD=RES/'allocation'
BUDGET=K[5:8].copy()
def clouds_for_ring(name):
    # Uniform scale makes bending proportional to A^-1.5. Compress each side and frame
    # in (axial,bending) plane. This also works for disconnected reference masks.
    sets=[];sizes=[];ascale=[]
    dims=[]
    for j,(shape,dx) in enumerate(get_masks(name)):
        pts,sec=describe(shape,dx);_,orig=describe(*source(j))
        dims.append(max(sec[k]/orig[k] for k in ['width','depth','corner_radius']))
        raw=np.vstack([loadset(m)[j] for m in MODES])
        L=raw[ConvexHull(raw).vertices]
        B=np.c_[np.ones(len(pts)),pts[:,1],-pts[:,0]]
        inv=np.linalg.solve((B.T@B)*dx**2,B[ConvexHull(pts).vertices].T)
        F=L[:,0]/sec['area']
        bm=L[:,1:]@inv[1:]
        pp=np.vstack([np.c_[F,bm.max(1)],np.c_[F,bm.min(1)]])*1.e-6
        sets.append(pp[ConvexHull(pp).vertices])
    groups=[]
    for j in range(3):
        arr=np.concatenate([sets[j],sets[j+3]])
        groups.append(arr[ConvexHull(arr).vertices])
    return groups,np.maximum(dims[:3],dims[3:])
def policy(cloud,diam,limit):
    low=np.array([.76,.76,.76])
    high=np.minimum(1.34,(limit/diam)**2)
    if (high<low).any() or BUDGET@(high-1.)<0.:return None
    def stress(i,z):return abs(cloud[i]@np.array([1/z,1/(z*np.sqrt(z))])).max()
    def area(i,p):
        f=lambda z:stress(i,z)-p
        if f(low[i])<=0.:return low[i]
        if f(high[i])>=0.:return high[i]
        return brentq(f,low[i],high[i],xtol=5.e-13)
    def amounts(p):return np.array([area(i,p) for i in range(3)])
    # Water filling subject to box caps. If one section saturates, optimize the others.
    p=brentq(lambda p:BUDGET@(amounts(p)-1.),1.,350.,xtol=1.e-11)
    shares=amounts(p)
    peak=np.array([stress(i,z) for i,z in enumerate(shares)])
    assert abs(BUDGET@(shares-1.))<1e-6 and max(diam*np.sqrt(shares))<=limit+1e-10
    assert np.min(P[5:8]-BUDGET*(shares-1))>0
    return shares,peak
def direct(pattern,d,mode,code):
    S=[]
    for j,((mask,dx),L) in enumerate(zip(get_masks(pattern),loadset(mode,code,'all'))):
        pts,stat=describe(mask,dx)
        scale=np.sqrt(d[j%3])
        S.append(np.abs(independent_section(pts*scale,dx**2*scale**2,L)).max(1)*1.e-6)
    return np.stack(S,axis=1)
def plan():
    FD.mkdir(exist_ok=True)
    rows=[];selected={};t=time.perf_counter()
    for name in ['control','femur','hybrid','wide_box']:
        cloud,dim=clouds_for_ring(name)
        for limit in range(100,131):
            caps=limit/100.
            design=policy(cloud,dim,caps)
            if design is None:continue
            d,s=design
            n=f'{name}_{limit}'
            rows.append(dict(name=name,max_span=caps,real_span=max(dim*np.sqrt(d)),area_f=d[0],area_s=d[1],area_t=d[2],
                training=s.max(),thigh=s[0],shank=s[1],tarsus=s[2],bone_delta_kg=BUDGET@(d-1)))
            if limit in [112,120,124] or (limit==100 and name=='control'):
                selected[n]=dict(name=name,cap=caps,span=dim*np.sqrt(d),area=d,training=s,
                    mineral=BUDGET*d,passive=P[5:8]-BUDGET*(d-1.),moved_kg=np.sum(np.maximum(0.,BUDGET*(d-1.))))
    table(FD/'allocation_curve.csv',rows)
    writej(FD/'plans.json',dict(designs=selected,accounts=BUDGET,policies_tested=len(rows),wall_s=time.perf_counter()-t))
    checkpoint('allocation-plan',n=len(rows),detailed=len(selected))
    compare=[]
    for key,d in selected.items():
        train=[];late=[]
        for code in ['4','5']:
            for m in MODES:
                X=direct(d['name'],d['area'],m,code)
                if code=='4':
                    train.append(np.maximum(X[:TRAIN_N,:3].max(0),X[:TRAIN_N,3:].max(0)))
                    late.append(X.max())
                compare.append(dict(tag=key,code=code,mode=m,peak=X.max(),time_s=(np.argmax(X)//6+1)*.0001,
                    limiting=BONES[np.argmax(X)%6],**dict(zip(BONES,X.max(0)))))
        err=abs(np.max(train,0)-d['training']).max()
        assert err<1.e-6,err
        print(key,np.round(d['area'],3),'train',round(d['training'].max(),2),'whole',[round(x,2) for x in late],flush=True)
    table(FD/'comparisons.csv',compare)
def settings(d,variant='fixed',f=0.,base=None):
    # fixed: passive exchange locally balances each paired mass.
    # moved: the same mineral ledger moves between segments, recalculating segment mass, positions and inertia.
    a=(X0 if base is None else base).copy()
    r=np.array(d['area'])
    opts={}
    if d['name']!='control':opts.update(kwargs_ring(d['name'],f))
    if variant=='fixed':
        opts['by_section']=np.repeat(np.sqrt(r)[:,None],2,axis=1).tolist()
    elif variant=='moved':
        a[19:22]=r
        sq=evaluate(a,detail=True)
        assert abs(np.array(sq['area'])-r).max()<1.e-8
    else:raise ValueError(variant)
    return a,opts
def trials():
    designs=readj(FD/'plans.json')['designs']
    jobs=[];names={};t=time.perf_counter()
    tests=[('ten','fixed',0.,{}),('observe','fixed',0.,dict(threshold=400.)),
           ('moved','moved',0.,{}),('radial','fixed',.5,{}),('combined','moved',.5,{})]
    seen=set()
    for key,d in designs.items():
        token=(d['name'],*np.round(d['area'],9))
        if key=='control_100' or token in seen:continue
        seen.add(token)
        for mode in MODES:
            for test,var,frac,opts in tests:
                if frac and d['name']=='control':continue
                a,o=settings(d,var,frac)
                tag=f'{key}_{mode}_{test}'
                jobs.append((a,tag,FD/'ode',10.,50,dict(solver=mode,**o,**opts)))
                names[tag]=dict(plan=key,frame=mode,test=test,variant=var)
    with Meter('allocation',.25) as mon:
        mon.stage='direct_and_moved'
        rs=group_jobs(jobs,FD/'jobs.csv',16)
    rows=[dict(**names[r['tag']],**r) for r in rs]
    table(FD/'tests.csv',rows,keys=list(dict.fromkeys(k for d in rows for k in d)))
    cmp=readtab(FD/'comparisons.csv');errors=[]
    for r in rows:
        if r['test']!='observe':continue
        c=next(z for z in cmp if z['tag']==r['plan'] and z['mode']==r['frame'] and z['code']=='4')
        errors.append(abs(r['peak_MPa']-float(c['peak'])))
    assert max(errors)<1.e-6
    stats={'runs':len(rows),'wall_s':time.perf_counter()-t,'steps':int(sum(r['steps'] for r in rows)),'error_MPa':max(errors),'both':{}}
    for test,va,fr,_ in tests:
        if test=='observe':continue
        stats['both'][test]=[p for p in designs if sum(r['pass'] for r in rows if r['test']==test and r['plan']==p)==2]
    print(stats,flush=True);writej(FD/'summary.json',stats);checkpoint('allocation',**stats)
if __name__=='__main__':
    if '--reuse' not in sys.argv:plan()
    if '--plan' not in sys.argv:trials()
