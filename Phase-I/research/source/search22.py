"""Multi-start budget experiment and trackable shape optimization.
Use --phase 1 (multi-start), then --phase 2 (refine). Trials are exploratory.
"""
from constraints22 import *
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor,as_completed
import traceback
DIR=OUT/'curve22'
CAPS=(1.,1.025,1.05,1.075,1.10,1.125,1.15,1.175,1.20)
ORDERS={5:[[(6,5)],[(8,6)],[(11,8)],[(14,10)]],
        3:[[(6,5),(4,3)],[(8,6),(5,4)],[(11,8),(6,5)],[(14,10),(8,6)]]}
def family(j,kind,refinement=1):
    o=ORDERS[j][kind]
    n=[tuple(max(72,2*next_fast_len(int(6*x+16)))*refinement for x in h)for h in o]
    return Fouriers(j,o,n)
def transfer(f0,f1,x):
    out=f1.initial()*0
    out[:f0.v]=x[:f0.v]
    for s,t in zip(f0.layout,f1.layout):
        out[t[0]]=x[s[0]]
        for x0,x1 in zip(s[1:],t[1:]):
            a=(x0.stop-x0.start)//2;b=(x1.stop-x1.start)//2
            m=min(a,b)
            out[x1].reshape(2,b)[:,:m]=x[x0].reshape(2,a)[:,:m]
    return out
@lru_cache(None)
def obs_tree(j):return cKDTree(xy(obs(j)))
def check_guard(j,sec,N=8192):
    # Every witness compared with the full exterior of both closed curves.
    # Lower bound along arcs via an absolute Fourier speed bound.
    minimum=np.inf
    for pair in sec:
        c=pair[0]
        z=c.grid(N,0)[0]
        gap=obs_tree(j).query(xy(z))[0].min()
        bound=np.sum(abs(c.k*c.c))*np.pi/N
        # Distinct exterior components, witnesses can be inside but not touch.
        # Winding is constant through each group of nearby samples. A direct
        # polar check is possible because the pre-map discovery family is radial.
        k=c.k
        m=1
        r=(c.c[k==1][0]).real
        c0=c.c[k==0][0]
        a=(c.c[k==2][0]).conjugate()
        # z=e^(iu) R(u)+c_star. k=0 contains c_star and conjugate(mode 2).
        center=c0-a
        W=obs(j)-center
        radii=abs(z-center)
        idx=np.rint(np.angle(W)*N/(2*np.pi)).astype(int)%N
        if np.min(abs(W)-radii[idx]) <0:return -float(gap)
        minimum=min(minimum,gap-bound)
    return float(minimum)
def inspect_geometry(j,sec,cap):
    data=audit(sec)
    guard=check_guard(j,sec)
    xyE=envelope(j)
    ext=max((xy(p[0].grid(4096,0)[0])@xyE.T).max()for p in sec)
    ok=guard>=5. and ext<=cap-.00005 and data['min_wall_mm']>=15.2 and (
      data['gap_mm']==-1 or data['gap_mm']>=5.2) and data['radius_min_mm']>=10.05
    return dict(valid=int(ok),full_guard=guard,support=ext,wall=data['min_wall_mm'],
                gap=data['gap_mm'],min_radius=data['radius_min_mm'])
def pilot(j,kind,opt):
    F=family(j,kind)
    x=F.initial()
    if opt=='circle':x=F.initial('circle')
    if opt=='mild':
        rng=np.random.default_rng(2207250+100*j+kind)
        x+=rng.normal(size=len(x))*F.norm*.085
    return F,x
def tasks1():
    for j,cap in itertools.product(REGIONS,CAPS[::-1]):
        for kind,opt in [(0,'ellipse'),(1,'mild'),(1,'ellipse'),(2,'ellipse'),(2,'circle')]:
            yield (1,j,cap,kind,opt,None)
def tasks2():
    candidates=csvin('22_sweep1.csv')
    for j,cap in itertools.product(REGIONS,CAPS[::-1]):
        group=[x for x in candidates if int(x['j'])==j and float(x['cap'])==cap and 'rho'in x and x['rho']]
        group.sort(key=lambda x:(-int(x['valid']),float(x['checked_rho']),x['id']))
        if not group:continue
        for i in range(2 if cap<1.2 else 4):
            q=group[i%len(group)];kind=3 if i%2==1 else 2
            yield (2,j,cap,kind,f'pick{i}',q['id'])
def readopt(uid):
    rec=jread(DIR/(uid+'.json'))
    p=rec['plan']
    return family(p['j'],p['kind']),np.array(rec['info']['x'])
def runjob(job):
    phase,j,cap,kind,opt,parent=job
    uid=f'p{phase}_{j}_{round(cap*1000):04d}_{kind}_{opt}'
    dst=DIR/(uid+'.json')
    if dst.exists():
        obj=jread(dst)
        assert obj['script']==sha(__file__)
        return obj['row']
    t=time.perf_counter()
    if parent:
        f,z=readopt(parent);F=family(j,kind);x=transfer(f,F,z)
    else:F,x=pilot(j,kind,opt)
    # Full geometry is checked later. Use small positive slack during design.
    rmin=13. if phase==1 else 12.
    options=dict(n0=112 if phase==1 else 192,step=1.75 if phase==1 else .72,
       guard=6.35 if phase==1 else 5.75,radius=rmin,
       sep=5.65,wall=15.85,extent=cap-.0023,sigmas=(5.,15.))
    P=Challenge(F,**options)
    info,path=P.run(x,260 if phase==1 else 390,tol=3.e-8 if phase==1 else 1.e-8)
    sec=F.curves(info['x'])
    check=inspect_geometry(j,sec,cap)
    # Oversample the reduced-order design to avoid selecting by the optimizer's grid.
    ff=family(j,kind,2)
    a=ff.evaluate(info['x'])
    H=target(j,(5.,15.),224)
    r=ratio_fast(a['B'],H)[0]
    plan=dict(j=j,cap=cap,kind=kind,start=opt,parent=parent,phase=phase)
    row=dict(id=uid,**plan,steps=info['steps'],calls=info['calls'],success=int(info['success']),
        rho=info['rho'],checked_rho=r,**check,elapsed=time.perf_counter()-t)
    csvout(DIR/(uid+'.csv'),path)
    djson(dst,dict(row=row,plan=plan,options=options,info=info,script=sha(__file__)))
    return row
def go(phase,workers):
    sys.path.insert(0,str(ROOT/'src'))
    from monitor import Meter
    label=f'22_sweep{phase}'
    DIR.mkdir(exist_ok=True)
    jobs=list(tasks1() if phase==1 else tasks2())
    t=time.perf_counter();out=[];errors=[]
    with Meter(label,.27)as meter,ProcessPoolExecutor(max_workers=workers)as pool:
        meter.stage='fourier_optimization'
        futures={pool.submit(runjob,task):task for task in jobs}
        for k in as_completed(futures):
            try:
                r=k.result();out.append(r)
                print(r['id'],r['valid'],'rho %.6f guard %.3f %d calls'%(r['checked_rho'],r['full_guard'],r['calls']),flush=True)
            except Exception as ex:
                errors.append([futures[k],str(ex)])
                traceback.print_exc()
    if errors:djson(label+'_errors.json',errors)
    csvout(label+'.csv',sorted(out,key=lambda v:v['id']))
    print('completed',len(out),'of',len(jobs),'evaluations',sum(q['calls']for q in out),'elapsed',time.perf_counter()-t)
    if errors:raise RuntimeError(errors)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--phase',type=int,default=1);p.add_argument('--jobs',type=int,default=10)
    a=p.parse_args();go(a.phase,a.jobs)
