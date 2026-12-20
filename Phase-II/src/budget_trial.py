"""AB. Source of distal allocation. All simulations use direct evaluation."""
from limb_budget import *
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
from lineages import MEAS,SEED_T,REPORT,make_seed
from design import envelope
import itertools
OUTB=OUT/'limb_budget'
OBS_B=[REPORT.index(v) for v in MEAS]
TIME_B=[1,70,280,560,1120,1680,2240,3360,4480]
WIDTH=16
SB=812682751
WORLDS=[116817047+3271*i for i in range(8)]
def alternatives():
    yield 'basic',Budget()
    for k in [.05,.1,.20]:
        yield f'linear_{k}',Budget(strain=k)
        yield f'excess_{k}',Budget(strain=k,above=True)
    yield 'no_height',Budget(travel=0.)
    yield 'no_search',Budget(search=0.)
    yield 'neither',Budget(search=0.,travel=0.)
    yield 'pay_only',Budget(5/3)
    yield 'no_cap',Budget(5/3,thigh=.50)
    yield 'muscle_half',Budget(5/3,thigh=1.,muscle=.5,load=.5)
    yield 'moment_only',Budget(5/3,thigh=1.,muscle=0.,load=0.)
    yield 'support_only',Budget(5/3,thigh=1.,muscle=0.,load=1.)
    yield 'torque_only',Budget(5/3,thigh=1.,muscle=1.,load=0.)
    yield 'proportional',Budget(5/3,thigh=1.,equal=False)
    yield 'constant_area_trunk',Budget(1.,trunk=1.)
    yield 'constant_area_thigh',Budget(1.,thigh=1.,trunk=1.)
    yield 'double_cap',Budget(5/3,trunk=2.)
def funds():
    for r in (0.,.125,.25,.375,.50,.75,1.):
        yield f'fund_{r}',Budget(5/3,thigh=r,trunk=1.)
def contexts():
    yield -1,BASELINE
    for i,seed in enumerate(WORLDS):
        for j,w in enumerate(envelope(2,seed)):yield 4*i+j,w
def cases():
    for name,b in funds():
        yield -1,BASELINE,name,b,256
    for name,b in alternatives():
        yield -1,BASELINE,name,b,256 if name in ['basic','neither','moment_only','linear_0.1'] else 128
    for link in proxies().keys():
        if link!='diagonal':yield -1,BASELINE,link,Budget(proxy=link),96
    for j,w in contexts():
        if j<0:continue
        for name,b in [('basic',Budget()),('trunk',Budget(5/3,trunk=1.)),('thigh',Budget(5/3,trunk=1.,thigh=1.)),('neither',Budget(search=0.,travel=0.))]:
            yield j,w,name,b,48
def choices(a):
    b=a.bounds('local')
    return [a.t,.9*b.upper+.1*a.t,.9*b.lower+.1*a.t]
@lru_cache(maxsize=2)
def prepare(w,b):
    a=Factorization(basis(w,designs()['log']))
    methods=[charged(a,t,b) for t in choices(a)]
    seq=forcing(methods[0].m,.735,TIME_B[-1])
    return a,methods,seq
def profiles(y):
    g=np.stack([y.mean(0),y.std(0),np.quantile(y,.05,axis=0),np.quantile(y,.95,axis=0)])
    return g
PARTS=['kg','bite_N','turn_rel','acc_rel','bend_rel','support_rel','hip_m','cot_J_kg_m','swing_rel','distal_share','extra_kg','paid_kg','torso','thigh_factor']
def path(args):
    i,begin=args;f=OUTB/f'case{i:03d}_{begin:04d}'
    return f.with_suffix('.npz'),f.with_suffix('.json')
@lru_cache(maxsize=1)
def all_cases():return list(cases())
def run(item):
    i,first=item
    f,m=path(item)
    if f.exists() and m.exists() and get(m)['sha']==sha(f):return
    world,w,name,b,n=all_cases()[i]
    a,sims,k=prepare(w,b)
    q=sims[0];s=Scheme()
    start=perf_counter()
    states=[];cost=[];ends=[]
    for r in range(first,first+WIDTH):
        key=lambda *t:make_seed(SB,world+1,r,*t)
        u=q.initial(100,key(0),replace(s,initial=0.,residual=0.))
        p=Patch(u.bodies,.78*k[0,:,None]*q.m.m.src,u.additive,u.sex)
        assert np.max(abs(p.bodies))<1.e-15
        first_birth=q.travel(p,k[:1],[1],100,key(1),s)
        for j,sim in enumerate(sims):
            t=sim.travel(first_birth.end,k[1:],np.array(TIME_B)-1,100,key(2,i,j),s)
            states.append(t.obs[:,OBS_B])
            cost.append([t.cycles+int(j==0),t.work+(first_birth.work if j==0 else 0),
                         t.extinct+1 if t.extinct>=0 else -1,t.reproductive_loss+1 if t.reproductive_loss>=0 else -1])
            ends.append(t.end.bodies)
    snap=np.stack(states).reshape(WIDTH,3,len(TIME_B),len(OBS_B))
    np.testing.assert_allclose(snap[:,:,0],np.broadcast_to(snap[:,:1,0],snap[:,:,0].shape),equal_nan=True)
    counts=np.cumsum([0,*[len(x) for x in ends]])
    y=np.concatenate(ends)
    z=np.full((len(ends),len(PARTS)),np.nan)
    if len(y):
        a=true_body(w,y,b)
        data=np.column_stack([a[k] for k in PARTS])
        for p,(j,k) in enumerate(zip(counts,counts[1:])):
            if k>j:z[p]=data[j:k].mean(0)
    save=world<0 and name in ['basic','fund_0.0','fund_0.5','fund_1.0','neither']
    temp=f.with_suffix('.tmp')
    with temp.open('wb') as h:
        np.savez_compressed(h,mean=z.reshape(WIDTH,3,len(PARTS)),snap=snap,diag=np.array(cost).reshape(WIDTH,3,-1),
                   bodies=y if save else np.empty((0,3)),offset=counts)
    temp.replace(f)
    put(m,dict(sha=sha(f),seconds=perf_counter()-start,done=utc(),saved=save))
def read(i):
    n=all_cases()[i][-1]
    out=[]
    for r in range(0,n,WIDTH):
        f,m=path((i,r))
        assert get(m)['sha']==sha(f)
        with np.load(f) as h:out.append((h['snap'],h['diag'],h['mean']))
    v,d,y=[np.concatenate(x) for x in zip(*out)]
    np.testing.assert_array_equal(v[:,:,-1,0]>0,d[:,:,2]<0)
    np.testing.assert_allclose(M0*v[:,:,-1,MEAS.index('relative_kg')],y[:,:,0],rtol=2.e-13,equal_nan=True)
    return v,d,y
def one_body(i,r,arm):
    f,m=path((i,r//WIDTH*WIDTH))
    assert get(m)['saved'] and sha(f)==get(m)['sha']
    ix=r%WIDTH*3+arm
    with np.load(f) as h:
        x,y=h['offset'][ix:ix+2]
        return h['bodies'][x:y].copy()
def analyze():
    out=[];keys=['base','down','up'];changes=[];path_rows=[];bodies={};starts={}
    for i,(j,w,name,b,n) in enumerate(all_cases()):
        y,d,obs=read(i)
        q=y[:,:,-1]
        # First-generation phenotypes have no additive variance except new
        # contributions. With the same expression matrix, they are shared.
        k=(j,b.proxy)
        if k not in starts:starts[k]=y[:,0,0]
        z=starts[k];m=min(len(z),len(y))
        np.testing.assert_allclose(z[:m],y[:m,0,0],rtol=0.,atol=1.e-14)
        ctx=dict(case=i,world=j,budget=name,n=n,power=b.power,thigh=b.thigh,proxy=b.proxy)
        if j not in bodies:bodies[j]={}
        bodies[j][name]=q
        for k,tag in enumerate(keys):
            p=q[:,k];alive=p[:,0]>0.
            s=dict(**ctx,arm=tag,present=alive.sum(),N=p[:,0].mean(),updates=d[:,k,0].sum(),work=d[:,k,1].sum())
            if alive.any():
                for t in ['x','h','z','edge','sd','edge_x']:
                    a=p[alive,MEAS.index(t)]
                    s[t]=a.mean()
                    if t in ['x','h','z']:s['se_'+t]=a.std(ddof=1)/np.sqrt(len(a)) if len(a)>1 else np.nan
                s['log_distal']=s['z']+s['x']*w.distal
                s['positive_z']=int((p[:,MEAS.index('z')]>0.).sum())
                for t in PARTS:s[t]=obs[alive,k,PARTS.index(t)].mean()
            out.append(s)
            if j<0:
                for l,step in enumerate(TIME_B):
                    a=y[:,k,l]
                    path_rows.append(dict(**ctx,arm=tag,step=step,present=int((a[:,0]>0).sum()),
                        **{t:np.nanmean(a[:,MEAS.index(t)]) for t in ['N','x','h','z']}))
    for j,reg in bodies.items():
        a,b=('trunk','thigh') if j>=0 else ('fund_0.0','fund_1.0')
        for k,tag in enumerate(keys):
            x=reg[a][:,k,MEAS.index('z')];y=reg[b][:,k,MEAS.index('z')]
            mask=np.isfinite(x+y);n=mask.sum()
            dif=(x-y)[mask]
            changes.append(dict(world=j,arm=tag,n=len(x),both=n,gap=dif.mean() if n else np.nan,
                se=dif.std(ddof=1)/np.sqrt(n) if n>1 else np.nan,positive=int((dif>0.).sum()),
                opposite=int((x[mask]>0.).any() and x[mask].mean()>0 and y[mask].mean()<0) if n else 0))
    a=pd.DataFrame(out);gap=pd.DataFrame(changes)
    a.to_csv(OUTB/'summary.csv',index=False);gap.to_csv(OUTB/'source.csv',index=False);dump(OUTB/'paths.csv',path_rows)
    z=a[a.world==-1].set_index(['budget','arm'])
    u=z.loc['fund_0.0'];v=z.loc['fund_1.0']
    w=gap[(gap.world>=0)&gap.arm.isin(['down','up'])]
    m=a[(a.world==-1)&a.proxy.str.startswith('absolute')&a.arm.isin(['down','up'])]
    status=dict(AB1=bool(u.z.min()>.01 and v.z.max()<-.01),AB2=bool((w.gap>.025).sum()>=32),
        AB3=bool((m.z>0.).sum()>=16),AB4=bool(z.loc['moment_only'].z.mean()>v.z.mean()+.02),
        worlds_reversed=int(w.opposite.sum()),gaps_above_025=int((w.gap>.025).sum()),positive_absolute=int((m.z>0.).sum()),
        starts_new=256+32*48,first_repeats=int(a.n.sum()//3-256-32*48),branches=int(a.n.sum()),
        work=int(a.work.sum()),updates=int(a.updates.sum()))
    put(OUTB/'decisions.json',status)
    print(z.loc[[('fund_'+str(r),v) for r in [0.,.125,.25,.375,.5,.75,1.] for v in keys]][['present','x','z','se_z','kg','bend_rel','support_rel']].round(4))
    print(status)
def main():
    OUTB.mkdir(exist_ok=True)
    if 'check' not in sys.argv:
        check().to_csv(OUTB/'verification.csv',index=False)
        t=perf_counter();plan=all_cases()
        put(OUTB/'plan.json',dict(cases=[dict(world=j,w=asdict(w),budget=n,b=asdict(b),replicates=k) for j,w,n,b,k in plan],
            subjects=MEAS,times=TIME_B,diag=['updates','work','loss','mate_loss'],bodies=PARTS,world_seeds=WORLDS,seed=SB))
        jobs=[(i,r) for i,(j,w,n,b,k) in enumerate(plan) for r in range(0,k,WIDTH)]
        nj=int(os.getenv('APEX_JOBS',16))
        with ProcessPoolExecutor(nj) as p:
            for i,_ in enumerate(p.map(run,jobs),1):
                if i%8==0 or i==len(jobs):print(i,len(jobs),round(perf_counter()-t,2),flush=True)
        put(OUTB/'clock.json',dict(wall=perf_counter()-t,workers=nj,done=utc()))
    analyze()
if __name__=='__main__':main()