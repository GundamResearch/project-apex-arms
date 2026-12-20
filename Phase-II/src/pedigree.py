"""Account for the switch-time ancestors of a later cohort.
A trace contains realized parent roles, not alleles. The x channel follows
the same averaging or copy operation as the log-mass phenotype.
"""
import copy,sys,time,itertools
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import pandas as pd
from individual import *
from design import designs,envelope
from turnover import schedule
from native import WORK,build
from scipy.stats import rankdata
R=OUT/'pedigree'
ROOTSEED=215654190
SEEDS=[33771731+cl*7499 for cl in range(8)]
INHERIT=('clone','midparent','assorted','mosaic')
MEALS=('ends','partial','log')
ARMS=('switch','hold','uniform','no_scatter')
GRID=(33,17,17)
SNAPS=(10,35,70,230)
# The equal-parent experiment changes only relative weights given the state.
# Keep the unmodified C implementation for every other arm.
@lru_cache(maxsize=2)
def uniform_dll(vector):
    import hashlib
    path=ROOT/'src/individuals.c'
    source=(ROOT/'src/draws.h').read_text('utf-8')+'\n'+path.read_text('utf-8')
    marker='int born=draw_generation(&q,&rng,n,sel,adult,next);'
    assert source.count(marker)==1
    new='''double total_original=0.;
        for(int i=0;i<n;i++) total_original+=sel[i].weight;
        for(int i=0;i<n;i++) sel[i].weight=total_original/n;
        '''+marker
    alt=source.replace(marker,new)
    name=WORK/('pedigree_uniform_'+hashlib.sha256(alt.encode()).hexdigest()[:12]+'.c')
    WORK.mkdir(exist_ok=True,parents=True)
    if not name.exists():name.write_bytes(alt.encode())
    d=C.CDLL(str(build(vector,name)))
    d.lineage.argtypes=lib(vector).lineage.argtypes;d.lineage.restype=C.c_int
    return d
def equal_model(sim):
    x=copy.copy(sim);x.dll=uniform_dll(sim.vector)
    return x
def labels_at(t,r,mode,begin=0):
    idx=r['frame_offset']
    if t<begin or t>=len(idx)-1:raise IndexError(t)
    n=idx[t+1]-idx[t]
    if not n:raise ValueError('zero endpoint')
    a=np.full(n,1./n)
    for k in range(t,begin,-1):
        parent=r['parents'][idx[k]:idx[k+1]]
        dim=idx[k]-idx[k-1]
        if mode.kind=='clone':
            a=np.bincount(parent[:,0],a,minlength=dim)
        elif mode.kind=='mosaic':
            a=np.bincount(np.where((parent[:,2]&1)==0,parent[:,0],parent[:,1]),a,minlength=dim)
        else:
            if mode.overlap:raise NotImplementedError
            a=.5*(np.bincount(parent[:,0],a,minlength=dim)+np.bincount(parent[:,1],a,minlength=dim))
    if abs(a.sum()-1)>1.e-12:raise ArithmeticError('ancestry weights')
    return a
def ancestry_vector(body):
    # Frequency-weighted labels give exactly ten per cent, including ties.
    n=len(body)
    x=body[:,0];i=np.argsort(-x)
    m=np.exp(x)
    q=np.floor(n/10).astype(int)
    c=x[i[min(n-1,q)]]
    label=(x>c).astype(float)
    label[x==c]=(.1*n-label.sum())/np.sum(x==c)
    assert abs(label.mean()-.1)<1.e-12
    return label
def contribution(j,mode,t,x,decile):
    u=j.trace
    idx=u['frame_offset']
    y=u['traits'][idx[t]:idx[t+1],0]
    if not len(y):return {}
    a=labels_at(t,u,mode)
    ne=1./(a@a)
    selected=a@x
    return dict(top=a@decile,effective=ne,sharing=ne/len(x),largest=a.max(),support=(a>0).sum(),
        selected_mean=selected,sorting=selected-x.mean(),residual=y.mean()-selected,
        shift=y.mean()-x.mean(),x=y.mean(),sd=y.std(),kg=M0*np.exp(y).mean())
@lru_cache(maxsize=2)
def model(w,food,shape):
    sim=Individuals(w,food,shape)
    pre,early,late=schedule(sim,f=.735,h=160)
    return sim,equal_model(sim),pre,late[:70],late[70:],np.concatenate([late[:70],late[140:]])
def setup(w,style,shape,method,token,rec=False):
    h=model(w,designs()[style],shape)
    sim,uniform,pre,small,switch,held=h
    sd=lambda j:make_seed(ROOTSEED,*token,j)
    m=MODELS[method]
    a=sim.initial(100,sd(0))
    prep=sim.travel(a,pre,np.arange(101) if rec else [100],100,sd(1),m,rec)
    first=sim.travel(prep.end,small,np.arange(71) if rec else [70],100,sd(2),m,rec)
    return h,prep,first
def repeat(h,s,method,token,name,full=True):
    sim,uniform,pre,small,switch,held=h
    m=MODELS[method]
    if name=='no_scatter':m=replace(m,mutation=0.,segregation=0.)
    u=uniform if name=='uniform' else sim
    return u.travel(s,held if name=='hold' else switch,np.arange(231) if full else SNAPS,100,
        make_seed(ROOTSEED,*token,3+ARMS.index(name)),m,full)
def tracks(w,style,shape,method,token):
    h,p,q=setup(w,style,shape,method,token)
    n=len(q.end.bodies)
    steps=lambda j,t:t if j.extinct<0 else j.extinct
    prefix=dict(N_fork=len(p.end.bodies),N_switch=n,work_pre=p.work+q.work,updates_pre=steps(p,100)+steps(q,70))
    rec=[]
    if n:
        v=q.end.bodies;D=ancestry_vector(v);x=v[:,0]
        prefix.update(switch_x=x.mean(),switch_kg=M0*np.exp(x).mean(),decile_mass_share=D@np.exp(x)/np.exp(x).sum())
        for name in ARMS:
            r=repeat(h,q.end,method,token,name)
            for t in SNAPS:
                c=contribution(r,MODELS[method],t,x,D)
                rec.append(dict(arm=name,t=t,loss=r.extinct,N=r.obs[t,0],work=r.work if t==SNAPS[-1] else 0,updates=steps(r,230) if t==SNAPS[-1] else 0,**c))
    return prefix,rec
def experiment():
    for si,k in enumerate(MEALS):
        for ri,a in enumerate(INHERIT):
            n=4096 if (ri,si)==(0,0) else (2048 if si==0 else 1024)
            for s in range(0,n,128):yield 0,-1,0,si,ri,s,128,BASELINE
    for b,seed in enumerate(SEEDS):
        for j,w in enumerate(envelope(3,seed)):yield 1,b,j,0,0,0,128,w
def files(arg):
    g,b,j,u,v,s,n,w=arg
    stem=f'{g}_{b+1:02d}_{j}_{u}_{v}_{s:05d}'
    return R/(stem+'_starts.csv.gz'),R/(stem+'_branches.csv.gz'),R/(stem+'.json')
def make(arg):
    g,b,j,u,v,s,n,w=arg
    a,z,f=files(arg)
    if f.exists() and a.exists() and z.exists() and get(f)['A']==sha(a) and get(f)['Z']==sha(z):return
    loc=dict(group='anchor' if g==0 else 'envelope',block=b,world=j,style=MEALS[u],model=INHERIT[v])
    now=time.perf_counter()
    A,Z=[],[]
    grid=(49,25,25) if g==u==0 else GRID
    for i in range(s,s+n):
        key=dict(**loc,id=i)
        p,t=tracks(w,MEALS[u],grid,INHERIT[v],(g,b+1,j,u,v,i))
        A.append(dict(**key,**p))
        Z.extend([dict(**key,**row) for row in t])
    for path,rows in [(a,A),(z,Z)]:
        tmp=path.with_suffix('.tmp')
        pd.DataFrame(rows).to_csv(tmp,index=False,compression={'method':'gzip','mtime':0,'compresslevel':5})
        tmp.replace(path)
    put(f,dict(first=s,n=n,branches=len(Z)//len(SNAPS),done=utc(),A=sha(a),Z=sha(z),elapsed=time.perf_counter()-now))
def run():
    t=time.perf_counter()
    R.mkdir(exist_ok=True,parents=True)
    uniform_dll(has_simd())
    jobs=list(experiment())
    put(R/'plan.json',dict(root=ROOTSEED,seeds=SEEDS,styles=MEALS,rules=INHERIT,times=SNAPS,arms=ARMS))
    with ProcessPoolExecutor(int(os.environ.get('APEX_JOBS',12))) as pool:
        for i,_ in enumerate(pool.map(make,jobs)):
            if i%4==0 or i==len(jobs)-1:print(i+1,len(jobs),round(time.perf_counter()-t,1),flush=True)
    put(R/'clock.json',dict(elapsed=time.perf_counter()-t,done=utc()))
def score():
    starts=[];end=[]
    for job in experiment():
        a,z,f=files(job)
        m=get(f)
        assert m['A']==sha(a) and m['Z']==sha(z)
        starts.append(pd.read_csv(a))
        if m['branches']:end.append(pd.read_csv(z))
    starts=pd.concat(starts,ignore_index=True)
    end=pd.concat(end,ignore_index=True)
    keys=['group','block','world','style','model']
    work=starts.groupby(keys).agg(n=('id','size'),prefix_work=('work_pre','sum'),prefix_steps=('updates_pre','sum'),alive=('N_switch',lambda x:(x>0).sum()))
    work=work.join(end.groupby(keys).agg(paths=('arm','size'),work=('work','sum'),steps=('updates','sum')))
    work['paths']=work['paths']/len(SNAPS)
    work.to_csv(R/'work.csv')
    assert np.max(abs(end.sorting+end.residual-end['shift']))<1.e-10
    rows=[];contrasts=[]
    for k,d in end.groupby(keys+['t']):
        loc=dict(zip(keys+['t'],k))
        a=d[d.arm=='switch'].set_index('id')
        for arm,b in d.groupby('arm'):
            b=b.set_index('id')
            assert np.array_equal(a.index,b.index)
            v=b.N>0;u=a.N>0;both=u&v
            ok=b[v]
            row=dict(**loc,arm=arm,n=len(b),survived=len(ok),presence=v.mean(),enriched_all=b.top.fillna(0).mean(),N_all=b.N.mean())
            for key in ('top','effective','sharing','largest','support','selected_mean','sorting','residual','shift','x','sd','kg'):
                row[key]=ok[key].mean()
                row[key+'_se']=ok[key].sem()
            rows.append(row)
            if arm=='switch':continue
            risk=v.astype(int)-u.astype(int)
            contrast=dict(**loc,versus=arm,n=len(a),both=int(both.sum()),switch_only=int((u&~v).sum()),other_only=int((v&~u).sum()),
                risk_difference=risk.mean(),risk_se=risk.sem())
            for key in ('top','sorting','residual','shift','kg','sharing'):
                e=(a.loc[both,key]-b.loc[both,key])
                contrast[key+'_gap']=e.mean()
                contrast[key+'_gap_se']=e.sem()
            contrasts.append(contrast)
    z=pd.DataFrame(rows);v=pd.DataFrame(contrasts)
    z.to_csv(R/'summary.csv',index=False);v.to_csv(R/'paired.csv',index=False)
    val=z.query("group=='anchor' and style=='ends' and arm=='switch' and t==70").set_index('model')
    alt=v.query("group=='anchor' and style=='ends' and model=='clone' and t==70").set_index('versus')
    env=v.query("group=='envelope' and t==70 and versus=='hold' and both>=20")
    decision=dict(G1=bool(val.loc['clone','top']>.25 and alt.loc['hold','top_gap']>.10),
        G2=bool(alt.loc['uniform','risk_difference']<-.10),
        G3=bool(len(env)>=32 and env.top_gap.median()>.05),informative=len(env),
        median_enrichment=float(env.top_gap.median()) if len(env) else None)
    put(R/'decisions.json',decision)
    print(val[['n','survived','top','effective','sorting','residual','shift']].round(4))
    print(alt[['n','both','risk_difference','top_gap','shift_gap']].round(4))
    print(decision)
if __name__=='__main__':
    if 'score' not in sys.argv:run()
    score()