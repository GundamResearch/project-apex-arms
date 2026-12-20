"""Q · Distinguish early versus late enlargement at identical final patch scale.
The scale kappa multiplies absolute area and counts, no spatial barriers.
Resource stocks are densities. No dispersal is modelled.
"""
from selection import *
import hashlib
from margin import fixed,limits,reference_values
R=OUT/'area'
SEED_Q=13908479
SEED_DEV=280532039
@lru_cache(maxsize=2)
def rounded(vector):
    u=compiled('rounded',['draws.h','rounding.h','individuals.c','quantitative.c'],vector)
    ref=addon(vector).quantitative
    u.quantitative.argtypes=ref.argtypes;u.quantitative.restype=ref.restype
    return u
def multiply(s,area):
    if area==1:return s
    assert isinstance(area,int) and area>1
    return Patch(np.tile(s.bodies,(area,1)),s.R,np.tile(s.additive,(area,1,1,1)),np.tile(s.sex,area))
def atlas():
    yield 'anchor',Trial(duration=4480),768,8,'full'
    yield 'half',Trial(duration=2240),384,8,'full'
    yield 'smooth',Trial(duration=4480,style='log'),256,8,'mini'
    yield 'partial',Trial(duration=4480,style='partial'),256,8,'mini'
    for b in range(8):
        for j,w in enumerate(envelope(2,34745129+3023*b)):
            yield f'b{b}_{j}',Trial(w=w,duration=4480),48,8,'mini'
def design_q(size):
    # Keys name the parent treatment, first-period scale, and all later scales.
    # Preserve first, second stream indices across reduced experiments.
    ans=[('chosen',1,(1,2,4,8) if size=='full' else (1,2)),('chosen',2,(2,4) if size=='full' else (2,))]
    if size=='full':ans+=[('chosen',4,(4,)),('random',1,(1,2)),('random',2,(2,)),('matched',2,(2,4)),('matched',4,(4,))]
    return ans
def times(L,h=160):return sorted(set([0,1,2,3,4,5,8,12,20,30,40,60,80,120,160,240,320,480,640,800,1120,1680,2240,L,L+h]))
@lru_cache(maxsize=1)
def models(c):
    q,pre,low,high,*_=recipe(c)
    alt=Quantitative(q.m);alt.dll=rounded(q.m.vector)
    shape=fixed(q.m.m)[0]
    return q,alt,pre,low,high,shape
def initial_data(s,q,shape,high):
    p=s.end;g=q.m.m
    if not p.n:return np.full(6,np.nan)
    a=p.bodies.mean(0)[None,:]
    v=reference_values(g.w,g.food,a,g.d)
    z,cross,_=limits(g,v,shape,high[0])
    return np.r_[z,cross,a[0],np.exp(p.bodies[:,0]).sum()*M0]
MARKS=['N','x','sd','h','z','relative_kg','a_x','a_h','a_z','sa_x','sa_h','sa_z','edge','female','R','large_stock']
KEEP=[REPORT.index(k) for k in MARKS]
def comparison(c,size,root,j,r):
    q,alt,pre,low,high,shape=models(c)
    seed=lambda *a:make_seed(root,j,r,*a)
    z=q.initial(c.scale,seed(0),c.rule)
    y=q.travel(z,pre,[c.pre],c.scale,seed(1),c.rule)
    rows=[];signals=[];stocks=[]
    ts=times(c.duration,c.h)
    for k,(act,a,paths) in enumerate(design_q(size)):
        rule=replace(c.rule,uniform=act=='random',new_ratio=c.rule.new_ratio/(a if act=='matched' else 1))
        s=q.travel(multiply(y.end,a),low,[c.duration],a*c.scale,seed(11,k),rule)
        d=initial_data(s,q,shape,high)
        plans=[('normal',i) for i in paths]
        if size=='full' and act=='chosen' and a==1:plans+=[('pooled',1),('round',1),('both',1)]
        for m,(diag,b) in enumerate(plans):
            p=multiply(s.end,b//a)
            driver=alt if diag in ('round','both') else q
            u=replace(c.rule,mode='pooled' if diag in ('pooled','both') else c.rule.mode)
            t=driver.travel(p,high,ts,b*c.scale,seed(19,k,m),u)
            alive=bool(t.end.n>0)
            if alive:assert t.extinct<0
            labels=dict(rep=r,mode=act,early=a,late=b,test=diag)
            row=dict(**labels,N_pre=y.end.n,at_switch=s.end.n,Z=d[0],boundary_f=d[1],x=d[2],h=d[3],z=d[4],biomass=d[5],
                sd_x=s.obs[0,2],sg_x=s.obs[0,17],edge=s.obs[0,9],sex0=s.obs[0,20],births_first=float(t.weights.sum()),
                survived=int(alive),viable=int(t.reproductive_loss<0),loss=t.extinct,stop=t.reproductive_loss,min_count=t.minimum,
                loss_pre=y.extinct,loss_early=s.extinct,work=t.work+(s.work if m==0 else 0)+(y.work if k==0 and m==0 else 0),
                updates=t.cycles+(s.cycles if m==0 else 0)+(y.cycles if k==0 and m==0 else 0))
            row['name']='_'.join([act,str(a),str(b),diag])
            rows.append(row);signals.append(t.obs[:,KEEP]);stocks.append(s.end.R)
    return rows,np.array(signals),np.array(stocks)
def loc(dest,j,first):
    b=dest/f'area_{j:03d}_{first:04d}'
    return b.with_suffix('.csv.gz'),b.with_suffix('.npz'),b.with_suffix('.json')
def job(item):
    d,j,c,size,root,first,num=item
    p,f,m=loc(d,j,first)
    if all(x.exists() for x in (p,f,m)) and get(m)['seed']==root and get(m)['hashes']==[sha(p),sha(f)]:return
    t=time.perf_counter()
    runs=[comparison(c,size,root,j,i) for i in range(first,first+num)]
    rows=pd.DataFrame([r for y in runs for r in y[0]])
    rows.to_csv(p,index=False,compression={'method':'gzip','mtime':0,'compresslevel':4})
    with f.with_suffix('.tmp').open('wb') as h:
        np.savez_compressed(h,trajectory=np.concatenate([v[1] for v in runs]),stock=np.concatenate([v[2] for v in runs]))
    f.with_suffix('.tmp').replace(f)
    put(m,dict(first=first,n=num,seed=root,case=j,wall=time.perf_counter()-t,done=utc(),hashes=[sha(p),sha(f)]))
def operate(d,plan,seed):
    d.mkdir(exist_ok=True,parents=True)
    addon(has_simd());lib(has_simd());rounded(has_simd())
    put(d/'plan.json',dict(seed=seed,features=MARKS,cases=[dict(label=l,config=asdict(c),n=n,batch=b,design=design_q(s),times=times(c.duration,c.h)) for l,c,n,b,s in plan]))
    tasks=[(d,j,c,s,seed,i,b) for j,(l,c,n,b,s) in enumerate(plan) for i in range(0,n,b)]
    t=time.perf_counter()
    with ProcessPoolExecutor(int(os.environ.get('APEX_JOBS',12))) as pool:
        for i,_ in enumerate(pool.map(job,tasks)):
            if i%5==0 or i==len(tasks)-1:print(i+1,len(tasks),round(time.perf_counter()-t,3),flush=True)
    put(d/'clock.json',dict(wall=time.perf_counter()-t,jobs=len(tasks),done=utc()))
def read_case(d,plan,j):
    l,c,n,b,s=plan[j];runs=[]
    for i in range(0,n,b):
        p,f,m=loc(d,j,i);assert get(m)['hashes']==[sha(p),sha(f)]
        u=np.load(f)
        runs.append((pd.read_csv(p),u['trajectory'],u['stock']))
    x=pd.concat([u[0] for u in runs],ignore_index=True)
    y=np.concatenate([u[1] for u in runs]);z=np.concatenate([u[2] for u in runs])
    assert len(x)==len(y)==len(z) and x.groupby('name').size().eq(n).all()
    assert np.array_equal(x.survived.to_numpy(),y[:,-1,0]>0)
    np.testing.assert_allclose(x.at_switch*x.late/x.early,y[:,0,0])
    return x,y,z
def dev():
    # Only a timing and identity check. Fresh streams in panel Q.
    c=Trial(duration=2240)
    a,y,rs=comparison(c,'full',SEED_DEV,0,0)
    d=pd.DataFrame(a)
    s=d.iloc[0]
    t=d[(d['mode']=='chosen')&(d.early==1)]
    np.testing.assert_allclose(t.births_first/t.late,s.births_first)
    print(len(a),y.shape,rs.shape)
if __name__=='__main__':
    if 'dev' in sys.argv:dev()
    else:operate(R,list(atlas()),SEED_Q)
