"""Post hoc diagnosis of R's largest held-out probability error. No refitting.
Swap state summaries at reversal inside the approximation and repeat its
post-switch dynamics. Decomposition is descriptive, conditional on these states.
"""
from closure_trial import R as APPROX,ROOT_R,VARIANTS
from closure import prepare,moment_path
from area import *
from area import R as AREA
from math import comb
D=OUT/'failure'
SEED=510934181
FACTORS=('log_mass','head','leg','variance','ecology')
def source(j=6):
    plan=list(atlas());tag,c,num,batch,size=plan[j]
    data,y,stocks=read_case(AREA,plan,j)
    sel=data.name=='chosen_2_2_normal'
    v=y[sel,0];s=data[sel]
    branch=2
    m,K,p,start=prepare(c,'chosen',2,2)
    duration=c.pre+c.duration
    rng=make_seed(ROOT_R,j,branch,list(VARIANTS).index('variance'))
    seeds=np.random.SeedSequence(rng).generate_state(256,dtype=np.uint64)
    z,u,stats=moment_path(m,K[:duration],p[:duration],[duration],start,initial_scale=c.scale,noise='drift',seeds=seeds[:num])
    expected_data=np.load(APPROX/f'run_{j:03d}_{branch:02d}_variance.npz')['v'][:num,2]
    np.testing.assert_array_equal(z[:,0,:],expected_data)
    assert np.all(v[:,0]>0.) and np.all(z[:,0,0]>0.)
    e=np.tile(start[-3:],(num,1))
    old=np.column_stack([v[:,0],v[:,6:9],v[:,9:12]**2,stocks[sel].reshape(num,-1),e])
    new=np.column_stack([z[:,0,:7],u.reshape(num,-1),e])
    return c,m,K[duration:],p[duration:],old,new
def combine(first,other,mask):
    x=first.copy()
    for k in range(3):
        if mask&(1<<k):x[1+k]=other[1+k]
    if mask&8:x[4:7]=other[4:7]
    if mask&16:x[0]=other[0];x[7:-3]=other[7:-3]
    return x
def swaps(mask,bundle,npaths=24):
    c,m,k,p,a,b=bundle
    rows=[];samples=[0,20,60,160,len(k)]
    for j in range(len(a)):
        x=combine(a[j],b[j],mask)
        seeds=np.random.SeedSequence([SEED,mask,j]).generate_state(npaths,dtype=np.uint64)
        y,r,d=moment_path(m,k,p,samples,x,initial_scale=2*c.scale,noise='drift',seeds=seeds)
        observed=y[:,-1,0]>0.
        base=dict(mask=mask,rep=j,tries=npaths,success=int(observed.sum()),survival=observed.mean(),
                    N=x[0],x=x[1],h=x[2],z=x[3],Gx=x[4],Gh=x[5],Gz=x[6],stock=x[7:-3].sum(),updates=int(d[:,1].sum()))
        for l in [1,2,3,4]:
            name=str(samples[l]);base['alive_'+name]=int((y[:,l,0]>0.).sum());base['N_'+name]=y[:,l,0].mean()
        rows.append(base)
    return rows
def allocation(table):
    # Exact average over all possible orders of adding these components.
    s=table.pivot(index='rep',columns='mask',values='survival')
    a={}
    for j,key in enumerate(FACTORS):
        q=0.
        for k in range(32):
            if k&(1<<j):continue
            gain=s[k+(1<<j)]-s[k]
            q+=gain/(5*comb(4,k.bit_count()))
        a[key]=q
    x=pd.DataFrame(a)
    np.testing.assert_allclose(x.sum(1),s[31]-s[0],atol=5.e-15)
    x.to_csv(D/'contributions.csv',index=False)
    r=pd.DataFrame(dict(average=x.mean(),se=x.sem()))
    r.to_csv(D/'allocation.csv')
    return r
def run():
    from concurrent.futures import ThreadPoolExecutor
    from closure import core
    D.mkdir(parents=True,exist_ok=True)
    x=pd.read_csv(APPROX/'agreement.csv').query('version=="variance"')
    a=x.loc[x.es.idxmax()]
    assert int(a['case'])==6 and a['name']=='chosen_2_2_normal'
    t=time.perf_counter()
    args=source(6)
    core(has_simd())
    def compute(k):
        f=D/f'mask_{k:02d}.csv'
        if f.exists() and len(pd.read_csv(f))==48:return
        dump(f,swaps(k,args))
    with ThreadPoolExecutor(int(os.environ.get('APEX_JOBS',3))) as pool:
        for i,_ in enumerate(pool.map(compute,range(32))):
            if i%4==0:print(i,time.perf_counter()-t,flush=True)
    table=pd.concat([pd.read_csv(D/f'mask_{k:02d}.csv') for k in range(32)],ignore_index=True)
    d=table.groupby('mask').agg(n=('tries','sum'),success=('success','sum'),survival=('survival','mean'),se=('survival','sem'),
        x=('x','mean'),head=('h','mean'),leg=('z','mean'),Gx=('Gx','mean'),N=('N','mean'),N_20=('N_20','mean'),N_160=('N_160','mean'),
        stock=('stock','mean'),updates=('updates','sum'))
    d.to_csv(D/'summary.csv')
    z=allocation(table)
    print(z.round(5).to_string());print(d.loc[[0,1,2,4,7,8,16,24,31]].round(5).to_string())
    put(D/'clock.json',dict(done=utc(),seed=SEED,updates=int(d.updates.sum()),runs=int(d.n.sum()),wall=time.perf_counter()-t))
if __name__=='__main__':run()
