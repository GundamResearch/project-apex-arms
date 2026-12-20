"""BQ4 | Exact genome-matched translocation, introduction and repeat bottlenecks."""
from windows_apex import *
import hashlib
FSET=BH/'founders'
INDEX8=9057236
REGCOL=['focal.'+k for k in ('n','arrival','effective','L','A','J','G','arm','flex','grip','strong_arm','learn','retain','kg_body','coverage','carrion','neural','fitness','intercept','held')]
EXTRA_CASES=dict(isolated=dict(disp=0.),freeze=dict(mut=0.),neutral=dict(neutral=1.),wind=dict(regime='wind'),
    lighter=dict(mass=.58),fixed=dict(guild='H0R0'),backward=dict(sequence='backward'),stable=dict(nochange=True))
CELL_TICKS=sorted(set(TICKS+[47,95,143,191]))
WIDTH=384
FMAIN=1152
def design(g):
    if g=='allocation':
        for n,k,h in product((6,24,60),(1,2,3,6),('whole','never','first32')):
            yield dict(type=g,case='full',start_n=n,sites=k,arm=h)
    elif g=='facets':
        for (name,m),n,k,h in product(EXTRA_CASES.items(),(6,24,60),(1,6),('whole','never')):
            yield dict(type=g,case=name,start_n=n,sites=k,arm=h)
    elif g=='donors':
        for name in ('retained','replacement','naive','both','adults','newcomer'):
            for n,h in product(([0] if name=='adults' else [6,24]),('whole','never','first32')):
                yield dict(type=g,case=name,start_n=n,sites=1,arm=h)
    else:raise ValueError(g)
def group(g):
    return list(design(g)),dict(allocation=FMAIN,facets=384,donors=1536)[g]
def code(g):return dict(allocation=25,facets=26,donors=27)[g]
def tconfig(row):
    x=dict(label=row['case'],block=code(row['type']),arm=row['arm'])
    if row['type']=='facets':
        if row['case']=='stable':x.update(sequence='flat')
        else:x.update(EXTRA_CASES[row['case']])
    if row['type']=='donors':x.update(sequence='cycle')
    return x
def distribution(n,offset):
    assert n%6==0 and offset%6==0
    out=np.empty((n,6),dtype='i4')
    for i in range(0,n,6):
        key=(offset+i)//6
        y=np.random.Generator(np.random.Philox([INDEX8,key]))
        u=y.permutation(6)
        ix=y.permutation(6)
        out[i:i+6]=u[(np.arange(6)[None,:]+ix[:,None])%6]
    for j in range(6):
        assert np.all(np.bincount(out[:,j],minlength=6)==n//6)
    return out
def check_empty(s):
    # Sanity check that no future exercise can read residual members.
    v=s.pool[:,:s.cap]
    mask=s.xp.arange(s.cap)[None,:]<s.pop[:,:,0].reshape(-1,1)
    assert not s.xp.any(v[~mask])
def digest(v):
    return hashlib.sha256(np.ascontiguousarray(v).view('u1')).hexdigest()
def donor_pool(s,n,offset,empty=False):
    xp=s.xp
    x=dict(block=29,arm='whole',sequence='cycle')
    # Distinct streams for donors, community-only history and the post-sampling phase.
    # Matched seed with and without founders during prehistory.
    w=worlds(x,offset,n,pre=True)
    if not empty:w=[replace(z,start='plains') for z in w]
    configured(s,w);s.span=(0,264)
    result=s.run([0,31,79,131],132)
    counts=count_all(result)
    f=s.host(s.pool[:,:s.cap]).reshape(n,s.d,s.cap,NG)
    if empty:assert not counts[:,:,0].any()
    alive=s.host(s.pop[:,:,0])
    mask=np.arange(s.cap)[None,None,:]<alive[:,:,None]
    sample=np.zeros((n,24,NG),dtype='f8')
    donors=np.full((n,24),-1,'i4')
    for i in range(n):
        a0=np.random.Generator(np.random.Philox([INDEX8,713,offset+i]))
        a=a0.permutation(np.flatnonzero(mask[i].ravel()))[:24]
        sample[i,:len(a)]=f[i].reshape(-1,NG)[a];donors[i,:len(a)]=a
    q=result['qc']
    summary=dict(first=w[0].seed,events=q[...,:4].sum((0,1,2)).tolist(),errs=q[...,7:12].max((0,1,2)).tolist(),
        empty=empty,checksum=digest(sample),offset=offset)
    return dict(states=s.pool.copy(),census=s.pop.copy(),sampled=xp.asarray(sample),alive=alive.sum(1).astype('i4'),
        counts=counts,addresses=donors,snap=result['snapshot'].sum(2).astype('f4'),meta=summary)
def place(s,row,offset,n,source=None):
    x=tconfig(row)
    xp=s.xp;target=row['start_n'];k=row['sites'];style=row['case']
    post=row['type']=='donors'
    sites=distribution(n,offset)
    if post:sites[:,0]=0
    seed=init(s,x|dict(ninit=max(1,target)),offset,n)
    own=s.pool[::s.d,:max(target,1)].copy()
    cens=np.full(n,target,'i4')
    if post:
        assert source is not None
        if style in ('retained','naive','adults','newcomer'):
            s.pool[:,s.cap:]=source['states'][:,s.cap:]
            s.pop[:,:,1:]=source['census'][:,:,1:]
        if style=='adults':
            s.pool[:,:s.cap]=source['states'][:,:s.cap]
            s.pop[:,:,0]=source['census'][:,:,0]
            return seed,dict(start=s.host(s.pop[:,:,0]),eligible=source['alive']>0),digest(s.host(s.pool[:,:s.cap]))
        if style!='newcomer':cens=np.minimum(cens,source['alive'])
        if style in ('retained','replacement'):own=source['sampled'][:,:target]
    # Assign founder j to site rank j modulo k. This preserves every founder exactly once.
    s.pop[:,:,0]=0
    s.pool[:,:s.cap]=0.
    worlds=xp.arange(n,dtype='i4')[:,None]
    individuals=xp.arange(target,dtype='i4')[None,:]
    rows=xp.asarray(sites[:,np.arange(target)%k])
    loc=worlds*s.d+rows
    seat=individuals//k
    valid=individuals<xp.asarray(cens[:,None])
    s.pool[loc,seat]=xp.where(valid[:,:,None],own,0.)
    expected=np.zeros((n,s.d),'u4')
    world=np.arange(n)
    for j in range(k):
        expected[world,sites[:,j]]=np.maximum(0,(cens-j+k-1)//k)
    s.pop[:,:,0]=xp.asarray(expected)
    assert (expected.sum(1)==cens).all()
    picked=s.pool[loc,seat]
    assert not xp.any((picked!=own)&valid[...,None])
    check_empty(s)
    return seed,dict(start=expected,eligible=cens>0),digest(s.host(picked))
def calculate(s,row,offset,n,source):
    t=perf_counter()
    seed,start,check=place(s,row,offset,n,source)
    r=s.run(CELL_TICKS,keep=True,visit=(ep:=Endpoints(s)))
    seconds=perf_counter()-t
    q=r['qc'];end=r['terminal']
    f=np.concatenate([q[...,0],end[None,:,:,0]],axis=0).transpose(1,0,2).astype('u1')
    np.testing.assert_array_equal(f[:,0],start['start'])
    assert (f[:,-1].sum(1)[~start['eligible']]==0).all()
    out=trim(s,r,[FIELDS[c] for c in TRAJECTORY],[FIELDS[c] for c in REGCOL])|dict(census=f,derived=ep.out)|start
    y=r['snapshot'][-1,:,:,FIELDS['focal.n']]
    assert np.all(y.sum(1)==ep.out[:,0])
    info=dict(n=n,seed=seed,founder_hash=check,first=offset,gpu_s=seconds,all_s=perf_counter()-t,
       breeders=q[...,:4].sum((0,1,2)).tolist(),max_err=q[...,7:12].max((0,1,2)).tolist(),steps=s.steps,cap=s.cap,turns=s.turns)
    return out,info
def run(g):
    folder=FSET/g;folder.mkdir(exist_ok=True,parents=True)
    h,rep=group(g)
    metadata=dict(cells=h,rep=rep,firstkey=[worlds(tconfig(v),0,1)[0].seed for v in h],width=WIDTH,allocation_key=INDEX8,
            regions=KEYS,ticks=CELL_TICKS,columns=ALL,history=TRAJECTORY,area=REGCOL,derived=Endpoints.names,
            fate=FATES,bounds=EDGES,pre_ticks=[0,31,79,131])
    book=folder/'plan.json'
    if book.exists():assert get(book)==json.loads(json.dumps(metadata))
    else:put(book,metadata)
    sig=sha(book);t=perf_counter();total=rep*len(h)
    outidx=0;sim=None;work=None
    with Meter(.75) as log,ThreadPoolExecutor(1) as pool:
        for offset in range(0,rep,WIDTH):
            n=min(WIDTH,rep-offset)
            donor=None;missing=None
            for j,a in enumerate(h):
                f=folder/f'p{j:03d}_{offset:04d}.npz';meta=f.with_suffix('.json');outidx+=n
                if f.exists() and meta.exists():
                    hd=get(meta);assert hd['sha']==sha(f) and hd['first']==offset and hd['design']==sig
                    continue
                if sim is None:sim=Expression()
                if g=='donors':
                    emp=a['case']=='newcomer'
                    if donor is None or emp!=missing:
                        missing=emp;log.active='pre'
                        donor=donor_pool(sim,n,offset,emp)
                        extras=dict(counts=donor['counts'],addresses=donor['addresses'],adult=donor['snap'])
                        srcfile=folder/f'prior_{int(emp)}_{offset:04d}.npz'
                        checkpointer(srcfile,donor['meta']|dict(design=sig),extras)
                log.active=f.stem
                out,record=calculate(sim,a,offset,n,donor)
                record.update(row=j,design=sig)
                if work:work.result()
                work=pool.submit(checkpointer,f,record,out)
                if j%4==0 or outidx==total:
                    print(g,outidx,total,j,a['case'],round(record['gpu_s'],2),round(perf_counter()-t,1),flush=True)
                    if log.records:dump(folder/('profile_'+log.stamp.replace(':','-')+'.csv'),log.records)
        if work:work.result()
        if log.records:dump(folder/('profile_'+log.stamp.replace(':','-')+'.csv'),log.records)
    put(folder/('device_'+log.stamp.replace(':','-')+'.json'),dict(stats=log.stats(),model=model()))
if __name__=='__main__':run('allocation');run('donors');run('facets')
