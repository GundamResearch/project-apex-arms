"""AS. Selection accounting. Each original AO path is required back, including all terminal bodies."""
from curvature_trial import *
from quantitative import Inheritance,arr,MATING,C
from exact_body import WORK,cc
from probes import full
from invasion import resident
from concurrent.futures import ThreadPoolExecutor
import hashlib
RE=OUT/'replay'
WINDOW=np.array(STEPS)-1
@lru_cache(maxsize=2)
def make_lib(avx):
    def source(n):return (ROOT/'src'/n).read_text('utf8')
    base=source('individuals.c');s=source('direct.h')
    s=s.replace('const double u=exp(-U),v=exp(-V),com=', '''const double *nodes=size+m->g;
    const double u=exp(-calibrated(U,nodes)),v=exp(-calibrated(V,nodes+10)),com=''')
    lo=base.index('static inline void interpolate(');hi=base.index('API void evaluate_bodies(')
    q=source('quantitative.c')
    q=q.replace('API int quantitative(','API int replay(')
    q=q.replace('double *diag,uint64_t seed){','double *diag,uint64_t seed,const double *more,double *area,double *scores,int active){')
    q=q.replace('        int born=new_cohort(','''        if(at>=c.nt||pairing!=1||randomize){status=-36;break;}
        double *out=scores+at*AS_W;
        status=assess(&c,tab,more,n,L,now,G,R,den,work,inv,weight,area,out,active);
        if(status)break;
        int born=new_cohort(''')
    q=q.replace('        n=born;','''        if(!born){status=-34;break;}
        add_realized(born,G1,L,out);
        n=born;''')
    text='\n'.join([source('draws.h'),base[:lo],source('probes.h'),s,base[hi:],source('replay.h'),q])
    path=WORK/('replay_'+hashlib.sha256(text.encode()).hexdigest()[:12]+'.c')
    WORK.mkdir(exist_ok=True,parents=True)
    if not path.exists():path.write_bytes(text.encode())
    dll=C.CDLL(str(cc(avx,path)))
    dll.replay.argtypes=[C.c_void_p]*18+[C.c_uint64,C.c_void_p,C.c_void_p,C.c_void_p,C.c_int]
    dll.replay.restype=C.c_int
    return dll
@lru_cache(maxsize=1)
def params():
    c=settings()[0]
    q,sims,seq,g=prepare(c)
    more=arr([sims[k].m.table for k in [0,3,2,1]])
    assert more.shape==(4,411)
    assert np.allclose(more[:,14:17],[1.9875,3.975,0.],atol=1.e-13)
    return c,q,sims,seq,g,more
def first(r):
    c,q,sims,seq,g,more=params()
    seed=lambda *v:make_seed(MASTER,c.world+1,r,*v)
    z=q.initial(100,seed(0),replace(c.rule,initial=0.,residual=0.))
    p=Patch(z.bodies,.78*seq[0,:,None]*q.m.m.src,z.additive,z.sex)
    return q.travel(p,seq[:1],[1],100,seed(1),c.rule).end
def replay(r,arm,state=None,times=WINDOW,seed=None):
    c,q,sims,seq,g,more=params()
    sim=sims[arm].m;rule=c.rule
    s=state if state is not None else first(r)
    seed=make_seed(MASTER,0,r,2,0,arm) if seed is None else seed
    n=s.n;L=rule.components
    _,env,new=rule.scales()
    z=arr(np.r_[new,env]);cap=628
    t=np.ascontiguousarray(times,dtype=np.int32)
    supply=arr(seq[1:int(t[-1])+1])
    assert t[0]==0 and (np.diff(t)>0).all() and t[-1]==len(supply)
    dims,par=sim.inputs(len(supply),len(t),n,cap,0,100,Inheritance())
    dims=np.r_[dims,[L,MATING.index(rule.mode),0]].astype(np.int32)
    y=np.empty((len(t),len(REPORT)))
    end=np.empty((cap,3));endR=np.empty_like(s.R,dtype=float)
    G=np.empty((cap,3,L,2));roles=np.empty((cap,3),np.int32)
    meta=np.zeros(5,np.int32);diag=np.zeros(cap+1);stats=np.zeros((len(t),37));area=np.empty(cap*(3*sim.width+6))
    args=(dims,par,sim.table,sim.params,arr(s.bodies),arr(s.R),arr(s.additive),np.ascontiguousarray(s.sex,dtype=np.int32),z,supply,t,y,end,endR,G,roles,meta,diag)
    status=make_lib(sim.vector).replay(*(x.ctypes.data for x in args),int(seed),more.ctypes.data,area.ctypes.data,stats.ctypes.data,arm*3)
    if status:raise RuntimeError(('replay',status))
    p,lost,tmp,tcount,empty=map(int,meta)
    assert tcount==len(t) and lost<0 and empty<0 and p>0 and np.isfinite(stats).all()
    assert np.array_equal(stats[:,36],np.r_[0,np.diff(t)]) and diag[-1]==stats[:,34].sum()
    true=y[:,14:17]-y[0,14:17]
    acc=(stats[:,:3]+stats[:,3+arm*21:6+arm*21]+stats[:,27:30]).cumsum(0)
    err=np.max(abs(true-acc))
    assert err<3.e-11 and stats[:,35].max()<2.e-13,(err,stats[:,35])
    return y[:,OBS],stats,end[:p].copy(),err
def explicit(state):
    c,q,sims,seq,g,more=params()
    a=Factorization(basis(c.w,designs()['log']))
    s=state
    pop=s.additive.sum(axis=(2,3))
    kinds=[s.sex==i for i in (0,1)]
    B=sum(pop[l].mean(0) for l in kinds)/2
    tables=np.stack([full(a,curves(c,key,a),s.bodies)[:,:2*a.n+2] for key in ['minus','reach_plus','reach_minus','plus']])
    d=a.mv(s.bodies)[1]
    data=[]
    for j in range(8):
        active=(j&1)+2*((j>>(1+(d<0).astype(int)))&1)
        tab=tables[active,np.arange(len(d))]
        y=np.r_[np.ones(s.n)/100.,s.R.ravel()]
        u,_,fitness=resident(a,y,tab,seq[1])
        C=sum(np.average(pop[l],0,weights=fitness[l]) for l in kinds)/2
        data.append(C-B)
    return B-pop.mean(0),np.stack(data)
def audit():
    c,q,sims,seq,g,more=params()
    results=[]
    for arm in [0,1]:
        for t in [1,140,840,2240,4479,4480]:
            for rep in [3,91]:
                state=first(rep)
                if t>1:state=sims[arm].travel(state,seq[1:t],[t-1],100,make_seed(MASTER,0,rep,2,0,arm),c.rule).end
                B,U=explicit(state)
                y,v,p,err=replay(rep,arm,state,[0,1],seed=30002022)
                rel=max(abs(B-v[1,:3]).max(),abs(U.ravel()-v[1,3:27]).max())
                assert rel<1.e-12
                results.append(dict(arm=arm,time=t,rep=rep,n=len(state.sex),switches=8,error=rel,closure=err))
    dump(RE/'verification.csv',results)
    print('independent',len(results),max(x['error'] for x in results),flush=True)
def worker(start):
    f,j=path(0,start);assert sha(f)==get(j)['sha']
    rec=RE/f'as_{start:04d}.npz';ok=rec.with_suffix('.json')
    if rec.exists() and ok.exists() and get(ok)['sha']==sha(rec):return
    start0=perf_counter();rows=[];err=0.;eb=0.;es=0.;size=0
    with np.load(f) as a:
        ref=a['values'];offset=a['offset'];allb=a['bodies']
    for r in range(UNIT):
        p=first(start+r)
        for k in range(2):
            obs,d,b,dev=replay(start+r,k,p)
            q=ref[r,k];i=r*5+k
            bodies=allb[offset[i]:offset[i+1]]
            eb=max(eb,np.max(abs(b-bodies)));es=max(es,np.max(abs(obs-q)));err=max(err,dev)
            assert max(eb,es)<1.e-11
            size+=len(b);rows.append(d)
    data=np.stack(rows).reshape(UNIT,2,len(WINDOW),37)
    temp=rec.with_suffix('.tmp.npz')
    np.savez_compressed(temp,stats=data)
    temp.replace(rec)
    put(ok,dict(sha=sha(rec),size=size,elapsed=perf_counter()-start0,closure=err,body=eb,record=es))
def start():
    start0=perf_counter();RE.mkdir(exist_ok=True)
    c,q,sims,seq,g,more=params();make_lib(sims[0].m.vector)
    audit()
    if 'test' in sys.argv:
        s=perf_counter()
        for arm in (0,1):
            y,v,p,err=replay(21,arm)
            b=animals(21,arm)
            print(len(p),np.max(abs(b-p)),err,round(perf_counter()-s,3))
        return
    n=int(os.getenv('APEX_JOBS',4))
    tasks=list(range(0,c.n,UNIT))
    with ThreadPoolExecutor(n) as pool:
        for i,_ in enumerate(pool.map(worker,tasks),1):
            print(i,len(tasks),round(perf_counter()-start0,2),flush=True)
    put(RE/'clock.json',dict(jobs=n,elapsed=perf_counter()-start0,batches=len(tasks),done=utc()))
if __name__=='__main__':start()
