"""CM2c. Every reachable uncertainty on the flag ledger. One CPU explorer per child process."""
from fork_contact import *
FORK=CM/'uncertainty'
@lru_cache(maxsize=1)
def single():return Explorer()
def init():
    if os.name=='nt':psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    single()
def destination(j,k):return FORK/'cases'/f'c{j:02d}_{k:04d}.json'
def job(record0):
    p,j,i,cell,parent,a,b,extra=record0
    f=destination(j,i)
    if f.exists():
        result=get(f)
        assert result['primary']==parent and result['cell']==j and result['key']==i
        return j,i,len(result['tree']),False
    start=perf_counter()
    x=single().explore(cell,i)
    assert x['tree'] and x['seed']==SEED+cell['h']['block']*100000+i
    verify_one(x['leaves'][0],a,b)
    paths=contrast_check(cell,x,i,True) if extra else 0
    put(f,dict(group=p,cell=j,key=i,primary=parent,extra=extra,additional=paths,seconds=perf_counter()-start,**x))
    return j,i,len(x['tree']),True
def prepare_replays(n,plan):
    area,sig=prepare(plan)
    w=plan['width'];assert n%w==0
    jobs=[];base=np.zeros((len(plan['cells']),n))
    census=np.zeros_like(base);mask=np.zeros_like(base)
    for off in range(0,n,w):
        for j,cell in enumerate(plan['cells']):
            x,m=record(plan,j,off,sig)
            base[j,off:off+w]=x['out_persistence']
            census[j,off:off+w]=x['terminal'][:,:,0].sum(1)
            unknown=x['energy'][:,3,:,14].sum(1)
            mask[j,off:off+w]=unknown
            for k in np.flatnonzero(unknown):
                jobs.append((plan['group'],j,off+int(k),cell,m['sha'],x['terminal'][k],x['energy'][k,3],len(jobs)%25==0))
    return jobs,base,census,mask
def audit(n=None,workers=12,read_only=False):
    start=perf_counter()
    plan=design_cm()
    if n is None:n=plan['n']
    jobs,A,B,X=prepare_replays(n,plan)
    print('ledger',n,len(jobs),int(X.sum()),flush=True)
    (FORK/'cases').mkdir(parents=True,exist_ok=True)
    cpu(inst())
    if not read_only:
        with ProcessPoolExecutor(max_workers=workers,initializer=init) as service:
            fs=[service.submit(job,q) for q in jobs]
            done=0
            for i,f in enumerate(as_completed(fs)):
                if f.exception():
                    for x in fs:x.cancel()
                    f.result()
                j,k,m,new=f.result();done+=int(new)
                if i%24==0 or i+1==len(fs):print('tree',i+1,len(fs),j,k,m,done,round(perf_counter()-start,1),flush=True)
    return evaluate_results(jobs,A,B,X,n==plan['n'])
def evaluate_results(jobs,A,B,X,save):
    groups=[A.copy() for _ in range(4)]
    census=[B.copy() for _ in range(4)]
    report=[];traces=[];primary=[];full=0
    n=A.shape[1];summary=[];tested=0
    for _,j,k,c,h,ref,tot,ex in jobs:
        f=destination(j,k)
        d=get(f)
        assert d['primary']==h and d['key']==k and d['cell']==j and d['extra']==ex
        events=d['tree'];leaves=d['leaves']
        verify_one(leaves[0],ref,tot)
        tested+=int(ex)
        assert leaves[0]['sequence']=='0'*int(X[j,k]) and not '0' in leaves[-1]['sequence']
        assert len(events)+1==len(leaves)
        assert len({v['prefix'] for v in events})==len(events)
        ids={v['prefix'] for v in events}|{v['sequence'] for v in leaves}
        assert len(ids)==len(events)+len(leaves)
        assert all(w['prefix']+s in ids for w in events for s in '01')
        assert all(t['answer'] in (0,1) for t in events)
        for item in events:
            traces.append(dict(cell=j,key=k,**{x:item[x] for x in ['prefix','gen','turn','region','unit','answer','sampled_gap','at']}))
        y=[v for v in leaves if v['refined']]
        assert len(y)==1
        L=min(leaves,key=lambda w:w['focal']);U=max(leaves,key=lambda w:w['focal'])
        for idx,w in enumerate([leaves[-1],y[0],L,U]):
            groups[idx][j,k]=w['alive'];census[idx][j,k]=w['focal']
        report.append(dict(cell=j,key=k,original=len(leaves[0]['sequence']),explored=len(events),height=max(len(w['sequence']) for w in leaves),
            lower=L['focal'],upper=U['focal'],negative=leaves[0]['focal'],positive=leaves[-1]['focal'],certified=y[0]['focal'],
            decision=int(L['alive']!=U['alive']),changed=int(L['focal']!=U['focal']),
            touched=int(len({str(w['terminal']) for w in leaves})>1),work=d['work'],calls=d['feeds'],
            cross=d['additional'],file=sha(f)))
    U,H,L,R=groups # optimistic endpoint, refined endpoint, minimum and maximum observed
    safe=X==0
    assert np.array_equal(A[safe],L[safe]) and np.all(R>=L)
    assert np.all((A>=L)&(A<=R)) and np.all((H>=L)&(H<=R))
    for j in range(len(A)):
        summary.append(dict(cell=j,n=n,initial=A[j].sum(),disputed=(X[j]>0).sum(),eligible=int(X[j].sum()),
             accept=U[j].sum(),ball=H[j].sum(),lowest=L[j].sum(),highest=R[j].sum(),changed_accept=(A[j]!=U[j]).sum(),
             changed_refined=(A[j]!=H[j]).sum(),abundance=B[j].mean(),accept_count=census[0][j].mean(),
             ball_count=census[1][j].mean(),low_count=census[2][j].mean(),high_count=census[3][j].mean()))
    for delay,off in [(.5,0),(.75,9)]:
        for label,w,b in levels(np.eye(9).reshape(3,3,9)):
            q=np.zeros(18);q[off:off+9]=w
            plus,minus=q.clip(0),q.clip(max=0)
            low,high=plus@L+minus@R,plus@R+minus@L
            x=q@A
            assert np.all(low<=x) and np.all(high>=x)
            span=abs(q)@(X>0)
            assert ((x-low<=span)&(high-x<=span)).all()
            for tag,y in [('negative',x),('positive',q@U),('refined',q@H),('worst_low',low),('worst_high',high)]:
                primary.append(dict(lag=delay,test=label,rule=tag,broad_radius=span.mean(),**est_cm(y,'persistence',24,b)))
    p=pd.DataFrame(report)
    meta=dict(worlds=A.size,batches=n,affected=len(p),reference_events=int(X.sum()),all_events=int(p.explored.sum()),
      full_replays=tested,feeds=int(p.calls.sum()),visits=int(p.work.sum()),check_trajectories=int(p.cross.sum()),max_depth=int(p.height.max()),
      true_contacts=sum(q['answer'] for q in traces),any_census=int(p.touched.sum()),focal_changes=int(p.changed.sum()),
      possible_flips=int(p.decision.sum()),accept_flips=int((A!=U).sum()),ball_flips=int((A!=H).sum()))
    print(meta,flush=True)
    if save:
        for label,v in [('evaluations',report),('ledger',traces),('panels',summary),('comparisons',primary)]:dump(FORK/(label+'.csv'),v)
        put(FORK/'complete.json',meta)
    return meta