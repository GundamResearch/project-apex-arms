"""CM4b. Exact reachable extrema for route recurrence under the CM2c ambiguity.
A complete leaf has the prey census before t+1 births and the predators after
the last births. The contrast coefficients are applied only to their right times.
"""
from fork_panel import *
from recurrence_score import *
from interval_panel import resource_plan,LEVELS_T
import sys
from collections import Counter
class Capture(Explorer):
    def visit(self,sequence,witness,aka=None):
        before=len(self.out)
        super().visit(sequence,witness,aka)
        if len(self.out)==before+1:
            u=self.out[-1]
            assert u['sequence']==sequence
            sim=self.sim
            stat,_=summary_ch(sim.evasion,sim.current['binary'])
            u['phases']=[stat[a:b,0].mean(0).tolist() for a,b in SLICES.values()]
@lru_cache(maxsize=1)
def capture():return Capture()
def init_r():
    if os.name=='nt':psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    capture()
def route_file(group,j,i):
    return CM/group/'forks'/f'c{j:02d}_{i:04d}.json'
def route_task(z):
    group,j,i,cell,parent,a,b,extra=z
    f=route_file(group,j,i)
    if f.exists():
        x=get(f)
        assert x['primary']==parent and x['key']==i and x['cell']==j and x['extra']==extra
        return len(x['tree']),False
    start=perf_counter()
    x=capture().explore(cell,i)
    assert x['tree'] and x['seed']==SEED+cell['h']['block']*100000+i
    verify_one(x['leaves'][0],a,b)
    extra_paths=contrast_check(cell,x,i,True) if extra else 0
    put(f,dict(cell=j,key=i,primary=parent,extra=extra,additional=extra_paths,seconds=perf_counter()-start,**x))
    return len(x['tree']),True
def matrix_rules():
    y={}
    for index,(p,k) in enumerate(product(BOTH,LINK)):
        y[p,k]={f+'_'+r:np.eye(6)[index] if r in ('X','alive') else np.zeros(6) for f in SLICES for r in ('X','W','V','alive')}
        y[p,k]['persistence']=np.eye(6)[index]
    q,r=comparison_ch(y,BOTH)
    return {'persistence':q['persistence','interaction_silent_F'],
             'interaction_paid_B':q['late_X','interaction_paid_B'],'match':q['late_X','match']}
MEAS=['persistence','abundance']+[t+'_'+r for t,r in product(('early','late'),('X','W','V'))]
def measures(term,phase):
    v=term[...,0].sum(-1)
    return np.concatenate([np.stack([v>0,v/512.],-1),phase[...,1:3,:,:3].mean(-2).reshape(v.shape+(6,))],-1)
def collect_forks(plan,n,jobs):
    folder,sig=prepare(plan)
    A=np.zeros((len(plan['cells']),n,len(MEAS)))
    for j in range(len(A)):
        z,m=collect(plan,n,folder,sig,j)
        A[j]=measures(z['terminal'],z['evo'])
    L=A.copy();U=A.copy();B=A.copy();R=A.copy()
    changes=[];events=[];stats=Counter()
    for group,j,i,cell,parent,t,a,extra in jobs:
        f=route_file(group,j,i)
        y=get(f)
        assert y['primary']==parent and y['key']==i and y['cell']==j
        leaves=y['leaves']
        verify_one(leaves[0],t,a)
        v=measures(np.array([l['terminal'] for l in leaves]),np.array([l['phases'] for l in leaves]))
        np.testing.assert_allclose(A[j,i],v[0],rtol=0.,atol=1e-14)
        L[j,i]=np.minimum(A[j,i],v.min(0));U[j,i]=np.maximum(A[j,i],v.max(0))
        B[j,i]=v[-1]
        R[j,i]=v[next(c for c,l in enumerate(leaves) if l['refined'])]
        changed=U[j,i]-L[j,i]
        changes.append(dict(cell=j,key=i,branches=len(leaves),height=max(len(l['sequence']) for l in leaves),
                      **dict(zip(MEAS,changed)),sha=sha(f)))
        for e in y['tree']:
            events.append(dict(cell=j,key=i,generation=e['gen'],patch=e['region'],turn=e['turn'],unit=e['unit'],
                               prefix='s'+e['prefix'],collision=e['answer']))
        stats.update(dict(extra=y['additional'],feeds=y['feeds'],revisited=y['work']))
    report=dict(statistics=dict(stats),worlds=A.shape[0]*n,affected=len(changes),events=len(events),capacity=512,
           positive=sum(w['collision'] for w in events),flipped=int((U[...,0]!=L[...,0]).sum()),changes=int((U[...,1]!=L[...,1]).sum()),
           recurrence=int((U[...,5]!=L[...,5]).sum()),design=sig,depth=max(x['height'] for x in changes))
    return [A,B,R,L,U],report,changes,events
def evaluate(plan,n,values):
    # Values are in blocks of cells by key by metric. The rectangular hull is
    # exact for each scalar contrast given independent choices at the forks.
    rows=[]
    A,B,R,L,U=values
    if plan['group']=='recurrence':
        q=matrix_rules()
        forms=[]
        for i in range(6):
            for m,k in estimands_ch('stress'):
                coeff=np.zeros(36);coeff[i*6:i*6+6]=q[k if k!='interaction_silent_F' else 'persistence']
                forms.append((i,m,k,coeff))
    elif plan['group']=='interval':
        forms=[]
        for i in range(5):
            x=np.eye(4)[i] if i<4 else (np.eye(4)[2]-np.eye(4)[0])
            for m in MEAS[:2]:
                for k,y,_ in levels(np.eye(9).reshape(3,3,9)):forms.append((i,m,k,np.kron(x,y)))
    else:raise KeyError(plan['group'])
    for i,m,k,coeff in forms:
        j=MEAS.index(m)
        x,y,r=[coeff@t[:,:,j] for t in [A,B,R]]
        plus=coeff.clip(min=0);minus=coeff.clip(max=0)
        lower=plus@L[:,:,j]+minus@U[:,:,j]
        upper=plus@U[:,:,j]+minus@L[:,:,j]
        assert np.all(lower<=x+1e-14) and np.all(upper>=x-1e-14)
        assert np.all(lower<=r+1e-14) and np.all(upper>=r-1e-14)
        v=assess_ch(r,m,len(forms))
        # Worst-case t limits by triangle inequality for the centred L2 norm
        # (centering is an orthogonal projection) across independent keys.
        radius=np.maximum(upper-x,x-lower)
        se0=x.std(ddof=1)/np.sqrt(n)
        se_add=np.linalg.norm(radius)/np.sqrt(n*(n-1))
        cost=t.isf(.025/len(forms),n-1)*(se0+se_add)
        rows.append(dict(test=i,metric=m,contrast=k,original=x.mean(),accept=y.mean(),minimum=lower.mean(),maximum=upper.mean(),
                  unconditional_low=lower.mean()-cost,unconditional_high=upper.mean()+cost,**{'refined_'+a:b for a,b in v.items()}))
    return rows
def run(group,n=None,workers=8):
    plan=(plan_repeat() if group=='recurrence' else resource_plan())
    assert group==plan['group']
    if n is None:n=plan['n']
    folder=CM/group/'forks';folder.mkdir(exist_ok=True,parents=True)
    cases,_,_,X=prepare_replays(n,plan)
    print('cases',len(cases),n,int(X.sum()),flush=True)
    if not cases:return
    cpu(inst())
    t0=perf_counter();fresh=total=0
    with ProcessPoolExecutor(max_workers=workers,initializer=init_r) as service:
        fs=[service.submit(route_task,q) for q in cases]
        for j,f in enumerate(as_completed(fs)):
            if f.exception():
                for u in fs:u.cancel()
                f.result()
            count,new=f.result();fresh+=int(new);total+=count
            if j%32==0 or j+1==len(fs):print('resolved',j+1,len(fs),total,fresh,round(perf_counter()-t0,2),flush=True)
    values,info,rows,events=collect_forks(plan,n,cases)
    info.update(reference=int(X.sum()))
    result=evaluate(plan,n,values)
    if n==plan['n']:
        main=pd.read_csv(CM/group/'primary.csv')
        if group=='recurrence':
            for v,r in zip(main.to_dict('records'),result):
                assert (v['index'],v['metric'],v['contrast'])==(r['test'],r['metric'],r['contrast'])
                assert abs(v['estimate']-r['original'])<1e-13
        else:
            for row in result:
                name=LEVELS_T[row['test']] if row['test']<4 else '2.4-4.8'
                item='persistence' if row['metric']=='persistence' else 'focal_count'
                x=main[(main['exposure']==name)&(main.test==row['contrast'])&(main.metric==item)]
                assert len(x)==1 and abs(float(x['mean'].values[0])-row['original'])<1.e-13
        dump(folder/'results.csv',result);dump(folder/'cases.csv',rows);dump(folder/'steps.csv',events)
        put(folder/'assessment.json',info)
    print(info,flush=True)
if __name__=='__main__':
    run(sys.argv[1],workers=int(os.environ.get('APEX_JOBS','10')))