"""Area19b / a placement-free upper bound for a fixed amount of sampled material."""
from scale18 import *
from collections import defaultdict
Y=RES/'area19';R=Y/'hot'
def optimize(v,geo,seed,how_many,control=False):
    A,B,tau=geo
    n=len(A);k=n-how_many
    def perc(y):
        y.partition(k)
        return np.sqrt(y[k:].mean())
    def direct(t):
        return perc((A@v[t,:3])**2+tau*v[t,3]**2)
    trials={};bound_count=0;skipped=0;max_drop=0.
    def test(t):
        if t not in trials:trials[t]=direct(t)
        return trials[t]
    def bound(l,r):
        m=v[l:r];lo=m.min(0);hi=m.max(0)
        base=abs(A@((lo[:3]+hi[:3])*.5))
        base+=B@((hi[:3]-lo[:3])*.5)
        return perc(base**2+tau*max(abs(lo[3]),abs(hi[3]))**2)
    samples={0,len(v)-1,seed}
    for col in range(4):samples.add(int(abs(v[:,col]).argmax()))
    best,who=max((test(t),-t)for t in samples)
    # Recursion partitions all step indices. Extra seed evaluations are cached.
    stack=[(0,len(v))];width=0;exact_count=0
    while stack:
        l,r=stack.pop()
        if r-l>3:
            q=bound(l,r);bound_count+=1
            if q+1.e-9<best:
                max_drop=max(max_drop,q);skipped+=r-l;continue
            t=(l+r)//2
            best,who=max((best,who),(test(t),-t))
            stack.extend([(l,t),(t+1,r)]);exact_count+=1
        else:
            for t in range(l,r):best,who=max((best,who),(test(t),-t));exact_count+=1
    assert skipped+exact_count==len(v) and max_drop<=best+1e-9
    x=v[-who]
    all_stress=np.hypot(A@x[:3],np.sqrt(tau)*x[3])
    sel=np.argpartition(all_stress,k)[k:]
    true=np.linalg.norm(all_stress[sel])/np.sqrt(how_many);error=abs(float(true)-best)
    assert error<1.e-8
    brute=''
    if control:
        m=0.
        for i in range(0,len(v),20):
            z=v[i:i+20];s=np.hypot(z[:,:3]@A.T,z[:,3,None]*np.sqrt(tau))
            s.partition(k,axis=1)
            m=max(m,float(np.max(np.linalg.norm(s[:,k:],axis=1)/np.sqrt(how_many))))
        brute=abs(m-best);assert brute<1.e-8
    return dict(hottest=best,at_step=1-who,seeds=len(samples),unique_exact=len(trials),direct=exact_count,pruned=skipped,
                nodes=bound_count,largest_dropped=max_drop,points=n,best_check=error,brute_error=brute,minimum=float(all_stress[sel].min()),largest=float(all_stress[sel].max()))
def one(key,ref):
    f=R/(key+'.json');src=inputs(key)
    if f.exists():
        rec=readj(f);assert rec['script']==sha(__file__) and rec['loads']==sha(src)
        return rec['rows']
    with np.load(src)as z:v=sosfilt(butter(2,5.,fs=10000.,output='sos'),z['wrench'],axis=0)
    out=[]
    for r in ref:
        j=int(r['shaft']);pitch=float(r['pitch_mm']);b=r['body']
        A=q17.area(b,j,pitch);take=int(r['each']);assert take==round(25/pitch**2)
        z=optimize(np.ascontiguousarray(v[:,[0,2,3,5].index(j),:]),A,int(r['at_step'])-1,take,
             key=='P01_S_box'and j==2 and pitch==2.5)
        assert z['hottest']>=float(r['square'])-1.e-7
        out.append(dict(case=r['case'],body=b,law=r['law'],shaft=j,pitch_mm=pitch,load=r['load'],take=take,**z))
    writej(f,dict(script=sha(__file__),loads=sha(src),rows=out));return out
def main(n):
    R.mkdir(exist_ok=True)
    file=Y/'squares.csv';source=ROOT/'docs/Placement19.md';spec=R/'implementation.json'
    info=dict(method=sha(__file__),script=sha(q17.__file__),rule=sha(source),squares=sha(file))
    if not spec.exists():
        writej(spec,info);checkpoint('Placement19_repair',sha=sha(source),plan=sha(spec),issue='separate component loop and order statistic indices after failed self test; zero completed histories')
    else:assert readj(spec)==info
    jobs=defaultdict(list)
    for r in readtab(file):jobs['_'.join(r[t] for t in ['case','body','law'])].append(r)
    assert len(jobs)==384
    start=time.perf_counter();rows=[]
    with Meter('placement19',1.)as m,ThreadPoolExecutor(n)as pool:
        m.stage='prepare'
        for p,b,j in itertools.product([2.5,1.25,.625],'SLB',[0,2,3,5]):q17.area(b,j,p)
        m.stage='top-area'
        for i,task in enumerate(as_completed(pool.submit(one,key,z)for key,z in jobs.items())):
            rows+=task.result()
            if(i+1)%32==0:print('Spatial',i+1,round(time.perf_counter()-start,2),flush=True)
    rows.sort(key=lambda r:(r['case'],r['body'],r['law'],r['shaft'],r['pitch_mm']))
    assert len(rows)==4608
    table(Y/'hottest.csv',rows)
    r=dict(rows=len(rows),direct=sum(x['unique_exact']for x in rows),elapsed=time.perf_counter()-start,
        brute=[x['brute_error']for x in rows if x['brute_error']!=''],sha=sha(Y/'hottest.csv'))
    writej(Y/'hot_summary.json',r);checkpoint('Placement19_end',**r);print(r)
if __name__=='__main__':main(int(sys.argv[1]))