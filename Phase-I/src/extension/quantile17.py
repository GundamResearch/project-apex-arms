"""Exploratory maximum over time of spatial quantiles. Exact order-statistic pruning on sampled inputs."""
from plan12 import *
from scipy.signal import butter,sosfilt
import heapq,threading,functools
from concurrent.futures import ThreadPoolExecutor,as_completed
from section_fem import warping
from margin_capture import matrix
from monitor import Meter
D=RES/'smooth17';R=D/'quantile'
NAMES=readj(RES/'paired_segments/summary.json')['order']
@functools.lru_cache(None)
def area(b,j,h):
    root=ET.fromstring(gzip.decompress((D/'inputs'/f'N_P01_{b}'/'configuration.xml.gz').read_bytes()))
    _,(mask,p,c)=matrix(root,NAMES[j])
    v,xy,a=warping(mask,p,int(round(p[0]*1000/h)))
    assert v['weak_residual']<1e-7
    a[:,:3]*=1e-6;a[:,3]*=np.sqrt(3)*1e-6
    return np.ascontiguousarray(a[:,:3]),np.ascontiguousarray(abs(a[:,:3])),np.ascontiguousarray(a[:,3]**2)
def optimize(v,geo,seed,control=False):
    A,B,tau=geo
    # Evaluate linear interpolation after taking square roots.
    n=len(A);a,rem=divmod((n-1)*95,100);ix=[a,a+1];delta=rem*.01
    def perc(y):
        y.partition(ix)
        return (1.-delta)*np.sqrt(y[a])+delta*np.sqrt(y[a+1])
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
    for k in range(4):samples.add(int(abs(v[:,k]).argmax()))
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
    # Different quantile implementation at the maximizing step.
    x=v[-who];p=np.hypot(A@x[:3],np.sqrt(tau)*x[3])
    error=abs(float(np.percentile(p,95))-best);assert error<1.e-9
    brute=''
    if control:
        m=0.
        for t in range(0,len(v),24):
            h=v[t:t+24];u=(h[:,:3]@A.T)**2+h[:,3,None]**2*tau
            u.partition(ix,axis=1)
            m=max(m,float(np.max((1.-delta)*np.sqrt(u[:,a])+delta*np.sqrt(u[:,a+1]))))
        brute=abs(m-best);assert brute<1.e-8
    return dict(q95=best,at_step=1-who,times=len(v),seeds=len(samples),unique_exact=len(trials),direct=exact_count,pruned=skipped,
                nodes=bound_count,largest_dropped=max_drop,points=n,best_check=error,brute_error=brute)
def one(key):
    file=R/(key+'.json');lds=D/'runs'/('N_'+key+'_local')/'loads.npz'
    inp=D/'equivalent'/(key+'.json')
    if file.is_file():
        z=readj(file);assert z['script']==sha(__file__) and z['data']==sha(lds)and z['source']==sha(inp)
        return z['rows']
    with np.load(lds)as f:x=f['wrench']
    cases=readj(inp)['rows']
    v=sosfilt(butter(2,5.,fs=10000.,output='sos'),x,axis=0)
    records=[]
    for t in cases:
        j=t['shaft'];i=[0,2,3,5].index(j)
        p=t['pitch_mm'];model=t['body']
        ref=area(model,j,p)
        rec=optimize(np.ascontiguousarray(v[:,i,:]),ref,t['at_step']-1,key=='P01_B_box' and j==2 and p==2.5)
        assert rec['q95']<=t['combined_MPa']+1e-7 and rec['q95']+1e-7>=t['q95_at_max']
        records.append(dict(case=t['case'],body=model,law=t['law'],region=t['part'],shaft=j,pitch_mm=p,
                    peak=t['combined_MPa'],at_peak=t['q95_at_max'],load=t['force_sha'],**rec))
    writej(file,dict(script=sha(__file__),data=sha(lds),source=sha(inp),rows=records))
    return records
def run(workers,partial=False):
    R.mkdir(exist_ok=True);spec=ROOT/'docs/Quantile17.md'
    if not (R/'spec.json').exists():
        writej(R/'spec.json',dict(sha=sha(spec),script=sha(__file__)))
        checkpoint('Q17_spec',sha=sha(spec))
    jobs=sorted(f.stem for f in (D/'equivalent').glob('*.json'))
    if not partial:assert len(jobs)==96
    now=time.perf_counter();data=[]
    with Meter('q17_bound',2.)as m,ThreadPoolExecutor(workers)as pool:
        m.stage='quantile'
        for task in as_completed(pool.submit(one,x)for x in jobs):
            data.extend(task.result())
            if len(data)%64==0:print('Shaft histories',len(data),round(time.perf_counter()-now,3),flush=True)
    print('Total',len(data),sum(x['nodes']for x in data),sum(x['unique_exact']for x in data),flush=True)
    if not partial:
        data.sort(key=lambda r:(r['case'],r['body'],r['law'],r['shaft'],r['pitch_mm']))
        dest=ROOT/'publication/data/Q17_fields.csv'
        table(dest,data)
        shutil.copyfile(spec,ROOT/'publication/protocols/Quantile17.md')
        checkpoint('Q17_end',sha=sha(dest),n=len(data))
if __name__=='__main__':run(int(sys.argv[1]),'--partial'in sys.argv)