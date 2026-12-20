"""Paired per-condition re-solving of CP2k and CP2m."""
from equal_codes import *
from cue_check import count_bound
from both_bits import walk,score
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
BOTH=Z/'joint'
def table(q):
    x=q.reshape(-1,6,q.shape[-1]).transpose(1,2,0)
    return [[int.from_bytes(s.tobytes(),'little') for s in a] for a in np.packbits(x,axis=-1,bitorder='little')]
def exact(grid,n):
    full=(1<<n)-1
    return max(sum(max((v&u).bit_count() for v in x)+max((v&(full-u)).bit_count() for v in x) for x in grid) for u in range(1<<(n-1)))
def checks():
    rng=np.random.Generator(np.random.Philox(5204063))
    t=perf_counter()
    for i in range(150):
        n=4+i%9;q=1+i%7;h=1+i%11
        grid=rng.integers(0,1<<n,size=(q,h)).tolist()
        v=exact(grid,n)
        a=walk(grid,0)
        assert a['value']==v and score(grid,a['choices'])==v
    return dict(tests=150,seed=5204063,elapsed=perf_counter()-t)
def paired(i,x,v):
    t=perf_counter()
    proof={}
    for k in (0,1):
        w=v[k]
        g=x.sum(k).transpose(1,2,0).tolist()
        nr,nodes=count_bound(g,w['score'])
        assert nr==w['ties']
        proof[['allocation','length'][k]]=dict(ties=nr,visited=nodes)
    mid=perf_counter()
    lower=max(obj['score'] for obj in v)
    y=table(x)
    r=walk(y,lower,300000000)
    cut=x.reshape(-1,6,x.shape[-1])
    a,b=[cut[:,np.arange(6),np.asarray(row)].sum(-1) for row in r['choices']]
    assert int(np.maximum(a,b).sum())==r['value']
    return dict(condition=i,**r,better=r['value']-lower,ties=int((a==b).sum()),proof=proof,
            times=[mid-t,perf_counter()-mid])
def run():
    t=perf_counter();BOTH.mkdir(parents=True,exist_ok=True)
    test=checks();print('tests',test,flush=True)
    b,d,j=panel()
    r=pd.read_csv(Z/'free/solutions.csv')
    src={k:sha(ROOT/'src'/k) for k in ['both_bits.py','cue_check.py','both_panel.py']}
    print(paired(j,b[j],[r.iloc[450+j].to_dict(),r.iloc[j].to_dict()]),flush=True)
    workers=int(os.getenv('APEX_JOBS','8'))
    jobs=[];terms=[]
    with ProcessPoolExecutor(workers) as pool:
        for i,x in enumerate(b):
            file=BOTH/f'joint{i:03d}.json'
            if file.exists():
                data=get(file);assert data['source']==src
                terms.append(data)
            else:
                jobs.append(pool.submit(paired,i,x,[r.iloc[450+i].to_dict(),r.iloc[i].to_dict()]))
        from concurrent.futures import as_completed
        for u in as_completed(jobs):
            z=u.result();i=z['condition'];z['source']=src
            put(BOTH/f'joint{i:03d}.json',z);terms.append(z)
            if len(terms)%10==0:print('done',len(terms),i,z['value'],z['better'],round(perf_counter()-t,2),flush=True)
    terms.sort(key=lambda a:a['condition'])
    assert len(terms)==len(b)
    put(BOTH/'all.json',terms)
    u=pd.DataFrame(terms)
    assert np.all(u.value<=d.available) and (u.better>=0).all()
    nodes=sum(w[k]['visited'] for w in u.proof for k in ('length','allocation'))
    z=dict(conditions=len(u),tests=test,total_masks=int(r.trials.sum()),length_and_allocation_nodes=nodes,
           pairs_tested=int(u.tries.sum()),nodes=int(u.visited.sum()),improved=int((u.better>0).sum()),
           delta=int(u.better.sum()),peak=int(u.better.max()),wall=perf_counter()-t,job_sum=np.array(list(u.times)).sum(0).tolist(),
           inputs=sha(D/'panel.npz'),free=sha(Z/'free/solutions.csv'),output=sha(BOTH/'all.json'),source=src)
    put(BOTH/'summary.json',z);print(z,flush=True)
if __name__=='__main__':run()
