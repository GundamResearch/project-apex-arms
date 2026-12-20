"""Deliberately expensive numerical checks on development anchors.
No reuse of time steps after a failed run. Safe to resume completed conditions.
"""
from panel import *
from io_apex import readcsv
import gc
def config(n,nd,span):
    return Box(2*n,n,n,nd,-2.75*span,1.25*span,.48*span,.32*span)
def conditions():
    for p in [.60,.72,.74,.76,.78,.80,.9]:
        for n in [12,16,24,32,40]:
            yield (p,n,8,1.,0.,2)
        for nd in [4,16,32]:
            yield (p,16,nd,1.,0.,2)
        for n,nd in [(24,12),(32,16)]:yield (p,n,nd,1.,0.,2)
        for n,span in [(16,.8),(20,1.25),(24,1.50)]:yield (p,n,8,span,0.,2)
    for p in [.60,.70,.76,.82]:
        for rho in [.25,1.]:
            for g in [5,9,11,17,25,37,57]:
                yield (p,16,8,1.,rho,g)
            for n,nd in [(12,8),(20,8),(24,12)]:
                yield (p,n,nd,1.,rho,11)
def one(index,cfg,out):
    p,n,nd,span,rho,g=cfg
    box=config(n,nd,span)
    t0=time.perf_counter()
    m=Population(replace(BASELINE,heavy=p),box,Food(g,rho))
    e=Native(m,has_simd())
    until=2400
    picks=[120,400,800,1600,2200,2400]
    s,tt=e.trace(np.zeros(until),times=picks)
    snap=np.stack([marginal(m,v) for v in tt.values()])
    a=brief(m,s)
    times=(0,12,40,80,120,160,240,320,480,600,800)
    _,tr=path_test(m,times=times,return_state=True)
    dyn=np.stack([[marginal(m,v),marginal(m,w)] for j,v,w in tr])
    raw=dict(id=index,heavy=p,n=n,nd=nd,span=span,bridge=rho,guilds=g,cells=int(m.N),food_cells=m.G*m.n,updates=until+100+2*(140+max(times)),TV1600=.5*sum(abs(snap[3]-snap[-1])),TV2200=.5*sum(abs(snap[-2]-snap[-1])),**a)
    for j,v,w in tr:
        r=stat_from(m,v,w)
        for key in ['x','sorting','h','z','number','L1_mass']:raw['pair_'+key+'_'+str(j)]=r[key]
    raw['wall_seconds']=time.perf_counter()-t0
    np.savez_compressed(out/f'grid_{index:04d}.npz',centers=m.mass_grid,hist=snap,snapshot=picks,pair_hist=dyn,common=times)
    put(out/f'grid_{index:04d}.json',raw)
    return raw
def main():
    out=OUT/'refinement';out.mkdir(exist_ok=True,parents=True)
    data=list(conditions())
    def run(item):
        i,cfg=item
        f=out/f'grid_{i:04d}.json'
        if f.is_file() and f.with_suffix('.npz').is_file():return get(f)
        return one(i,cfg,out)
    start=time.perf_counter()
    init=utc()
    jobs=int(os.environ.get('APEX_JOBS',4))
    rows=[]
    with ThreadPoolExecutor(jobs) as ex:
        for i,x in enumerate(ex.map(run,enumerate(data))):
            rows.append(x)
            if i%5==0 or i+1==len(data):
                dump(out/'checks.csv',rows)
                info=dict(record_utc=init,threads=jobs,done=i+1,cases=len(data),elapsed=time.perf_counter()-start)
                put(out/'progress.json',info)
                print(i+1,len(data),round(info['elapsed'],1),flush=True)
if __name__=='__main__':main()