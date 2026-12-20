"""BR. A clock adapter for the existing AH engine. No changes to historical files."""
import horizon as h
import horizon_score as hs
from epoch import Epoch
from dataclasses import dataclass,asdict
from functools import lru_cache,partial
from concurrent.futures import ProcessPoolExecutor,as_completed
from time import perf_counter
from contextlib import contextmanager
import os,sys,numpy as np,random
from io_apex import OUT,put,get,utc
ROOT=OUT/'supported_years'
SEED=739581247
GRID={'young':17.,'central':19.1,'late':21.7,'extended':28.}
N=32
ITER=132
@dataclass(frozen=True)
class Clock(Epoch):
    def length(self):return round(500000/GRID[self.interval])
@lru_cache(maxsize=1)
def designs():return [Clock(name=name,interval=key,n=N) for key in GRID for name in h.CASES]
def common(c):return 301
def timing():return GRID
@contextmanager
def scope():
    # Every worker has a private import of the old engine. Restore after use.
    old=[];h.setup.cache_clear()
    try:
        for mod,mapping in [
            (h,dict(DEST=ROOT,SEED=SEED,calendar=timing,initial=partial(h.initial,seed_root=SEED),cases=designs,key=common)),
            (hs,dict(DEST=ROOT,SEED=SEED,calendar=timing,cases=designs,key=common))]:
            for k,v in mapping.items():
                old.append((mod,k,getattr(mod,k)))
                setattr(mod,k,v)
        yield
    finally:
        h.setup.cache_clear()
        for mod,k,v in old:setattr(mod,k,v)
def runner(item):
    with scope():h.task(item)
def audit():
    assert h.TILES==ITER
    old=h.cases()[0]
    u=Clock(name=old.name,n=N,interval='central')
    # Common unforced patch, same tape, same 512-step budget.
    sim=h.setup(old)[0]
    p0=h.initial(h.setup(old)[1],old,11,SEED)
    t=sim.travel(p0,np.repeat(old.prep()[:1],512,0),np.arange(1,513),100,h.make_seed(SEED,11,2,301,0),old.rule())
    with scope():
        p1=h.initial(h.setup(u)[1],u,11)
        z=h.setup(u)[0].travel(p1,np.repeat(u.prep()[:1],512,0),np.arange(1,513),100,h.make_seed(SEED,11,2,common(u),0),u.rule())
        for x,y in [(t.obs,z.obs),(t.end.bodies,z.end.bodies),(t.end.sex,z.end.sex),(t.end.additive,z.end.additive),(t.end.R,z.end.R)]:
            np.testing.assert_array_equal(x,y)
        book=h.asplan()
        assert len(book['cases'])==20 and max(book['generations'].values())<=28.
        assert all(h.name(i,0)[0].parent==ROOT for i in range(20))
    assert h.DEST!=ROOT and h.cases()[0]==old
    return dict(replay=512,work=int(t.work),matched=True,physical_error_years={k:round(v*ITER*round(500000/v)-66.e6,6) for k,v in GRID.items()})
def start():
    t=perf_counter()
    ROOT.mkdir(exist_ok=True)
    pilot=audit()
    print('audit',pilot,flush=True)
    if 'audit' in sys.argv:return
    with scope():
        book=h.asplan()
        queue=h.jobs()
    book.update(preflight=pilot,origination='BR',reference=h.sha(h.ROOT/'src/horizon.py'))
    path=ROOT/'plan.json'
    if path.exists():assert get(path)==h.json.loads(h.json.dumps(book))
    else:put(path,book)
    n=int(os.environ.get('APEX_JOBS',16))
    print('processors',n,'branches',len(queue),'planned',book['max_updates'],flush=True)
    with ProcessPoolExecutor(n) as pool:
        tasks=[pool.submit(runner,i) for i in queue]
        for k,ready in enumerate(as_completed(tasks),1):
            ready.result()
            if k==1 or k%4==0:print(k,len(tasks),round(perf_counter()-t,1),flush=True)
    put(ROOT/'duration.json',dict(wall=perf_counter()-t,workers=n,done=utc()))
if __name__=='__main__':start()
