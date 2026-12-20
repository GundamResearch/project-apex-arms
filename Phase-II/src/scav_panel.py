"""CB5. Save integer votes for two channels crossed within each rank and shared pair."""
from scav_basis import *
import sys
from concurrent.futures import as_completed
import psutil
SPAN=10
def path5(off,i,k):
    return CASES/f'p{off:04d}_s{i:02d}_j{k:02d}.npz'
def one(off,i,k,sig):
    f=path5(off,i,k)
    if available(f,sig):return 0,0.,0.
    d=source(off);t=perf_counter()
    account,att=VARIANTS[i];a=stage(off,account,att)
    q=draws(off)[k:k+SPAN];rows=[];seen=[];e0=h0=0.
    for mask in q:
        r,e,h,c,v=onemask(a,d,mask,account,att)
        rows.append(r);seen.append(c);e0=max(e0,e);h0=max(h0,h)
    elapsed=perf_counter()-t
    meta=dict(design=sig,off=off,variant=i,chunk=k,n=len(q),n_selected=int(d['valid'].sum()),error=e0,budget=h0,seconds=elapsed,
        encounters=int(d['initial'][:,:2].sum())*2*len(q)*24*3,kernels=N*len(q)*2*3,ledgers=N*len(q)*4*len(SUPPLY)*3)
    checkpointer(f,meta,dict(ids=q,votes=np.stack(rows),seen=np.stack(seen)))
    return len(q),elapsed,e0
def run():
    CASES.mkdir(exist_ok=True,parents=True)
    cfg=plan()|dict(span=SPAN,runner=sha(ROOT/'src'/'scav_panel.py'))
    f=CASES/'plan.json'
    if f.exists():assert get(f)==cfg
    else:put(f,cfg)
    sig=sha(f)
    starts=[int(x) for x in sys.argv[1:]] or list(range(0,cfg['hosts'],N))
    for off in starts:source(off)
    keys=list(product(starts,range(len(VARIANTS)),range(0,len(draws(0)),SPAN)))
    threads=int(os.environ.get('APEX_JOBS',10))
    u=psutil.Process();wall=perf_counter();cpu0=sum(u.cpu_times()[:2]);at0=utc()
    exprcode(24,64,1,False,True)
    q=0;rows=[];mem0=0.
    with ThreadPoolExecutor(threads) as pool:
        items={pool.submit(one,*key,sig):key for key in keys}
        for j,job in enumerate(as_completed(items)):
            n,sec,err=job.result()
            if n:
                q+=n
                r=dict(off=items[job][0],case=items[job][1],start=items[job][2],rows=n,seconds=sec,
                    cpu=sum(u.cpu_times()[:2])-cpu0,resident=u.memory_info().rss,spent=perf_counter()-wall,rel=err)
                mem0=max(mem0,r['resident'])
                rows.append(r)
                if len(rows)%3==1:print(j+1,len(keys),q,items[job],round(r['spent'],2),round(r['cpu']/r['spent'],2),flush=True)
    if rows:
        name=at0.replace(':','-')
        dump(CASES/('history_'+name+'.csv'),rows)
        put(CASES/('timing_'+name+'.json'),dict(workers=threads,elapsed=perf_counter()-wall,slots=q,
             cpu=sum(u.cpu_times()[:2])-cpu0,started=at0,sampled_resident=mem0))
if __name__=='__main__':run()
