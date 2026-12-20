"""Direct CPU / GPU agreement across the locked study and metadata integrity.
The held contexts are reproducible functions of block and spectrum.
"""
from prospective import *
from native import has_simd
from concurrent.futures import ThreadPoolExecutor
import os,time,sys
def compare_cell(job):
    k,i,j,style,mode,ref=job
    w=worlds(k)[i]
    q=cpu_cell(w,FGRID[j],designs()[style],implementation=mode)
    delta=np.abs(q-ref)
    tv=delta[:,len(KEYS):].sum(1)/2
    rel=abs(ref-q)/(abs(q)+1e-8)
    out=dict(block=k,world=i,f=FGRID[j],spectrum=style,backend=mode,TV=float(tv.max()),max_log=float(delta[:,1].max()),rel_density=float(rel[:,0].max()),max_kg=float(delta[:,5].max()),max_bite_N=float(delta[:,6].max()),global_abs=float(delta.max()),updates=3080)
    if not np.isfinite(delta).all() or out['TV']>5.e-8:raise ValueError(str(out))
    return out
def for_block(k):
    d=OUT/'landscape'/f'block_{k:02d}'
    mode='avx' if has_simd() else 'scalar'
    jobs=[]
    for b,style in enumerate(FAMILIES):
        a=read_batch(d,style)
        pat=np.random.default_rng(1207322+k*110+b)
        i,j=pat.integers(0,[32,35],size=(8,2)).T
        for u,v in zip(i,j):
            jobs.append((k,int(u),int(v),style,mode,a[u,:,v,:].copy()))
        jobs.append((k,int(i[0]),int(j[0]),style,'scalar',a[i[0],:,j[0],:].copy()))
        if k%2==0:jobs.append((k,int(i[-1]),int(j[-1]),style,'numpy',a[i[-1],:,j[-1],:].copy()))
    return jobs
def run(start=0,stop=16):
    folder=OUT/'audit'
    folder.mkdir(exist_ok=True,parents=True)
    s=time.perf_counter()
    with ThreadPoolExecutor(int(os.environ.get('APEX_JOBS',10))) as pool:
        for k in range(start,stop):
            f=folder/f'cpu_{k}.csv'
            if f.is_file():continue
            records=list(pool.map(compare_cell,for_block(k)))
            dump(f,records)
            print(k,round(time.perf_counter()-s,1),max(r['TV'] for r in records),flush=True)
    if all((folder/f'cpu_{k}.csv').exists() for k in range(16)):
        frame=pd.concat([pd.read_csv(folder/f'cpu_{k}.csv') for k in range(16)],ignore_index=True)
        frame.to_csv(folder/'all_cpu.csv',index=False)
        print(frame.groupby('backend').agg({'TV':['count','max'],'max_log':'max','rel_density':'max','max_kg':'max','max_bite_N':'max','updates':'sum'}))
if __name__=='__main__':run(*(int(j) for j in sys.argv[1:]))
