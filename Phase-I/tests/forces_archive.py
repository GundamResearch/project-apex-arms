"""Reconcile every archived motion in live24–48 with its frozen job, raw-stream digests and contacts."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,gzip,json,csv,hashlib,time,sys
import numpy as np
from functools import lru_cache
ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'research'/'data'
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ghash(p):
    with gzip.open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
@lru_cache(None)
def binary(p):return sha(p)
def one(item):
    k,c,r,j=item
    tag=r['trial'];base=D/f'live{k}';b=base/'runs'/tag
    meta=json.loads((b/'meta.json').read_text('utf8'))
    assert all(meta[n]==v for n,v in j.items()),tag
    for n in ['load_sha','trace_sha','bins_sha','source_sha','exe_sha','full_axes_sha','trial']:
        assert meta[n]==r[n],(tag,n)
    assert len(meta['full_axes_sha'])==64 and int(meta['steps'])==int(float(r['steps']))
    assert sha(b/'loads.npz')==r['load_sha']and sha(b/'trace.npz')==r['trace_sha'],tag
    assert ghash(b/'bins.csv.gz')==r['bins_sha'],tag
    assert binary(ROOT/j['binary'])==r['exe_sha']
    assert r['source_sha']==c[meta['stem']],tag
    assert (b/(r['law']+'.csv')).is_file() and (b/'solver.log').is_file()
    if k>=33:
        assert meta['filtered_sha']==r['filtered_sha']
        if '--scratch' in sys.argv and meta['comparable']:
            p=Path(os.environ['APEX_RND'])/f'transient{k}'/(tag+'.npy')
            a=np.load(p,mmap_mode='r',allow_pickle=False)
            assert a.shape==(10000000//int(r['us']),4,6)and a.dtype==np.float64
            assert hashlib.sha256(memoryview(a)).hexdigest()==r['filtered_sha'],tag
            return p.stat().st_size
    return 0
def main():
    S=time.time()
    results=[]
    for n,num in [(24,480),(25,320),(27,400),(31,480),(33,800),(40,768),(46,128),(47,384),(48,256)]:
        base=D/f'live{n}'
        with (base/'runs.csv').open(encoding='utf-8-sig')as f:rows=list(csv.DictReader(f))
        lock=json.loads((base/'lock.json').read_text('utf8'))
        jobs={r['trial']:r for r in lock['jobs']}
        inputs={j['stem']:j['source_sha'] for j in jobs.values()}
        assert len(rows)==num==len(jobs)==len(lock['jobs'])
        assert set(jobs)==set(x.name for x in (base/'runs').iterdir())=={r['trial']for r in rows}
        for x,key in inputs.items():
            assert ghash(base/'inputs'/x/'configuration.xml.gz')==key,(n,x)
        with ThreadPoolExecutor(max_workers=5)as pool:
            lengths=list(pool.map(one,[(n,inputs,r,jobs[r['trial']])for r in rows]))
        if n>=33 and '--scratch'in sys.argv:
            path=Path(os.environ['APEX_RND'])/f'transient{n}'
            assert len(list(path.glob('*.npy')))==sum(k>0 for k in lengths)
        results.append(dict(study=n,entries=num,inputs=len(inputs),steps=sum(int(float(r['steps']))for r in rows),temporaries=sum(k>0 for k in lengths),bytes=sum(lengths)))
        print(results[-1],round(time.time()-S,2),flush=True)
    assert sum(r['entries']for r in results)==4016
    z=dict(checked_motion_records=4016,seconds=time.time()-S,studies=results,temporary_bytes=sum(r['bytes']for r in results))
    if '--scratch'in sys.argv:(ROOT/'logs/new_integrity.json').write_text(json.dumps(z,indent=2),'utf8')
    print('Verified',z['checked_motion_records'],'archived motion records and',z['temporary_bytes'],'bytes of disposable derivatives.')
if __name__=='__main__':main()
