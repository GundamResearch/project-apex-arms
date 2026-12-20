"""Repeat the first 2 seconds of R25 at 100 times the stored pose rate."""
from study25 import *
from read25 import signed25
from concurrent.futures import ThreadPoolExecutor,as_completed
import path_audit as pa
DENSE=OUT/'dense30'
def dense30(q):
    t=time.perf_counter()
    name=q['trial']
    p=DENSE/(name+'.json')
    if p.exists():
        u=jread(p);assert u['script']==sha(__file__) and q['source_sha']==u['source']
        return u
    basepath=DATA25/'runs'/name
    prior=jread(basepath/'meta.json')
    assert sha(basepath/'trace.npz')==prior['trace_sha']
    assert sha(basepath/'loads.npz')==prior['load_sha']
    path=path25(q['stem'])
    src=gzip.decompress(path.read_bytes())
    assert dig(src)==q['source_sha']
    binary=ROOT/q['binary'];assert sha(binary)==q['exe_sha']
    with tempfile.TemporaryDirectory(dir=base.W,prefix='check30_')as tmp:
        w=Path(tmp);(w/'src.xml').write_bytes(src)
        (w/'trace.flag').write_text('1');(w/'axes.flag').touch()
        env=dict(os.environ,APEX_CONE_EPS='1e-11',APEX_BOX_FULL='1')
        env.pop('APEX_BOX_PASSIVE',None)
        pr=subprocess.run([binary,'-c','src.xml','--simulationTimeLimit','2','--runTimeLimit','2'],cwd=w,
                        env=env,capture_output=True,timeout=900)
        assert pr.returncode==0,(name,pr.stdout[-400:])
        raw=np.fromfile(w/'axes.f64','<f8').reshape(-1,6,19)
        count=len(raw);n=40000;assert count in (n,n+1)
        X,err,rel=local24(raw[:n],ET.fromstring(src))
        with np.load(basepath/'loads.npz')as z:assert np.array_equal(z['wrench'],X)
        force=dig(memoryview(np.ascontiguousarray(X)))
        del X,raw
        data=np.fromfile(w/'motion.f64','<f8').reshape(-1,292)
        assert len(data)==count
        T=data[:n,0];assert abs(T[-1]-2.)<1e-9 and np.max(abs(np.diff(T)-5.e-5))<1e-12
        body=data[:n,1:274].reshape(n,21,13)[:,:,:7]
        with np.load(basepath/'trace.npz')as z:
            assert np.array_equal(z['time'][:400],T[::100])
            assert np.array_equal(z['states'][:400],body[::100])
            bodies=z['bodies']
        np.savez(w/'trace.npz',time=T,bodies=bodies,states=body)
        states=dig(memoryview(data[:n]));del body,data
        js,z,ids,hit,a,poly=pa.capture((path.parent,w),96,False)
        assert abs(a[:,:,2:4]).max()<2e-9
        length=abs(a[:,:,1]/a[:,:,0]-1.).max()
        del a,z
    out=[]
    assert np.max(abs(hit[:,7]))<5e-12
    hitsha=dig(memoryview(hit))
    for idx,j in ((0,5),(1,3)):
        h=hit[(hit[:,2].astype(int)%3==idx)&(np.max(abs(hit[:,3:5]),axis=1)<=.235)]
        ep=h[:,5:7].min(1)
        cache={}
        for cutoff in (0,10,30,50):
            g=h[ep>cutoff*.001]
            tmin=tuple((len(g),g[0,0]))
            if tmin in cache and np.all(ep[ep>cache[tmin][0]*.001]>cutoff*.001):
                item=cache[tmin][1].copy()
            else:
                u=(g[:,3]+1j*np.where(g[:,2]>=3,-g[:,4],g[:,4]))*1000
                inside,gap,k,pad=signed25('R25',j,u)
                blocked=g[inside,0].astype(int)
                item=dict(region=REGIONS[j],case=q['case'],law=q['law'],trial=name,frames=n,count=len(g),
                   hit_points=int(inside.sum()),hit_frames=len(np.unique(blocked)),
                   hit_muscles='|'.join(sorted({ids[i]for i in np.unique(g[inside,1].astype(int))})),
                   clear=int(not len(blocked) and gap>0),perimeter_gap=gap,sample_guard=pad,upper=gap+pad,
                   at=(int(g[k,0])+1)*.00005,muscle=ids[int(g[k,1])],x=u[k].real,y=u[k].imag,
                   from_ends=1000*g[k,5:7].min())
                cache[tmin]=(cutoff,item.copy())
            item['exclude_mm']=cutoff;out.append(item)
    record=dict(trial=name,steps=count,matched_steps=n,wrench=force,motion=states,crossing=hitsha,source=dig(src),
            script=sha(__file__),probe=sha(pa.P),arc=96,hit_count=len(hit),length_error=length,elapsed=time.perf_counter()-t)
    djson(p,dict(**record,rows=out))
    return dict(**record,rows=out)
def main(workers,limit):
    tasks=[r for r in jread(DATA25/'lock.json')['jobs']if r['arm']=='K'and r['body']=='R25']
    assert len(tasks)==64
    if limit:tasks=tasks[:limit]
    DENSE.mkdir(exist_ok=True)
    t=time.perf_counter();rows=[];stats=[]
    with Meter('30_dense'+('_check'if limit else''),.8)as m,ThreadPoolExecutor(max_workers=workers)as pool:
        m.stage='R25_dense'
        pending={pool.submit(dense30,r):r for r in tasks}
        for f in as_completed(pending):
            q=f.result()
            rows+=q.pop('rows');stats.append(q)
            print(q['trial'],q['hit_count'],len(stats),'elapsed %.1f'%(time.perf_counter()-t),flush=True)
    if not limit:
        csvout('30_dense.csv',sorted(rows,key=lambda r:(r['trial'],r['region'],r['exclude_mm'])))
        csvout('30_diagnostics.csv',sorted(stats,key=lambda r:r['trial']))
    for h in (0,10,30,50):
        for j in REGIONS.values():
            v=[q for q in rows if q['region']==j and q['exclude_mm']==h]
            print(h,j,'clear',sum(a['clear']for a in v),'min',min(a['perimeter_gap']for a in v),'hits',sum(a['hit_points']for a in v))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--jobs',type=int,default=9);p.add_argument('--limit',type=int,default=0)
    a=p.parse_args();main(a.jobs,a.limit)
