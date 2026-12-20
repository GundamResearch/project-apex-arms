"""Audit T13 raw integrations, retries, rank decisions, long paths and role aliases."""
from tune13 import *
import path_audit as pa
import io,statistics
sys.path.insert(0,str(ROOT/'tests'))
import box_kkt as kk
kk.OUT=T
RESULT=T/'review'
def check(key):
    d=T/'runs'/key
    r=readj(d/'meta.json')
    assert r['trial']==key
    assert abs(r['mass_kg']-7206.495718438044)<1e-7
    log=(d/'solver.log').read_bytes()
    hit=log.count(b'LCP internal error')
    assert r['complete']==bool(r['time_s']>=r['seconds']-r['us']*2.e-8 and not r['invalid']and b'Failed'not in log)
    assert r['abort']==(b'Failed due to contact abort'in log)
    assert r['repairs']==hit
    assert r['upright']==bool(r['min_z']>=2. and r['max_sin_pitch']<.38 and r['min_vx']>0 and r['max_abs_y']<=1.05)
    assert abs(r['travel_m']/r['time_s']-r['mean_mps'])<1.e-10
    assert r['speed_ok']==(abs(r['mean_mps']/5.56-1.)<=.03)
    assert r['comparable']==bool(r['complete']and r['upright']and r['speed_ok']and not r['nonconv']and not r['route'])
    assert r['qualified']==bool(r['comparable']and r['peak']<=100.)
    assert r['peak']==max(r[f'peak{i}']for i in range(6))
    with gzip.open(d/'bins.csv.gz','rt')as h:bins=list(csv.DictReader(h))
    assert r['bins']==len(bins)==int(r['steps'])//(250000//r['us'])
    for sec in [1,2,5,10]:
        if r['bins']>=4*sec:
            for k in range(3):assert max(float(z[f's{i}'])for z in bins[:4*sec]for i in [k,k+3])==r[f's{k}_{sec}']
    events=kk.trial(('runs',key))if hit else []
    assert len(events)==hit
    r['sha_meta']=sha(d/'meta.json')
    return r,events
def path_check(r):
    key=r['trial'];origin=T/'inputs'/r['key'];out=RESULT/'paths'/(key+'.json')
    if out.exists():
        v=readj(out)
        assert v['sha']==sha(T/'runs'/key/'trace.npz')and v['config']==r['source_sha']
        return v
    v,by,_,data=pa.audit(key,(origin,T/'runs'/key),48,False,True)
    q=data[data[:,10]>0];old=q[q[:,8]<=0]
    v.update(key=key,old_worse=len(np.unique(old[(old[:,8]-old[:,7])>.005,0])),
             lost_clearance=len(np.unique(q[(q[:,8]>0)&(q[:,7]<0),0])),config=r['source_sha'])
    assert 2000<=v['T']<=2001
    table(out.with_suffix('.csv'),by);writej(out,v);return v
def audit(stage,threads):
    start=time.perf_counter()
    folder=RESULT/stage;folder.mkdir(parents=True,exist_ok=True)
    summary=readj(T/(stage+'_summary.json'))
    lock=readj(T/'protocol.json')
    assert all(sha(next(p for p in [ROOT/'docs'/f,ROOT/'src'/f,ROOT/'src/extension'/f]if p.is_file()))==v for f,v in lock['files'].items())
    roles=readtab(T/'plan'/(stage+'.csv'))
    index={r['key']:r['sha256']for r in readtab(T/'plan'/(stage+'_inputs.csv'))}
    assert set(r['key']for r in roles)==set(index)
    registry=readtab(T/(stage+'_runs.csv'))
    assert len(set(r['trial']for r in registry))==len(registry)==summary['n']
    with ThreadPoolExecutor(threads)as pool:
        outputs=list(pool.map(check,[r['trial']for r in registry]))
    allruns=[a for a,e in outputs];events=[b for a,e in outputs for b in e]
    assert len(events)==summary['repairs']
    assert sum(int(r['steps'])for r in allruns)==summary['steps']
    by=collections.defaultdict(list);wrappers=[]
    for r in allruns:
        by[r['key']].append(r)
        assert r['source_sha']==index[r['key']]
        vals={f:r[f]for f in ['stage','tag','case','block','body','vector','key','contact','mode','us','seconds','steps','time_s','mass_kg','travel_m','mean_mps',
           'min_z','max_abs_y','min_vx','max_sin_pitch','mechanical_J','metabolic_J','peak','complete','upright','speed_ok','abort','route','nonconv','repairs','comparable','qualified','bins']}
        vals.update({f:r[f]for f in r if f.startswith('peak')and f[-1].isdigit()or (len(f)>3 and f[0]=='s'and f[1].isdigit()and f[2]=='_')})
        vals.update(xml=r['source_sha'],meta=r['sha_meta'])
        wrappers.append(vals)
    assert set(by)==set(index)
    table(folder/'trials.csv',wrappers)
    res=None
    if events:
        res={k:max(r[k]for r in events)for k in ['before','fixed','err_native','bvls','delta','symmetry','K','b','free','frozen']}
        assert res['fixed']<5.e-11 and res['err_native']<1.e-9 and res['bvls']<1.e-7 and max(res[k]for k in ['delta','symmetry','K','b','free','frozen'])<1.e-6,res
        table(folder/'kkt.csv',events)
    summary.update(maxima=res)
    changes=[];qual=[];status=[]
    for label,rows in by.items():
        source=gzip.decompress((T/'inputs'/label/'configuration.xml.gz').read_bytes())
        assert digest(source)==index[label]
        if stage=='free':
            assert b'TrunkFloatingHinge' not in source
            base=(T/'inputs'/label.replace('free_F_','test_N_')/'configuration.xml.gz')
            from foot_nodes import FREE
            assert source==FREE.sub(b'',gzip.decompress(base.read_bytes()))
        assert len(rows)==(2 if stage in ('free','pilot')else 4)
        if len(rows)==4:
            for g in LAWS:
                p,l=[r for r in rows if r['contact']==g]
                if p['complete'] and l['complete']:
                    changes.append(max(abs(p[f]-l[f])for f in ['travel_m','steps','mechanical_J','metabolic_J']))
        if all(z['qualified']for z in rows)and stage in ('test','half'):qual.extend(r for r in rows if r['mode']=='local')
    assert max(changes,default=0)<1e-6
    if qual:
        with ThreadPoolExecutor(min(threads,3))as pool:status=list(pool.map(path_check,qual))
        table(folder/'routes.csv',status)
    if stage in ('test','half','free'):
        paths=[]
        for label,rows in by.items():
            checks=[v for v in status if v['key']in {r['trial']for r in rows}]
            assert len(checks)==(2 if stage!='free'and all(r['qualified']for r in rows)else 0)
            paths.append(dict(key=label,checked=len(checks),frames_with_new=sum(z['frames_with_new']for z in checks),
                       deeper=sum(z['old_worse']for z in checks),lost=sum(z['lost_clearance']for z in checks)))
        table(folder/'paths.csv',paths)
    summary.update(axis_gap=max(changes,default=None),paths=len(status),audit_elapsed=time.perf_counter()-start)
    writej(folder/'report.json',summary);checkpoint('audit13_'+stage,**summary)
    print(stage,summary['n'],summary['steps'],summary['paths'],summary['repairs'],summary['audit_elapsed'],flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--stages',nargs='+',default=['pilot','choose','test','half','free']);a.add_argument('--threads',type=int,default=4)
    opts=a.parse_args()
    with Meter('t13check_'+opts.stages[0],.75)as meter:
        for stage in opts.stages:meter.stage=stage;audit(stage,opts.threads)
