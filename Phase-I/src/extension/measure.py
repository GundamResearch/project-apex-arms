"""Reduce the actual F12 outputs. Identical processing for all cells, no exclusions by performance."""
from plan12 import *
import statistics,io
import argparse,collections
import path_audit as pa
from concurrent.futures import ThreadPoolExecutor
from monitor import Meter
sys.path.insert(0,str(ROOT/'tests'))
import box_kkt as kk
kk.OUT=OUT
ORDER=['LeftMidShankJoint','LeftMidTarsusJoint','LeftMidThighJoint','RightMidShankJoint','RightMidTarsusJoint','RightMidThighJoint']
metrics=['shank','tarsus','thigh']
def control(key):
    arm,c,b=key.split('_');cfg=OUT/'inputs'/key/'configuration.xml.gz'
    with gzip.open(cfg,'rb')as h:config=hashlib.sha256(h.read()).hexdigest()
    series=[];events=[];reference=[];windows=[];meta=[];bins={}
    for law,mode in itertools.product(LAWS,AXES):
        name=f'{key}_{law}_{mode}';d=OUT/'runs'/name
        raw=readj(d/'meta.json');meta.append(raw)
        assert raw['source_sha']==raw['config']==config and raw['trial']==name
        assert raw['steps']>0 and abs(raw['mass_kg']-7206.495718438044)<1e-7
        assert raw['us']==(50 if arm in 'HK' else 100)
        if raw['repairs']:events+=kk.trial(('runs',name))
        assert raw['converged'] if 'converged'in raw else True
        with gzip.open(d/'bins.csv.gz','rt')as h:
            parts=list(csv.DictReader(h))
        n=len(parts);assert n==raw['bins']==int(raw['steps'])//(250000//raw['us']) and n<=40
        for ix,v in enumerate(parts,1):
            assert int(v['end_step'])==ix*(250000//raw['us'])
            assert abs(float(v['end_s'])-.25*ix)<1e-8
        z=np.array([[float(p[f's{j}'])for j in range(6)]for p in parts],float).reshape(n,6)
        full=np.array([raw[f'peak{i}']for i in range(6)])
        assert np.isfinite(z).all()and np.all(z>=0)and np.all(z<=full)
        mx=np.maximum.accumulate(z,axis=0)
        bins[law,mode]=(mx,full,parts)
        v=dict(arm=arm,case=c,block=(int(c[1:])-1)//8+1,cell=b,law=law,axis=mode,
               us=raw['us'],steps=int(raw['steps']),observed_s=raw['time_s'],motion_s=n/4,complete=int(raw['complete']),
               posture=int(raw['upright']),speed=int(raw['speed_ok']),route=raw['route'],nonconv=raw['nonconv'],repairs=raw['repairs'],
               comparable=int(raw['comparable']),qualified=int(raw['qualified']),travel_m=raw['travel_m'],mass_kg=raw['mass_kg'],velocity=raw['mean_mps'],
               mechanical_J=raw['mechanical_J'],metabolic_J=raw['metabolic_J'],sha_xml=config,sha_meta=sha(d/'meta.json'),sha_bins=sha(d/'bins.csv.gz'))
        for win in [1,2,5,10,0]:
            for i,f in enumerate(ORDER):
                v[f'{f[:-5]}_{"full"if win==0 else win}']=full[i] if not win else mx[4*win-1,i] if n>=4*win else ''
        series.append(v)
    routes=[]
    qualified=all(r['qualified']for r in meta)
    strict=bool(qualified);errors=[]
    for law in LAWS:
        m0,m1=[r for r in meta if r['contact']==law]
        for f in ['steps','travel_m','mean_mps','min_z','max_z','mechanical_J','metabolic_J']:
            errors.append(abs(m1[f]-m0[f]))
        if m0['complete']and m1['complete']:assert max(abs(m1[f]-m0[f]) for f in ['travel_m','mechanical_J','metabolic_J'])<1.e-6
        width=min(len(bins[law,m][0])for m in AXES)
        pieces=np.stack([bins[law,m][0][:width]for m in AXES])
        full=np.stack([bins[law,m][1]for m in AXES]).max(0)
        for i in range(width):
            datap=[bins[law,m][2][i]for m in AXES]
            assert all(datap[0][k]==v for k,v in datap[1].items() if k not in [f's{ii}'for ii in range(6)])
        for i,peaks in enumerate(list(pieces.max(0))+[full]):
            win=(i+1)*.25 if i<width else 0.
            sec=peaks.reshape(2,3).max(0)
            windows.append(dict(arm=arm,case=c,block=(int(c[1:])-1)//8+1,cell=b,law=law,t=win,peak=sec.max(),**dict(zip(metrics,sec))))
        if qualified:
            r=m1;assert r['mode']=='local'
            name=r['trial'];dest=OUT/'routes';dest.mkdir(parents=True,exist_ok=True);audit=dest/(name+'.json')
            if not audit.is_file():
                v,by,_,data=pa.audit(name,(ROOT/r['src'],OUT/'runs'/name),48,False,True)
                q=data[data[:,10]>0];old=q[q[:,8]<=0];delta=old[:,8]-old[:,7]
                v.update(trial=name,old_worse=len(np.unique(old[delta>.005,0])),lost_clearance=len(np.unique(q[(q[:,8]>0)&(q[:,7]<0),0])),config=config)
                table(dest/(name+'.csv'),by);writej(audit,v)
            else:v=readj(audit)
            assert v['config']==config and v['sha']==sha(OUT/'runs'/name/'trace.npz') and 2000<=v['T']<=2001
            strict &= not(v['frames_with_new'] or v['old_worse'] or v['lost_clearance']);routes.append(v)
    flags=dict(arm=arm,case=c,block=(int(c[1:])-1)//8+1,cell=b,support=min(r['bins']for r in meta)/4.,
                complete=int(all(r['complete']for r in meta)),posture=int(all(r['complete']and r['upright']for r in meta)),
                speed=int(all(r['complete']and r['upright']and r['speed_ok']for r in meta)),
                comparable=int(all(r['comparable']for r in meta)),qualified=int(qualified),strict=int(strict),
                peak=max(r['peak']for r in meta),axis_gap=max(errors),events=len(events))
    assert sum(r['repairs']for r in meta)==len(events)
    return flags,windows,series,routes,events
def process(arms,blocks=8,partial=False,threads=4):
    assert readj(RES/'paired_segments/summary.json')['order']==ORDER
    design=readj(OUT/'protocol.json')
    assert design['policy']==sha(SPEC)
    wanted=[a+'_'+c['case']+'_'+b for a in arms for c in design['cases']if c['block']<=blocks and (a=='N'or(c['position']<=4 and c['case'][0]=='P'))for b in (CELLS if a=='N'else'SR')]
    folder=(W/'edition12'/'preview_analysis')if partial else (OUT/'reduction'/arms)
    folder.mkdir(exist_ok=True,parents=True)
    t=time.perf_counter()
    with Meter('fx12_check_'+('monitor'if partial else arms),1.)as meter,ThreadPoolExecutor(threads)as pool:
        meter.stage='independent'
        data=list(pool.map(control,wanted))
    flags,wins,runs,links,checks=zip(*data)
    table(folder/'outcomes.csv',flags)
    meta=[]
    for name,records in [('windows',wins),('endpoints',runs),('clearance',links),('validation',checks)]:
        y=[q for group in records for q in group]
        if y:table(folder/(name+'.csv'),y)
        if name=='endpoints':meta=y
    mx=None
    if y:
        mx={k:max(r[k]for r in y)for k in ['before','fixed','err_native','bvls','delta','symmetry','K','b','free','frozen']}
        assert mx['fixed']<5.e-11 and mx['err_native']<1.e-9 and mx['bvls']<1.e-7 and max(mx[k]for k in ['delta','symmetry','K','b','free','frozen'])<1.e-6,mx
    elapsed=time.perf_counter()-t
    status=dict(cells=len(flags),trials=len(meta),steps=sum(r['steps']for r in meta),seconds=sum(r['observed_s']for r in meta),complete=sum(r['complete']for r in meta),
       checked=len(y),maxima=mx,missing=sum(r['nonconv']for r in meta),route=sum(r['route']for r in meta),axis_gap=max(r['axis_gap']for r in flags),paths=sum(len(r)for r in links))
    writej(folder/'summary.json',status)
    if not partial:checkpoint('factor12_check_'+arms,elapsed=elapsed,**status)
    print(arms,blocks,status,elapsed,flush=True)
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('--arms',default='NMHK');q.add_argument('--threads',default=4,type=int)
    q.add_argument('--blocks',default=8,type=int);q.add_argument('--partial',action='store_true')
    cfg=q.parse_args()
    for arm in cfg.arms:process(arm,cfg.blocks,cfg.partial,cfg.threads)
