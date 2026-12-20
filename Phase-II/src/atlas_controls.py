"""Supplementary, paired diagnostic in the same twelve BK HR blocks. No simulated updates."""
from pathlib import Path
import csv,gzip,io,json,sys,math,statistics,hashlib
import importlib.util
H=Path(__file__).resolve().parent
def module(name):
    spec=importlib.util.spec_from_file_location(name,H/(name+'.py'))
    a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a);return a
d=module('atlas_directions');A=d.A
branches=['neutral','noarm','off','alone','free']
keys=['kg_body','L','A','G','arm','flex','head','neck','nflex','crown','girth','curve','hind','tail','coverage','learn','retain','social','carrion']
def issue():
    import numpy as np
    from io_apex import get,sha,ROOT,OUT,dump
    src=OUT/'ecosystem/worlds/branches'
    plan=get(src/'plan.json')
    all0=[];log=[]
    ix=[plan['columns'].index('focal.'+k) for k in ['n']+keys]
    for j,h in enumerate(plan['cells']):
        meta=h['label'];branch=meta['branch']
        if not (meta['guild']=='HR' and branch in branches):continue
        ref=85*meta['block']+77
        assert h['first']['seed']==plan['cells'][ref]['first']['seed']
        f=src/f'p{j//3:04d}.npz'
        manifest=get(f.with_suffix('.json'))
        assert manifest['sha']==sha(f) and manifest['cells'][j%3]==j
        z=np.load(f);ids=np.arange(128)+128*(j%3)
        adults=z['adult'][ids][:,ix]
        pop=z['terminal'][ids,:,0].sum(1)
        log.append(dict(reference=ref,cell=j,branch=branch,source=f.relative_to(ROOT).as_posix(),offset=int(ids[0]),sha256=manifest['sha']))
        for i in range(128):
            all0.append(dict(cell=j,rep=i,seed=h['first']['seed']+i,reference=ref,branch=branch,end=int(pop[i]),**dict(zip(['n']+keys,map(float,adults[i])))))
    assert len(all0)==128*12*5
    (A/'switches.csv.gz').write_bytes(gzip.compress(d.csv_buffer(all0),mtime=0))
    dump(A/'switch_sources.csv',log)
def compute():
    pooled=[]
    tests=[]
    rows,lab=d.getrows()
    with gzip.open(A/'switches.csv.gz','rt',encoding='utf8',newline='') as f:
        r=list(csv.DictReader(f))
    out=[];groups={}
    for x in r:
        j=int(x['reference']);i=int(x['rep']);s=x['branch']
        g=groups.setdefault((j,s),[])
        u,seed,n,ending,Y=rows[j][i]
        assert seed==int(x['seed']) and i==len(g) and lab[j][2]=='HR'
        m=int(float(x['n']))
        g.append((ending>0,int(x['end'])>0,[Y[d.keys.index(k)] for k in keys] if n else None,
           [float(x[k])/m for k in keys] if m else None))
    for (j,s),g in sorted(groups.items()):
        assert len(g)==128
        p=sum(a and not b for a,b,*_ in g);q=sum(b and not a for a,b,*_ in g)
        for i,k in enumerate(keys):
            x=[a[i] for _,_,a,b in g if a];y=[b[i] for _,_,a,b in g if b]
            delta=[a[i]-b[i] for _,_,a,b in g if a and b]
            assert len(delta)>20
            u=statistics.mean(delta);e=statistics.stdev(delta)/math.sqrt(len(delta))
            impute=lambda z,ref,missing: z[i] if z is not None else (ref if missing is None else missing)
            base=d.origin[d.keys.index(k)]
            fill=[impute(a,base,None)-impute(b,base,None) for _,_,a,b in g]
            if k=='L' and s=='noarm':
                lo=math.exp(d.S['lo'][3]);hi=math.exp(d.S['hi'][3])
                # Pairs with neither adult cancel by definition. Bound only unequal survival.
                s1=sum(a is not None and b is None for _,_,a,b in g)
                s0=sum(a is None and b is not None for _,_,a,b in g)
                low=statistics.mean(fill)+(s1*(1-hi)+s0*(lo-1))/128
                high=statistics.mean(fill)+(s1*(1-lo)+s0*(hi-1))/128
                extra=(128-s1-s0-len(delta))*(hi-lo)/128
                u1=statistics.mean(a[i]-b[i] for _,_,a,b in g[:64] if a and b)
                u2=statistics.mean(a[i]-b[i] for _,_,a,b in g[64:] if a and b)
                tests.append(dict(cell=j,food=lab[j][0],regime=lab[j][1],original=u,se=e,n=len(delta),
                   ref_only=s1,switch_only=s0,both_empty=128-s1-s0-len(delta),low=low,high=high,all_lower=low-extra,all_upper=high+extra,rep0_63=u1,rep64_127=u2))
            out.append(dict(filled=statistics.mean(fill),filled_se=statistics.stdev(fill)/math.sqrt(len(fill)),cell=j,food=lab[j][0],regime=lab[j][1],branch=s,variable=k,
                only_ref_recruits=p,only_switch_recruits=q,ref_adult_histories=len(x),switch_adult_histories=len(y),
                both_adults=len(delta),mean_ref=statistics.mean(x),mean_switch=statistics.mean(y),pair_delta=u,
                pair_se=e,low5=u-5*e,high5=u+5*e))
    assert len(out)==len(keys)*60
    for s in branches:
        for k in keys:
            v=[x for x in out if x['branch']==s and x['variable']==k]
            assert len(v)==12
            av=lambda field:statistics.mean(x[field] for x in v)
            es=lambda field:math.sqrt(math.fsum(x[field]**2 for x in v))/12
            center=av('pair_delta');sd=es('pair_se')
            miss=av('filled');miss_sd=es('filled_se')
            q=[x['pair_delta'] for x in v]
            pooled.append(dict(branch=s,variable=k,both=sum(x['both_adults'] for x in v),
              n1=sum(x['ref_adult_histories'] for x in v),n2=sum(x['switch_adult_histories'] for x in v),
              r_only=sum(x['only_ref_recruits'] for x in v),s_only=sum(x['only_switch_recruits'] for x in v),
              mean_ref=av('mean_ref'),mean_switch=av('mean_switch'),
              center=center,se=sd,low5=center-5*sd,high5=center+5*sd,
              positive=sum(x>0 for x in q),negative=sum(x<0 for x in q),
              min_cell=min(q),max_cell=max(q),
              min_drop=(12*center-max(q))/11,max_drop=(12*center-min(q))/11,
              filled=miss,filled_se=miss_sd,filled_low5=miss-5*miss_sd,filled_high5=miss+5*miss_sd))
    assert len(tests)==12
    return out,pooled,tests
if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions required')
    if '--issue' in sys.argv and not d.LOCAL:
        issue()
        t0,t1,t2=compute()
        (A/'arm_checks.csv').write_bytes(d.csv_buffer(t2))
        (A/'controls.csv').write_bytes(d.csv_buffer(t0))
        (A/'pooled.csv').write_bytes(d.csv_buffer(t1))
    d.main()
    y,t1,t2=compute();d.check('arm_checks',t2);d.check('controls',y);d.check('pooled',t1)
    print('PASS',len(y),'switch checks in 12 HR blocks, five comparisons each')