"""Prospective strict-positive-clearance trial. Independent rays; no use of tc_holdout outcomes."""
from common import *
import tc_holdout as method
import respace_check as rc
import factorial as fx,feedback as fb
from monitor import Meter
from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
OUT=RES/'respace_holdout'
SEEDS=list(range(703501,703509))
def plan():
    frozen=rc.OUT/'validation.csv'
    keep=[r for r in readtab(frozen) if r['strict']=='True']
    assert len(keep)==1 and keep[0]['key']=='RC3B-H0'
    ref=fx.panel()[0]
    pool={k:ref[k] for k in ('Stan-H0','NR30-H0')}
    x,meta=readj(RES/'trichannel/verification/protocol.json')['choices']['MD3TC5-H0']
    pool.update({'MD3TC5-H0':(np.array(x),meta),'RC3B-H0':rc.panel()['RC3B-H0']})
    assert np.array_equal(pool['MD3TC5-H0'][0],pool['RC3B-H0'][0])
    for k,(a,params) in pool.items():
        q=fx.evaluate(a,detail=True);assert abs(q['shape']['mass']-fx.M0)<1.e-8
        assert np.array_equal(a[:19],fx.X0[:19]) and np.array_equal(a[22:27],fx.X0[22:27])
        if 'bitmap_file' in params:assert sha(IN/'patterns'/(params['bitmap_file']+'.json'))==params['bitmap_hash']
    method.SEEDS=SEEDS;method.OUT=OUT
    cases=method.cases()
    assert len(cases)==128 and len(set(x['case'] for x in cases))==128
    table(OUT/'cases.csv',cases)
    v=dict(subjects=pool,selected=keep[0]['key'],prior=sha(frozen),criteria=sha(ROOT/'docs/正净空留出.md'),seeds=SEEDS,
        samples=sha(OUT/'cases.csv'),n=8*len(cases)*len(pool),feedback={str(k):v for k,v in fb.BIN.items()},
        executables={p.name:sha(p) for prefix in ('cone_','route_') for p in (ROOT/'third_party').glob(prefix+'*.exe')})
    fixed=OUT/'protocol.json'
    if fixed.exists():assert readj(fixed)==json.loads(json.dumps(v,default=pyval))
    else:
        writej(fixed,v)
        checkpoint('respace_holdout_plan',sha=sha(fixed),n=v['n'])
    print('Locked:',list(pool),sha(fixed),v['n'],flush=True)
    return pool,cases
def analyze(groups,repeats,paths,shafts,steps,duration):
    code=readj(OUT/'protocol.json')
    assert 4*len(groups)==code['n'] and len(repeats)==len(paths)==sum(2*r['qualified'] for r in groups)
    tab={(d['key'],d['control'],d['case']):d for d in groups}
    assert len(tab)==len(groups)
    table(OUT/'paired.csv',groups)
    if repeats:table(OUT/'recapture.csv',repeats);table(OUT/'routes.csv',paths);table(OUT/'shafts.csv',shafts)
    summary=[];contrasts=[]
    for k,mode,arm in product(code['subjects'],method.CONTROL,'PQ'):
        rows=[r for r in groups if r['key']==k and r['control']==mode and r['arm']==arm]
        assert len(rows)==64
        pair=[r for r in rows if r['complete'] and r['matched']]
        summary.append(dict(key=k,control=mode,arm=arm,n=len(rows),complete=sum(r['complete'] for r in rows),comparable=len(pair),
            qualified=sum(r['qualified'] for r in rows),stable=sum(r['stable'] for r in rows),strict=sum(r['strict'] for r in rows),
            peak_median_matched=np.median([r['peak'] for r in pair]) if pair else '',
            blocks='|'.join(str(sum(r['strict'] for r in rows if r['replicate']==i)) for i in range(8))))
        if k=='RC3B-H0':continue
        pairs=[(tab[code['selected'],mode,r['case']],r) for r in rows]
        common=[(x,y) for x,y in pairs if x['complete'] and x['matched'] and y['complete'] and y['matched']]
        a=dict(key=code['selected'],control=mode,arm=arm,reference=k,n=len(pairs),common=len(common))
        for level in ['qualified','stable','strict']:
            for what,(i,j) in {'gain':(1,0),'loss':(0,1),'joint':(1,1),'neither':(0,0)}.items():
                a[level+'_'+what]=sum(x[level]==i and y[level]==j for x,y in pairs)
        for v in ('peak','box_cost','disk_cost'):
            delta=[x[v]-y[v] for x,y in common]
            a[v+'_fewer']=sum(z<0 for z in delta);a[v+'_median_delta']=np.median(delta) if delta else ''
        a['both_less']=sum(x['box_cost']<y['box_cost'] and x['disk_cost']<y['disk_cost'] for x,y in common)
        contrasts.append(a)
    table(OUT/'summary.csv',summary);table(OUT/'contrasts.csv',contrasts)
    s=dict(primary_solves=code['n'],primary_steps=steps,groups=len(groups),qualified=sum(r['qualified'] for r in groups),
        stable=sum(r['stable'] for r in groups),strict=sum(r['strict'] for r in groups),nonconv=sum(r['nonconv'] for r in groups),
        recaptures=len(repeats),recapture_steps=sum(r['steps'] for r in repeats),route_evaluations=sum(r['n_paths'] for r in paths),
        elapsed=duration,protocol=sha(OUT/'protocol.json'))
    writej(OUT/'summary.json',s)
    checkpoint('respace_holdout_finished',**s);print(s)
def run(n,only):
    t=time.perf_counter();pool,rows=plan()
    if only:return
    fx.lens0('4');fb.set_reference()
    groups=[];steps=0;repeats=[];paths=[];shafts=[]
    with Meter('respace_holdout',1.) as mon:
        for ix in range(len(SEEDS)):
            mon.stage=f'motion_{ix}'
            z,u=method.first(ix,pool,[r for r in rows if r['replicate']==ix],n)
            mon.stage=f'repeat_{ix}'
            v,l,w=method.confirm(ix,z,n)
            loss=defaultdict(list)
            for p in l:loss[p['key'],p['case'],p['control']].append(p['lost_clearance'])
            for r in z:
                vals=loss[r['key'],r['case'],r['control']]
                assert len(vals)==2*int(r['qualified'])
                r['lost']=sum(vals) if vals else ''
                r['strict']=r['stable'] and r['lost']==0
            table(OUT/f'validated{ix}.csv',z)
            groups+=z;steps+=u;repeats+=v;paths+=l;shafts+=w
            checkpoint('respace_holdout_block',block=ix,qualified=sum(r['qualified'] for r in z),strict=sum(r['strict'] for r in z),repeats=len(v))
    analyze(groups,repeats,paths,shafts,steps,time.perf_counter()-t)
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--plan',action='store_true');p.add_argument('--threads',type=int,default=26)
    a=p.parse_args();run(a.threads,a.plan)