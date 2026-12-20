"""Prospective evaluation of one fixed gain pair across the complete factorial panel.
Uses compressed XMLs from the open-loop run. Work can be resumed per block.
"""
from feedback import *
import factorial as fx
from argparse import ArgumentParser
OUT=RES/'feedback_cross'
def plan():
    v=dict(source=sha(fx.OUT/'protocol.json'),criteria=sha(ROOT/'docs/固定反馈复验.md'),control='G19',grid=[4.,.04],fixed=True,n=4224,cross=16)
    if not (OUT/'protocol.json').is_file():
        writej(OUT/'protocol.json',v)
        checkpoint('fixed_reflex_plan',**v)
    assert readj(OUT/'protocol.json')==v and GRID[19]==tuple(v['grid'])
    return readj(fx.OUT/'protocol.json')
def jobs(n,ref):
    arr=readtab(fx.OUT/f'set{n}.csv')
    trials=[]
    for r in arr:
        key,id=r['key'],r['case']
        p=BASE_T*ref['perturbations'][id].get('clock_factor',1.)
        origin=fx.OUT/'ode'/f'{key}_{id}_box_local'
        # Both projections and both contact algorithms receive the same morphology and stimulus bytes.
        raw=gzip.decompress((origin/'configuration.xml.gz').read_bytes())
        actual=readj(origin/'meta.json')['summary']['period']
        assert abs(p-actual)<1e-9,(p,actual)
        for c in ('box','disk'):
            for m in MODES:
                same=fx.OUT/'ode'/f'{key}_{id}_{c}_{m}'
                assert raw==gzip.decompress((same/'configuration.xml.gz').read_bytes())
                trials.append((key,id,c,m,4.,.04,.050,.024,.10,OUT/'ode',n==0,same,p))
    return trials,arr
def as_bool(txt):return txt=='True' or txt is True
def export(x):
    for d in x:
        d['pass']=as_bool(d['qualified'])
        d['mechanical_COT']=float(d['cost'])
        d['cone_nonconv']=int(float(d['nonconv']))
        for k in ('completed','upright'):d[k]=as_bool(d[k])
        for k in ('time_s','route_samples','travel_m','peak_MPa','mean_mps'):d[k]=float(d[k])
    return x
def pairs(x,arr):
    by_id={r['case']:r for r in fx.cases()[1]}
    x=export(x)
    # factorize structural and speed screens separately
    for r in x:r['pass']=as_bool(r['structural'])
    z=fx.combine(x,list(by_id.values()))
    for d,e in zip(z,arr):
        assert d['case']==e['case'] and d['key']==e['key']
        d['open_pass']=as_bool(e['qualified'])
        d['open_peak']=float(e['peak'])
        d['open_complete']=as_bool(e['complete'])
        d['open_matched']=as_bool(e['matched'])
        d['gain']=int(d['qualified'])-int(d['open_pass'])
        d['cost_delta_box']=d['box_cost']-float(e['box_cost'])
        d['cost_delta_disk']=d['disk_cost']-float(e['disk_cost'])
    return z
def execute_part(block,protocol,threads):
    cfg,orig=jobs(block,protocol)
    out=OUT/f'block{block}.csv'
    data=execute(cfg,out,threads)
    z=pairs(data,orig)
    table(OUT/f'set{block}.csv',z)
    if block==0:
        prev={(r['animal'],r['contact'],r['mode']):r for r in readtab(FB/'active.csv') if r['test']=='G19'}
        errors=[]
        for r in data:
            if r['test']!='Q00' or not r['animal'].endswith('-H0'):continue
            ref=prev[r['animal'].split('-')[0],r['contact'],r['mode']]
            errors.append(abs(r['peak_MPa']-float(ref['peak_MPa'])))
        assert len(errors)==16 and max(errors)<1e-7,errors
        checkpoint('G19_repeat',n=16,max_peak_diff=max(errors))
    checkpoint('G19_block',block=block,n=len(data),steps=sum(int(d['steps']) for d in data))
def save():
    runs=[];records=[]
    if not all((OUT/f'set{n}.csv').is_file() for n in range(5)):return
    for i in range(5):
        data=readtab(OUT/f'block{i}.csv')
        assert len(data)==(128 if i==0 else 1024)
        records+=pairs(data,readtab(fx.OUT/f'set{i}.csv'));runs+=data
    table(OUT/'runs.csv',runs)
    table(OUT/'paired.csv',records)
    stats=fx.collect_stats(records)
    for q in stats:
        v=[j for j in records if j['key']==q['key'] and not j['anchor'] and j['arm']==q['arm']]
        co=[j for j in v if j['complete'] and j['open_complete'] and j['matched'] and j['open_matched']]
        q.update(open_pass=sum(j['open_pass'] for j in v),gained=sum(j['gain']==1 for j in v),lost=sum(j['gain']==-1 for j in v),
          matched_both_strategies=len(co),peak_reduced=sum(j['peak']<j['open_peak'] for j in co),
          cost_reduced_both=sum(j['cost_delta_box']<0 and j['cost_delta_disk']<0 for j in co))
    table(OUT/'summary.csv',stats)
    st=dict(n=len(runs),steps=sum(int(float(d['steps'])) for d in runs),sets=len(records),anchors=32,
       joint_sets=len(records)-32,passed=sum(d['qualified'] for d in records if not d['anchor']),
       nonconv=sum(d['nonconv']>0 for d in records),gained=sum(d['gained'] for d in stats),lost=sum(d['lost'] for d in stats),
       open=sum(d['open_pass'] for d in stats),solver_seconds=sum(float(d['wall_s']) for d in runs),
       protocol=sha(OUT/'protocol.json'))
    assert st['passed']==st['open']+st['gained']-st['lost']
    writej(OUT/'summary.json',st);checkpoint('G19_validation',**st)
    print(st)
def main():
    p=ArgumentParser();p.add_argument('--block',type=int,nargs='+',default=list(range(5)));p.add_argument('--plan',action='store_true')
    p.add_argument('--threads',type=int,default=16)
    args=p.parse_args()
    protocol=plan()
    if args.plan:return
    set_reference()
    start=time.perf_counter()
    with Meter('G19_'+'-'.join(map(str,args.block)),.5) as mon:
        for n in args.block:
            mon.stage='block'+str(n);execute_part(n,protocol,args.threads)
    checkpoint('feedback_cross_invocation',blocks=args.block,seconds=time.perf_counter()-start)
    save()
if __name__=='__main__':main()