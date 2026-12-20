"""Paired confirmation for the full-body selection, with reduced XML checks for independent tooth variables."""
from common import *
import tc_holdout as tc, factorial as fx, feedback as fb, final_cross as fc, synthesis as sy
import tempfile,ode
from argparse import ArgumentParser
from monitor import Meter
from itertools import product
OUT=sy.OUT
def plan():
    design=sy.register()
    choice=readj(OUT/'selection.json')
    assert choice['motion']==sha(fc.OUT/'paired.csv') and choice['ranking']==sha(fc.OUT/'ranking.csv')
    chosen=choice['selected']
    gen=fc.panel()[0]
    pool={k:gen[k] for k in ['Stan-H0']+list(chosen)}
    tc.SEEDS=design['schedule'];tc.OUT=OUT
    scenarios=tc.cases()
    assert len(scenarios)==64
    table(OUT/'cases.csv',scenarios)
    meta=dict(subjects=pool,seeds=tc.SEEDS,cases=sha(OUT/'cases.csv'),preregistration=sha(sy.PROT),
         upstream=sha(OUT/'selection.json'),design=sha(OUT/'design.json'),feedback=sha(fb.DATA),
         aliases=chosen,n=len(pool)*512 if chosen else 0)
    spec=OUT/'protocol.json'
    if spec.exists():assert readj(spec)==json.loads(json.dumps(meta,default=pyval))
    else:
        writej(spec,meta);checkpoint('joint_check_lock',sha=sha(spec),n=meta['n'])
    return chosen,pool,gen,scenarios
def check_alias(gen,groups,settings,chosen):
    rows=[]
    c={r['case']:r for r in settings}
    for r in groups:
        if r['control']!='S4':continue
        name=r['key']
        tooth=sorted({k.split('-')[1] for k in chosen}) if name=='Stan-H0' else ['H0']
        for h in tooth:
            aka=name.split('-')[0]+'-'+h
            if aka==name:continue
            a,options=gen[aka]
            mix={**options,**{f:c[r['case']][f] for f in fx.SCALE}}
            with tempfile.TemporaryDirectory(dir=W,prefix='toothmap_') as tmp:
                raw,info=ode.build_xml(a,Path(tmp),**mix,threshold=400.)
            checksum=hashlib.sha256(raw).hexdigest()
            assert checksum==r['hash']
            rows.append(dict(record=name,counterpart=aka,case=r['case'],sha=checksum))
    return rows
def analyze(all_rows,repeats,paths,shafts,links,steps,t,chosen):
    m={(r['key'],r['control'],r['case']):r for r in all_rows}
    assert len(m)==len(all_rows)==len(readj(OUT/'protocol.json')['subjects'])*128
    assert len(repeats)==len(paths)==2*sum(r['qualified'] for r in all_rows)
    stats=[];paired=[]
    for row in all_rows:
        for g in ['box','disk']:
            v=sy.costs(OUT,row['key'],row['control'],row['case'],g)
            assert abs(row[g+'_cost']-v['net'])<1.e-8
            row[g+'_model']=v['metabolic']
    for (key,ctrl,code),x in m.items():
        if key=='Stan-H0':continue
        y=m['Stan-H0',ctrl,code]
        common=all(z['complete'] and z['matched'] for z in (x,y))
        flags={}
        for field in ['cost','model']:
            flags[field+'_lower']=all(x[g+'_'+field]<y[g+'_'+field] for g in tc.ARMS) if common else ''
        flags['both_peaks_lower']=all(x[g+'_cap']<y[g+'_cap'] for g in tc.ARMS) if common else ''
        flags['overall_lower']=(x['peak']<y['peak']) if common else ''
        flags['peak_delta']=x['peak']-y['peak'] if common else ''
        flags['all_lower']=all(flags[k] for k in ['cost_lower','model_lower','both_peaks_lower']) if common else ''
        paired.append(dict(key=key,case=code,arm=code[0],control=ctrl,paired=common,passes=x['strict'],baseline=y['strict'],
                   **flags))
    for key,arm,ctrl in product(['Stan-H0']+list(chosen),'PQ',tc.CONTROL):
        trial=[r for r in all_rows if r['key']==key and r['control']==ctrl and r['arm']==arm]
        assert len(trial)==32
        rec=dict(key=key,arm=arm,control=ctrl,n=32,matched=sum(r['complete'] and r['matched'] for r in trial),
             qualified=sum(r['qualified'] for r in trial),stable=sum(r['stable'] for r in trial),strict=sum(r['strict'] for r in trial),
             blocks='|'.join(str(sum(r['strict'] for r in trial if r['replicate']==ix)) for ix in range(4)))
        if key!='Stan-H0':
            pairs=[r for r in paired if r['key']==key and r['control']==ctrl and r['arm']==arm]
            co=[r for r in pairs if r['paired']]
            rec.update(gain=sum(r['passes'] and not r['baseline'] for r in pairs),loss=sum(r['baseline'] and not r['passes'] for r in pairs),common=len(co),
                  **{k:sum(r[k] for r in co) for k in ['cost_lower','model_lower','both_peaks_lower','overall_lower','all_lower']},
                  peak_delta=np.median([r['peak_delta'] for r in co]) if co else '')
        stats.append(rec)
    table(OUT/'summary.csv',stats,keys=list(dict.fromkeys(k for r in stats for k in r)))
    table(OUT/'contrasts.csv',paired);table(OUT/'paired.csv',all_rows)
    if links:table(OUT/'links.csv',links)
    if repeats:
        table(OUT/'recapture.csv',repeats);table(OUT/'routes.csv',paths);table(OUT/'shafts.csv',shafts)
    out=dict(primary_solves=len(all_rows)*4,primary_steps=steps,groups=len(all_rows),qualified=sum(r['qualified'] for r in all_rows),
        stable=sum(r['stable'] for r in all_rows),strict=sum(r['strict'] for r in all_rows),nonconv=sum(r['nonconv'] for r in all_rows),
        recaptures=len(repeats),recapture_steps=sum(r['steps'] for r in repeats),route_evaluations=sum(r['n_paths'] for r in paths),
        tooth_equivalence=len(links),elapsed=time.perf_counter()-t,protocol=sha(OUT/'protocol.json'))
    writej(OUT/'summary.json',out);checkpoint('joint_check',**out);print(out)
def run(n,planonly):
    chosen,pool,gen,cases=plan()
    t=time.perf_counter()
    if not chosen:
        writej(OUT/'summary.json',dict(primary_solves=0,reason='No nominee'))
        return
    if planonly:return
    fb.set_reference();fx.lens0('4')
    all_rows=[];repeats=[];paths=[];shafts=[];steps=0;links=[]
    with Meter('joint_check',1.) as m:
        for ix in range(len(tc.SEEDS)):
            m.stage='integrate_'+str(ix)
            data=[r for r in cases if r['replicate']==ix]
            group,s=tc.first(ix,pool,data,n);steps+=s
            m.stage='check_'+str(ix)
            rec,route,sha0=tc.confirm(ix,group,n)
            where={(r['key'],r['control'],r['case'],r['ground']):r for r in route}
            for r in group:
                r['lost']=sum(where[r['key'],r['control'],r['case'],g]['lost_clearance'] for g in tc.ARMS) if r['qualified'] else ''
                r['strict']=bool(r['stable'] and r['lost']==0)
            link=check_alias(gen,group,data,chosen)
            table(OUT/f'validated{ix}.csv',group)
            all_rows+=group;repeats+=rec;paths+=route;shafts+=sha0;links+=link
            checkpoint('joint_block',block=ix,links=len(link),qualified=sum(q['qualified'] for q in group),strict=sum(q['strict'] for q in group))
    analyze(all_rows,repeats,paths,shafts,links,steps,t,chosen)
if __name__=='__main__':
    a=ArgumentParser();a.add_argument('--plan',action='store_true');a.add_argument('--threads',type=int,default=26)
    arg=a.parse_args();run(arg.threads,arg.plan)
