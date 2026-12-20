"""Recompute the same paired decisions after ODE fallback. Never modify any original tables."""
from box_review import *
import path_audit as pa,ode,tc_holdout as tc,synthesis
import functools
A=OUT/'analysis';A.mkdir(exist_ok=True,parents=True)
B=OUT/'replay';CAP=OUT/'captures'
FIELDS=['box_valid','box_matched','box_stress_ok','box_pass','disk_valid','disk_matched','disk_stress_ok','disk_pass','complete','matched','qualified','stable','strict','anchor']
NUM=['box_cost','disk_cost','box_model','disk_model','box_published','box_local','box_cap','box_speed','box_end','disk_cap','peak']
truth=lambda a:a in (True,'True')
def triple(x):return x['key'],x['control'],x['case']
def route_check(x,st,g):
    k,c,code=triple(x);d=f'{k}_{code}_{g}_local'
    original=RES/st/'ode'/d
    folder=B/st/('G19'if c=='G19'else'ode')/d
    if g=='disk':
        folder=RES/st/'repeat'/c/d
        if not(folder/'trace.npz').is_file():
            folder=CAP/st/c/d
            src=readj(original/'meta.json')
            prev=readj(RES/st/('G19'if c=='G19'else'ode')/d/'meta.json')
            prev=prev.get('summary',prev)
            if not(folder/'trace.npz').is_file():
                if c=='S4':
                    ans=ode.run(np.array(src['a']),d,folder.parent,seconds=10.,trace=50,**src['options'])
                else:
                    ans=fb.run_case(tc.feedback_job(k,code,g,'local',original,folder.parent,True,src['summary']['period']))
            m=readj(folder/'meta.json');a=m.get('summary',m)
            for tag in ('steps','peak_MPa','travel_m','mechanical_J','metabolic_J','time_s'):
                assert abs(a[tag]-prev[tag])<1.e-8,(d,tag,a[tag],prev[tag])
    assert (folder/'trace.npz').is_file(),(folder,x)
    label=f'{k}_{code}_{g}_{c}'
    path=A/'routes'/st/(label+'.json')
    if path.is_file() and readj(path)['sha']==sha(folder/'trace.npz'):return readj(path)
    v,byshaft,_,data=pa.audit(label,(original,folder),48,False,True)
    q=data[data[:,10]>0];old=q[q[:,8]<=0];delta=old[:,8]-old[:,7]
    assert v['T']==2001
    v.update(key=k,case=code,control=c,ground=g,old_worse=len(np.unique(old[delta>.005,0])),maximum_extra_mm=1.e3*float(max(delta)),
        lost_clearance=len(np.unique(q[(q[:,8]>0)&(q[:,7]<0),0])))
    writej(path,v);table(path.with_suffix('.csv'),byshaft)
    return v
def study(st,threads=4):
    fb.set_reference();ode.lens0('4')
    data=readtab(RES/st/'paired.csv')
    flags={r['origin']:r for r in index('main')if r['study']==st}
    found=set();rows=[];checks=[]
    for a in data:
        c=a.get('control','G19' if st=='feedback_cross'else'S4')
        stem=st+'/'+('G19'if c=='G19'and st!='feedback_cross'else'ode')+'/'+a['key']+'_'+a['case']+'_box_'
        ids=[stem+q for q in ['published','local']]
        changed=any(i in flags for i in ids)
        x={k:truth(a[k])for k in FIELDS if k in a}
        x.update({k:float(a[k])for k in NUM if k in a and a[k]})
        x.update(key=a['key'],control=c,case=a['case'],study=st,arm=a['arm'],flagged=changed,
            original=truth(a['qualified']),was_strict=truth(a.get('strict',a.get('stable',''))),
            previous_peak=float(a['peak']),lost=a.get('lost',''),old_valid=truth(a['matched'])and truth(a['complete']))
        if changed:
            assert all(i in flags for i in ids),ids
            found.update(ids)
            p,l=[readj(B/i/'meta.json') for i in ids]
            assert p['xml']==l['xml'] and p['command']==l['command']
            if p['completed']and l['completed']:assert abs(p['travel_m']-l['travel_m'])<1.e-8
            valid=all(z['completed']and z['upright']and not z['route_samples']for z in (p,l))
            fixed=valid and p['structural'] and l['structural']
            matched=all(z['matched'] for z in (p,l))
            x.update(box_valid=valid,box_matched=matched,box_stress_ok=fixed,box_pass=fixed and matched,box_published=p['peak_MPa'],
                box_local=l['peak_MPa'],box_cap=max(p['peak_MPa'],l['peak_MPa']),box_speed=l['mean_mps'],box_end=min(p['time_s'],l['time_s']),
                box_cost=l['mechanical_COT'],box_model=l['metabolic_J']/l['mass_kg']/max(.01,l['travel_m']))
            x.update(complete=valid and x['disk_valid'],matched=matched and x['disk_matched'],qualified=x['box_pass'] and x['disk_pass'],
                     peak=max(x['box_cap'],x['disk_cap']))
            if st in STUDIES[:4]:
                x.update(stable=False,lost='',strict=False)
                if x['qualified']:checks.append(x)
        if st=='tc_holdout'and not changed:x['strict']=x['stable']
        x['comparable']=x['complete']and x['matched']
        rows.append(x)
    assert found==set(flags)
    if checks:
        tasks=[(x,g)for x in checks for g in ('box','disk')]
        with ThreadPoolExecutor(threads)as pool:
            v=list(pool.map(lambda q:route_check(q[0],st,q[1]),tasks))
        table(A/(st+'_routes.csv'),v)
        for j,x in enumerate(checks):
            duo=v[2*j:2*j+2]
            assert all(triple(x)==triple(q)for q in duo)
            x['stable']=all(q['frames_with_new']==0 and q['old_worse']==0 for q in duo)
            x['lost']=sum(q['lost_clearance']for q in duo)
            x['strict']=x['stable']and (x['lost']==0 or st=='tc_holdout')
    if st=='tc_holdout':
        # This panel predates the stronger positive-clearance rule. Keep both columns.
        ref=readtab(RES/st/'routes.csv')
        for r in rows:
            if not r['flagged'] and r['qualified']:
                rr=[v for v in ref if triple(v)==triple(r)]
                assert len(rr)==2
                r['lost']=sum(int(q['lost_clearance'])for q in rr)
            r['positive_clearance']=bool(r['stable'] and r['lost']==0)
    table(A/(st+'.csv'),rows,list(dict.fromkeys(k for v in rows for k in v)))
    def metrics(d):
        return dict(n=len(d),flagged=sum(v['flagged']for v in d),old=sum(v['original']for v in d),old_clean=sum(v['original']and not v['flagged']for v in d),
          clean=sum(not v['flagged']for v in d),now=sum(v['qualified']for v in d),gain=sum(v['qualified'] and not v['original']for v in d),
          loss=sum(not v['qualified'] and v['original']for v in d),strict_old=sum(v['was_strict']for v in d),
          strict_clean=sum(v['was_strict']and not v['flagged']for v in d),strict_new=sum(v.get('strict',False)for v in d),
          strict_gain=sum(v.get('strict',False)and not v['was_strict']for v in d),strict_loss=sum(not v.get('strict',False)and v['was_strict']for v in d),
          comparable=sum(v['comparable']for v in d))
    detail=[]
    for key,c,zone in sorted({(v['key'],v['control'],v['arm'])for v in rows}):
        subset=[v for v in rows if v['key']==key and v['control']==c and v['arm']==zone and (not v['anchor'] or st=='final_cross')]
        detail.append(dict(key=key,control=c,arm=zone,**metrics(subset)))
    table(A/(st+'_cells.csv'),detail)
    s=metrics(rows)
    if st=='tc_holdout':s['positive_clearance']=sum(r['positive_clearance']for r in rows)
    if st in STUDIES[-2:]:s['holdout']=metrics([v for v in rows if not v['anchor']])
    writej(A/(st+'.json'),s);print(st,s,flush=True)
    if st=='joint_check':paired_cost(rows)
    if st=='final_cross':composite(rows)
    return rows
def paired_cost(rows):
    by={triple(x):x for x in rows};q=[]
    for x in rows:
        k,c,code=triple(x)
        if k=='Stan-H0':continue
        z=by['Stan-H0',c,code]
        common=x['comparable']and z['comparable']
        r=dict(key=k,case=code,control=c,common=common,passed=x['strict'])
        for f in ['cap','cost','model']:
            r[f]=all(x[g+'_'+f]<z[g+'_'+f]for g in ['box','disk'])if common else ''
        q.append(r)
    table(A/'contrasts.csv',q)
    summary=dict(n=len(q),common=sum(x['common']for x in q),**{k:sum(bool(x[k])for x in q) for k in ['cap','cost','model','passed']})
    print('contrasts',summary,flush=True)
    writej(A/'costs.json',summary)
def composite(rows):
    data=readtab(RES/'final_cross/joint.csv')
    by={triple(x):x for x in rows};full=[]
    for a in data:
        c=a['control'];u=a['case'];m=by[a['representative'],c,u];s=by['Stan-H0',c,u]
        r={k:a[k] for k in ['key','representative','arm','case','control']}
        r.update({k:truth(a[k])for k in ['head_valid','head_relaxed','head_strict']})
        r.update({k:float(a[k])for k in ['Q','static_kN','rate','reach']})
        r.update(comparable=m['comparable'],peak=m['peak'],strict=m['strict'],stable=m['stable'],qualified=m['qualified'],flagged=m['flagged'],front=False)
        r['vs_control']=r['comparable']and s['comparable']
        for name in ['box_net','disk_net','box_metabolic','disk_metabolic']:
            field='box_model' if name=='box_metabolic'else'box_cost'
            use=name.startswith('box_')
            r[name]=m[field] if use and m['flagged']else float(a[name])
            r[name+'_ref']=s[field] if use and s['flagged']else float(a[name+'_ref'])
        r['neg_net']=-max(r['box_net'],r['disk_net'])
        r['neg_metabolic']=-max(r['box_metabolic'],r['disk_metabolic'])
        r['neg_peak']=-r['peak']
        r['allowed']=r['strict']and r['head_relaxed']
        r['lower_all']=r['vs_control']and all(r[f]<=r[f+'_ref']for f in ['box_net','box_metabolic','disk_net','disk_metabolic'])
        r['joint_strict']=r['allowed']and r['head_strict']and r['lower_all']
        full.append(r)
    assert all(float(a['min_checks'])>=1.-1.e-9 for a in readtab(RES/'final_cross/aliases.csv'))
    synthesis.pareto(full)
    table(A/'joint.csv',full)
    summary={k:sum(v[k]for v in full)for k in ['strict','qualified','stable','allowed','lower_all','joint_strict','front','comparable']}
    summary['choices']=[(r['key'],r['control'],r['case'])for r in full if r['allowed']]
    print('assembly',summary,flush=True);writej(A/'assembly.json',summary)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('study',nargs='*',default=STUDIES)
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    for st in a.study:study(st,a.threads)
