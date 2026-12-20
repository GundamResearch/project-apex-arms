"""Post-hoc independent reaggregation of archived peaks. The decision tables are read only as tests."""
from common import *
import itertools,statistics,math
from collections import Counter
SPEC=ROOT/'docs/分段配对复核.md'
DATA=RES/'paired_segments'
LAWS=('box','disk')
BODIES={'Stan':'Stan-H0','RC3B':'RC3B-T2'}
GROUP=('thigh','shank','tarsus')
SEGMENT=tuple(side+'_'+part for side in ('L','R')for part in GROUP)
METRICS=('cap','cost','model')+GROUP+SEGMENT
def layout():
    keys=[]
    for folder in ('joint_check/repeat','solver_review/replay/joint_check'):
        for name in sorted((RES/folder).rglob('trace.npz')):
            with np.load(name)as z:
                keys.append(tuple(str(k)for k in z['shafts']))
    assert len(set(keys))==1 and len(keys[0])==6
    idx={s[0]+'_'+s[1].lower():keys[0].index(s[0]+'Mid'+s[1]+'Joint')for s in itertools.product(('Left','Right'),('Thigh','Shank','Tarsus'))}
    return {key:idx[('Left'if key[0]=='L'else 'Right')+key[1:]] for key in SEGMENT},len(keys),keys[0]
def locate(c,t,u,b,g,a):
    if u==100:
        rel=Path('joint_check')/('ode'if t=='S4'else 'G19')/'_'.join([BODIES[b],c,g,a])
        before=RES/rel
        repaired=RES/'solver_review/replay'/rel
        problem=b'LCP internal error' in (before/'solver.log').read_bytes()
        assert problem==(repaired/'meta.json').is_file(),before
        return (repaired if problem else before),problem
    name='_'.join([c,b,str(u),g,a])
    choices=[RES/f/'runs'/name for f in ('refine','fill_p') if (RES/f/'runs'/name/'meta.json').is_file()]
    assert t=='S4'and c[0]=='P' and len(choices)==1,(name,choices)
    return choices[0],False
def readone(index,c,t,u,b,g,a):
    folder,repair=locate(c,t,u,b,g,a)
    meta=folder/'meta.json'
    raw=readj(meta);r=raw.get('summary',raw)
    log=(folder/'solver.log').read_bytes()
    duration=r['time_s'];d=r['travel_m'];mass=r['mass_kg'];v=d/duration
    assert abs(mass-7206.495718438044)<1e-6 and math.isclose(v,r['mean_mps'],abs_tol=1.e-12)
    full=duration>=10-u*2.e-8 and r['invalid']==0 and b'Failed'not in log
    upright=r['min_z']>=2. and r['max_sin_pitch']<.38 and r['min_vx']>0 and r['max_abs_y']<=1.05
    speed=abs(v-5.56)<=.03*5.56
    routes=r['route_samples'] if u==100 else r['route']
    converged=not r.get('cone_nonconv',r.get('nonconv',0))
    valid=bool(full and upright and speed and not routes and converged)
    assert full==r.get('completed',r.get('complete')) and upright==r['upright'],folder
    if u!=100:assert valid==r['comparable']
    peaks={s:r['peak'+str(i)] for s,i in index.items()}
    assert max(peaks.values())==r.get('peak_MPa',r.get('peak')),folder
    return dict(case=c,control=t,us=u,body=b,law=g,axis=a,relative=meta.relative_to(RES).as_posix(),sha256=sha(meta),
        repaired=repair,complete=full,upright=upright,speed=speed,routes=routes,converged=converged,valid=valid,
        mass_kg=mass,distance_m=d,time_s=duration,velocity=v,work_J=r['mechanical_J'],model_J=r['metabolic_J'],**peaks)
def combine(z):
    p,l=z
    valid=p['valid']and l['valid']
    if valid:
        assert abs(l['velocity']-p['velocity'])<1.e-8 and l['distance_m']>0
        assert abs(l['work_J']-p['work_J'])<1.e-6 and abs(l['model_J']-p['model_J'])<1.e-6
    side={s:max(p[s],l[s]) for s in SEGMENT}
    pair={s:max(side['L_'+s],side['R_'+s]) for s in GROUP}
    M=l['mass_kg']*l['distance_m']
    return dict(**side,**pair,cap=max(side.values()),valid=valid,v=l['velocity'],repair=p['repaired'] or l['repaired'],
      cost=l['work_J']/M if valid else None,model=l['model_J']/M if valid else None,worst=max(pair,key=pair.get))
def aggregate(destination=DATA):
    proof=sha(SPEC);index,nlabels,order=layout()
    observations=[];body=[];groups=[];matched=[]
    for u in (100,50,25):
        for t,zone,i in itertools.product(('S4','G19')if u==100 else ('S4',),'PQ'if u==100 else 'P',range(1,33)):
            c=f'{zone}{i:02d}'
            pre=dict(case=c,control=t,us=u,block=1+(i-1)//8)
            pool={}
            for b in BODIES:
                laws=[]
                for g in LAWS:
                    obs=[readone(index,c,t,u,b,g,a)for a in ('published','local')]
                    observations.extend(obs)
                    value=combine(obs)
                    item=dict(**pre,body=b,law=g,**value)
                    body.append(item);laws.append(item)
                pool[b]=laws
            valid={k:all(w['valid'] for w in z)for k,z in pool.items()}
            common=all(valid.values())
            rec=dict(**pre,**valid,common=common,repair=any(x['repair']for u0 in pool.values()for x in u0))
            if common:
                delta=dict(**pre,repair=rec['repair'])
                diffs=[]
                for g,ref,cand in zip(LAWS,pool['Stan'],pool['RC3B']):
                    assert g==cand['law']==ref['law']
                    diffs.append(100.*abs(cand['v']-ref['v'])/5.56)
                    delta[g+'_mps_ref']=ref['v'];delta[g+'_mps_candidate']=cand['v']
                    for k in METRICS:delta[g+'_'+k]=100.*(cand[k]/ref[k]-1.)
                    delta[g+'_worst_ref']=ref['worst'];delta[g+'_worst_candidate']=cand['worst']
                delta['gap_target_pct']=max(diffs)
                for k in METRICS:delta['lower_'+k]=all(delta[g+'_'+k]<0. for g in LAWS)
                delta['lower_three']=all(delta['lower_'+k] for k in GROUP)
                delta['lower_six']=all(delta['lower_'+k] for k in SEGMENT)
                matched.append(delta)
            groups.append(rec)
    assert len(groups)==192 and len(observations)==1536
    # All primary quantities above were computed without reading any published comparisons.
    base={(r['case'],r['control'],r['key']):r for r in readtab(RES/'solver_review/analysis/joint_check.csv')}
    fine={(r['case'],int(r['us']),r['body']):r for r in readtab(RES/'refined_pairs/panel.csv')}
    count=0;err=0.
    for q in groups:
        for b in BODIES:
            ref=base[q['case'],q['control'],BODIES[b]] if q['us']==100 else fine[q['case'],q['us'],b]
            assert q[b]==(ref['comparable']=='True'),(q,b,ref)
            for v in body:
                if v['body']!=b or any(q[k]!=v[k]for k in ('case','control','us')):continue
                for metric in ['cap']+(['cost','model']if q[b]else []):
                    key=v['law']+'_'+metric
                    diff=abs(float(ref[key])-v[metric])
                    assert diff<1.e-9,(v,key,diff)
                    err=max(diff,err);count+=1
    def describe(d,tag):
        r=dict(group=tag,n=len(d))
        for k in METRICS+('three','six'):
            r[k+'_lower']=sum(v['lower_'+k]for v in d)
            if not k in METRICS:continue
            for g in LAWS:
                a=[v[g+'_'+k]for v in d]
                r[g+'_'+k+'_median']=statistics.median(a)if a else None
                r[g+'_'+k+'_min']=min(a) if a else None
                r[g+'_'+k+'_max']=max(a) if a else None
        return r
    main=[q for q in matched if q['us']==100]
    summary=[describe(main,'100'),describe([q for q in main if not q['repair']],'clean')]
    for u in (100,50,25):
        summary.append(describe([q for q in matched if q['us']==u and q['case'][0]=='P' and q['control']=='S4'],'S4_P_'+str(u)))
    for lim in [2.,1.,.5,.25,.1]:
        summary.append(describe([q for q in main if q['gap_target_pct']<=lim],f'gap_{lim:g}'))
    for j in range(1,5):summary.append(describe([q for q in main if q['block']!=j],'omit_'+str(j)))
    for name,data in [('observations',observations),('by_law',body),('groups',groups),('paired',matched),('comparison',summary)]:table(destination/(name+'.csv'),data)
    flags=[]
    for t,z in itertools.product(('S4','G19'),'PQ'):
        g=[r for r in groups if r['case'][0]==z and r['control']==t and r['us']==100]
        assert len(g)==32
        flags.append(dict(zone=z,ctrl=t,n=len(g),both=sum(q['common']for q in g),
          only_Stan=sum(q['Stan'] and not q['RC3B'] for q in g),only_RC3B=sum(q['RC3B'] and not q['Stan'] for q in g),
          neither=sum(not(q['Stan'] or q['RC3B']) for q in g)))
    table(destination/'attrition.csv',flags)
    r=dict(plan=proof,order=order,layouts=nlabels,outputs=count,max_diff=err,n=len(observations),primary=len(main),
      common=len(matched),max_gap_pct=max(q['gap_target_pct'] for q in main),gap_median_pct=statistics.median(q['gap_target_pct'] for q in main),
      worst={b:{g:dict(Counter(q[g+'_worst_'+k]for q in main)) for g in LAWS}for b,k in [('Stan','ref'),('RC3B','candidate')]})
    writej(destination/'summary.json',r)
    print(r,flags,flush=True)
    for q in summary:print(q['group'],q['n'],[q[i+'_lower']for i in METRICS+('three','six')])
    for k in METRICS:print(k,[round(summary[0][g+'_'+k+'_median'],3) for g in LAWS])
    return r
if __name__=='__main__':aggregate()
