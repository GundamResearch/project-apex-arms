"""Register aggregate tests and combine gait and jaw model outputs only on verified XML aliases."""
from common import *
from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
import moocore
A=RES/'final_cross'
OUT=RES/'joint_check'
PROT=ROOT/'docs/综合检验.md'
def register():
    plan=readj(A/'protocol.json')
    h=readj(A/'heads.json')
    assert h['lock']==sha(A/'protocol.json') and plan['code']==sha(A/'aliases.csv')
    assert plan['rules']==sha(ROOT/'docs/末轮装配.md')
    assert h['table']==sha(A/'heads.csv')
    z=dict(procedure=sha(PROT),heads=h['table'],stage=sha(A/'protocol.json'),schedule=list(range(752111,752115)),
          jaws=list(range(752201,752209)),q_caps=[1.01,1.02,1.05,1.1,None],arms=['P','Q'],controls=['S4','G19'])
    file=OUT/'design.json'
    if file.exists():assert readj(file)==z
    else:
        writej(file,z);checkpoint('joint_design',sha=sha(file))
    return z
def costs(root,name,control,case,law):
    f=root/('ode' if control=='S4' else 'G19')/f'{name}_{case}_{law}_local'/'meta.json'
    a=readj(f);a=a.get('summary',a)
    return dict(net=a['mechanical_J']/a['mass_kg']/max(.01,a['travel_m']),
                metabolic=a['metabolic_J']/a['mass_kg']/max(.01,a['travel_m']))
def pareto(rows):
    # Motivation: retained frontal alternatives after kinematic validity, before 100 MPa threshold.
    for c,arm in product(['S4','G19'],['P','Q']):
        keep=[r for r in rows if r['head_valid'] and r['comparable'] and r['control']==c and r['arm']==arm]
        axes=['Q','static_kN','rate','reach','neg_peak','neg_net','neg_metabolic']
        y=np.array([[v[f] for f in axes] for v in keep])
        if not len(y):continue
        choice=moocore.is_nondominated(y,maximise=True,keep_weakly=True)
        for i,v in enumerate(keep):
            # Independent O(n^2) dominance test, keeping ties.
            exact=not np.any(np.greater_equal(y,y[i]).all(1)&np.greater(y,y[i]).any(1))
            assert exact==choice[i]
            v['front']=exact
def expand():
    z=register()
    records=readtab(A/'paired.csv');ref={(r['key'],r['control'],r['case']):r for r in records}
    aliases=readtab(A/'aliases.csv')
    heads={r['key']:r for r in readtab(A/'heads.csv')}
    assert len(records)==len(ref)==readj(A/'summary.json')['groups']
    cost={(k,c,id,g):costs(A,k,c,id,g) for k,c,id in ref for g in ('box','disk')}
    expanded=[];rank=[]
    for row in aliases:
        h=heads[row['head']];lead=row['representative']
        for arm,c in product(z['arms'],z['controls']):
            case=arm+'00'
            m=ref[lead,c,case];o=ref['Stan-H0',c,case]
            assert row['hash_'+arm.lower()]==m['hash']
            q=dict(key=row['key'],head=row['head'],leg=row['leg'],representative=lead,control=c,case=case,arm=arm,
                  matched=m['matched']=='True',complete=m['complete']=='True',qualified=m['qualified']=='True',
                  stable=m['stable']=='True',strict=m['strict']=='True',head_valid=h['valid']=='True',
                  head_relaxed=h['relaxed_head']=='True',head_strict=h['strict_head']=='True',
                  static_kN=float(h['M5_kN']),Q=float(h['capped_mean']),rate=float(h['rate_proxy']),
                  reach=float(h['reach']),peak=float(m['peak']),loss=m['lost'],front=False)
            q['comparable']=q['complete'] and q['matched']
            q['vs_control']=q['comparable'] and o['complete']=='True' and o['matched']=='True'
            for g in ['box','disk']:
                for cat in ['net','metabolic']:
                    n=g+'_'+cat
                    q[n]=cost[lead,c,case,g][cat]
                    q[n+'_ref']=cost['Stan-H0',c,case,g][cat]
                    if cat=='net':assert abs(float(m[g+'_cost'])-q[n])<1.e-8
            for cat in ['net','metabolic']:
                q['neg_'+cat]=-max(q[g+'_'+cat] for g in ['box','disk'])
            q['neg_peak']=-q['peak']
            q['allowed']=q['strict'] and q['head_relaxed'] and float(row['min_checks'])>=1.-1.e-9
            q['lower_all']=q['vs_control'] and all(q[f]<=q[f+'_ref'] for f in ('box_net','disk_net','box_metabolic','disk_metabolic'))
            q['joint_strict']=q['allowed'] and q['head_strict'] and q['lower_all']
            expanded.append(q)
        wins=[r for r in expanded[-4:] if r['allowed']]
        rank.append(dict(key=row['key'],representative=lead,groups=len(wins),cases='|'.join(r['case']+'_'+r['control'] for r in wins),
                    peak=max((r['peak'] for r in wins),default=None),Q=float(h['capped_mean']),selected=False))
    assert len(expanded)==560
    pareto(expanded)
    rank.sort(key=lambda r:(-r['groups'],r['peak'] if r['groups'] else 1.e30,-r['Q'],r['key']))
    used=set();chosen={}
    for r in rank:
        if r['groups'] and len(used)<2 and r['representative'] not in used:
            used.add(r['representative']);r['selected']=True
            chosen[r['key']]=r['representative']
    table(A/'joint.csv',expanded);table(A/'ranking.csv',rank)
    tally=[]
    for arm,c in product(z['arms'],z['controls']):
        sub=[r for r in expanded if r['control']==c and r['arm']==arm]
        tally.append(dict(arm=arm,control=c,n=len(sub),**{k:sum(r[k] for r in sub) for k in
            ('comparable','qualified','stable','strict','head_valid','front','allowed','joint_strict')},
            front_strict=sum(r['front'] and r['strict'] for r in sub)))
    table(A/'joint_summary.csv',tally)
    select=dict(selected=chosen,alias=sha(A/'aliases.csv'),ranking=sha(A/'ranking.csv'),motion=sha(A/'paired.csv'),
           head=sha(A/'heads.csv'),archive=sha(A/'joint.csv'),plan=sha(OUT/'design.json'),groups=tally)
    dest=OUT/'selection.json'
    if dest.exists():assert readj(dest)==select
    else:
        writej(dest,select);checkpoint('full_synthesis',selected=chosen,sha=sha(dest))
    print(select)
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--register',action='store_true')
    if p.parse_args().register:print(register())
    else:expand()
