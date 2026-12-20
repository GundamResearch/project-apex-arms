"""Paired support-node and order tests with two numerical treatments, fixed membership."""
from common import *
import foot_nodes as fn
import itertools,collections
from scipy.stats import kendalltau
A=RES/'solver_review/analysis';B=A.parent/'replay/foot_nodes/cases';A.mkdir(exist_ok=True,parents=True)
F=RES/'foot_nodes'
def review():
    cfg=readj(A.parent/'nodes_protocol.json')
    flagged={v['origin'].split('/')[-1]:v for v in cfg['jobs']}
    assert len(flagged)==101 and sum(v['old_warnings']for v in flagged.values())==9848
    rows=[];sources=[];where={};groups=[];differences=[];sim=[]
    for j in fn.schedule():
        name=fn.textname(j)
        old=readj(F/'cases'/name/'meta.json')
        for fix in [False,True]:
            m=old.copy();path=F/'cases'/name/'sample.npz'
            m.update(repaired=fix,events=flagged.get(name,{}).get('old_warnings',0),changed=name in flagged)
            if fix and name in flagged:
                q=readj(B/name/'meta.json');path=B/name/'trace.npz'
                assert q['xml']==old['xml'] and q['old_steps']==old['steps']
                for k in ('steps','time_s','mean_mps','travel_m','mechanical_J','metabolic_J','upright','head_Ns','tail_Ns'):
                    if k in q:m[k]=q[k]
                m.update(events=q['repairs'],peak=q['peak_MPa'],complete=q['completed'],speed_ok=q['matched'],route=q['route_samples'],
                    matched=q['completed'] and q['upright'] and not q['route_samples'] and q['matched'],passed=q['qualified'])
            row={k:m[k] for k in ['arm','mode','key','control','contact','axis','us','repaired','changed','events','peak','time_s','steps','travel_m',
                       'mean_mps','complete','upright','speed_ok','matched','passed','route','head_Ns','tail_Ns','nonconv','mechanical_J','metabolic_J','xml']}
            if m['mode']=='source':sources.append(row)
            row['trace']=path.relative_to(RES).as_posix()
            rows.append(row);where[(fix,)+j]=row
    assert len(rows)==1540 and len(sources)==28
    table(A/'nodes_source.csv',sources);table(A/'nodes_rows.csv',rows)
    keys={i[:5]+i[-1:]for i in where if i[2]=='hinge'}
    for key in sorted(keys):
        fix,a,mode,k,c,dt=key
        sub=[where[fix,a,mode,k,c,g,m,dt]for g in ['box','disk']for m in ['published','local']]
        assert len(set(i['xml']for i in sub))==1
        for i in [0,2]:
            p,q=sub[i:i+2]
            if p['complete']and q['complete']:assert abs(p['travel_m']-q['travel_m'])<1.e-7
        groups.append(dict(arm=a,key=k,control=c,us=dt,repaired=fix,changed=any(v['changed']for v in sub),events=sum(v['events']for v in sub),
           complete=all(v['complete'] for v in sub),matched=all(v['matched']for v in sub),passed=all(v['passed']for v in sub),
           peak=max(v['peak']for v in sub),box=max(v['peak'] for v in sub[:2]),disk=max(v['peak'] for v in sub[2:]),
           common_s=min(v['time_s']for v in sub),slow=min(v['mean_mps']for v in sub)))
    table(A/'nodes_groups.csv',groups)
    defs=[('N','M'),('U','H'),('N','R'),('N','D'),('N','I'),('N','U')]
    lookup={(q['arm'],q['repaired'],q['us'],q['key'],q['control']):q for q in groups}
    for fix in (False,True):
        for a,b in defs:
            for k,c in itertools.product(readj(RES/'multirate/protocol.json')['specimens'],fn.mt.CODES):
                g,h=[lookup[z,fix,100,k,c]for z in [a,b]]
                for ground in ['box','disk']:
                    p,q=[where[fix,z,'hinge',k,c,ground,'local',100]for z in [a,b]]
                    def load(r):
                        with np.load(RES/r['trace'])as y:
                            u=y['trunk'] if 'trunk'in y else y['states'][:,list(y['bodies']).index('Trunk')]
                            return y['time'],u[:,:3]
                    x,u=load(p);y,w=load(q);n=min(len(x),len(y));assert np.array_equal(x[:n],y[:n])
                    d=np.linalg.norm(w[:n]-u[:n],axis=1)
                    cutoff=lambda t:float(d[x[:n]<=t+1.e-7].max())
                    differences.append(dict(pair=a+b,repaired=fix,key=k,control=c,contact=ground,common=x[n-1],mm_first_1s=cutoff(1)*1000,
                      mm_first_2s=cutoff(2)*1000,max_mm=d.max()*1000,first100mm=x[:n][d>.1][0]if(d>.1).any()else '',
                      valid=p['matched']and q['matched'],delta_MPa=q['peak']-p['peak']if p['matched']and q['matched']else''))
        for a in fn.ARMS:
            q=[v for v in groups if v['repaired']==fix and v['arm']==a and v['us']==100]
            q50=[v for v in groups if v['repaired']==fix and v['arm']==a and v['us']==50]
            other=[v for v in rows if v['repaired']==fix and v['arm']==a and v['mode']=='free']
            assert len(q)==16 and len(q50)==3 and len(other)==32
            pairs=[(lookup['N',fix,100,v['key'],v['control']],v)for v in q]
            valid=[(u,v)for u,v in pairs if u['matched']and v['matched']]
            fine=[(lookup[v['arm'],fix,100,v['key'],v['control']],v)for v in q50]
            rev=sum((x[0]['peak']-y[0]['peak'])*(x[1]['peak']-y[1]['peak'])<0 for x,y in itertools.combinations(valid,2))
            same=sum(x['passed'] and y['passed']for x,y in pairs)
            sim.append(dict(arm=a,repaired=fix,complete=sum(v['complete']for v in q),matched=sum(v['matched']for v in q),passes=sum(v['passed']for v in q),
               common_pass=same,gained=sum(y['passed']and not x['passed'] for x,y in pairs),
               lost=sum(x['passed']and not y['passed']for x,y in pairs),shared_valid=len(valid),orders=len(valid)*(len(valid)-1)//2,reversals=rev,
               fine_count=sum(x['passed']for x in q50),coarse_fine=sum(x['passed']and y['passed'] for x,y in fine),
               free_head=sum(x['head_Ns']>0 for x in other),free_tail=sum(x['tail_Ns']>0 for x in other),
               free_complete=sum(v['complete']for v in other),earliest=min(v['time_s']for v in other),latest=max(v['time_s']for v in other)))
    table(A/'nodes_pairs.csv',differences);table(A/'nodes_summary.csv',sim)
    print((A/'nodes_summary.csv').read_text('utf-8-sig'))
    p=[r for r in rows if r['repaired']and r['mode']=='free']
    t=dict(n=len(groups),scenarios=len(rows)//2,free=len(p),complete=sum(x['complete']for x in p),
           heads=sum(x['head_Ns']>0 for x in p),passes_all=sum(all(lookup[z,True,100,k,c]['passed']for z in fn.ARMS) for k,c in itertools.product(readj(RES/'multirate/protocol.json')['specimens'],fn.mt.CODES)))
    writej(A/'nodes.json',t);print(t)
if __name__=='__main__':review()
