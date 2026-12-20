"""Independent ID-based audit. An interrupted CSV can have gaps even when its length is
a multiple of four. Reconstruct result sets by key and demand a complete Cartesian product.
"""
import sys,random,math,itertools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import *
FOUR=set(itertools.product(['box','disk'],['published','local']))
def ok(x):
    assert str(x) in ('True','False')
    return str(x)=='True'
def index(records,strict=True):
    groups={}
    for x in records:
        subject,case,c,m=x['tag'].split('_')
        quad=groups.setdefault((subject,case),{})
        assert (c,m) in FOUR and (c,m) not in quad,x['tag']
        quad[c,m]=x
    if strict:
        for key,v in groups.items():assert set(v)==FOUR,(key,set(v))
    return {k:v for k,v in groups.items() if set(v)==FOUR}
def audit(folder,pairs_name,storage,n,kind,skip_files=False):
    base=RES/folder
    records=readtab(base/'runs.csv')
    random.Random(991133).shuffle(records)
    assert len(records)==4*n
    grouped=index(records)
    assert len(grouped)==n
    extra=readtab(base/pairs_name)
    a,b=('key','case') if 'key' in extra[0] else ('animal','test')
    pairs={(r[a],r[b]):r for r in extra}
    assert set(pairs)==set(grouped) and len(pairs)==len(extra)
    if kind=='threshold':
        inputs=readj(base/'protocol.json')
        assert set(pairs)==set(itertools.product(inputs['animals'],inputs['cases']))
    if kind in ['fc','fx']:
        design=readj(RES/'factorial/protocol.json')
        assert set(pairs)==set(itertools.product(design['design_order'],design['case_order']))
    if kind=='reflex':
        design=readj(base/'protocol.json')
        assert set(pairs)==set(itertools.product(design['charts'],[f'G{k:02d}' for k in range(21)]))
    matches=0;unqualified=0;bad=0
    for key,v in grouped.items():
        p=pairs[key];modes=[]
        for c in ('box','disk'):
            peak=0;valid=True;speed=True
            for m in ('published','local'):
                r=v[c,m]
                if not skip_files:
                    meta=readj(base/storage/r['tag']/'meta.json')
                    z=meta.get('summary',meta)
                    assert z['tag']==r['tag']
                    for q in ['time_s','steps','peak_MPa','travel_m','mean_mps']:
                        assert math.isclose(float(z[q]),float(r[q]),rel_tol=1.e-12,abs_tol=1e-10),(r['tag'],q)
                    if kind in ['threshold','fx','robust']:
                        o=meta['options']
                        assert o['contact_model']==c and o['solver']==m
                        if kind=='threshold':
                            for q0,w in inputs['cases'][key[1]].items():assert o[q0]==w,(key,q0)
                        if kind=='fx':
                            for q0,w in design['perturbations'][key[1]].items():assert o[q0]==w,(key,q0)
                    else:
                        assert meta['contact']==c and meta['mode']==m
                        assert meta['animal']==key[0] and meta['test']==key[1]
                peak=max(peak,*[float(r[f'peak{q}']) for q in range(6)])
                assert abs(float(r['peak_MPa'])-max(float(r[f'peak{q}']) for q in range(6)))<1.e-9
                converged=not int(float(r.get('cone_nonconv') or r.get('nonconv') or '0'))
                if not converged:bad+=1
                if not (ok(r['completed']) and ok(r['upright']) and not float(r['route_samples']) and converged):valid=False
                if abs(float(r['mean_mps'])-5.56)>5.56*.03:speed=False
            col=c+('_cap' if kind in ['fc','fx'] else '_max')
            assert abs(peak-float(p[col]))<1e-8,(key,col,peak,p[col])
            m0=valid and peak<=100.
            m1=m0 and speed
            modes.append((m0,m1))
        outcome=all(z[0] for z in modes);gated=all(z[1] for z in modes)
        if kind=='threshold':assert outcome==ok(p['pass_both']) and gated==ok(p['pass_speed']),key
        if kind=='robust':assert (gated if key[1].startswith('ctrl') else outcome)==ok(p['passed_all']),key
        if kind in ['fc','fx']:assert gated==ok(p['qualified']) and outcome==ok(p['stress_ok']),key
        if kind=='reflex':assert gated==ok(p['pass_both']),key
        matches+=int(gated);unqualified+=int(outcome)
    return dict(folder=folder,groups=n,runs=len(records),checked_files=0 if skip_files else len(records),passed_structural=unqualified,
      passed_with_speed=matches,nonconverged=bad,steps=sum(int(float(r['steps'])) for r in records))
def main():
    # Deliberately drop one element of four different groups. Row count still divides by four.
    rows=readtab(RES/'mu_followup/runs.csv')
    broken=[r for i,r in enumerate(rows) if i not in [0,5,10,15]]
    assert len(broken)%4==0
    assert len(index(broken,False))==124
    try:index(broken,True)
    except AssertionError:pass
    else:raise RuntimeError('incomplete groups accepted')
    checks=[('mu_followup','paired.csv','ode',128,'threshold'),('robust/tests','comparisons.csv','ode',136,'robust'),
       ('feedback','pairs.csv','runs',294,'reflex'),('factorial','paired.csv','ode',1056,'fx'),('feedback_cross','paired.csv','ode',1056,'fc')]
    out=[]
    for q in checks:
        if '--partial' in sys.argv and not (RES/q[0]/q[1]).exists():continue
        r=audit(*q,skip_files='--fast' in sys.argv);out.append(r);print(r,flush=True)
    if '--fast' not in sys.argv:
        audit_summary=dict(dropout_test_passed=True,checks=out,verified_count=sum(q['checked_files'] for q in out),complete=len(out)==len(checks))
        writej(LOG/('solver_group_audit.json' if len(out)==len(checks) else 'solver_group_partial.json'),audit_summary)
if __name__=='__main__':main()