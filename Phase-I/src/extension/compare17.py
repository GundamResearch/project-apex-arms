"""B17. Equal physical quadrature for the shortlist. Compare separate shank components."""
from smooth17 import *
import sys
D=RES/'smooth17'
def values(x):
    return (x['part'],int(x['r']),float(x['extra']),float(x['buffer']),float(x['width']),float(x['growth']),float(x['loading']),int(x['method']))
def components(a):
    s,num=label(a)
    areas=sorted([(s==i).sum()/a.sum() for i in range(1,num+1)],reverse=True)
    return np.array(areas)
@lru_cache(None)
def baseline(k):
    s,p=base_mask('S',k)
    return warping(s,p,4)[0],components(s)
def check(z):
    q,a=opt(values(z));v,g=baseline(q['part'])
    assert abs(q['worst']-float(z['worst']))<1.e-10
    w=warping(a,q['pitch'],4//q['r'])[0]
    J,tau=metric(w,v)
    change=max(abs(components(a)/g-1.))
    return dict(**q,uid=z['uid'],origin=z['origin'],J125=J,tau125=tau,component_diff=change,
         qmax125=w['max_unit_tau']/v['max_unit_tau'],elements125=w['elements'],weak125=w['weak_residual'])
def plan():
    rows=[]
    for band in ['r1','r2','r3']:
        if not (D/band/'designs.csv').is_file():continue
        for z in readtab(D/band/'designs.csv'):
            z.update(uid=band+'_'+z['index'],origin=band);rows.append(z)
    pool=[]
    for k in PARTS[:2]:
        baseline(k)
        opts=[z for z in rows if z['part']==k and float(z['min_guard_mm'])>=5 and float(z['q95'])<.995 and float(z['J'])>1.03]
        print(k,len(opts),flush=True)
        seen=set()
        for goal in ('worst','q95'):
            for z in sorted(opts,key=lambda t:float(t[goal]))[:24]:
                if z['uid']not in seen:pool.append(z);seen.add(z['uid'])
    return pool
def run():
    jobs=plan()
    with Meter('b17_fine',1.)as m,ThreadPoolExecutor(4)as pool:
        m.stage='Torsion'
        data=list(pool.map(check,jobs))
    table(D/'fine.csv',data)
    for part in PARTS[:2]:
        r=[q for q in data if q['part']==part and q['J125']>1. and q['tau125']<1.]
        print('Passing',part,len(r),flush=True)
        if r:
            for order in ['worst','tau125','component_diff']:
                chosen=sorted(r,key=lambda z:z[order])[:3]
                print(order,[(q['uid'],*[round(q[j],4)for j in ['worst','J125','tau125','component_diff','min_guard_mm','qmax125']])for q in chosen],flush=True)
    checkpoint('B17_finer',n=len(data),sha=sha(D/'fine.csv'))
if __name__=='__main__':run()