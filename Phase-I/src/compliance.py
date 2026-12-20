"""Sensitivity to how ODE's global ERP and CFM are continued at smaller timesteps.
The ground accepts spring/damping in all runs. No tissue stiffness is inferred.
"""
from common import *
import multirate as d
import feedback as fb
from concurrent.futures import ThreadPoolExecutor
from monitor import Meter
from argparse import ArgumentParser
import itertools
OUT=RES/'compliance'
panel=['Stan-H0','NR30-H0','MD3TC5-H0','MD5TC2-C2','RC3B-H0']
def stages():
    # S4 is the common out-of-the-box control for the most expensive refinements.
    return [(100,True,['Stan-H0'],d.CODES),(50,True,panel,d.CODES),
            (25,True,panel,d.CODES),(12.5,True,panel,['S4']),(12.5,False,panel,['S4'])]
def protocol():
    fb.set_reference()
    cfg=readj(d.OUT/'protocol.json')
    assert sha(fb.DATA)==cfg['reference']
    assert all(sha(ROOT/'third_party'/name)==sig for name,sig in cfg['executables'].items())
    modes=[]
    for us,j,k,c in stages():
        m=1.e-6*us
        ks=2.e13;kd=8.e9
        erp=us/1.e6*ks/(us/1.e6*ks+kd) if j else .2
        cfm=1./(us/1.e6*ks+kd) if j else 1.e-10
        if us==100:assert erp==.2 and cfm==1.e-10
        modes.append(dict(step_us=us,held='spring_damping' if j else 'ERP_CFM',models=k,controls=c,erp=erp,cfm=cfm,
                          ks=erp/(m*cfm),kd=(1.-erp)/cfm,n=len(k)*len(c)*4))
    plan=dict(continuations=modes,origin=sha(d.OUT/'protocol.json'),constant_foot='SpringConstant and DampingConstant unchanged',
              source=sha(ROOT/'src/multirate.py'),exes=cfg['executables'],n=sum(r['n'] for r in modes))
    p=OUT/'protocol.json'
    if p.exists():assert readj(p)==plan
    else:
        writej(p,plan);checkpoint('compliance_plan',sha=sha(p),n=plan['n'])
    return plan
def path(eq,us):
    if eq and us<100:return OUT/'equivalent'
    return d.OUT if us>=25 else OUT/'constant'
def diffs(eq,k,c,ground,u,v):
    def get(s):
        f=path(eq,s)/'runs'/f'{k}_{c}_{ground}_local_{s}'
        return np.load(f/'sample.npz')
    old=get(u);new=get(v)
    a=old['time'];b=new['time'];valid=(a>=b[0])&(a<=b[-1])
    time=a[valid]
    dx=old['trunk'][valid]-np.array([np.interp(time,b,y) for y in new['trunk'].T]).T
    ds=np.linalg.norm(dx,axis=1)
    stats=dict(condition='elastic' if eq else 'fixed',key=k,control=c,contact=ground,coarse_us=u,fine_us=v,
        overlap=float(time[-1]),first_10cm_s=float(time[ds>.1][0]) if (ds>.1).any() else None)
    for second in [1,2,4,8,10]:
        sel=time<=second+1.e-5
        stats['mm'+str(second)]=float(1000*ds[sel].max()) if time[-1]>=second-.006 else None
    old.close();new.close()
    return stats
def aggregate(campaigns,t):
    pairs=[];errors=[]
    main=readtab(d.OUT/'groups.csv')
    for eq in [False,True]:
        series=campaigns[eq]
        sel={(r['key'],r['control'],r['us']):r for r in d.group(series)}
        for k,c in itertools.product(panel,d.CODES):
            fn=lambda us:sel[k,c,us] if (k,c,us) in sel else next(r for r in main if r['key']==k and r['control']==c and int(r['us'])==us)
            level=[100,50,25]+([12.5] if c=='S4' else [])
            for u in level:
                b=fn(u)
                row=dict(condition='elastic' if eq else 'fixed',source='new' if (k,c,u) in sel else 'multirate',**b)
                pairs.append(row)
            for u,v in zip(level[:-1],level[1:]):
                for g in ['box','disk']:errors.append(diffs(eq,k,c,g,u,v))
    table(OUT/'paired.csv',pairs)
    table(OUT/'halving.csv',errors)
    rows=campaigns[True]+campaigns[False]
    assert len(rows)==readj(OUT/'protocol.json')['n']
    out=dict(solves=len(rows),steps=int(sum(r['steps'] for r in rows)),nonconv=sum(r['nonconv'] for r in rows),
        exact_100=max(abs(q['base']-q['peak']) for q in rows if q['us']==100),
        shared_groups=sum(r['source']=='multirate' for r in pairs),duration=time.perf_counter()-t)
    writej(OUT/'summary.json',out);checkpoint('compliance',**out);print(out)
def run_setup(job):
    trial,eq=job
    return d.run(trial,OUT/('equivalent' if eq else 'constant'),eq)
def main(n,only_plan):
    t=time.perf_counter();plan=protocol()
    print(plan['n'],sha(OUT/'protocol.json'),flush=True)
    if only_plan:return
    campaigns={True:[],False:[]}
    with Meter('compliance',1.) as m, ThreadPoolExecutor(n) as pool:
        for us,eq,keys,controls in stages():
            ident=('elastic' if eq else 'fixed')+'_'+str(us)
            m.stage=ident
            tasks=[(spec,eq) for spec in itertools.product(keys,controls,['box','disk'],['published','local'],[us])]
            runs=list(pool.map(run_setup,tasks))
            table(OUT/(ident+'.csv'),runs,keys=list(dict.fromkeys(k for r in runs for k in r)))
            campaigns[eq].extend(runs)
            print(ident,len(runs),sum(r['qualified'] for r in d.group(runs)),flush=True)
            checkpoint('compliance_step',part=ident,n=len(runs))
    aggregate(campaigns,t)
if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--threads',type=int,default=6);p.add_argument('--plan',action='store_true')
    a=p.parse_args();main(a.threads,a.plan)
