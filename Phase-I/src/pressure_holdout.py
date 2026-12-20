"""CPU retest of force and pressure minima, finite-angle closure and dental counterfactuals."""
from pressure import *
import jaw_holdout as h1
SEEDS3=[370311,370312,370313,370314]
def get_locked():
    t=readj(OUT/'train.json')
    assert t['selection']==sha(OUT/'selection.csv') and t['protocol']==sha(PROT)
    p={k:v for k,v in h1.locked().items() if k=='Stan' or k[0] in 'XD'}
    ctx=genome()
    for s in readtab(OUT/'selection.csv'):
        a=series(s['arm'],np.array([int(s['proposal'])]),ctx)[:,0]
        assert np.max(abs(a[23:27]-np.array([float(s[k]) for k in NAMES[23:27]])))<1.e-14
        p[s['key']]=a
    assert len(p)==21
    return p
def closure(a,pars):
    # Equal absolute opening at each task and maximum normalized speed 10 per s.
    # The slowest normalized displacement lower-bounds common unloaded closing time.
    g=geometry(a)
    p=dict(zip(BANDS,pars.T))
    t=np.stack([ja.solve(g,task,p,m,0.)['strain'].max(1)/10. for task,m in itertools.product(CASES,('mixed','affine','iso'))],axis=1)
    return t
def stats(k,y,c,seed,ix):
    z=y[ix].min(1)
    v=quality(z[None],np.array([c*c]))[0]
    joint=z/max(1.,c*c)
    return dict(key=k,draws=len(ix),batch=seed,**dict(zip(FIELDS[:4]+FIELDS[6:10],v)),
       relative_pressure_mean=z.mean()/c**2,positive=(joint>1.+1.e-10).mean(),no_loss=(joint>=1.-1.e-10).mean(),
       lower_q25=np.quantile(joint,.25),higher_q75=np.quantile(joint,.75),n_gain5=np.sum(joint>1.05),
       gain_at_exponent_1=(z/np.maximum(1.,c)>1.05).mean(),force_mean=z.mean())
def run():
    t=time.perf_counter();pop=get_locked()
    raw,ok,b=ensemble(SEEDS3,12);P=raw[ok];B=b[ok]
    n=len(P)
    archive={};rows=[];ablations=[];batches=[];evals=0
    ids=np.repeat(SEEDS3,4096)[ok]
    refT=closure(X0,P)
    nominal=np.array([list(BASE.values())])
    tau0=closure(X0,nominal)
    avg=evaluate(X0)
    check=[]
    ref=np.load(OUT/'design.npz');T0=ref['draws'];B0=ref['reference']
    for k,a in pop.items():
        g=geometry(a);c=g['radius'];q=evaluate(a,detail=True)
        actual=raw_cpu(a,P);y=actual/B;archive[k]=actual
        r=stats(k,y,c,0,np.arange(n));evals+=n*18
        for s in SEEDS3:batches.append(stats(k,y,c,s,np.flatnonzero(ids==s)))
        times=closure(a,P)
        ratios=refT/times
        forces=raw_cpu(a,nominal)[0]
        r.update(crown=c,packing=q['pack'],lever=a[23],teeth=int(a[25]),dental=a[26],position=a[24],
            jaw=g['mu'],hl=g['h'],hd=g['d'],hw=g['width'],nl=g['n'],neck=q['shape']['muscle_ratio'][1],
            shoulder=g['ext'],M5_kN=forces[0]*.001,M5_at_speed_kN=forces[1]*.001,pressure_MPa=forces[0]/(108.692*c**2),
            reach=q['reach']/avg['reach'],rate_proxy=avg['close_s']/q['close_s'],min_nominal_free_rate=np.min(tau0/closure(a,nominal)),
            m5_nominal_free_rate=tau0[0,0]/closure(a,nominal)[0,0],
            median_min_rate=np.median(ratios.min(1)),fraction_no_slower=(ratios.min(1)>=1.-1.e-10).mean(),
            both5_no_slower=np.mean((ratios.min(1)>=1.-1.e-10)&(y.min(1)/max(1.,c*c)>1.05)),
            negative_average=r['raw_mean']<1.)
        rows.append(r)
        print(k,np.round([r[u] for u in ('capped_mean','p10','share5','invalid','rate_proxy','median_min_rate','both5_no_slower')],5),flush=True)
        if k[0] not in ('J','T'):continue
        v=next(r for r in readtab(OUT/'selection.csv') if r['key']==k)
        test=quality(paired_cpu(a,T0,B0)[0,None],np.array([c*c]))[0]
        err=np.max(abs(test-np.array([float(v[u]) for u in FIELDS[:4]+FIELDS[6:10]])))
        assert err<1.e-10,(k,err)
        check.append(err)
        for label,alter in [('lever',slice(23,24)),('teeth',slice(25,26)),('no_dental_change',slice(23,27)),('same_skull',slice(0,23))]:
            alt=a.copy();alt[alter]=X0[alter]
            feasible=bool(query(alt[:,None])[1][0])
            b0=geometry(alt)
            if min(b0['dist'],.95,4.75-b0['hinge'])<b0['post'] or max(b0['dist'],.95,4.75-b0['hinge'])>b0['tip']:
                raise ValueError('outside dental arc')
            y2=raw_cpu(alt,P)/B
            ar=stats(k,y2,b0['radius'],0,np.arange(n))
            ar.update(revert=label,feasible=feasible,speed_proxy=avg['close_s']/evaluate(alt)['close_s'])
            ablations.append(ar);evals+=n*18
    table(OUT/'holdout.csv',rows);table(OUT/'batches.csv',batches);table(OUT/'ablation.csv',ablations)
    np.savez_compressed(OUT/'raw.npz',parameters=raw,valid=ok,ref=B,variables=list(BANDS),tasks=[f'{a}_{m}_{v}' for a,m,v in TASKS],**archive)
    writej(OUT/'genomes.json',pop)
    sr=dict(n=len(pop),n_cf=len(ablations),available=n,draws=len(raw),valid_joint_evaluations=evals,primary_evaluations=n*18*len(pop),seeds=SEEDS3,
       seconds=time.perf_counter()-t,max_replay_error=max(check),selection=sha(OUT/'selection.csv'))
    writej(OUT/'validation.json',sr);checkpoint('joint_pressure_holdout',**sr);print(sr)
if __name__=='__main__':run()