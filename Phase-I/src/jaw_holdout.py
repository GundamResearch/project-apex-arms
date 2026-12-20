"""All frozen finalists, paired independent draws, same tasks, archival joint forces."""
from jaw_joint import *
import jaw_joint as jj
import hashlib
SEEDS2=list(range(370279,370283))
def locked():
    assert readj(OUT/'train.json')['selection']==sha(OUT/'selection.csv')
    assert readj(OUT/'train.json')['protocol']==sha(PROT)
    ctx=genotype()
    population={'Stan':X0.copy()}
    population.update({k:a for k,(a,_) in designs().items()})
    for row in readtab(OUT/'selection.csv'):
        a=proposal(row['arm'],int(row['proposal']),ctx)
        assert np.max(abs(a[23:27]-np.array([float(row[k]) for k in NAMES[23:27]])))<1.e-13
        population[row['key']]=a
    return population
def bench_confirm(a,sub):
    B=np.load(OUT/'design.npz')
    d=paired_cpu(a,B['draws'],B['ref'])
    m=summary(d[:,None])[0]
    return np.max(abs(m-np.array([float(sub[key]) for key in HEAD[:9]])))
def performance(key,a,P,ix,B,seed,pairs):
    results=raw_cpu(a,P)
    y=results[ix]/B[ix]
    r=y.min(1)
    gt=(r>1.05)
    x=summary(np.stack([r,y[:,0]])[:,None])[0]
    j=geometry(a)
    z=evaluate(a,detail=True)
    q0=evaluate(X0,detail=True)
    nominal=raw_cpu(a,np.array([list(BASE.values())]))[0]
    if seed==0:
        for idx,(task,mode,speed) in enumerate(TASKS):
            col=y[:,idx]
            pairs.append(dict(key=key,task=task,mode=mode,speed=speed,
                nominal_N=nominal[idx],joint_D=len(y),out=int((col==0.).sum()),higher=float((col>1.05).mean()),
                loss=float((col<.95).mean()),median=float(np.median(col)),worst_including_ties=int((col==r).sum())))
    return dict(key=key,seed=seed,draws=len(P),ref_ok=len(r),candidate_all=int(np.all(results>0.,axis=1).sum()),
        joint=int((r>0).sum()),above5=int(gt.sum()),**dict(zip(HEAD[:9],x)),
        greater_than_ref=float((r>1.+1.e-10).mean()),lose_more_than_1=float((r<.99).mean()),
        gain_and_pressure_sustained=float((gt&(r>=j['radius']**2)).mean()),
        conditional_median=float(np.median(r[r>0])),m5_static_N=nominal[0],m5_closing_N=nominal[1],
        pressure_MPa=nominal[0]/(108.692*j['radius']**2),crown=j['radius'],packing=z['pack'],lever=a[23],teeth=int(a[25]),
        reach=z['reach']/q0['reach'],speed=q0['close_s']/z['close_s'],m5_m=j['dist'],muscle=j['mu'],mass=z['mass'],
        yaw=z['yaw'],head_w=j['width'],head_h=j['d'],head_l=j['h'],neck_l=j['n'],neck_muscle=z['shape']['muscle_ratio'][1]),results
def main():
    start=time.perf_counter()
    pop=locked()
    t1=readtab(OUT/'selection.csv')
    errors=[bench_confirm(pop[r['key']],r) for r in t1]
    # At exact ties CPU and device can disagree on the strict 5% boundary; do not silently ignore changes.
    assert max(errors)<1.e-10,errors
    p,ix,ref=ensemble(SEEDS2,12)
    pairs=[];bybatch=[];rows=[];store={}
    for key,a in pop.items():
        row,y=performance(key,a,p,ix,ref,0,pairs)
        rows.append(row);store[key]=y
        print(key,row['above5'],row['ref_ok'],np.round([row[n] for n in ['p10','median','mean','gain','loss','invalid','gain_and_pressure_sustained','speed']],4),flush=True)
        for k,indices in zip(SEEDS2,np.split(np.arange(len(p)),4)):
            block,b=performance(key,a,p[indices],ix[indices],ref[indices],k,pairs)
            assert abs(b-y[indices]).max()<1.e-6
            bybatch.append(block)
    assert np.array_equal(store['Stan'],ref)
    out=OUT/'paired.npz'
    np.savez_compressed(out,parameters=p,reference_ok=ix,variables=list(BANDS),
       task_order=[f'{a}_{m}_{s}' for a,m,s in TASKS],**store)
    writej(OUT/'genomes.json',pop)
    table(OUT/'tasks.csv',pairs);table(OUT/'byseed.csv',bybatch);table(OUT/'holdout.csv',rows)
    conclusion=dict(heldout_draws=len(p),ref_ok=int(ix.sum()),designs=len(pop),n_evaluations=18*len(p)*len(pop),
          elapsed=time.perf_counter()-start,replication_error=float(max(errors)),seeds=SEEDS2,sources=sha(OUT/'selection.csv'))
    writej(OUT/'validation.json',conclusion);checkpoint('jaw_joint_holdout',**conclusion);print(conclusion)
if __name__=='__main__':main()