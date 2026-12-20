"""Matched Sobol sensitivity experiment. No posterior, prior or sampling distribution is inferred.
The same input draw is used on both sides of every comparison.
"""
from dynamics import *
from scipy.stats import qmc
from scipy.stats import rankdata
UQ=RES/'uncertainty'
SEED=5832183
POWER=14
EXAMPLES=['FE2-0399258','OE2-0281409','FE2-0931189','OE2-0149522','FE3-0815094','OE2-0208046','FR2-0586469','OR2-0253397']
RANGES={'mass':(.90,1.15),'power':(.75,1.25),'tissue':(.8,1.2),'stress':(.82,1.24),
        'allow':(.80,1.20),'mu':(.60,1.4),'gape':(.78,1.34),'contact':(.80,1.25),
        'work_share':(0.,1.),'hip':(.8,1.2),'distal':(.8,1.2),'adductor':(.78,1.22),
        'skull':(.75,1.25),'tooth':(.75,1.25),'neck':(.72,1.28),'reaction':(.5,2.),'static_part':(.30,.62)}
def refined(c,intervals=512):
    """Resolve the near-stop endpoint via v = 4(1-u^3). Integrate positive du on [0,1]."""
    aa,bb=dynamics_at(4.,c)
    t=0.;d=0.
    for i in range(intervals):
        u=(i+.5)/intervals;v=4*(1.-u**3);dv=12*u*u/intervals
        a,b=dynamics_at(v,c)
        t=t+dv/np.maximum(a,1.e-12)
        d=d+v*dv/np.maximum(b,1.e-12)
    t=np.where(aa>0.,t,1.e6);d=np.where(bb>0.,d,1.e6)
    Y=np.stack([c['bite'],t,d,c['turn'],c['lat'],c['margin'],c['cost'],c['reach'],c['foot']])
    return Y,(t<1.e6)&(d<1.e6)&(c['lat']>0.)&(c['margin']>=1.)&(c['strain']<=.36)&(c['bite']>0.)
def main():
    UQ.mkdir(exist_ok=True);t=time.perf_counter()
    A,names=ids();indices=[int(np.flatnonzero(names==k)[0]) for k in ['Stan']+EXAMPLES]
    C=np.load(RES/'transfer.npz')['cost'][indices].T
    Pk=dict(np.load(RES/'holdout/loads.npz'))
    lo,hi=np.array(list(RANGES.values())).T
    draws=lo+(hi-lo)*qmc.Sobol(len(lo),scramble=True,seed=SEED).random_base2(POWER)
    n=len(draws)
    # Each candidate uses precisely the same input samples as the reference.
    un={k:v for k,v in zip(RANGES,draws.T)}
    design=np.broadcast_to(A[:,indices][:,:,None],(N,len(indices),n))
    writej(UQ/'design.json',dict(names=names[indices],indices=indices,ranges=RANGES,sobol_power=POWER,scrambled=True,seed=SEED,draws_per_pair=n,
            within_animal='shared multipliers only',extra_differential='adversarial loss 2% or 5% of each relative benefit'))
    np.savez_compressed(UQ/'draws.npz',values=draws,terms=np.array(list(RANGES)))
    metric=[];results=[];drivers=[];arrays={};err=[];w=0
    combined=np.ones((len(indices)-1,n),bool);okpairs=combined.copy()
    with Meter('uncertainty',.25) as m:
        for key in ['published_train','local_train','published_late','local_late']:
            m.stage=key
            peaks=Pk[key][indices].max(1)
            YY=[];OK=[];head=[]
            for j,i in enumerate(indices):
                X=design[:,j];q=evaluate(X,detail=True)
                c=constants(X,q,peaks[j],C[:,j,None],unc=un)
                Y,ok=refined(c,1024)
                YY.append(Y);OK.append(ok);head.append(np.stack([c['neck_limit'],c['head_limit'],c['bite']]))
                w+=len(ok)
                if j in [0,1,3]:
                    check={k:v[:128] if np.ndim(v) else v for k,v in c.items()}
                    y2,ok2=refined(check,4096);mask=ok2&ok[:128]
                    err.append(float(abs(y2[:,mask]/Y[:,:128][:,mask]-1).max()))
                if j==0:continue
                z=ratios(Y,YY[0])
                common=OK[0]&ok
                assert common.any()
                f=z.min(0);h=z.max(0)
                strict=common&(f>=1.)&(h>=1.05)
                combined[j-1]&=strict;okpairs[j-1]&=common
                short=common&(f>=.95)&(h>=1.05)
                sens=np.corrcoef(rankdata(np.c_[draws[common],f[common]],axis=0),rowvar=False)[:-1,-1]
                order=np.argsort(-np.nan_to_num(abs(sens)))
                drivers.extend(dict(frame=key,name=names[i],parameter=list(RANGES)[u],rank_r=sens[u],rank=at+1) for at,u in enumerate(order))
                results.append(dict(frame=key,name=names[i],trials=n,stan_valid=int(OK[0].sum()),candidate_valid=int(ok.sum()),paired_valid=int(common.sum()),
                     candidate_only=int((ok&~OK[0]).sum()),reference_only=int((~ok&OK[0]).sum()),strict=int(strict.sum()),within5=int(short.sum()),
                     strict_given_pair=strict.sum()/common.sum(),any_strict_share=strict.mean(),relaxed_given_pair=short.sum()/common.sum(),
                     survive2=int((common&(f*.98>=1.)&(h*.98>=1.05)).sum()),survive5=int((common&(f*.95>=1.)&(h*.95>=1.05)).sum()),
                     minratio_05=np.percentile(f[common],5),minratio_med=np.median(f[common]),minratio_95=np.percentile(f[common],95),
                     sensitivity=list(RANGES)[order[0]],driver_r=sens[order[0]]))
                for k,name in enumerate(METRICS):
                    vals=z[k,common]
                    metric.append(dict(frame=key,name=names[i],metric=name,p05=np.percentile(vals,5),median=np.median(vals),p95=np.percentile(vals,95),improves=(vals>=1).mean()))
            arrays[key+'_metrics']=np.stack(YY);arrays[key+'_valid']=np.stack(OK);arrays[key+'_head']=np.stack(head)
            print(key,'valid Stan',OK[0].sum(),'paired strict',np.round([r['strict_given_pair'] for r in results[-8:]],3),flush=True)
            table(UQ/'comparison.csv',results);table(UQ/'metrics.csv',metric);table(UQ/'rank.csv',drivers)
        combos=[]
        for i,tag in enumerate(EXAMPLES):
            combos.append(dict(name=tag,total=n,all_four_pairs=int(okpairs[i].sum()),all_four_strict=int(combined[i].sum()),
                   fraction_on_joint_valid=combined[i].sum()/max(1,okpairs[i].sum())))
        table(UQ/'joint.csv',combos)
        np.savez_compressed(UQ/'evaluations.npz',names=names[indices],**arrays)
        assert max(err)<.0003,max(err)
        report=dict(records=w,subjects=len(indices),pairs=len(indices)-1,conditions=4,trials=n,inputs=len(RANGES),max_rel_error_sample_1024_vs_4096=max(err),
                    checks=len(err)*128,wall_s=time.perf_counter()-t)
        writej(UQ/'report.json',report);print(report);checkpoint('uncertainty',**report)
if __name__=='__main__':main()
