"""Continuous-phenotype solver audit. Reference energy and anatomy evaluated from scratch."""
from individual import *
from finite import getpaths
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import time
R=OUT/'individual_audit'
def error(y,q):
    r=abs(y/q-1)
    return dict(max_rel=float(np.max(r)),p99=float(np.quantile(r,.99)),rms=float(np.mean(r*r)**.5),med=float(np.median(r)))
def interpolation():
    records=[]
    for scale in [(25,13,13),(33,17,17),(49,25,25),(65,33,33)]:
        for food in [Food(),Food(11,1.)]:
            m=Individuals(BASELINE,food,scale)
            rng=np.random.default_rng(995026)
            for region in ['global','ancestral','lineages']:
                if region=='global':
                    batch=rng.uniform(*m.bounds.T,size=(8192,3))
                elif region=='ancestral':batch=m.initial(1000,6624,n=8192).bodies
                else:
                    s=m.initial(100,77481)
                    x,y,z=getpaths(m.m,.735)
                    seq=np.concatenate((x,z))
                    a=m.travel(s,seq,np.arange(len(seq)+1),100,1805,MODELS['assorted'],True)
                    b=a.trace['traits'];batch=b[rng.integers(0,len(b),size=8192)]
                k=m.evaluate(batch)
                k2=m.evaluate(batch,'scipy')
                k3=m.evaluate(batch,'exact')
                cpu_e=float(abs(k/k2-1).max())
                assert cpu_e<5.e-10
                def eval_fixed(y):
                    b=(m.m.basal[:,None]*m.m.src).ravel()
                    t=b.size
                    meal=y[:,t:2*t]@b
                    ratio=(meal/y[:,2*t])/(1.0+1.*m.w.interference+meal/y[:,2*t+1])
                    return m.w.survival+(1-m.w.survival)*ratio**m.w.selection
                q=m.m.G*m.m.n
                for metric,p,x in [('raw',k[:,:2*q],k3[:,:2*q]),('fitness',eval_fixed(k),eval_fixed(k3)),('demand',k[:,2*q],k3[:,2*q]),('bite',k[:,2*q+2],k3[:,2*q+2]),('turn',k[:,2*q+3],k3[:,2*q+3])]:
                    records.append(dict(nx=scale[0],nh=scale[1],region=region,bins=food.bins,trait=metric,n=len(batch),engine_diff=cpu_e,**error(p,x)))
            del m
    return pd.DataFrame(records)
def individual_check(n=3000):
    # Repeated one-step reproduction with all parents unique and away from boundaries.
    rows=[]
    for food in [Food(),Food(11,1.)]:
        w=replace(BASELINE,selection=.95)
        v=Individuals(w,food)
        state=v.initial(100,9731)
        mat=v.evaluate(state.bodies,'scipy')
        seq=np.stack([v.m.K(-1.)])
        for index,(key,r) in enumerate(MODELS.items()):
            weights,prey=expected(w,state,mat,(100,v.m),seq[0],r.overlap)
            expected_n=weights.sum()+(len(weights)*w.survival if r.overlap else 0.)
            var_n=weights.sum()+(len(weights)*w.survival*(1-w.survival) if r.overlap else 0.)
            pm=weights/weights.sum()
            mean=pm@state.bodies
            if r.overlap:mean=(weights@state.bodies+w.survival*state.bodies.sum(0))/expected_n
            ncount=[];pairs=[];totals=[];max_e=0.;surv=[]
            A=state.bodies
            maxerr=0.
            for j in range(n):
                a=v.travel(state,seq,[0,1],100,make_seed(98991,index,j),r,True)
                tr=a.trace;n0=len(A)
                b=tr['parents'][n0:]
                assert len(b)==len(a.end.bodies)
                child=b[:,2]!=-2
                if r.kind!='clone':
                    z=b[child,:2]
                    pairs.append(np.stack([A[z[:,0],0],A[z[:,1],0]],axis=1))
                maxerr=max(maxerr,float(abs(a.first_weights-weights).max()),float(abs(a.end.R-prey).max()))
                ncount.append(len(b));totals.append((a.end.bodies-mean).sum(0))
                surv.append(np.sum(~child))
            z_n=(np.mean(ncount)-expected_n)/np.sqrt(var_n/n)
            z_trait=np.mean(totals,axis=0)/np.maximum(1e-12,np.std(totals,axis=0,ddof=1)/np.sqrt(n))
            if pairs:
                p=np.concatenate(pairs)
                corr=np.corrcoef(p.T)[0,1]
                dev=np.max(np.abs(p.mean(0)-pm@A[:,0]))
                if r.rho>.5:assert .78<corr<1.
                else:assert abs(corr)<.04
            else:corr=1.;dev=0.
            assert maxerr<1.e-12 and abs(z_n)<6 and abs(z_trait).max()<6
            rows.append(dict(model=key,bins=food.bins,draws=n,parent_mass_corr=corr,parent_mean_error=dev,
                z_count=z_n,variance_ratio=np.var(ncount,ddof=1)/var_n,z_x=z_trait[0],z_h=z_trait[1],z_z=z_trait[2],
                survival_observed=np.mean(surv)/len(A),first_step_error=maxerr))
    return pd.DataFrame(rows)
def preref():
    # Recreate the 64-path pilot used in selecting Test D.
    v=Individuals()
    seq=getpaths(v.m,.735,h=160)
    def run(job):
        k,idx=job
        r=MODELS[k]
        seed=lambda i:make_seed(123579,idx,i)
        a=v.initial(100,seed(0))
        p=v.travel(a,seq[0],[100],100,seed(1),r)
        out=dict(rule=k,preN=len(p.end.bodies))
        for j,t in enumerate(['early','late']):
            c=v.travel(p.end,seq[j+1],[70,140,300],100,seed(j+2),r)
            out.update({t+'N':len(c.end.bodies),t+'surv':c.extinct<0,t+'min':c.min_N,t+'x':c.obs[-1,1],t+'mid':c.obs[0,1]})
        out['gap']=out['latex']-out['earlyx']
        return out
    with ThreadPoolExecutor(8) as pool:
        f=pd.DataFrame(list(pool.map(run,[(k,j) for k in MODELS for j in range(64)])))
    (OUT/'census').mkdir(exist_ok=True,parents=True)
    f.to_csv(OUT/'census'/'continuous_pilot.csv',index=False)
    return f
if __name__=='__main__':
    R.mkdir(exist_ok=True,parents=True)
    z=interpolation()
    z.to_csv(R/'interpolation.csv',index=False)
    print(z.query("trait=='fitness' and bins==2")[['nx','region','med','p99','max_rel']].round(6).to_string(index=False),flush=True)
    a=individual_check()
    a.to_csv(R/'mating.csv',index=False)
    print(a.agg({'first_step_error':'max','parent_mean_error':'max'}))
    preref()
