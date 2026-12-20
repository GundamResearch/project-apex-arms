"""Separate changes in expected numbers, order-dependent extinction and evolution.
The Poisson example is an elementary null. It is not a claim of novelty.
"""
from io_apex import *
from population import *
from individual import *
from turnover import schedule
from scipy.stats import binomtest
import numpy as np,pandas as pd
import sys,time
from concurrent.futures import ProcessPoolExecutor
R=OUT/'nulls'
def survival_dynamic(sequence,n0):
    # u is per-founder survival to horizon. Evaluate the composed pgfs backwards.
    prob=1.
    for fertility in sequence[::-1]:prob=-np.expm1(-fertility*prob)
    risk=np.exp(n0*np.log1p(-prob)) if prob<1 else 0.
    return 1.-risk
def pgf_controls():
    rows=[]
    for k,x in enumerate([.86,.92,.96,.98,.99,1.]):
        for h in (0,160):
            for N in [10,60,300]:
                length=70
                for early,b in enumerate([x,1/x]):
                    p=np.repeat([b,1./b,1.],[length,length,h])
                    theory=survival_dynamic(p,N)
                    mean=np.prod(p)*N
                    rows.append(dict(first_better=early,small=x,generations=len(p),follow=h,initial=N,mean=mean,survival=theory,coeff=float(b)))
    df=pd.DataFrame(rows)
    np.testing.assert_allclose(df.initial,df['mean'],rtol=1e-12)
    # Independent stochastic comparison on a moderately perturbed pair.
    checks=[]
    for i,b in enumerate([.96,1/.96]):
        rng=np.random.default_rng(454408+i)
        p=np.repeat([b,1/b,1.],[70,70,160])
        z=np.full(200000,60)
        for rate in p:z=rng.poisson(rate*z)
        print(i,np.mean(z),np.mean(z>0),survival_dynamic(p,60),flush=True)
        prob=survival_dynamic(p,60)
        checks.append(dict(early_high=i,forecast=prob,observed=float((z>0).mean()),mean=float(np.mean(z)),n=len(z),z_survival=((z>0).mean()-prob)/np.sqrt(prob*(1-prob)/len(z)),z_size=(np.mean(z)-60)*np.sqrt(len(z))/np.std(z)))
    return df,pd.DataFrame(checks)
def fixed_values(m,x,h,z):
    body=np.array([[x,h,z]],float)
    k=reference_values(m.w,m.food,body,m.d)[0]
    q=m.n*m.G
    return k[:q],k[q:2*q],k[2*q],k[2*q+1]
def static_sim(m,seq,initial_N,initial_R,tables,kappa,seed):
    rng=np.random.default_rng(seed)
    A,E,cost,cap=tables
    n=initial_N.copy();v=initial_R.copy()
    w=m.w;g=m.G;d=m.n
    alive=[]
    for K in seq:
        qty=n/kappa
        capterm=1.+(v@E)/cap+w.interference*qty
        haz=np.outer(qty/capterm,A)
        accessible=v*safe_ratio(haz)
        intake=(accessible@E)/(cost*capterm)
        fitness=w.survival+(1-w.survival)*intake**w.selection
        n=rng.poisson(n*fitness)
        u=(v*np.exp(-haz)).reshape(len(n),g,d)
        z=m.growth[None,:,:]*u/(1.+m.k*u.sum(-1)/K)[:,:,None]
        v=((1.-w.immigration)*z@m.T[3]+w.immigration*K[None,:,None]*m.src).reshape(len(n),-1)
        alive.append((np.mean(n>0),n.mean()))
    return n,v,np.array(alive)
@lru_cache(maxsize=2)
def make_model(style):
    return Individuals(food=Food() if style=='ends' else Food(11,1.))
def fixed_job(args):
    i,style,x,h,z,rep=args
    s=make_model(style)
    m=s.m
    seq=schedule(s)
    p=np.full(rep,60)
    rr=np.tile(m.initial().R.ravel(),(rep,1))
    t=fixed_values(m,x,h,z)
    a,b,base=static_sim(m,seq[0],p,rr,t,100,make_seed(648374,i,0))
    arms=[];flags=[]
    for j,q in enumerate(seq[1:]):
        c,d,u=static_sim(m,q,a,b,t,100,make_seed(648374,i,j+1))
        flags.append((c>0).astype(float))
        arms.append(np.concatenate((base,u)))
    delta=flags[0]-flags[1]
    return (dict(spectrum=style,body_x=x,h=h,z=z,n=rep,fork=base[-1,0],early=float(np.mean(flags[0])),late=float(np.mean(flags[1])),
        gap=delta.mean(),se=delta.std(ddof=1)/np.sqrt(rep),expected_kg=M0*np.exp(x),cycles=rep*(100+2*300)),np.stack(arms))
def exact_suite():
    R.mkdir(exist_ok=True,parents=True)
    plan=[]
    for k in ['ends','log']:
        for x in [-1.5,-1.25,-1.,-.85,-.75,-.6,-.50,-.35,-.25,-.1,0.,.10,.20,.35,.5]:
            plan.append((len(plan),k,x,0.,0.,8192 if x==0 else 1024))
        for h,z in [(-.1,0),(.1,0.),(0.,-.10),(0.,.10),(-.1,-.05),(.1,.05)]:plan.append((len(plan),k,0.,h,z,1024))
    jobs=int(os.environ.get('APEX_JOBS',10))
    with ProcessPoolExecutor(jobs) as pool:
        pairs=list(pool.map(fixed_job,plan))
    rows,values=zip(*pairs)
    df=pd.DataFrame(rows)
    df.to_csv(R/'fixed.csv',index=False)
    np.savez_compressed(R/'fixed_trajectories.npz',time=np.arange(1,401),observables=['surviving','mean_N'],data=np.stack(values))
    print(df[(df.body_x==0.)&(df.h==0.)&(df.z==0.)].round(4).to_string(index=False),flush=True)
    a,b=pgf_controls()
    a.to_csv(R/'branching.csv',index=False);b.to_csv(R/'verification.csv',index=False)
    assert max(b.z_survival.abs().max(),b.z_size.abs().max())<6.
if __name__=='__main__':exact_suite()
