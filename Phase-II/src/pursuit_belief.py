"""CL4. Hidden encounter states, fixed control policies and capitalizing on information."""
from pursuit_cue import *
from pursuit_score import estimate,code4
from pursuit_learning import gain
from scipy.stats import binom
from scipy.special import expit
import pandas as pd
NATURAL=['blind','preview','environment','sign']
RUNS=['active','myopic']
T=24;B=.6
def observation(z,b=B):
    high=.5+.5*b
    return np.ascontiguousarray(np.stack([p*z[...,0]+(1-p)*z[...,1] for p in (1-high,high)],-3),dtype='d')
def deterministic(z):
    u=z.argmax(-1)
    return np.arange(z.shape[-2]),u
def direct_value(train,test,n=T,b=B):
    # test: (panels,bins,choices,sides)
    o=observation(train,b)
    w=observation(test,b)
    i,g=deterministic(train.mean(-1))
    blind=test[:,i,g,:].mean((1,2))
    j,h=deterministic(train.transpose(2,0,1))
    d=np.arange(2)[:,None]
    preview=test[:,j,h,d].mean((1,2))
    j,h=deterministic(o)
    environment=w[:,d,j,h].mean((1,2))
    sign=np.zeros_like(blind)
    for t in range(n):
        # Given j positive signs, odds on the two environments from the prior.
        p=np.array([.5-.5*b,.5+.5*b])
        z=binom.pmf(np.arange(t+1)[:,None],t,p)
        prob=z/z.sum(-1,keepdims=True)
        i,g=deterministic(np.einsum('rs,sna->rna',prob,o))
        scores=w[:,:,i,g].mean(-1)
        sign+=np.einsum('her,re->h',scores,z)*(.5/n)
    return dict(blind=blind,preview=preview,environment=environment,sign=sign)
def solver(o,n=T,K=512):
    # o: Pr(contact | environment, bit pattern, act).
    assert K%2==0
    g=np.arange(K+1,dtype='d')/K
    p=g[:,None,None]*o[1]
    marginal=p+(1-g)[:,None,None]*o[0]
    # avoid cancellation for tiny nonzero failure probability
    u=g[:,None,None]*(1.-o[1])
    w=u+(1.-g)[:,None,None]*(1.-o[0])
    post=np.stack([np.divide(a,z,out=np.broadcast_to(g[:,None,None],a.shape).copy(),where=z>0.) for a,z in [(u,w),(p,marginal)]],-1)
    np.testing.assert_allclose(post[...,0]*(1-marginal)+post[...,1]*marginal,g[:,None,None]+np.zeros_like(p),atol=2.e-15)
    y=np.clip(post*K,0,K)
    lo=np.minimum(y.astype('i4'),K-1)
    lam=y-lo
    v=np.zeros(K+1)
    selected=[];myopic=np.argmax(marginal>=marginal.max(2,keepdims=True)-1.e-13,axis=2).astype('i4')
    for t in range(n):
        nxt=v[lo]*(1-lam)+v[lo+1]*lam
        a=nxt[...,0]+marginal*(1.+nxt[...,1]-nxt[...,0])
        mx=a.max(2)
        choice=np.argmax(a>=mx[...,None]-1.e-13,axis=2)
        selected.append(choice)
        v=mx.mean(1)
        assert np.diff(v,2).min(initial=0)>-1.e-11
    fm=marginal[K//2]
    foregone=fm.max(-1)-fm[np.arange(len(fm)),selected[-1][K//2]]
    policies=dict(active=np.asarray(selected,dtype='i4'),myopic=np.repeat(myopic[None],n,axis=0))
    return policies,lo,lam,dict(upper=v[K//2]/n,sacrifice=foregone.mean(),fraction=(foregone>1.e-12).mean())
@lru_cache(maxsize=1)
def operator():
    code='\n'.join((ROOT/'src'/k).read_text() for k in ['types.h','belief.h'])
    f=cpu(code).evaluate_controller
    f.restype=None
    return f
def evaluate_sequence(actions,lo,lam,probes):
    h,g,n=actions.shape
    m=probes.shape[-1]
    assert lo.shape==(g,n,m,2) and probes.shape[-2]==n and lam.shape==lo.shape
    assert actions.min()>=0 and actions.max()<m and lo.min()>=0 and lo.max()<g-1
    assert lam.min()>=0. and lam.max()<=1.
    assert lam.dtype==probes.dtype==np.float64 and lo.dtype==actions.dtype==np.int32
    probes=np.ascontiguousarray(probes).reshape(-1,n,m)
    batch=len(probes);work=np.zeros((batch,2,g));out=np.empty(batch)
    operator()(batch,n,m,g,h,ptr(actions),ptr(lo),ptr(lam),ptr(probes),ptr(work),ptr(out))
    return out.reshape(-1,2).mean(1)
def evaluate_numpy(actions,lo,lam,probes):
    h,g,n=actions.shape
    v=np.zeros((len(probes),g))
    s=np.arange(g)[:,None];i=np.arange(n)[None,:]
    for policy in actions:
        p=probes[:,i,policy]
        j=lo[s,i,policy];r=lam[s,i,policy]
        z=np.arange(len(v))[:,None,None,None]
        u=v[z,j]*(1-r)+v[z,j+1]*r
        v=(u[...,0]*(1-p)+(1+u[...,1])*p).mean(2)
    return v[:,g//2].reshape(-1,2).mean(1)/h
def inspect(train,test,H=T,b=B,K=512,audit=False):
    # First row test = training. Second row = pooled assessment. Other rows are fresh replicates.
    u=direct_value(train,test,H,b)
    obs=observation(test,b)
    fits,lo,r,q=solver(obs[0],H,K)
    err=0.
    for key in RUNS:
        u[key]=evaluate_sequence(fits[key],lo,r,obs)
        if audit:
            chk=evaluate_numpy(fits[key],lo,r,obs[:3].reshape(-1,*obs.shape[2:]))
            err=max(err,np.max(abs(chk-u[key][:3])))
    assert err<1.e-12
    q['gap']=q['upper']-u['active'][0]
    q.update(error=float(err))
    assert q['gap']>=-1.e-12 and q['upper']<=u['sign'][0]+1.e-11
    assert u['myopic'][0]<=q['upper']+1.e-12 and u['blind'][0]<=q['upper']+1.e-12
    return u,q,fits['active'][-1,K//2],fits['myopic'][-1,K//2]
def split_counts(x,level):
    return x.reshape(*x.shape[:-3],2**level,64//2**level,10,2).mean(-3)
def load_panels(k,opposite=False):
    train,n,guards=train4(k)
    info=[];eps=[];unresolved=0;ref=[]
    if opposite:
        for j in range(REPS):
            q=get(blob(k,j).with_suffix('.json'))
            u=fresh(j,False);marked=[]
            for v in q['witnesses']:
                if v['row']>=len(u):continue
                a=v['arm']
                if k=='base':
                    if a//2 not in [*range(5),*range(len(BEARINGS),len(BEARINGS)+5)]:continue
                    if a>=len(BEARINGS)*2:a=a-len(BEARINGS)*2+10
                marked.append((v['row'],a,v['answer']))
            if marked:
                diff=np.zeros((len(u),20))
                for i,a,b in marked:diff[i,a]+=1-2*(b==1)
                train+=counts(u,diff.reshape(-1,10,2),True)
    for r in range(REPS):
        hit,c,a=load_test(k,r)
        info.append(c*64./a['rows'])
        e=len({q['row'] for q in a['issues']})/a['rows']
        eps.append(e)
        unresolved+=sum(q['answer']==-1 for q in a['issues'])
        d=code4(hit)
        base=gain((d==3).mean(),((d==3)|(d==1)).mean(),T,B)
        ref.append(dict(key=k,r=r,blind=(np.minimum(d,2)*.5).mean()-base['preview'],**base))
    t=train*64./n
    proc=np.stack([t,np.mean(info,0),*info])
    return t,proc,ref,guards,np.mean(eps),unresolved
def run_case(k,K=512,opposite=False,levels=LEVEL,audit=False):
    t,group,ref,guards,eps,unresolved=load_panels(k,opposite)
    out=[];tests=[];actions0=[];summaries=[]
    for level in levels:
        n=2**level
        time=perf_counter()
        fit=split_counts(t,level);test=split_counts(group,level)
        scores,info,act,myp=inspect(fit,test,K=K,audit=audit)
        for i,(a,m) in enumerate(zip(act,myp)):
            actions0.append(dict(key=k,bits=level,context=i,active=a,myopic=m))
        params=dict(key=k,bits=level,K=K,reverse=opposite)
        r={**params,**info,'guard_cases':guards,'test_eps':eps,'unresolved':unresolved}
        for name,s in scores.items():
            r['fitted_'+name]=s[0];r['pooled_'+name]=s[1]
        summaries.append(r)
        for name in [*NATURAL[1:],*RUNS,'exploration']:
            a,b=('active','myopic') if name=='exploration' else (name,'blind')
            x=scores[a]-scores[b]
            tests.append(dict(**params,**estimate(k,name,x[2:],90,25*eps),fit=x[0],pooled=x[1]))
        for j in range(REPS):out.append(dict(**params,r=j,**{m:v[j+2] for m,v in scores.items()}))
        print(k,level,K,opposite,round(info['fraction'],4),info['gap'],round(perf_counter()-time,3),flush=True)
    return dict(samples=out,contrasts=tests,first=actions0,diagnostics=summaries,full=ref)
def calculate():
    scores={}
    for key in JOBS:
        z=run_case(key,512,audit=True)
        for name,data in z.items():scores.setdefault(name,[]).extend(data)
        for K,flip in [(128,False),(1024,False),(512,True)]:
            if flip and z['diagnostics'][0]['guard_cases']==0:continue
            q=run_case(key,K,flip)
            for name in ['contrasts','diagnostics']:scores.setdefault('check_'+name,[]).extend(q[name])
        for name,results in scores.items():dump(HOLD/(name+'.csv'),results)
if __name__=='__main__':calculate()