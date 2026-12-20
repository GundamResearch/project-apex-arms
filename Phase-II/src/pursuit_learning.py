"""CL3. Cost thresholds before neural and developmental charges."""
from pursuit_score import *
from scipy.stats import binom
from scipy.special import bdtr
KINDS=['preview','environment','sign','contact','last']
@lru_cache(maxsize=100)
def predict(T,b):
    j=np.arange(T);p=(1+b)/2
    wrong=binom.cdf((j-1)//2,j,p)+.5*(j%2==0)*binom.pmf(j//2,j,p)
    a=.5*b*(1-2*wrong)
    a[0]=0.
    np.testing.assert_array_less(np.maximum(0.,-np.diff(a)),1e-12)
    return a
def gain(d,f,T,b):
    a=predict(T,b)
    j=np.arange(T)
    g=a@binom.pmf(j[:,None],j[None,:],f)
    return dict(preview=d*.5,environment=d*.5*b,sign=d*a.mean(),contact=d*g.mean(),
                last=d*b*b*.5*(1-(1-f)**j).mean())
def direct(counts,T,b):
    # Independent Bellman calculation for iid geometry. Include a probe at every
    # safe contact, even if a diagnostic action there would be infeasible.
    zero,single,common,split=counts/counts.sum()
    H=(1+b)/2
    access=np.arange(2*T+1)-T
    if b==1.:p=np.sign(access)*.5+.5
    else:p=1./(1.+np.exp(-np.log(H/(1-H))*access))
    p=p*H+(1-p)*(1-H)
    g=np.maximum(p,1.-p)
    V=np.zeros_like(p)
    for _ in range(T):
        Q=p*np.roll(V,-1)+(1-p)*np.roll(V,1)
        y=np.maximum(V+1.,g+Q)
        V=zero*V+common*y+single*(Q+.5)+split*(g+Q)
    return V[T]/T-(common+.5*(single+split))
def raw(r):
    z,rec=open_sample('base',r)
    # hit matrix of the first library is embedded in the second
    out=[]
    for k,v in [('base',subset(z)),('dense',z)]:
        a=code4(v)
        out.append((k,np.bincount(a,minlength=4),rec['initial']/len(z)))
    return out
def build():
    inputs=[raw(j) for j in range(REPS)]
    errors=[];series=[];stats=[];local=[]
    for r,cases in enumerate(inputs):
        for k,v,eps in cases:
            d=v[-1]/v.sum();f=(v[-1]+v[1])/v.sum()
            source=dict(name=k,r=r,n=int(v.sum()),d=d,f=f,eps=eps)
            for T in (1,2,4,8,12,24,48,96):
                for b in (0.,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.):
                    y=gain(d,f,T,b)
                    errors.append(abs(y['contact']-direct(v,T,b)))
                    assert y['preview']>=y['environment']-1.e-12 and y['environment']>=y['sign']-1.e-12
                    assert y['sign']>=y['contact']-1.e-12 and y['contact']>=y['last']-1.e-12
                    if T==24 and b==.6:
                        local.append(dict(**source,**y))
                    series.append(dict(**source,T=T,b=b,**y))
    assert max(errors)<1.e-12
    runs=pd.DataFrame(local)
    x=runs[runs.name=='base'].sort_values('r').reset_index(drop=True)
    y=runs[runs.name=='dense'].sort_values('r').reset_index(drop=True)
    assert np.array_equal(x.r,y.r)
    effects=[]
    for k in KINDS:
        for name,data,e in [('base',x[k],x.eps),('dense',y[k],y.eps),('difference',y[k]-x[k],x.eps+y.eps)]:
            # Union bound for any uncertain start in the past or now, averaged over t.
            # Both the informed and the comparator outcomes can change.
            effects.append(estimate(name,k,data,15,25*e.mean()))
    for j in range(len(x)):
        old,new=x.iloc[j],y.iloc[j]
        func=lambda d,f:gain(d,f,24,.6)['contact']
        a,b=func(old.d,new.f),func(new.d,old.f)
        D=.5*(b-old.contact+new.contact-a)
        F=.5*(a-old.contact+new.contact-b)
        assert abs(D+F-(new.contact-old.contact))<1.e-15
        stats.append(dict(r=j,change=new.contact-old.contact,split=D,learning=F))
    print('recursion',max(errors),len(errors),flush=True)
    print(pd.DataFrame(effects).round(8).to_string(index=False))
    print(pd.DataFrame(stats).mean())
    dump(CL/'learning.csv',effects)
    dump(CL/'components.csv',stats)
    dump(CL/'opportunities.csv',series)
    put(CL/'learning_check.json',dict(bellman=len(errors),maxError=max(errors),formula='103d_learning.md'))
if __name__=='__main__':build()