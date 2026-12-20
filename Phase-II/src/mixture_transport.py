"""BL5. Sharp risk bounds with unknown maturity–mass dependence.

Two marginals are held fixed. Extra formula/curve choices remain independent.
Supply primal near-feasibility, a dual certificate, and an attainable law.
"""
from mixture_tail import *
from scipy.sparse import coo_matrix
from scipy.special import ndtr
from functools import lru_cache
D5=L/'dependence'
from exact_transport import integer_solve
def joint(p,down,up,keep=False):
    # Each term pays 1 if a uniform rank is below the lower or above the upper cutoff.
    # Integrate over independent shape choices. Never constrain the same shared
    # maturity–mass distribution differently on different curves.
    cuts=np.unique(np.r_[0.,down.ravel(),up.ravel(),1.])
    q=np.diff(cuts)
    assert np.all(q>0) and np.all(up>=down)
    c=((cuts[1:][None,:,None]<=down[:,None,:])|(cuts[:-1][None,:,None]>=up[:,None,:])).mean(2)
    ind=p@c@q
    exact=p@(down+1.-up).mean(1)
    assert abs(ind-exact)<1.e-13
    low,cl=integer_solve(c,p,cuts,1);high,ch=integer_solve(c,p,cuts,-1)
    out=dict(lo=low['value'],hi=high['value'],lo_primal=low['primal'],hi_primal=high['primal'],
        independent=ind,width=high['value']-low['value'],tolerance=max(low['gap'],high['gap']),marginal=max(low['error'],high['error']),
        adjustment=max(low['slack'],high['slack']),cols=len(q))
    if down.max()==0 and down.shape[1]==1:
        # Scalar Fréchet rank bound for U >= tau, U uniform, the law of tau known.
        t=up.ravel()
        low0=max(0.,max(np.sum(p[t<=a])-a for a in np.unique(t)))
        high0=1.-max(0.,max(a-np.sum(p[t<a]) for a in np.unique(t)))
        out['rank_check']=max(abs(low0-out['lo']),abs(high0-out['hi']))
        assert out['rank_check']<5.e-9
    cert=dict(p=p,q=q,cuts=cuts,c=c,up=up,down=down)
    for k,z in [('lo',cl),('hi',ch)]:cert.update({k+'_'+n:v for n,v in z.items()})
    return out,cert if keep else None
def trunc(m,v):
    z=(v-m.mu)/m.sd
    return np.clip((ndtr(z)-m.drop)/(1.-m.drop),0.,1.)
def bounds(m,t,types):
    down=[];up=[]
    for kind,j in types:
        logb=np.log10(t[:,j])
        if kind==0:
            c=trunc(m,10**((logb-.927)/.362))
            down.append(np.zeros_like(c));up.append(c)
        else:
            # f(M)=10^.872 * M^(-.020) below log10 M=2.6,
            #           or 10^(.872-2.6*.746) * M^.726 above.
            interior=(logb>.872-.020*2.6)
            lower=trunc(m,10**((logb-.872)/(-.020)))
            upper=trunc(m,10**((logb-.872+.746*2.6)/.726))
            down.append(np.where(interior,lower,0.))
            up.append(np.where(interior,upper,0.))
    return np.stack(down,1),np.stack(up,1)
@lru_cache(maxsize=64)
def levels(n,lower,scale,kind='floor'):
    out=[]
    for s in range(1,24):
        row=[]
        for mode in MODE[:4]:
            k=0 if kind=='floor' else 1
            def test(u):return infer_limits(scale*schedule(n,s,u,mode),lower)[k]-1.
            b=brentq(test,.001,1.e10,xtol=1.e-13)
            assert abs(test(b))<1.e-9
            row.append(b)
        out.append(row)
    return np.array(out)
def stresses():
    for n in [28,33,40]:
        for f,scale in [(.001,1.),(.001,.5),(.001,.25),(.0001,1.)]:
            yield n,f,scale
def cycles():
    for a in range(2):
        for k in range(4):
            yield AEN[a],MODE[k],[(a,k)]
        yield AEN[a],'mix',[(a,k) for k in range(4)]
    yield 'Both','mix',list(product(range(2),range(4)))
def ceiling(m,x,save=False):
    up=trunc(m,m.level(x).T)
    return joint(m.w,np.zeros_like(up),up,save)
def write_cert(f,cert):
    with f.with_suffix('.tmp').open('wb') as h:np.savez_compressed(h,**cert)
    f.with_suffix('.tmp').replace(f)
def summary():
    D5.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    items=[];tail=[];medians=[]
    for style in ['round','floor','ceil']:
        m=Mixed(style)
        for n,f,v in stresses():
            t=levels(n,f,v)
            small=levels(n,f,v,'cap')
            for kind,curve,types in cycles():
                down,up=bounds(m,t,types)
                keep=(style=='round' and curve=='mix' and v==1. and f==.001 and n==28)
                r,c=joint(m.w,down,up,keep)
                # Even under arbitrary dependence, the upper feasibility condition
                # can be lost only below the maximum mass cut, or on a small-mass side.
                # Take the union over maturity for each independently chosen schedule.
                low,high=bounds(m,small,types)
                rare=(high.max(0)-low.min(0)).mean()
                if keep:write_cert(D5/(kind+'.npz'),c)
                items.append(dict(style=style,n=n,floor=f,scale=v,model=kind,form=curve,cap_loss_upper=rare,**r))
        for v in [29.,31.,32.,33.,34.,m.quant(.5),35.,36.,37.,38.5,40.,42.,44.,45.,46.,50.]:
            r,c=ceiling(m,v,True)
            if style=='round' and v in (29.,38.5,45.):write_cert(D5/f'raw_{v}.npz',c)
            tail.append(dict(style=style,age=v,**r))
        # Outer enclosing age interval for any median, including flat CDFs.
        for side in ['lo','hi']:
            tol=2.e-9
            target=.5+(tol if side=='lo' else -tol)
            test=lambda level:ceiling(m,level)[0][side]
            a,b=29.,65.
            base,high=test(a),test(b)
            assert high<target
            hit=base>target
            if hit:
                for _ in range(17):
                    y=(a+b)*.5
                    if test(y)>target:a=y
                    else:b=y
            medians.append(dict(style=style,which=side,failure_at_29=base,clear=hit,
               edge_lo=a if hit else np.nan,edge_hi=b if hit else np.nan,lo_risk=test(a),hi_risk=test(b)))
    for k,data in [('risk',items),('tail',tail),('median',medians)]:
        pd.DataFrame(data).to_csv(D5/(k+'.csv'),index=False)
    df=pd.DataFrame(items)
    check=dict(gap=float(df.tolerance.max()),residual=float(df.marginal.max()),rank_check=float(df.rank_check.max()),
       rare_upper=float(df.cap_loss_upper.max()),size=len(items),verification=int(df.rank_check.notna().sum()),seconds=perf_counter()-start)
    put(D5/'summary.json',check)
    print(df.query("n==28 & floor==.001 & scale==1 & style=='round'")[['model','form','lo','independent','hi','cap_loss_upper','tolerance']].round(10).to_string(index=False))
    print(pd.DataFrame(medians).round(10).to_string(index=False))
    print(check)
if __name__=='__main__':summary()
