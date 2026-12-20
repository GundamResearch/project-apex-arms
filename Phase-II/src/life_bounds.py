"""BL2. Sharp age constraints with an arbitrary non-increasing survival profile.
Nothing in this file requires that the actual life table be stationary.
"""
from feasibility import *
from scipy.optimize import linprog
from functools import lru_cache
K=.001
def age_extrema(b,f=.001,target=1.):
    b=np.asarray(b)
    low,high=infer_limits(b,f)
    if not low<=target<=high:return None,None
    middle=b[1:-1];d=len(b)
    top=np.r_[1.,np.full(d-2,(target-b[0]-b[-1]*f)/sum(middle)) if sum(middle) else np.full(d-2,f),f]
    bottom=np.full(d,float(f));bottom[0]=1.
    residue=target-low
    for j,w in enumerate(middle,1):
        extra=min(1-f,residue/w if w>0 else 1-f)
        bottom[j]+=extra
        residue=max(0.,residue-extra*w)
    for l in [bottom,top]:
        assert np.max(np.diff(l))<1.e-11 and abs(l@b-target)<5.e-11
    return bottom,top
def lp_check(b,f=.001,target=1.,age=None):
    # Maximize or minimize the weighted age over all monotone life tables.
    n=len(b);c=np.arange(n) if age is None else np.asarray(age)
    mat=np.diff(np.eye(n),axis=0)
    answers=[]
    for sign in [1,-1]:
        r=linprog(sign*b*c,A_ub=mat,b_ub=np.zeros(n-1),A_eq=b[None,:],b_eq=[target],
          bounds=[(1.,1.)]+[(f,1.)]*(n-2)+[(f,f)],method='highs')
        if r.status==2:return None
        if not r.success:raise ArithmeticError(r.message)
        answers.append(float(sign*r.fun/target))
    return np.array(answers)
def growth(last=28,mass=7090.):
    return 5.+mass/(1.+np.exp(-.55*(np.arange(last+1)-16.2)))
def size(m,g,intercept=2.991,years=2.4e6):
    # mass input in kg, power law in grams. Output PER square km throughout the specified geological interval.
    return 10.**intercept*(1000.*m)**(-.75)*years/g
def sheet(l,b,s):
    if l is None:return (np.nan,)*3
    g=(b*l)@np.arange(len(l))/(b@l)
    kg=l[s:]@growth(len(l)-1)[s:]/l[s:].sum()
    return g,kg,size(kg,g)
def quantify(r,stop,price):
    b,src=unpack(r,True)
    b*=price
    low,high=infer_limits(b,stop)
    ell_min,ell_max=age_extrema(b,stop)
    stable=solve(b,stop)
    root=np.isfinite(stable)
    lam=surv(stable,r.end,stop) if root else None
    # Includes exact endpoint cases that require limiting rather than finite lambda.
    if low<1.<high:assert root and ell_min is not None
    lp=lp_check(b,stop)
    err=np.nan
    m_err=np.nan
    g0,m0,n0=sheet(ell_min,b,r.sm);g1,m1,n1=sheet(ell_max,b,r.sm)
    g,m,n=sheet(lam,b,r.sm)
    if ell_min is None:
        assert lp is None
    else:
        err=abs(lp-np.array([g0,g1])).max()
        assert err<2.e-8
        assert g0>=r.sm-1.e-10 and g1<=r.end+1.e-10
        if root:assert g0-1.e-9<=g<=g1+1.e-9
        if r.form=='step':
            mm=lp_check(b,stop,age=growth(r.end))
            m_err=abs(mm-np.array([m0,m1])).max()
            assert m_err<5.e-7
            if root:assert m0-1.e-7<=m<=m1+1.e-7 and n1-1.e-7<=n<=n0+1.e-7
    if r.model=='extant':m0=m1=n0=n1=m=n=np.nan # LP uses a mathematical monotone benchmark, not an extant taxon job.
    return dict(id=r.id,scenario=r.type,form=r.form,sm=r.sm,floor=stop,q=price,hard_low=low,hard_high=high,root=root,
         finite_lambda=stable,monotone=ell_min is not None,lp_error_g=err,lp_error_M=m_err,
         g_min=g0,g_max=g1,g_fit=g,eco_mass=m,abundance_per_km2=n,
         m_min=m0 if r.form=='step' else np.nan,m_max=m1 if r.form=='step' else np.nan,
         n_min=n1 if r.form=='step' else np.nan,n_max=n0 if r.form=='step' else np.nan,
         max_terminal=1./b.sum(),q_lo=price/high,q_hi=price/low if low else np.inf)
def controls(r):
    b,ell=unpack(r,True)
    if r.model=='MTR':b,ell=unpack(r)
    v=indicators(ell,b,r.sm)
    eps=.0005 if r.table==3 else .005
    # Exact lower bound allowing all printed gross totals to have been rounded up.
    print_min=(r.gross-eps)*.001
    sigma=solve(b) if r.model!='MTR' else np.nan
    candidates=surv(sigma,r.end) if np.isfinite(sigma) else None
    s,m,n=sheet(candidates,b,r.sm) if r.model!='MTR' else sheet(ell,b,r.sm)
    g,ms,ns=sheet(ell,b,r.sm)
    if r.model=='extant':m=n=ms=ns=np.nan
    return dict(id=r.id,gross_unrounded=b.sum(),gross_anomaly=b.sum()-r.gross,
       floor_critical_print=1./r.gross,lower_after_rounding=print_min,
       impossible_even_rounded=print_min>1.,input_impossible=infer_limits(b)[0]>1.,
       recomputed_R=v['R'],unscaled_moment=v['moment'],printed_g=r.g,
       support_error=max(0.,r.sm-r.g,r.g-r.end),replay_minus_print=v['moment']-r.g,
       normalization=1./v['R'],normalized_age=g,printed_shape_eco_mass=ms,normalized_n=ns,
       root=sigma,stable_time=s,stable_mass=m,stable_n=n,
       e0_omitlast=v['e0']-ell[-1]-r.e0,ead_omitfirst=v['ead']-1.-r.ead,
       val_omitfirst=v['value']-b[r.sm]-r.value,
       e0_inclusive=v['e0']-r.e0,ead_inclusive=v['ead']-r.ead,val_inclusive=v['value']-r.value)
def check_r(a):
    r=pd.read_csv(L/'legacy_R.csv')
    table=r.merge(a,on='id',validate='m:1')
    out=[]
    for (w,k),h in table.groupby(['which_aen','which_shape']):
        for model,grp in h.groupby('model'):
            eq=[];mir=[]
            for q in grp.to_dict(orient='records'):
                b=schedule(q['end'],q['sm'],q['amount'],q['form'])
                lx={'legacy':legacy(b),'root':solve(b),'reported':q['shape']}[k]
                assert np.isnan(lx)==np.isnan(q['lambda'])
                if not np.isnan(lx):
                    c=indicators(surv(lx,q['end']),b,q['sm'])
                    eq.append([lx-q['lambda'],c['R']-q['R0'],c['moment']-q['moment'],c['gross']-q['gross_x']])
                    mir.append([abs(lx-q['shape'])<=.0005001,abs(c['gross']-q['gross_y'])<=.0005001,abs(c['moment']-q['g'])<=.0005001])
            errors=np.max(np.abs(eq),axis=0)
            assert np.max(errors)<1.e-8
            out.append(dict(aen=w,test=k,model=model,attempts=len(grp),finite=len(eq),max_shape=errors[0],max_R=errors[1],max_moment=errors[2],
                max_gross=errors[3],matched_published_shape=sum(t[0] for t in mir),matched_published_gross_3dp=sum(t[1] for t in mir),
                matched_published_moment=sum(t[2] for t in mir)))
    dump(L/'R_agreement.csv',out)
    return out
def extended():
    a=read_tables();agg=check_r(a)
    raw=a.merge(pd.DataFrame(controls(r) for r in a.itertuples()),on='id')
    raw.to_csv(L/'controls.csv',index=False)
    d=pd.DataFrame(quantify(r,f,h) for r in a[a.model!='MTR'].itertuples()
              for f in [.001,.0001,.000001,0.] for h in [1.,.5,.25,.1])
    d.to_csv(L/'monotone.csv',index=False)
    runs=[]
    for r in a[a.model=='GTR'].itertuples():
        for H in (24,28,33,40,48):
            b=schedule(H,r.sm,r.aen,r.form)
            for f in (.001,.0001):
                lo,hi=infer_limits(b,f)
                x=solve(b,f)
                val=sheet(surv(x,H,f),b,r.sm)[0] if np.isfinite(x) else np.nan
                runs.append(dict(id=r.id,last=H,floor=f,low=lo,high=hi,root=x,mean_age=val))
    pd.DataFrame(runs).to_csv(L/'lifespan.csv',index=False)
    z=raw.query('model=="GTR"')
    summary=dict(replay_R=len(agg),T3_GTR=len(z),T3_controls=4,T4=len(raw[raw.table==4]),
          age_out=int((z.support_error>0).sum()),impossible=int(sum(z.impossible_even_rounded)),
          impossible_within=int(sum(z.impossible_even_rounded&(z.support_error==0))),
          T4_impossible=int(raw.query('table==4').impossible_even_rounded.sum()),T4_age_out=int((raw.query('table==4').support_error>0).sum()),
          printed_R_allclose=int(np.sum(abs(z.recomputed_R-1)<.01)),max_moment_shift=float(abs(z.replay_minus_print).max()),
          LP_age_finite=int(d.lp_error_g.notna().sum()),LP_mass_finite=int(d.lp_error_M.notna().sum()),
          max_age_lp=float(d.lp_error_g.max()),max_mass_lp=float(d.lp_error_M.max()))
    put(L/'summary.json',summary)
    print(summary,flush=True)
    print(d.query("id=='T3-02' and (floor == .001 or q==1)")[
       'id floor q hard_low root g_fit g_min g_max eco_mass abundance_per_km2'.split()].round(6).to_string(index=False))
if __name__=='__main__':extended()
