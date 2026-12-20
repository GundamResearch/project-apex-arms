"""BL. Numerical audit of stationary demography. No angle or ecosystem approximations.
All tests condition on printed inputs, which are modeled quantities, not actual egg counts.
"""
from io_apex import *
import math,re
import numpy as np,pandas as pd
from scipy.optimize import brentq
from dataclasses import dataclass
D=INPUT/'life';L=OUT/'life'
CODE=D/'SAD_survivorship_curves_extant_species_dinosaurs.R'
FEC=('step','hyperbolic','linear','Weibull')
COLUMNS='sm aen shape e0 surviv ead gross value g'.split()
def verify():
    rows=readcsv(D/'sources.csv')
    for r in rows:assert sha(D/r['file'])==r['sha256']
    return len(rows)
def read_tables():
    import pymupdf
    verify()
    with pymupdf.open(D/'gtr.pdf') as doc:
        a=doc[10].get_text().replace('−','-').splitlines()
        b=doc[15].get_text().replace('−','-')
    i=a.index('MTR');rows=[]
    for k in range(36):
        v=a[i+k*11:i+(k+1)*11]
        assert v[0] in ('GTR','MTR')
        name=v[1].split(' ')[0] if v[0]=='GTR' else 'MTR'
        kind=v[1].split(' ')[-1].strip(')')
        row=dict(id='T3-%02d'%(k+1),table=3,model=v[0],type=name,species='Tyrannosaurus rex',form=kind,m=7090.,end=28,
                 **dict(zip(COLUMNS,[float(r) for r in v[2:]])))
        row['sm']=int(row['sm'])
        assert row['sm']==14+k//9 and kind in FEC
        rows.append(row)
    t=' '.join(b[b.index('Loxodonta'):].split())
    t=t.replace('30 022.00','30022.00').replace('29 580.500','29580.500')
    p=re.compile(r'([A-Z][A-Za-z]* [a-z]+)'+r' ([-.0-9]+)'*11)
    for k,m in enumerate(p.finditer(t)):
        name=m[1]
        vals=[float(r) for r in m.groups()[1:]]
        mass,s,aen,age=vals[:4]
        rows.append(dict(id='T4-%02d'%(k+1),table=4,model='extant',type='observed_input',species=name,form='step',
          m=mass,end=int(age),sm=int(s),aen=aen,**dict(zip(COLUMNS[2:],vals[4:]))))
    assert len(rows)==59,len(rows)
    df=pd.DataFrame(rows)
    assert df.id.is_unique
    return df
def annual(m,kind):
    """kg as in the 2021 call site. Exponents checked by direct replay."""
    log=np.log10(m)
    if kind=='Reptile':return 10.**((-.695+.690*log)-(-1.622+.328*log))
    if kind=='Bird':return 10.**((-.363+.726*log)-(-1.235+.746*np.minimum(2.6,log)))
    raise ValueError(kind)
def schedule(last,s,amount,form,discrete=True):
    """Independent expression of the four schedules in GTR."""
    assert last>s>0 and amount>0.
    x=np.arange(last-s+1)
    h=last-s
    if form=='step':v=amount*np.ones(h+1)
    elif form=='linear':v=amount*(1.-x/h)
    elif form=='hyperbolic':v=-amount*np.expm1(np.log(.001/amount)*x/h)
    elif form=='Weibull':
        z=x/(.30*h)
        d=z*np.exp(-z*z)
        v=d*amount/(d.max() if discrete else .5**.5*math.exp(-.5))
    elif form=='fall':v=amount*np.exp(np.log(.001/amount)*x/h)
    else:raise ValueError(form)
    return np.r_[np.zeros(s),v]
def surv(lam,last,floor=.001):
    """Survival by age for Eq. 4. Stable at positive and negative extremes."""
    age=np.arange(last+1)/last
    if lam==0.:y=1.-age
    elif lam>0.:y=np.expm1(lam*(age-1.))/np.expm1(-lam)
    else:y=np.exp(lam*age)*np.expm1(lam*(1.-age))/np.expm1(lam)
    return floor+(1.-floor)*y
def infer_limits(b,f=.001):
    """Attainable closure under monotone survival with fixed endpoints."""
    b=np.asarray(b)
    assert 0<=f<=1 and np.isfinite(b).all() and np.min(b)>=0. and len(b)>=2
    return b[0]+f*math.fsum(b[1:]),math.fsum(b[:-1])+f*b[-1]
def solve(b,f=.001,goal=1.):
    """Reject non-brackets before solving. No returned endpoint masquerades as an interior root."""
    lo,hi=infer_limits(b,f)
    if not lo<goal<hi:return np.nan
    def error(z):return math.fsum(b*surv(z,len(b)-1,f))-goal
    bound=2.
    for _ in range(38):
        if error(-bound)<=0<=error(bound):break
        bound*=2
    else:raise ArithmeticError('lost a feasible root')
    x=brentq(error,-bound,bound,xtol=1.e-13,rtol=1.e-14)
    if abs(error(x))>5.e-11*goal:raise ArithmeticError((x,error(x)))
    return x
def legacy(b,eps=.1):
    """Emulate comparison and width termination of the 2021 R script (not an assertion re 2023 code)."""
    y=-999.;z=1.e3;it=0
    while z-y>eps:
        mid=(z+y)/2.
        if np.dot(surv(mid,len(b)-1),b)<1.:y=mid
        else:z=mid
        it+=1
    return (y+z)/2
def indicators(ell,b,sm):
    mass=math.fsum(ell*b)
    raw=math.fsum(ell*b*np.arange(len(b)))
    return dict(R=mass,moment=raw,normalized=raw/mass if mass>0 else np.nan,e0=float(ell.sum()),gross=float(b.sum()),
       value=mass/ell[sm] if ell[sm]>0 else np.nan,surviv=float(ell[sm]),ead=float(ell[sm:].sum()/ell[sm]) if ell[sm]>0 else np.nan)
def unpack(r,round_inputs=False):
    a=r.aen if round_inputs or r.model!='GTR' else annual(r.m,r.type)
    b=schedule(r.end,r.sm,a,r.form)
    if r.model=='MTR':
        x=np.arange(r.end+1)
        ell=np.exp(-.002/.2214*np.expm1(.2214*x))
        if not round_inputs:b/=b@ell
    else:ell=surv(r.shape,r.end)
    return b,ell
def compare(r):
    b,l=unpack(r)
    rounded,_=unpack(r,True)
    sm=r.sm;last=r.end
    a=indicators(l,b,sm);br=indicators(l,rounded,sm)
    root=solve(b)
    generated=legacy(b)
    replay=indicators(surv(generated,last),b,sm)
    # Shape brackets account for printing at 0.001, AEN of Table 3 at 0.001 and of Table 4 at 0.01.
    delta=.0005 if r.table==3 else .005
    bot=schedule(last,sm,r.aen-delta,r.form);top=schedule(last,sm,r.aen+delta,r.form)
    f0,f1=.001,.001
    lower=bot@surv(r.shape-.0005,last,f0)
    upper=top@surv(r.shape+.0005,last,f1)
    low,high=infer_limits(b)
    impossible=low>=1. or high<=1.
    flag='NO_ROOT' if impossible else ('PRINT_INTERVAL' if lower<=1.<=upper else 'SHAPE_MISMATCH')
    if r.model=='MTR':flag='GOMPERTZ_CONTROL'
    return dict(id=r.id,calculated_aen=float(b.max()),gross_recalc=b.sum(),gross_residual=b.sum()-r.gross,
          gross_lower_R=.001*r.gross,impossible_print=.001*(r.gross-.0005)>=1,
          hard_low=low,hard_high=high,flag=flag,overage=r.g>last or r.g<sm,
          R_min_print=lower,R_max_print=upper,R_using_rounded_aen=br['R'],
          **{'reported_input_'+k:v for k,v in a.items()},equal_shape_shift=generated-r.shape,
          width_only=generated,width_R=replay['R'],width_g=replay['moment'],width_g_error=replay['moment']-r.g,
          moment_shift=a['moment']-r.g,solution=root,
          g_solution=indicators(surv(root,last),b,sm)['normalized'] if np.isfinite(root) else np.nan,
          e0_shift=a['e0']-r.e0,e0_minuslast=a['e0']-.001-r.e0,ead_shift=a['ead']-r.ead,ead_minusfirst=a['ead']-1-r.ead,
          v_shift=a['value']-r.value,v_minusfirst=a['value']-b[sm]-r.value,
          MTR_other_R=float(surv(r.shape,last)@rounded) if r.model=='MTR' else np.nan)
def run():
    L.mkdir(exist_ok=True,parents=True)
    frame=read_tables()
    frame.to_csv(L/'extracted.csv',index=False)
    df=frame.merge(pd.DataFrame(compare(r) for r in frame.itertuples()),on='id',validate='1:1')
    df.to_csv(L/'replay.csv',index=False)
    v=df[df.model=='GTR']
    print(df.groupby(['model','type','flag'])[['overage','impossible_print']].agg({'overage':['sum','size'],'impossible_print':'sum'}))
    print('annual',annual(7090,'Reptile'),annual(7090,'Bird'))
    print(v.query("sm == 14 or form=='Weibull'")['id type sm form shape gross_residual g reported_input_R reported_input_moment width_only width_g_error solution g_solution'.split()].round(5).to_string(index=False))
    print('matched printed gross',sum(abs(v.gross_residual)<.00051),'matched width-only',sum(abs(v.equal_shape_shift)<.00051),'matched raw moment',sum(abs(v.moment_shift)<.00051))
    print(df[(df.model=='extant')&(abs(df.gross_residual)>.01)]['species gross gross_residual reported_input_R g'.split()])
if __name__=='__main__':run()
