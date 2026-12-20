"""Independent high precision replay of the published, rounded annual figures.
Uses high-precision geometric progression and no production survival function.
"""
from io_apex import *
import mpmath as mp
from decimal import Decimal
L=OUT/'life'
mp.mp.dps=75
Q=mp.mpf
F=Q('0.001')
def births(k,s,n,u):
    j=mp.arange(s,n+1)
    days=n-s
    t=[(x-s)/days for x in j]
    if k=='step':return [u]*len(t)
    if k=='hyperbolic':return [u*(1-(F/u)**x) for x in t]
    if k=='linear':return [u*(1-x) for x in t]
    assert k=='Weibull'
    a=[x*mp.exp(-(x*10/3)**2) for x in t]
    return [u*v/max(a) for v in a]
def expect(b,shape,s,n):
    if shape==0:ell=[F+(1-F)*Q(n-x)/n for x in range(s,n+1)]
    else:
        r=mp.exp(shape/n)
        z=r**n
        w=(1-F)/(1-z)
        base=1-w
        v=r**s*w
        ell=[]
        for _ in range(len(b)):
            ell.append(base+v)
            v*=r
    mass=mp.fdot(ell,b)
    return mass,mp.fdot(ell,[z*(j+s) for j,z in enumerate(b)])
def run():
    reference={q['id']:q for q in readcsv(L/'controls.csv')}
    out=[]
    for r in readcsv(L/'extracted.csv'):
        if r['model']=='MTR':continue
        # Integer representation for the printed 1/1000 lower bound allowing output rounding.
        u=Decimal(r['gross'])
        mult=1000 if r['table']=='3' else 100
        g0=int(u*mult)
        assert Decimal(g0)/mult==u
        printed=2*g0-1>2*mult*1000
        s,n=int(r['sm']),int(r['end'])
        b=births(r['form'],s,n,Q(r['aen']))
        low=mp.fsum(b)*F
        high=mp.fsum(b[:-1])+b[-1]*F
        R,T=expect(b,Q(r['shape']),s,n)
        ref=reference[r['id']]
        assert (ref['impossible_even_rounded']=='True')==printed and (low>1)==printed
        assert abs(R-Q(ref['recomputed_R']))<Q('1e-10')
        assert abs(T-Q(ref['unscaled_moment']))<Q('1e-9')
        root='';residual='';g='';error=0.;delta=0.
        if low<1<high:
            a,c=Q(-200),Q(200)
            assert expect(b,a,s,n)[0]<1<expect(b,c,s,n)[0]
            for _ in range(245):
                mid=(a+c)/2
                if expect(b,mid,s,n)[0]<1:a=mid
                else:c=mid
            lam=(a+c)/2
            z,m=expect(b,lam,s,n)
            assert abs(z-1)<Q('1e-65')
            root=mp.nstr(lam,67);residual=mp.nstr(z-1,8);g=mp.nstr(m/z,67)
            error=float(abs(lam-Q(ref['root'])))
            delta=float(abs(m/z-Q(ref['stable_time'])))
            assert error<1e-9 and delta<1.e-9
        out.append(dict(id=r['id'],integer_over_floor=2*g0-1-2*mult*1000,units_per_birth=mult,printed_excluded=printed,
           low=mp.nstr(low,66),R=mp.nstr(R,66),moment=mp.nstr(T,66),root=root,residual=residual,mean=g,
           dto_shape=error,dto_g=delta))
    dump(L/'multiprecision.csv',out)
    print('checked',len(out),'excluded',sum(x['printed_excluded'] for x in out),'max deviations',max(x['dto_shape'] for x in out),max(x['dto_g'] for x in out))
if __name__=='__main__':run()
