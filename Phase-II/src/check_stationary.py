"""Portable check, standard Python 3.10+. Run python check_stationary.py [extracted.csv].
Input: numerical data in Griebeler (2023), Tables 3 and 4, doi:10.1111/pala.12648,
CC BY 4.0. Transcription and row identifiers added by Project APEX.
No network, graphics card, numerical libraries or original authors' code needed.
"""
import csv,sys
from decimal import Decimal as D,localcontext
from pathlib import Path
from collections import Counter
from functools import lru_cache

F=D('.001')
HALF=F/2
def read(file=None):
    if file is None:
        p=Path(__file__).resolve()
        file=p.with_name('extracted.csv')
        if not file.exists():file=p.parents[1]/'results/life/extracted.csv'
    with open(file,encoding='utf-8-sig',newline='') as f:table=list(csv.DictReader(f))
    assert [v['id'] for v in table]==[f'T{t}-{i:02d}' for t,m in [(3,36),(4,23)] for i in range(1,m+1)]
    return table

def direct(t,half=HALF):
    """These checks concern the printed definitions. No root finder here."""
    s,L=int(t['sm']),int(t['end'])
    G,V,E,p,T=(D(t[k]) for k in ('gross','value','ead','surviv','g'))
    q=half*(10 if t['table']=='4' else 1)
    n=L-s+1
    a=(G-q)*(E-half)
    b=(G+q)*(E+half)
    kind=t['form']
    ch1=kind in ('step','linear') and (V+half)*n<a
    ch2=kind in ('step','hyperbolic') and (V-half)*n>b
    ge=F*(G-q)>1 and t['model']!='MTR'
    age=T-half>L or T+half<s
    pr=(p+half)*(V+half)<1 or max(0,p-half)*(V-half)>1
    return dict(floor=ge,outside=age,quiet=ge and not age,product=pr,ceiling=V-half>G+q,ordering=ch1 or ch2)

@lru_cache(None)
def survival(L,shape):
    if shape=='Gompertz':
        return tuple((-D('.002')/D('.2214')*((D('.2214')*i).exp()-1)).exp() for i in range(L+1))
    z=D(shape)
    if not z:return tuple(1-(1-F)*i/L for i in range(L+1))
    c=(1-F)/(1-z.exp())
    return tuple(1+c*((z*i/L).exp()-1) for i in range(L+1))
def fert(t,annual=None):
    s,L=int(t['sm']),int(t['end'])
    A=D(t['aen']) if annual is None else D(annual)
    k=t['form']
    def val(i):
        j=D(i-s)/(L-s)
        if i<s:return D(0)
        if k=='step':return A
        if k=='linear':return max(D(0),A*(1-j))
        if k=='hyperbolic':return A*(1-((F/A).ln()*j).exp())
        if k=='Weibull':return j*(-j*j/D('.09')).exp()
        raise ValueError(k)
    b=[val(i) for i in range(L+2)]
    if k=='Weibull':
        scale=A/max(b[:-1])
        b=[v*scale for v in b]
    return b
def root_bounds(t):
    s,L=int(t['sm']),int(t['end'])
    b=fert(t)[:-1]
    lo=F*sum(b)
    hi=sum(b[:-1])+F*b[-1]
    shape=D(t['shape'])
    def mass(z):return sum(v*k for v,k in zip(survival(L,z),b))
    def age(z):return sum(i*v*k for i,(v,k) in enumerate(zip(survival(L,z),b)))
    guess=age(shape)
    if not lo<1<hi:return lo,hi,guess,None,None
    left,right=D(-2048),D(2048)
    assert mass(left)<1<mass(right)
    for _ in range(74):
        mid=(left+right)/2
        if mass(mid)<1:left=mid
        else:right=mid
    z=(left+right)/2
    assert abs(mass(z)-1)<D('1.e-15')
    return lo,hi,guess,z,age(z)/mass(z)
def shifted(t,row17):
    """Post hoc matches only. Neither preferred estimates nor claims about code."""
    s,L=int(t['sm']),int(t['end'])
    model=t['model']
    same=survival(L,'Gompertz' if model=='MTR' else t['shape'])
    common=survival(L,row17[t['type'],t['form']]) if model=='GTR' else same
    A=D(t['aen'])
    if model=='extant':A=D(t['gross'])/(L-s+1)
    if model=='MTR':A=1/sum(same[s:])
    b=fert(t,A)
    alt=sum(same[i]*b[i+1] for i in range(s+1,L+1))/same[s+1]
    return dict(e0=sum(common[:L]),ead=sum(common[s:L])/common[s],value=alt)

def verify(table):
    row17={(v['type'],v['form']):v['shape'] for v in table if v['sm']=='17' and v['model']=='GTR'}
    for model in ('GTR','MTR','extant'):
        rows=[t for t in table if t['model']==model]
        c=Counter(k for t in rows for k,v in direct(t).items() if v)
        print(model,len(rows),'Rows outside necessary conditions, grouped by test',dict(c))
        hits=Counter()
        for t in rows:
            a=shifted(t,row17)
            hits.update(k for k in a if abs(a[k]-D(t[k]))<=HALF)
        print('  Matching alternative expressions (exploratory)',dict(hits))
    print('ID    | floor bound | upper bound | raw moment | feasible shape | mean age')
    for t in table:
        if t['model']!='GTR':continue
        vals=root_bounds(t)
        print(t['id'],' '.join(f'{x:13.6f}' if x is not None else '           --' for x in vals))
        assert (vals[-1] is None)==direct(t)['floor']
        assert vals[-1] is None or int(t['sm'])<=vals[-1]<=28

if __name__=='__main__':
    with localcontext() as c:
        c.prec=52
        verify(read(*sys.argv[1:]))
