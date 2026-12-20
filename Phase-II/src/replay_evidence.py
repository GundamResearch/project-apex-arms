"""PROJECT APEX. Read aligned endpoints using ONLY the Python standard library (>=3.10).
Run python -I replay_evidence.py [path/to/observations]. The compact verifier rebuilds
the reported means, discordances and simulation intervals. It never fits a model.
"""
from pathlib import Path
from collections import defaultdict
from itertools import product
from statistics import fmean
from functools import lru_cache
import csv,gzip,sys,hashlib,math,json
HERE=Path(__file__).resolve().parent
DEFAULT=HERE/'observations'
if not DEFAULT.is_dir():DEFAULT=HERE.parent/'results/release/observations'
def rows(home,stem):
    with gzip.open(home/(stem+'.csv.gz'),'rt',encoding='utf-8',newline='') as fh:yield from csv.DictReader(fh)
def group(items,cols):
    d=defaultdict(list)
    for row in items:d[tuple(row[c] for c in cols)].append(row)
    return d
def pairs(entries):
    for k in range(0,len(entries),2):
        a,b=entries[k:k+2]
        assert a['pair']==b['pair'] and [a['direction'],b['direction']]==['0','1']
        yield a,b
def biased_beta(a,b,x):
    # Non-regularized continued fraction factor, modified Lentz algorithm.
    def small(z):return z if abs(z)>1.e-270 else math.copysign(1.e-270,z)
    c=1.;d=1./small(1.-(a+b)*x/(a+1));result=d
    for i in range(1,301):
        y=a+2*i
        for v in (i*(b-i)*x/((y-1)*y),-(a+i)*(a+b+i)*x/(y*(y+1))):
            c=small(1.+v/c);d=1./small(1.+v*d);result*=c*d
        if abs(c*d-1)<1.e-13:return result
    raise ArithmeticError(x)
@lru_cache(None)
def critical(n,df):
    a=df*.5;b=.5;lo=0.;hi=12.
    k=math.lgamma(a+b)-math.lgamma(a)-math.lgamma(b)
    for _ in range(51):
        v=(lo+hi)*.5
        x=df/(df+v*v)
        v0=math.exp(k+a*math.log(x)+b*math.log1p(-x))
        prob=v0*biased_beta(a,b,x)/a if x<(a+1)/(a+b+2) else 1-v0*biased_beta(b,a,1-x)/b
        if prob>.05/n:lo=v
        else:hi=v
    return (lo+hi)*.5
def summary(samples,family=1):
    n=len(samples)
    m=len(samples[0]);assert m>1 and all(len(a)==m for a in samples)
    ms=[fmean(a) for a in samples]
    var=[math.fsum((x-c)**2 for x in a)/(m-1)/m/n**2 for a,c in zip(samples,ms)]
    se=math.sqrt(sum(var))
    df=(m-1)*sum(var)**2/sum(z*z for z in var) if se else m-1
    estimate=fmean(ms);u=critical(family,round(df,6))*se if se else 0.
    return dict(estimate=estimate,mcse=se,n=n*m,low=estimate-u,high=estimate+u,family=family,
        positive=sum(int(x>0) for a in samples for x in a),negative=sum(int(x<0) for a in samples for x in a))
def present(r,k):return int(int(r[k])>0)
def field(r,k):return float(r[k])
def unit(r):
    n=float(r['focal.n'])
    return int(n>0 and present(r,'end') and field(r,'focal.L')>=1.25*n and field(r,'focal.A')>=1.2*n and field(r,'focal.G')>n)
@lru_cache(None)
def clopper(x,n,family):
    # Independently invert finite binomial tails in log space. Two simultaneous
    # limits on two discordance probabilities, in each arm of this family.
    tail=.05/(4*family)
    def find(k,p):
        coeff=[math.log(math.comb(n,j)) for j in range(k+1)]
        lo=0.;hi=1.
        for _ in range(52):
            mid=(lo+hi)/2
            a=math.log(mid);b=math.log1p(-mid)
            total=math.fsum(math.exp(c+j*a+(n-j)*b) for j,c in enumerate(coeff))
            if total>p:lo=mid
            else:hi=mid
        return (lo+hi)*.5
    return (find(x-1,1-tail) if x else 0.,find(x,tail) if x<n else 1.)
def arms(home,out):
    for file,n,terms,m in [('BP8',4096,['medium','liberal'],8),('BP9',1024,['needs_axial','needs_rise'],24)]:
        for (setting,),arr in group(rows(home,file),['setting']).items():
            data=group(arr,['arm'])
            ref=data['off',]
            for arm in terms:
                q=data[arm,]
                assert len(q)==len(ref)==n and all(a['seed']==b['seed'] and a['rep']==b['rep'] for a,b in zip(q,ref))
                for tag,f in [('jointly_ratio',unit),('F_persist',lambda x:present(x,'end'))]:
                    a=list(map(f,q));b=list(map(f,ref));y=summary([[c-d for c,d in zip(a,b)]],m)
                    wl,wh=clopper(y['positive'],n,m)
                    ll,lh=clopper(y['negative'],n,m)
                    y.update(exact_lo=wl-lh,exact_hi=wh-ll)
                    out.append(dict(panel=file,setting=setting,question=arm,outcome=tag,first=sum(a),second=sum(b),**y))
def reading(r,term):
    val=lambda a,b:present(r,a+'_'+b)
    def difference(p,t):return val(p,'enabled')-val(t,'enabled')
    if term=='access':return val('whole','enabled')-val('whole','blocked')
    comparator='silent' if term.endswith('total') else 'disabled'
    z=difference('whole',comparator)
    return z if term in ('total','information') else z-val('whole','blocked')+val(comparator,'blocked')
def info(home,out):
    terms=['access','total','information','access_by_total','access_by_information']
    for panel in ('main','stress'):
        g=group(rows(home,'CC_'+panel),['cell'])
        for term in terms:
            if panel=='main':
                for tag,indices in [('low',range(2)),('expanded',range(2,6))]:
                    x=[[reading(r,term) for r in g[str(i),]] for i in indices]
                    out.append(dict(panel='CC_main',setting=tag,question=term,outcome='persistence',**summary(x,5)))
            else:
                for rec in g.values():
                    y=summary([[reading(r,term) for r in rec]],260)
                    out.append(dict(panel='CC_stress',setting=rec[0]['setting'],question=term,outcome='persistence',**y))
def escape(home,out):
    for name,n in [('main',12),('stress',260)]:
        for rec in group(rows(home,'CH_'+name),['cell']).values():
            for target in ('X','W','V','persistence'):
                def effect(r,p):
                    def one(side):
                        stem=p+'_'+side
                        return present(r,stem) if target=='persistence' else field(r,stem+'_'+target)
                    return one('attached')-one('borrowed')
                v=[effect(r,'active')-effect(r,'paid_B') for r in rec]
                out.append(dict(panel='CH_'+name,setting=rec[0]['setting'],question='interaction_paid_B',
                          outcome='late_'+target if len(target)==1 else target,**summary([v],n)))
                if target=='X':
                    out.append(dict(panel='CH_'+name,setting=rec[0]['setting'],question='match',outcome='late_X',
                                 **summary([[effect(r,'active') for r in rec]],n)))
def moving(home,out):
    # Two directions of a recipient pair are averaged before estimating Monte Carlo error.
    q=list(pairs(list(rows(home,'BQ'))))
    selected=[pair for pair in q if all(int(r['count'])>=6 for r in pair)]
    assert len(q)==8192
    for policy in ['whole','never']:
        for term,a,b in [('home','home','foreign'),('portable','foreign','naive')]:
            x=[.5*sum(present(r,policy+'_'+a)-present(r,policy+'_'+b) for r in block) for block in selected]
            out.append(dict(panel='BQ',setting=policy,question=term,outcome='alive',**summary([x],12)))
    for (name,),rows0 in group(rows(home,'CT'),['setting']).items():
        only=list(pairs(rows0));valid=[p for p in only if min(int(r['first'+str(n)]) for r in p for n in (0,1))>=6]
        for mode in ('eligible','attempts'):
            usable=valid if mode=='eligible' else only
            effects=defaultdict(list)
            for pair in usable:
                def diff(r,f):
                    def one(d):return .5*sum(present(y,f'd{d}r{r}f{f}') for y in pair)
                    return one(1)-one(0)
                data={(r,f):diff(r,f) for r,f in product(range(2),repeat=2)}
                for (r,f),delta in data.items():effects[f'r{r}f{f}'].append(delta)
                effects['global'].append(fmean(data.values()))
                effects['match_future'].append(fmean(v*(2*f-1) for (r,f),v in data.items()))
                effects['match_community'].append(fmean(v*(2*r-1) for (r,f),v in data.items()))
                effects['interaction'].append(2*fmean(v*(2*r-1)*(2*f-1) for (r,f),v in data.items()))
            for term,arr in effects.items():
                out.append(dict(panel='CT',setting=name,question=term,outcome=mode,**summary([arr],216)))
def baseline(home,out):
    ref=7206.495718438044
    for (i,),block in group(rows(home,'BR'),['case']).items():
        pairs0=group(block,['rep']);assert len(pairs0)==32
        estimates=[]
        for arr in pairs0.values():
            assert len(arr)==12 and arr[-1]['last']=='131' and int(float(arr[-1]['n']))>0
            k=math.fsum(float(r['ratio_sum']) for r in arr)
            denom=sum(int(r['active']) for r in arr)
            estimates.append(ref*k/denom)
        out.append(dict(panel='BR',setting=i,question='late_mass',outcome='kg',**summary([estimates])))
    for (idx,),a in group(rows(home,'BK'),['cell']).items():
        assert len(a)==128
        for k in ('end','rival_end','small_end','large_end','focal.L','focal.A','focal.kg_body','absolute','focal.learn','focal.retain'):
            if k.endswith('end'):sample=[present(v,k) for v in a]
            else:sample=[field(v,k)/field(v,'focal.n') for v in a if field(v,'focal.n')>0]
            if len(sample)>1:out.append(dict(panel='BK',setting=idx,question='mean',outcome=k,**summary([sample])))
def analyze(home):
    out=[]
    for f in [baseline,arms,info,escape,moving]:f(home,out)
    return out
def verify(root):
    hashes=root/'checksums.csv'
    for r in csv.DictReader(hashes.open(encoding='utf-8',newline='')):
        p=root/r['path']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],r['path']
def test(home):
    if not __debug__:raise RuntimeError('Do not use python -O')
    verify(home)
    observed=analyze(home)
    expected=json.loads((home/'reference.json').read_text(encoding='utf-8'))
    assert len(observed)==len(expected)>0
    worst=0.
    for a,b in zip(observed,expected):
        assert a.keys()==b.keys()
        for k,v in a.items():
            if k in ['estimate','mcse','low','high','exact_lo','exact_hi']:
                error=abs(v-b[k]);worst=max(worst,error)
                assert error<=5.e-9,(k,a,b)
            else:assert v==b[k],(k,a,b)
    show=lambda x:x['panel']=='CT' and x['setting']=='again' and x['outcome']=='eligible' or x['panel']=='CC_main' and x['setting']=='expanded' or x['panel']=='BP9' and x['outcome']=='jointly_ratio' or x['panel']=='BR' and x['setting'] in ('6','7')
    for x in observed:
        if show(x):print('{panel:8s} {setting:9s} {question:24s} {outcome:15s} n={n:5d} {estimate:+.6f}'.format(**x))
    print('PASS',len(observed),'checks | max absolute difference',format(worst,'.3g'))
if __name__=='__main__':test(Path(sys.argv[1]) if len(sys.argv)>1 else DEFAULT)
