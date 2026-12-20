"""BL7. Test printed conditional columns, with no dependence on inferred mortality.
Simple bounds use exact fractions. The prefix envelope uses a shared conditional
survival curve, rational intersections and outwards-certified coefficient bounds.
"""
from io_apex import *
from fractions import Fraction as F
from itertools import product
import math,re
L=OUT/'life'
def distinct_read():
    from pypdf import PdfReader
    d=PdfReader(INPUT/'life'/'gtr.pdf')
    src=readcsv(L/'extracted.csv')
    a=[v.split()[-9:] for v in d.pages[10].extract_text().splitlines() if v.startswith(('MTR ','GTR '))]
    b=' '.join(d.pages[15].extract_text().split())
    raw=b[b.index('Loxodonta'):].split('BM,')[0].replace('30 022.00','30022.00').replace('29 580.500','29580.500')
    q=re.findall(r'(?<![a-zA-Z0-9.])−?\d+(?:\.\d+)?(?![.0-9a-zA-Z])',raw)
    b=[q[i:i+11] for i in range(0,len(q),11)]
    assert len(a)==36 and len(b)==23,(len(a),len(b),len(q))
    n=0;out={}
    for v,row in zip(a+b,src):
        keys=('sm aen shape e0 surviv ead gross value g' if row['table']=='3' else 'm sm aen end shape e0 surviv ead gross value g').split()
        info=dict(zip(keys,v,strict=True))
        for k,u in info.items():
            assert F(u.replace('−','-'))==F(row[k]),(k,u,row)
            n+=1
        out[row['id']]={k:(len(u.split('.')[1]) if '.' in u else 0) for k,u in info.items()}
    return src,n,out
def audit(row,digits,ulps=F(1,2)):
    delta=lambda k:ulps/10**digits[k]
    def bounds(k):
        v=F(row[k]);return v-delta(k),v+delta(k)
    a,b=bounds('surviv');c,d=bounds('value')
    e,f=bounds('ead');g,h=bounds('gross')
    y,z=bounds('g')
    s=int(row['sm']);end=int(row['end']);n=end-s+1
    assert a<=1 and b>=0 and min(c,e,g)>0
    floor=F(0) if row['model']=='MTR' else F(1,1000)
    a=max(a,F(0));b=min(b,F(1))
    prod=(c*a,d*b)
    kind=row['form']
    hi=kind in ('hyperbolic','step')
    low=kind in ('linear','step')
    fail=(hi and n*c>f*h) or (low and n*d<e*g)
    identity=prod[0]>1 or prod[1]<1
    price=c*max(a,floor)>1 or d*b<1
    impossible=g*floor>1
    return dict(id=row['id'],model=row['model'],form=kind,window=n,ulp=float(ulps),
        price_low=float(prod[0]),price_high=float(prod[1]),product=identity,product_floor=price,
        gross=g*floor>1,age=y>end or z<s,conditional=c>h,testable=hi or low,ordered=fail,
        ratio_low=float(n*c/(f*h)),ratio_high=float(n*d/(e*g)),
        either=fail or identity,any_simple=identity or fail or impossible or c>h or y>end or z<s,
        g_from_annual_step=kind=='step' and (n*bounds('aen')[0]>h or n*bounds('aen')[1]<g))
def annual_box(r,places,ulps=F(1,2)):
    # Use Arb just to certify independent rational enclosures. No LP tolerance
    # enters the prefix test. Input and output intervals are per printed row.
    import flint as fl
    fl.ctx.prec=220
    def precise(x):return fl.arb(fl.fmpq(x.numerator,x.denominator))
    s=int(r['sm']);n=int(r['end'])-s
    a=F(r['aen']);delta=ulps/10**places['aen']
    assert a-delta>F(1,1000)
    def output(A):
        b=[]
        for j in range(n+1):
            u=precise(F(j,n))
            if r['form']=='step':v=A
            elif r['form']=='linear':v=A*(1-u)
            elif r['form']=='hyperbolic':v=A*(1-((1/(1000*A)).log()*u).exp())
            else:v=u*(-(10*u/3)**2).exp()
            b.append(v)
        if r['form']=='Weibull':
            pick=max(range(len(b)),key=lambda j:float(b[j]))
            assert all(v<b[pick] for i,v in enumerate(b) if i!=pick)
            b=[A*v/b[pick] for v in b]
        return b
    scale=10**12
    def trim(v,sign):
        q=int((v*scale).mid().floor().unique_fmpz())+sign*(1 if sign==-1 else 2)
        assert (v*scale>q) if sign<0 else (v*scale<q)
        return q
    v,w=[output(precise(a+t*delta)) for t in (-1,1)]
    return [(max(0,trim(l,-1)),trim(h,1)) for l,h in zip(v,w)],scale
def envelope(b,sig,E1,E2,trimE,trimV):
    # Endpoint trims are (omit maturity, omit terminal age). Conditional
    # survival weights are measured at actual maturity even when trimmed.
    n=len(b)
    x=[max(0,min(j,n-trimE[1])-trimE[0]) for j in range(1,n+1)]
    l=h=0;r=[]
    for j,(a,d) in enumerate(b):
        if trimV[0]<=j<n-trimV[1]:
            l+=a;h+=d
        r.append((l,h))
    out=[]
    for i,t in enumerate(x):
        if E1<=t<=E2:out.append((F(r[i][0]),F(r[i][1])))
        if t>=E2:continue
        for j in range(i+1,n):
            if x[j]<=t or x[j]<E1:continue
            for e in [E1,E2]:
                if t<e<x[j]:
                    w=(e-t)/(x[j]-t)
                    out.append(tuple(a+(d-a)*w for a,d in zip(r[i],r[j])))
    if not out:return None
    return min(u[0] for u in out)/sig,max(u[1] for u in out)/sig
def lp_bounds(b,scale,l,h):
    import numpy as np
    from scipy.optimize import linprog
    y=np.array(b,dtype=float)/scale
    n=len(b);d=np.diff(np.eye(n),axis=0);t=np.ones((1,n))
    vals=[]
    for index,s in enumerate([1,-1]):
        p=linprog(y[:,index]*s,A_ub=np.vstack([d,t,-t]),b_ub=np.r_[np.zeros(n-1),float(h),-float(l)],
            bounds=[(1,1)]+[(0,1)]*(n-1),method='highs')
        assert p.success
        vals.append(s*p.fun)
    return vals
def full():
    rows,n,places=distinct_read()
    simple=[];cert=[];error=0.
    for r in rows:
        precision=places[r['id']]
        for width in (F(1,2),F(1),F(2)):
            simple.append(audit(r,precision,width))
            put_cert(r,precision,width,cert)
    error=max(u['lp_err'] for u in cert)
    summary=dict(pypdf_cells=n,rows=len(rows),max_lp_error=error)
    for name in ('MTR','GTR','extant'):
        for width in (.5,1.,2.):
            trials=[v for v in simple if v['model']==name and v['ulp']==width]
            count={m:sum(row[m] for row in trials) for m in ['product','product_floor','gross','age','conditional','testable','ordered','either','any_simple','g_from_annual_step']}
            sub=[v for v in cert if v['model']==name and v['ulp']==width]
            nominal={v['id']:v['excluded'] for v in sub if v['rule']=='e00_v00'}
            count.update(n=len(trials),excluded=sum(nominal.values()),any_joint=sum(row['any_simple'] or nominal[row['id']] for row in trials),
              all_trims=sum(all(item['excluded'] for item in sub if item['id']==u) for u in nominal))
            summary[name if width==.5 else name+'_'+str(int(width))]=count
    dump(L/'adult.csv',simple)
    dump(L/'prefix.csv',cert)
    put(L/'adult.json',summary)
    print(summary,flush=True)
def put_cert(r,precision,width,cert):
        bounds,scale=annual_box(r,precision,width)
        U=lambda k:width/10**precision[k]
        E=F(r['ead']);V=F(r['value'])
        l,h=E-U('ead'),E+U('ead')
        v,w=V-U('value'),V+U('value')
        for a,b,c,d in product((0,1),repeat=4):
            err=0.
            q=envelope(bounds,scale,l,h,(a,b),(c,d))
            if q is not None and not a+b+c+d:
                check=lp_bounds(bounds,scale,l,h)
                err=max(abs(t-float(s)) for s,t in zip(q,check))
                assert err<1.e-7

            if q is not None:
                y0,y1=q
                gap=max(F(0),y0-w,v-y1)
                status='below' if w<y0 else 'above' if v>y1 else 'overlap'
            else:y0=y1=gap=None;status='empty'
            cert.append(dict(id=r['id'],ulp=float(width),lp_err=err,model=r['model'],form=r['form'],rule='e%d%d_v%d%d'%(a,b,c,d),
               e_low=str(l),e_high=str(h),v_low=str(v),v_high=str(w),
               lower_fraction='' if y0 is None else str(y0),upper_fraction='' if y1 is None else str(y1),
               lower='' if y0 is None else float(y0),upper='' if y1 is None else float(y1),
               gap='' if gap is None else float(gap),flag=status,excluded=status!='overlap'))
if __name__=='__main__':full()
