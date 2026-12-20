"""Trace the two displayed regressions to the raw experiments using integer comparisons.
Entirely self-contained Python 3.11+ standard-library test.
"""
from fractions import Fraction as Q
from pathlib import Path
from zipfile import ZipFile
from itertools import combinations
import xml.etree.ElementTree as ET
import hashlib,csv,json,sys
if not __debug__:raise RuntimeError('Run without -O.')
HERE=Path(__file__).resolve().parent
RAW='peerj-09-11450-s001.xlsx'
PAPER='peterson2021.xml'
FIG='peerj-09-11450-g006.jpg'
EXPECTED={RAW:'d8bdf19d203106e96837914f2813795961f94e05bdf707ab4b8a33d266f73008',
          PAPER:'d35132bfba6a47a9e8508eeedde89b5614530f4deead7e874de37c522f2aec10',
          FIG:'da584652c22e7af88a375505faf43dedc192c006f87a003152f19ba3590ca8bf'}
def observations(root,raw=False):
    data={k:(root/k).read_bytes() for k in EXPECTED}
    for k,h in EXPECTED.items():
        if hashlib.sha256(data[k]).hexdigest()!=h:raise ValueError('Changed input '+k)
    doc=ET.fromstring(data[PAPER])
    rows={}
    for node in doc.findall('.//table-wrap//tbody/tr'):
        r=[''.join(c.itertext()).replace(',','') for c in node]
        rows[Q(r[4])]=Q(r[3]),r[5]
    assert len(rows)==17
    captions=[''.join(t.itertext()) for t in doc.findall('.//fig/caption')]
    assert sum('628.48' in v and '10,000' in v for v in captions)==1
    with ZipFile(root/RAW) as f:
        assert f.testzip() is None
        s=ET.fromstring(f.read('xl/worksheets/sheet1.xml'))
    v={q.get('r'):q.findtext('{*}v') for q in s.findall('.//{*}c')}
    obs=[]
    for r in range(3,25):
        n,speed,F,H=(Q(v[j+str(r)]) for j in 'ADHM')
        assert n==len(obs)+1
        if speed!=1:assert n>17
        flag=None
        if speed==1:
            match,=[a for a in rows if abs(F-a)<Q('1e-10')]
            flag=rows[match]
            assert abs(flag[0]-H)<Q('1e-10') and n<=17
            if not raw:H,F=flag[0],match
        obs.append((int(n),H,F,flag[1] if speed==1 else None))
    assert len(obs)==22
    a=obs[:17];assert len({f for _,_,f,_ in a})==17
    assert all(v[-1] in ('Yes','No') for v in a)
    return a
def vertical(z):
    # Choose exact common scales from the finite decimals.
    n,x,y,flag=z
    assert not (x*1000000000000000000)%1 and not (y*1000000000000000000)%1
    x=int(x*1000000000000000000);y=int(y*1000000000000000000)
    return (1,x,y,x*x,y*y,x*y)
def stats(q):
    n,x,y,a,b,c=q
    xx=n*a-x*x;yy=n*b-y*y;xy=n*c-x*y
    if not xx or not yy:return None
    return [(xy,xx),(y*xx-x*xy,1000000000000000000*n*xx),(xy*xy,xx*yy)]
def matches(num,den,target,scale):
    return 2*abs(num*scale-target*den)<=den
def evaluate(z):
    return [Q(n,d) for n,d in stats(tuple(map(sum,zip(*map(vertical,z)))))]
def run(root,out,raw=False):
    rows=observations(root,raw);signals=list(map(vertical,rows));p=len(rows)
    published=[(63741,86062,5361),(62848,55572,6346)]
    scales=(100,100,10000)
    names=('full','fracture_excluded')
    possibilities={k:dict(slope=0,intercept=0,r2=0,line=0,triple=[]) for k in names}
    n=singular=0
    record=[0]*6
    old=0
    for j in range(1,1<<p):
        # Gray code. Add or remove precisely one trial each time.
        new=j^(j>>1);m=new^old;index=m.bit_length()-1
        assert 1<<index==m
        sign=1 if new&m else -1
        record=[a+sign*b for a,b in zip(record,signals[index])]
        old=new
        if record[0]<2:continue
        n+=1
        q=stats(record)
        if q is None:singular+=1;continue
        for name,target in zip(names,published):
            share=possibilities[name]
            ok=[matches(*fraction,y,k) for fraction,y,k in zip(q,target,scales)]
            for key,good in zip(('slope','intercept','r2'),ok):share[key]+=int(good)
            share['line']+=int(ok[0] and ok[1])
            if all(ok):
                keep=[r for i,r in enumerate(rows) if (new>>i)&1]
                assert tuple(map(sum,zip(*map(vertical,keep))))==tuple(record)
                share['triple'].append([r[0] for r in keep])
    assert n==2**p-1-p
    cases=[]
    for name,fracture,cap in [('full',False,False),('range',False,True),('fracture',True,False),('both',True,True)]:
        kept=[r for r in rows if (not fracture or r[3]=='No') and (not cap or r[2]<10000)]
        b,a,r=evaluate(kept)
        xbar=sum(u[1] for u in kept)/len(kept)
        ss=sum((u[1]-xbar)**2 for u in kept)
        pred=[]
        for at in [Q(2,5),Q(15,2)]:
            w=[1/Q(len(kept))+(at-xbar)*(u[1]-xbar)/ss for u in kept]
            assert a+b*at==sum(vi*ri[2] for vi,ri in zip(w,kept))
            coef=sum(vi for vi,ri in zip(w,kept) if ri[2]>=10000)
            pred.append(dict(mm=float(at),pred_N=float(a+b*at),sum_weights_of_high_pair=float(coef)))
        cases.append(dict(report=name,kept=[u[0] for u in kept],n=len(kept),slope=float(b),intercept=float(a),r2=float(r),predictions=pred))
    result=dict(subsets=n,singular=singular,counts=possibilities,cases=cases)
    out.mkdir(exist_ok=True,parents=True)
    (out/('raw_precision.json' if raw else 'enumeration.json')).write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(n,singular,possibilities)
    for h in cases:print(h['report'],h['n'],*(round(h[v],5) for v in ['slope','intercept','r2']))
    return result
if __name__=='__main__':
    import os
    local=(HERE/RAW).is_file()
    p=HERE if local else HERE.parent/'data/cranial/indent'
    dest=HERE/'check' if local else Path(os.environ.get('APEX_OUTPUT',HERE.parent/'results'))/'cranial/indent'
    z=Path(sys.argv[1]) if len(sys.argv)>1 else dest
    a=run(p,z);b=run(p,z,True)
    for k in a['counts']:assert a['counts'][k]['triple']==b['counts'][k]['triple']
