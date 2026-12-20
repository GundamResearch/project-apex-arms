"""Independent standard-library audit of achieved terminal counts. Run python -I replay_contact.py."""
from pathlib import Path
from collections import defaultdict
from statistics import fmean
import csv,gzip,hashlib,importlib.util,math,sys
H=Path(__file__).resolve().parent
P=H/'contact'
if not P.is_dir():P=H.parent/'results/release/contact'
spec=importlib.util.spec_from_file_location('statistics_of_contrasts',H/'replay_evidence.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
def sheet(name):
    with (P/(name+'.csv')).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def presence(r,k='last'):return int(int(r[k])>0)
def difference(p,q):
    assert len(p)==len(q)
    return [x-y for x,y in zip(p,q)]
def credit(x,n):
    # Evaluate univariate projections of the Boolean table. The coefficients are exact
    # signed integers before division, with additive closure tested for every block.
    z=[]
    for j in range(n):
        s=0;b=1<<j
        for i in range(1<<n):
            if i&b:continue
            k=i.bit_count();s+=math.factorial(k)*math.factorial(n-1-k)*(x[i|b]-x[i])
        z.append(s)
    m=math.factorial(n)
    assert sum(z)==m*(x[(1<<n)-1]-x[0])
    return [w/m for w in z]
def run():
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    a.verify(P)
    expected={(r['kind'],r['context'],r['effect']):r for r in sheet('estimates')}
    assert len(expected)==104
    err=[]
    def record(kind,k,t,d,fam):
        ref=expected.pop((kind,str(k),t));s=a.summary([d],fam)
        for col in ('n','family','estimate','mcse','low','high'):
            e=abs(float(ref[col])-s[col]);assert e<2e-9,(kind,k,t,col,e);err.append(e)
        if kind=='paths' and t in ['total','injury','capture','meal'] or kind=='shapley' and t in ['width','arms']:
            print(kind,str(k),t,len(d),format(s['estimate'],'+.7f'),format(s['low'],'+.7f'),format(s['high'],'+.7f'))
    records=a.group(a.rows(P,'response'),['block','name','eighths'])
    ctrl={};order=None
    for (block,key,r),b in records.items():
        parts=a.group(b,['code']);v={}
        ids=None
        for (k,),vals in parts.items():
            u=[q['seed'] for q in vals]
            if ids is None:ids=u
            assert u==ids and len(set(u))==len(u)
            v[int(k)]=[presence(q) for q in vals]
        if int(block)==62:
            assert set(v)==set(range(10)) and key=='core'
            z=list(zip(*(credit(h,3) for h in zip(*(v[j] for j in range(8))))))
            for term,c in zip(['capture','injury','meal'],z):record('paths',r,term,c,24)
            for term,i,j in [('total',7,0),('capture_alone',1,0),('capture_last',7,6),('averaging_order',7,9),('same_law',8,0)]:
                record('paths',r,term,difference(v[i],v[j]),24)
            if r=='4':
                print('q=0.5 | event, pre-average:',sum(v[0]),sum(v[7]),'of',len(v[0]))
                assert (sum(v[0]),sum(v[7]))==(1714,2070)
        else:
            assert block=='63' and r=='4' and set(v)=={0,7}
            if order is None:order=ids
            assert ids==order
            ctrl[key]=difference(v[7],v[0])
    for key,d in ctrl.items():
        record('switch',key,'mean_vs_event',d,13)
        if key!='unchanged':record('switch',key,'interaction',difference(d,ctrl['unchanged']),13)
    m=a.group(a.rows(P,'skull'),['panel'])
    nat={q['panel']:q for q in sheet('skull_natural')}
    raw={};ids=None
    for (name,),b in m.items():
        u=[q['seed'] for q in b]
        if ids is None:ids=u
        assert u==ids and len(set(u))==len(b)==2048
        ok=[q for q in b if int(q['available'])>=6]
        exposed=[q for q in b if float(q['exposed'])>0]
        assert len(exposed)==int(nat[name]['exposed'])
        assert sum(presence(q) for q in b)==int(nat[name]['last'])
        for col in ['head','L','kg_body']:
            ref=float(nat[name]['mass_kg' if col=='kg_body' else col])
            avg=fmean(float(q[col])/float(q['exposed']) for q in exposed)
            assert abs(ref-avg)<1e-8,(name,col,ref,avg)
        group_means=list(zip(*(credit([presence(q,'m'+str(k)) for k in range(32)],5) for q in ok)))
        for term,g in zip(['width','neck','arms','updating','remainder'],group_means):
            record('shapley',name,term,g,378)
        for term,g in [('complete',ok),('policy',b)]:
            record('shapley',name,term,[presence(q,'m31')-presence(q,'m0') for q in g],378)
        v={'present':[int(float(q['exposed'])>0) for q in b]}
        for term in ['head','arm','mass','learn']:
            base=.24 if term=='learn' else 0.
            v[term]=[float(q[term])/float(q['exposed'])-base if float(q['exposed']) else 0. for q in b]
        raw[name]=v
    for name,v in raw.items():
        if name!='square_median':
            for term,arr in v.items():record('paired',name,term,difference(arr,raw['square_median'][term]),85)
    assert not expected
    print('PASS 104 contrasts and six natural panels. Largest statistical difference',format(max(err),'.3g'))
if __name__=='__main__':run()
