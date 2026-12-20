"""Trial summaries, independent OLS and finite joint-peak envelopes for CS1.
One replica geometry does not supply the cross sections of a different specimen.
"""
from cranial_audit import *
from itertools import combinations,permutations
from math import comb
from fractions import Fraction as Q
from collections import Counter
IND=G/'indent'
DEST=PATH/'indent'
def raw():
    for r in readcsv(IND/'sources.csv'):
        assert sha(IND/r['file'])==r['sha256']
    doc=ET.parse(IND/'peterson2021.xml')
    rows=[[''.join(c.itertext()).replace(',','') for c in t] for t in doc.findall('.//table-wrap//tbody/tr')]
    z=openpyxl.load_workbook(IND/'peerj-09-11450-s001.xlsx',data_only=True,read_only=True)
    assert z.sheetnames==['Trials']
    table=list(z['Trials'].values)
    assert not any(any(c is not None for c in r) for r in table[24:])
    assert all(all(c is None for c in r[14:]) for r in table)
    assert len(rows)==17
    data=[]
    for k in range(2,24):
        i=table[k];n=int(i[0])
        a=dict(trial=n,element=i[1],speed=i[3],peak=i[7],displacement=i[8],length=i[9],width=i[10],depth=i[11],thickness=i[12],
             at_range=i[7]>=10000,fracture='',article_row='')
        if n<=17:
            assert i[3]==1
            # Match the separately sorted study table by force, check against other columns.
            ids=[u for u,r in enumerate(rows) if float(r[4])==i[7]]
            assert len(ids)==1
            j=ids[0];r=rows[j]
            assert i[12]==float(r[3]) and i[9]==float(r[0]) and i[10]==float(r[1])
            assert float(str(i[11]).replace('~',''))==float(r[2])
            a['fracture']=r[5];a['article_row']=j+1
        data.append(a)
    assert len({r['article_row'] for r in data[:17]})==17
    dump(DEST/'trials.csv',data)
    return data
def fit(rows):
    # Retain the decimal inputs exactly as read for a second implementation.
    x=[Q(str(r['thickness'])) for r in rows]
    y=[Q(str(r['peak'])) for r in rows]
    n=len(x);a=sum(x)/n;b=sum(y)/n
    sx=sum((v-a)**2 for v in x);sy=sum((v-b)**2 for v in y)
    dot=sum((v-a)*(u-b) for v,u in zip(x,y))
    slope=dot/sx;intercept=b-slope*a
    X=np.c_[np.ones(n),np.array(x,float)]
    raw=np.array(y,float)
    beta=np.linalg.lstsq(X,raw,rcond=None)[0]
    formula=[float(intercept),float(slope)]
    assert np.max(abs(beta-formula))<1.e-8
    out=dict(n=n,min_mm=float(min(x)),max_mm=float(max(x)),slope=float(slope),intercept=float(intercept),
                 r2=float(dot**2/(sx*sy)))
    influence=[]
    for mark in ['0.4','7.5']:
        v=Q(mark)
        w=[1/Q(n)+(v-a)*(u-a)/sx for u in x]
        assert sum(w)==1 and sum(i*j for i,j in zip(w,y))==intercept+slope*v
        out['prediction_'+mark]=float(intercept+slope*v)
        out['in_span_'+mark]=int(min(x)<=v<=max(x))
        for r,z in zip(rows,w):
            influence.append(dict(trial=r['trial'],mark=mark,weight=float(z),exact=str(z)))
    return out,influence
def assess(trials):
    rows=[];deriv=[];loo=[]
    for c,b in [('complete',trials),('no_marked_fracture',[r for r in trials if r['fracture']=='No'])]:
        for k,g in [('all',b),('below_nominal',[r for r in b if not r['at_range']])]:
            obs,h=fit(g)
            rows.append(dict(sample=c,range=k,**obs))
            deriv+=[dict(sample=c,range=k,**z) for z in h]
            for r in g:
                u,_=fit([q for q in g if q!=r])
                loo.append(dict(sample=c,range=k,removed=r['trial'],**u))
    for j,values in [(0,[637.41,860.62,.5361]),(2,[628.48,555.72,.6346])]:
        for k,dp,expected in zip(['slope','intercept','r2'],[2,2,4],values):
            assert round(rows[j][k],dp)==expected
    assert [round(rows[0]['prediction_'+s],2) for s in ['0.4','7.5']]==[1115.58,5641.19]
    dump(DEST/'fits.csv',rows)
    dump(DEST/'influence.csv',deriv)
    dump(DEST/'delete_one.csv',loo)
    return rows
def loads(trials):
    d=pd.read_csv(PATH/'profiles.csv',dtype={'label_arm':str,'stored_M':str})
    d=d[d.specimen=='BHI 3033']
    arms=[(r.code,Q(r.label_arm)) for r in d.itertuples()]
    cap=Q(d.stored_M.iloc[0])
    results=[]
    for a,b in combinations(trials,2):
        for (u,g),(v,h) in permutations(arms,2):
            x=Q(str(a['peak']))*g;y=Q(str(b['peak']))*h
            lo=max(x,y);hi=x+y
            results.append(dict(first=a['trial'],second=b['trial'],first_position=u,second_position=v,
                over_nominal=int(a['at_range'] or b['at_range']),low_Nm=float(lo/100),high_Nm=float(hi/100),
                code='always' if hi<=cap else 'never' if lo>cap else 'timing'))
    assert len(results)==comb(17,2)*6*5
    dump(DEST/'timing.csv',results)
    summary=[]
    for k,z in [('all',results),('below_nominal',[r for r in results if not r['over_nominal']])]:
        c=Counter(r['code'] for r in z)
        summary.append(dict(sample=k,n=len(z),always=c['always'],never=c['never'],timing=c['timing'],
                            max_low=max(r['low_Nm'] for r in z),max_high=max(r['high_Nm'] for r in z)))
    return summary
def run():
    z=raw()
    detail=dict(trials=len(z),slow=17,fast=5,nominal_N=10000,near_or_above=[r['trial'] for r in z if r['at_range']],
        regressions=assess(z[:17]),levers=loads(z[:17]))
    put(DEST/'checks.json',detail)
    print(detail['levers'])
if __name__=='__main__':run()