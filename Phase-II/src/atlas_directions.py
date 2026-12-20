"""Descriptive directional screen. No resimulation. Standard library only."""
from pathlib import Path
import gzip,csv,json,math,statistics,io,sys,hashlib
H=Path(__file__).resolve().parent
LOCAL=(H/'adults.csv.gz').exists()
A=H if LOCAL else H.parent/'results/release/directions'
S=json.loads((A/'traits.json').read_bytes());names=S['genes']
keys=names+['kg_body','L','A','G','coverage','absolute']
origin=S['initial']+[7206.495718438044,1.,1.,1.,1./(1.+math.exp(2.75)),1.]
width=[b-a for a,b in zip(S['lo'],S['hi'])]
def dist(a,b,skip=(),absolute=False):
    d=[(v-u)/w for i,(v,u,w) in enumerate(zip(a,b,width)) if i not in skip]
    return math.fsum(abs(x) if absolute else x*x for x in d)
def csv_buffer(rows):
    s=io.StringIO()
    w=csv.DictWriter(s,rows[0].keys(),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    return s.getvalue().encode()
def aggregate(weights,values):
    st=math.fsum(weights)
    return math.fsum(w*x for w,x in zip(weights,values))/st
def getrows():
    with gzip.open(A/'adults.csv.gz','rt',encoding='utf8',newline='') as f:
        b=list(csv.DictReader(f))
    rows={};labs={}
    for x in b:
        j=int(x['cell']);nr=int(float(x['n']))
        labs[j]=(x['food'],x['regime'],x['guild'])
        assert int(x['rep'])==len(rows.setdefault(j,[]))
        assert nr or not int(x['end'])
        obs=[float(x[k])/nr for k in keys] if nr else None
        rows[j].append((int(x['rep']),int(x['seed']),nr,int(x['end']),obs))
    assert len(rows)==72 and all(len(x)==128 for x in rows.values())
    return rows,labs
def compute(verbose=False):
    rows,labs=getrows();stats=[];target={};cases=[]
    for j,grp in rows.items():
        food,regime,guild=labs[j]
        a=[x for x in grp if x[2]]
        n=len(a)
        center=[]
        for k,base,values in zip(keys,origin,zip(*(x[-1] for x in a))):
            mm=statistics.mean(values);me=statistics.median(values)
            delta=mm-base;se=statistics.stdev(values)/math.sqrt(n)
            w=aggregate([x[2] for x in a],values)
            nplus=sum(v>base for v in values)
            loo_up=(math.fsum(values)-min(values))/(n-1)
            loo_lo=(math.fsum(values)-max(values))/(n-1)
            stats.append(dict(cell=j,food=food,regime=regime,guild=guild,n=n,variable=k,origin=base,mean=mm,delta=delta,
                 se=se,lower5=mm-5*se,upper5=mm+5*se,median=me,adult_weighted=w,positive=nplus,loo_low=loo_lo,loo_high=loo_up))
            center.append(mm)
        target[j]=center
    brief=[]
    for k,base in zip(keys,origin):
        allk=[x for x in stats if x['variable']==k]
        for which in ['all','HR','usual','thin','delayed']:
            v=[r for r in allk if which=='all' or which in (r['guild'],r['food'])]
            assert len(v) in (72,12,24)
            ys=[r['mean'] for r in v]
            n=lambda col,op:sum(op(x[col],base) for x in v)
            more=lambda col:n(col,float.__gt__)
            less=lambda col:n(col,float.__lt__)
            brief.append(dict(variable=k,subset=which,total=len(v),origin=base,min=min(ys),mid=statistics.median(ys),max=max(ys),
                higher=more('mean'),lower=less('mean'),plus5=more('lower5'),minus5=less('upper5'),plus_w=more('adult_weighted'),
                minus_w=less('adult_weighted'),plus_m=more('median'),minus_m=less('median'),plus_loo=more('loo_low'),minus_loo=less('loo_high'),
                positive_rows=sum(x['positive'] for x in v),nonempty=sum(x['n'] for x in v)))
    # Post-hoc display. Select only coevolving communities; use all coordinates on inherited scales.
    js=[j for j in target if labs[j][2]=='HR']
    assert len(js)==12
    group=lambda q:list(map(statistics.median,zip(*(target[j] for j in q))))
    median=group(js)
    rank=lambda idx,centre,skip=(),absolute=False:sorted((dist(target[j],centre,skip,absolute),j) for j in idx)
    order=rank(js,median)
    central=order[0][1]
    chosen=[central]+[j for j in js if labs[j][1]==labs[central][1] and j!=central]
    assert len(chosen)==3
    for score,j in order:
        trials=sorted((dist(y,target[j]),r,s,n,m,y) for r,s,n,m,y in rows[j] if m>0)
        gap,r,s,n,m,y=trials[0]
        cases.append(dict(cell=j,food=labs[j][0],regime=labs[j][1],rank=len(cases)+1,distance=score,
               selected=chosen.index(j)+1 if j in chosen else 0,n_world=len(trials),rep=r,seed=s,n=n,recruits=m,gap=gap,
               **dict(zip(keys,y))))
    sensitivity=[]
    for label,centre,sk,ab in [('reference',median,[],False),('median72',group(list(rows)),[],False),
         ('L1',median,[],True),('body_only',median,range(15,26),False),
         ('without_mass',median,[0],False),('without_arm',median,range(3,7),False)]+[
           ('omit_'+k,median,[i],False) for i,k in enumerate(names)]:
        ls=[x[1] for x in rank(js,centre,sk,ab)]
        sensitivity.append(dict(metric=label,first=ls[0],second=ls[1],central_rank=ls.index(central)+1))
    if verbose:
        for x in brief:
            if x['subset']!='all':continue
            print('%-10s %7.3f %7.3f %7.3f +%2d -%2d ±5 +%2d -%2d med +%2d -%2d'%(x['variable'],x['min'],x['mid'],x['max'],x['higher'],x['lower'],x['plus5'],x['minus5'],x['plus_m'],x['minus_m']))
        print([(x['cell'],x['rep'],x['food'],x['regime'],round(x['L'],3),round(x['kg_body'])) for x in cases if x['selected']])
        print('alternatives',[x['first'] for x in sensitivity[:6]], 'LOO',sum(x['first']==central for x in sensitivity[6:]))
    return {'directions':stats,'overview':brief,'candidates':cases,'weighting':sensitivity}
def check(name,actual):
    old=list(csv.DictReader((A/(name+'.csv')).open(encoding='utf8',newline='')))
    assert len(old)==len(actual) and list(old[0])==list(actual[0])
    for r,b in zip(actual,old):
        for k,v in r.items():
            if isinstance(v,float):
                assert math.isclose(v,float(b[k]),abs_tol=2.e-10,rel_tol=2.e-12),(name,k,v,b[k])
            else:assert b[k]==str(v)
def main():
    if not __debug__:raise ValueError('Assertions required')
    if (H/'MANIFEST.csv').exists():
        for r in csv.DictReader((H/'MANIFEST.csv').open(encoding='utf-8',newline='')):
            assert hashlib.sha256((H/r['path']).read_bytes()).hexdigest()==r['sha256']
    out=compute('--verbose' in sys.argv)
    for label,t in out.items():
        if '--issue' in sys.argv and not LOCAL:(A/(label+'.csv')).write_bytes(csv_buffer(t))
        check(label,t)
    print('PASS',sum(map(len,out.values())),'records; 72 settings by 32 measures; centre',out['candidates'][0]['cell'])
if __name__=='__main__':main()