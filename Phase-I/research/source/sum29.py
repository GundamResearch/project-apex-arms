"""Paired two-second endpoint, retained denominator, mesh and span sensitivity."""
from make29 import *
from report21 import CELLS
from collections import defaultdict
def groups29(f,points=5,side=0,span=1100):
    rows=csvin(f)
    return {(q['source'],q['body'],q['case'],q['region'],q['law'],q['shaft']):float(q['peak'])for q in rows
            if int(q['points'])==points and int(q['side'])==side and int(q['span'])==span}
def panels(study,include):
    base=csvin(f'26_{study}_fine_peaks.csv')
    yield 'six',1100,{(q['body'],q['body'],q['case'],q['region'],q['law'],q['shaft']):float(q['peak'])for q in base}
    for grid in include:
        f=f'29_{study}_{grid}'
        yield grid,1100,groups29(f+'_main_peaks.csv')
        if grid in 'bc':
            for span in (550,2200,4400):
                yield grid,span,groups29(f+'_length_peaks.csv',span=span)
        if grid=='c':
            for h,n,s in [('dense',9,0),('left',5,-1),('right',5,1)]:
                yield h,1100,groups29(f+'_sample_peaks.csv',points=n,side=s)
def summary(study,include):
    comp=[];table=[];conv=[];records={}
    cases=csvin(f'live{study}/settings.csv')
    for method,span,data in panels(study,include):
        assert data
        tag=dict(study=study,grid=method,span=span)
        records[method,span]=data
        acts=defaultdict(list)
        for k,v in data.items():acts[k[:-1]].append(v)
        assert all(len(z)==2 for z in acts.values())
        db={k:max(v)for k,v in acts.items()}
        for src,b in sorted({k[:2]for k in db}):
            if b=='S15':continue
            scores=[]
            for r in cases:
                c=r['case']
                base=[];test=[]
                for j,l in CELLS:
                    a='S15','S15',c,j,l;d=src,b,c,j,l
                    if a not in db or d not in db:break
                    base.append(db[a]);test.append(db[d])
                if len(test)!=4:continue
                q=np.array(test)/base
                rec=dict(**tag,loads='own' if src==b else src,body=b,case=c,block=r['block'],base=max(base),test=max(test),
                    whole=max(test)/max(base),worst=q.max(),thigh=max(q[:2]),shank=max(q[2:]),
                    lower=int(q.max()<1.),safe=int(max(test)<=100),both=int(q.max()<1. and max(test)<=100),
                    **{j+'_'+l:t for (j,l),t in zip(CELLS,q)})
                scores.append(rec);comp.append(rec)
            def v(k):return np.array([q[k]for q in scores])
            stat=dict(**tag,loads='own'if b==src else src,body=b,N=len(cases),observed=len(scores),lower=sum(v('lower')),
                whole_lower=sum(v('whole')<1.),safe=sum(v('safe')),both=sum(v('both')),thigh=sum(v('thigh')<1.),
                shank=sum(v('shank')<1.),median_S=np.median(v('base')),median_test=np.median(v('test')),
                ratio=np.median(v('whole')),median_thigh=np.median(v('thigh')),median_shank=np.median(v('shank')),
                median_worst=np.median(v('worst')),nearest=min(abs(v('worst')-1)),largest=max(v('worst')),
                closest_MPa=min(abs(v('test')-100.)),minimum=min(v('test')),maximum=max(v('test')))
            table.append(stat)
            if src==b and span==1100 and method in ('six','a','b','c','d'):
                print(study,b,method,'lower',stat['lower'],'of',stat['N'],'100',stat['safe'],
                      'worst %.4f, med %.2f, ratio %.4f'%(stat['median_worst'],stat['median_test'],stat['ratio']))
    for ((a,l),(b,r))in [
        (('a',1100),('b',1100)),(('b',1100),('c',1100)),(('c',1100),('d',1100)),
        (('b',550),('c',550)),(('b',2200),('c',2200)),(('b',4400),('c',4400)),
        (('c',1100),('dense',1100)),(('c',1100),('left',1100)),(('c',1100),('right',1100)),
        (('six',1100),('c',1100)),(('six',1100),('c',4400)),(('six',1100),('c',550))]:
        if (a,l) not in records or (b,r) not in records:continue
        u=records[a,l];v=records[b,r]
        def flags(name,length,keys):
            return {(q['loads'],q['body'],q['case']):q for q in comp if q['grid']==name and q['span']==length and q['body']in keys}
        for body in ['all']+sorted({k[1]for k in u}):
            choices=set(k[1]for k in u)if body=='all'else{body}
            x=flags(a,l,choices);y=flags(b,r,choices)
            overlap=set(x)&set(y)
            for region in ('both','thigh','shank'):
                seq=[k for k in u if k[1]in choices and k in v and (region=='both'or region==k[3])]
                if not seq:continue
                delta=np.array([u[k]-v[k]for k in seq]);ratio=np.array([u[k]/v[k]-1. for k in seq])
                conv.append(dict(study=study,grid1=a,span1=l,grid2=b,span2=r,body=body,region=region,series=len(seq),
                    peak_error_MPa=max(abs(delta)),max_relative=max(abs(ratio)),q95_relative=np.quantile(abs(ratio),.95),
                    median_relative=np.median(abs(ratio)),pairs=len(overlap)if region=='both'else'',
                    relative_changed=sum(x[k]['lower']!=y[k]['lower']for k in overlap)if region=='both'else'',
                    absolute_changed=sum(x[k]['safe']!=y[k]['safe']for k in overlap)if region=='both'else''))
    if conv:csvout(f'29_{study}_convergence.csv',conv)
    csvout(f'29_{study}_summary.csv',table)
    csvout(f'29_{study}_cases.csv',comp)
if __name__=='__main__':summary(int(sys.argv[1]),sys.argv[2]if len(sys.argv)>2 else 'abc')
