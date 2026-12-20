"""Simultaneous pressure limits in the published scalar lever model.
Only the Python standard library and forces_table.py are required.
Use the original CC BY 4.0 Gignac & Erickson (2017) supplementary workbook.
All strict comparisons and ratios in this script are made with fractions.
"""
from forces_table import *
from itertools import combinations
from collections import defaultdict
from math import ceil
D=tuple(range(1,38,6))
SOURCES=('published','label','scaled','scaled_label')
CRIT=(65,71)
def sets(xs,k=1):
    for j in range(k,len(xs)+1):yield from combinations(xs,j)
def capacity(columns,depths):
    return 1/sum((t['cost'][d] for t,d in zip(columns,depths)),Q())
def profiles(path,mode):
    assert mode in SOURCES
    (r,_),(s,_)=readbook(path)
    names=[s['A'+str(i)] for i in range(4,11)]
    sides=mode in ['published','scaled'];scaling=mode in ['scaled','scaled_label']
    out=defaultdict(list)
    # Infer the lever actually used from all seven (A,p) rows. Resolve neither anatomical side.
    for c in LETTERS[1:]:
        if c+'65' in s:name=s[c+'65']
        i=names.index(name)
        b=s['N'+str(i+16)]
        m=b if not scaling or not i else (2*s['B'+str(i+4)]/s['B4'])*sum(s[v+'16']*s[v+str(i+4)] for v in MUS)
        lab=s[c+'66'].lower()
        side=lab[0];tooth=lab[6]
        area={d:s[c+str(53+j)] for j,d in enumerate(D)}
        p=[s[c+str(67+j)] for j in range(7)]
        flex={v:s[v+str(i+28)] for v in 'EFGKLM'}
        true=[v for v,L in flex.items() if all(small(p[j]*area[d]-b/L) for j,d in enumerate(D))]
        marker=[v for v in flex if s[v+'39'].lower().startswith(side+' m'+tooth+' ')]
        assert len(true)==len(marker)==1
        v=(true if sides else marker)[0]
        L=flex[v];cost={d:L*area[d]/m for d in D}
        assert all(cost[d]<cost[d+6] for d in D[:-1])
        out[name].append(dict(specimen=name,code=c,site=s[v+'39'].split(' (')[0].lower(),
                label=side+' m'+tooth,clear=s[c+'60']=='—',area=area,arm=L,torque=m,cost=cost))
    assert len(out)==7 and sum(map(len,out.values()))==29
    return out
def classify(columns,side='label'):
    p=[item[side] for item in columns]
    if len(p)==1:return 'single'
    if len(set(v[0] for v in p))>1:return 'bilateral'
    if len(p)==2 and abs(int(p[0][-1])-int(p[1][-1]))==1:return 'adjacent'
    return 'separated'
def names_of(x):
    return dict(specimen=x[0]['specimen'],key='+'.join(v['code'] for v in x),
       positions='+'.join(v['label'] for v in x),force_sites='+'.join(v['site'] for v in x))
def depth_limit(x,t,fixed=Q()):
    """Single common depth, including possible earlier fixed cost charged elsewhere."""
    # Last feasible recorded depth at target t, first failing one and piecewise-linear estimate.
    ratio=lambda d:fixed+sum((t*j['cost'][d] for j in x),Q())
    last=None
    for d in D:
        if ratio(d)>1:
            if last is None:return dict(last='',next=d,linear='',bound='below')
            z=last+(d-last)*(1-ratio(last))/(ratio(d)-ratio(last))
            assert last<=z<d
            return dict(last=last,next=d,linear=z,bound='bracket')
        last=d
    return dict(last=last,next='',linear='',bound='at_least')
def allsites(sites,mode):
    for specimen,items in sites.items():
        for x in sets(items):
            k=len(x)
            kind=classify(x)
            for d in D:
                p=capacity(x,[d]*k)
                # primal allocation & dual cost sum
                u=[p*a['cost'][d] for a in x]
                assert sum(u)==1
                assert min(v*a['torque']/(a['arm']*a['area'][d]) for v,a in zip(u,x))==p
                yield dict(mode=mode,**names_of(x),size=k,kind=kind,unambiguous=int(not any(v['code'] in ['Q','AB'] for v in x)),
                     unmarked=int(all(t['clear'] for t in x)),mm=d,limit_MPa=p,
                     equal_moment_MPa=1/(k*max(t['cost'][d] for t in x)),
                     at65=int(p>=65),at71=int(p>=71),required65=65/p,required71=71/p,
                     optimal_shares=' '.join('%.9f'%a for a in u))
def varying(sites,mode):
    for specimen,items in sites.items():
        for group in combinations(items,2):
            kind=classify(group)
            a,b=group
            for d,e in product(D,D):
                p=capacity(group,[d,e])
                yield dict(mode=mode,**names_of(group),kind=kind,unambiguous=int(not any(v['code'] in ['Q','AB'] for v in group)),
                     mm_first=d,mm_second=e,limit_MPa=p,at65=int(p>=65),at71=int(p>=71),
                     share_first=p*a['cost'][d],required65=65/p,required71=71/p)
def stagger(sites,mode):
    for spec,items in sites.items():
        for group in combinations(items,2):
            kind=classify(group)
            for target in CRIT:
                for a,b in [group,group[::-1]]:
                    # Condition on one tooth being at 25 mm and requiring full nominal pressure.
                    # Factor applied to its moment while the other is at 25 mm.
                    f=target*a['cost'][25];g=target*b['cost'][25]
                    relax=(1-g)/f
                    y=depth_limit([b],target,f)
                    yield dict(mode=mode,**names_of([a,b]),kind=kind,unambiguous=int(not any(v['code'] in ['Q','AB'] for v in group)),
                         target=target,first25=f,second25=g,**y,max_fraction_first_if_second25=relax,
                         first_alone_ok=int(f<=1),second_alone_ok=int(g<=1),both_in_sequence=int(max(f,g)<=1))
def upper(d,which):
    return max(d,key=lambda q:q[which])
def summaries(sites,mode):
    result=[]
    getgroups=lambda a:[c for x in a.values() for c in combinations(x,2)]
    pairs=getgroups(sites)
    for name in ['all','one_side','adjacent','clean','invariant','adjacent_clean_side','BHI3033']:
        groups=[g for g in pairs if (name=='all' or name=='one_side' and classify(g)!='bilateral' or
            name=='adjacent' and classify(g)=='adjacent' or name=='clean' and all(x['clear'] for x in g) or
            name=='invariant' and all(x['code'] not in ['Q','AB'] for x in g) or
            name=='adjacent_clean_side' and classify(g)=='adjacent' and all(x['code'] not in ['Q','AB'] for x in g) or
            name=='BHI3033' and g[0]['specimen']=='BHI 3033')]
        assert groups
        for t in CRIT:
            for d in D:
                score=lambda g:capacity(g,(d,d))
                a=max(groups,key=score);p=score(a)
                y=depth_limit(a,t)
                f=1-p/t
                result.append(dict(mode=mode,sample=name,target=t,depth=d,**names_of(a),eligible=len(groups),
                     pass_count=sum(score(g)>=t for g in groups),limit_MPa=p,extra_moment_pct=100*(t/p-1),
                     joint_cost_discount_pct=100*f,**y))
    return result
def counts(groups,mode):
    rows=[]
    for label,choose in [('all',lambda a:True),('unmarked',lambda a:a['clear']),
          ('side_unambiguous',lambda a:a['code'] not in ['AB','Q'])]:
        for t in CRIT:
            for d in D:
                cut=[(k,[1/item['cost'][d] for item in g if choose(item)]) for k,g in groups.items()]
                cut=[(k,q) for k,q in cut if q]
                N=sum(len(q) for k,q in cut)
                n=sum(sum(v>t for v in q) for k,q in cut)
                r=[Q(sum(v>t for v in q),len(q)) for _,q in cut]
                lo=[Q(n-sum(v>t for v in q),N-len(q)) for k,q in cut]
                rows.append(dict(mode=mode,sample=label,target=t,mm=d,n=n,total=N,equal_specimen=sum(r)/len(r),
                    best_in=sum(v>0 for v in r),all_in=sum(v==1 for v in r),number=len(r),
                    min_with_two_missing=Q(n,N+2) if label=='all' else '',max_with_two_missing=Q(n+2,N+2) if label=='all' else '',
                    omit_min=min(lo),omit_max=max(lo)))
    return rows
def task(path,d):
    a=audit(path,d)
    rows=[];var=[];lag=[];win=[];counts0=[];brackets=[];sitecounts=[]
    for mode in SOURCES:
        profiles0=profiles(path,mode)
        batch=list(allsites(profiles0,mode));rows+=batch
        assert sum(v['size']==2 and v['mm']==25 for v in batch)==56
        win+=summaries(profiles0,mode)
        var.extend(varying(profiles0,mode));lag.extend(stagger(profiles0,mode))
        counts0+=counts(profiles0,mode)
        for name,g in profiles0.items():
            for t in CRIT:
                for x in sets(g):
                    if len(x)>2:continue
                    brackets.append(dict(mode=mode,**names_of(x),kind=classify(x),target=t,**depth_limit(x,t)))
                for mm in D:
                    Y=sorted(1/a['cost'][mm] for a in g)
                    sitecounts.append(dict(mode=mode,specimen=name,target=t,depth=mm,
                       assigned=sum(v>t for v in Y),sites=len(Y),smallest_MPa=min(Y),largest_MPa=max(Y),
                       concurrent=max([len(x) for x in sets(g) if capacity(x,[mm]*len(x))>=t]+[0])))
    for name,table in [('limits',rows),('stagger',lag),('summary',win),('unequal',var),('single',counts0),
                      ('depths',brackets),('per_specimen',sitecounts)]:
        save(d/(name+'.csv'),table)
    out=[]
    for mode in SOURCES:
        w=next(v for v in win if v['depth']==25 and v['target']==65 and v['mode']==mode and v['sample']=='all')
        out.append(dict(mode=mode,maximum=float(w['limit_MPa']),pair=w['key'],n=w['eligible'],k=w['pass_count']))
    checks=dict(subsets=len(rows)//(len(SOURCES)*len(D)),bounds=len(rows),unequal=len(var),pairs_at25=out)
    (d/'concurrent.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(checks,indent=2))
if __name__=='__main__':
    here=Path(__file__).resolve().parent
    local=(here/FILE).is_file()
    src=here/FILE if local else here.parent/'data'/'raw'/FILE
    out=here/'audit' if local else here.parent/'results'/'cranial'/'book'
    task(Path(sys.argv[1]) if len(sys.argv)>1 else src,Path(sys.argv[2]) if len(sys.argv)>2 else out)