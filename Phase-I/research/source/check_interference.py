"""Verify same-history stress superposition and the convexity diagnostic.
Use Python -B -S. Only Python standard library and the local peak tables.
"""
from check_forces import *
def checked(n):
    original='29_31_d_main_peaks.csv'if n==31 else '33_solid_peaks.csv'
    def key(q):return (q['source'],q['body'],q['case'],q['law'],q['shaft'])
    records=read(original)if (DATA/original).exists()else itertools.chain.from_iterable(read('live33/solid/K'+str(i)+'/peak.csv')for i in range(1,5))
    base={key(q):q for q in records if q.get('arm','K')=='K'and q.get('hz','5')=='5'and q.get('window','2')=='2'}
    packs=defaultdict(dict);largest=0;trials=0;paired=0;branches=defaultdict(dict)
    for r in read(f'35_{n}_peaks.csv'):
        u,v,w=[float(r[k])for k in ('baseline_sq','cross_term','lateral_sq')]
        a=float(r['alpha'])
        h=stress(r,'d');trials+=1
        same(u+v*a+w*a*a,h*h,'quadratic identity')
        require(u>=0 and w>=0 and v*v<=4*u*w+1e-6,'Cauchy inequality')
        if a==1. and key(r)in base:
            ref=base[key(r)]
            require(r['load_sha']==ref['load_sha'],'load hash')
            largest=max(largest,abs(float(ref['peak'])-h));paired+=1
            same(ref['peak'],h,key(r))
        k=(r['source'],r['body'],r['case'])
        require((r['law'],r['shaft']) not in packs[k,a],k)
        packs[k,a][(r['law'],r['shaft'])]=r
        branches[k][a]=True
    cases=[];lines=[];summary=[]
    pairs=sorted(set(k[:2]for k in branches))
    for src,b in pairs:
        ids=sorted(k for k in branches if k[:2]==(src,b))
        require(len(ids)==(32 if n==31 else 64),'case count')
        scales=sorted(branches[ids[0]])
        batch=[];traces=defaultdict(list)
        for k in ids:
            require(scales==sorted(branches[k]),'scale list')
            peaks={}
            for a in scales:
                require(len(packs[k,a])==8,'sides and cells')
                top=max(packs[k,a].values(),key=lambda q:float(q['peak']))
                traces[a].append(float(top['peak']))
                peaks[a]=top
            def f(a):return float(peaks[a]['peak'])
            for a,x,y in zip(scales,scales[1:],scales[2:]):
                require((f(x)-f(a))/(x-a)<=(f(y)-f(x))/(y-x)+1e-7,'convex response')
            q=peaks[0.]
            cross=float(q['cross_term']);lat=float(q['lateral_sq'])
            at0=sqrt(float(q['baseline_sq'])+cross+lat)
            require(at0<=f(1)+1.e-7,'re-evaluated site exceeded maximum')
            if f(1)<f(0):require(cross+lat<1.e-6,'cancellation')
            r=dict(study=n,source=src,body=b,case=k[2],block=q['block'],zero=f(0),one=f(1),reverse=f(-1)if -1. in peaks else '',
               change=f(1)-f(0),ratio=f(1)/f(0),falls=int(f(1)<f(0)),rises=int(f(1)>f(0)),
               noV_region=q['region'],own_region=peaks[1.]['region'],noV_step=q['step'],own_step=peaks[1.]['step'],
               noV_shaft=q['shaft'],own_shaft=peaks[1.]['shaft'],law0=q['law'],law1=peaks[1.]['law'],
               cross=cross,lateral=lat,at_old_site=at0,old_site_diff=at0-f(0),relocation=f(1)-at0)
            cases.append(r);batch.append(r)
        for a,vals in sorted(traces.items()):
            lines.append(dict(study=n,source=src,body=b,alpha=a,median=median(vals),minimum=min(vals),maximum=max(vals),
                             n=len(vals),safe=sum(x<=100 for x in vals)))
        s=dict(study=n,source=src,body=b,count=len(batch),
               falls=sum(q['falls']for q in batch),rises=sum(q['rises']for q in batch),
               switch_region=sum(q['noV_region']!=q['own_region']for q in batch),
               switch_law=sum(q['law0']!=q['law1']for q in batch),
               **{'med_'+name:median(q[name]for q in batch)for name in ('zero','one','ratio','change','cross','lateral','old_site_diff','relocation')},
               closest=min(abs(q['change'])for q in batch))
        summary.append(s)
        print(n,src,'on',b,'falls',s['falls'],'rises',s['rises'],'of',s['count'],'median change %.3f MPa'%s['med_change'])
    return cases,lines,summary,dict(study=n,n=trials,original_pairs=paired,max_abs_MPa=largest)
def main():
    studies=[31,33] if (DATA/'35_33_peaks.csv').exists()else[31]
    cases=[];summaries=[];lines=[];checks=[]
    for n in studies:
        u,v,w,z=checked(n);cases+=u;lines+=v;summaries+=w;checks.append(z)
    if '--build'in sys.argv and BASE.name=='research':
        write('35_cases.csv',cases);write('35_curves.csv',lines);write('35_summary.csv',summaries);write('35_checks.csv',checks)
    else:
        expected=list(read('35_cases.csv'));require(len(expected)==len(cases),'case count')
        for a,b in zip(expected,cases):
            for k,v in b.items():
                if isinstance(v,float):same(a[k],v,k)
                else:require(str(v)==a[k],k)
    print('PASS. Peak identities, convexity and load matching.',checks)
if __name__=='__main__':main()
