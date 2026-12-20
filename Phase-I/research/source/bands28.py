"""Bandwidth test. Real filtered load histories, not synthetic impulses.
An unfiltered sample still contains the discretization-dependent contact spike.
"""
from read27 import *
from scipy.signal import butter,sosfilt
from collections import defaultdict
from report21 import CELLS
BANDS=(3.,4.,5.,6.,7.5,10.,15.,25.,0.)
def folder28(study):
    return OUT/f'live{study}'
def inputs28(study):
    f=folder28(study)
    v=[jread(f/'runs'/r['trial']/'meta.json')for r in jread(f/'lock.json')['jobs']if r['arm']=='K']
    assert all(r['us']==50 and r['converged']for r in v)
    return v
def read28(r):
    path=folder28(int(r['study']))/'runs'/r['trial']/'loads.npz'
    assert sha(path)==r['load_sha']
    with np.load(path)as src:return src['wrench']
def wrenches28(v,X,j,b):
    out=[];ids=[]
    A=fixed27(b,j)['A']
    for q,x in zip(v,X):
        for i,shaft in enumerate(s.NAMES):
            if shaft not in (j,j-3):continue
            w=x[:,i,:].copy()
            if shaft<3:w[:,[1,3,5]]*=-1.
            w[:,0]/=A
            out.append(w);ids.append((q,shaft))
    return ids,np.stack(out)
@lru_cache(48)
def basis(b,j,n,nr):
    return NewSix(b,j,.3,n).matrices(nr,'area')[1]
def collect28(study,scope='all',pilot=False):
    runs=inputs28(study)
    bodies=sorted(set(x['body'] for x in runs))
    fine=scope=='fine';n,nr=(4096,17)if fine else(2048,9)
    label=f'28_{study}_{scope}'if not pilot else '28_pilot'
    costs=[];out=[];t=time.perf_counter()
    with Meter(label,.65)as meter:
        for src in ['S15']+sorted(set(bodies)-{'S15'}):
            run=[dict(x,study=study)for x in runs if x['body']==src and x['two_seconds']]
            if pilot:run=run[:4]
            with ThreadPoolExecutor(5)as pool:loads=np.stack(list(pool.map(read28,run)))
            assert loads.shape==(len(run),40000,4,6)
            bench=bodies if src=='S15'else[src]
            if pilot:bench=['S15']
            for freq in BANDS:
                meter.stage=src+'_'+str(freq)
                if freq>0:
                    sos=butter(2,freq,fs=20000,output='sos')
                    with ThreadPoolExecutor(4)as pool:X=list(pool.map(lambda z:sosfilt(sos,z,axis=0),loads))
                else:X=loads
                for j in REGIONS:
                    for b in bench:
                        ids,z=wrenches28(run,X,j,b)
                        F=basis(b,j,n,nr)
                        stride=200 if 0<freq<10 else(60 if freq else 24)
                        v,cost=s.temporal(z,F,stride,True)
                        tag=dict(study=study,arm='K',source=src,body=b,region=REGIONS[j],Hz=freq,n=n,radii=nr)
                        for i,(q,shaft)in enumerate(ids):
                            k=int(v['site'][i])
                            row={a:x[i]for a,x in v.items()}
                            out.append(dict(**tag,case=q['case'],block=q['block'],law=q['law'],shaft=shaft,
                                layer=(k//n)%nr,angle=k%n,component=k//(n*nr),**row))
                        costs.append(dict(**tag,**cost))
                print(study,scope,src,freq,len(out),'elapsed %.1f'%(time.perf_counter()-t),flush=True)
            del loads,X
            csvout(label+'_peaks.csv',out);csvout(label+'_cost.csv',costs)
            if pilot:break
    print('Series',len(out),'visits',sum(c['visits']for c in costs),'max GPU discrepancy',max(c['err']for c in costs),flush=True)
def summarize28(study):
    def index(r):return r['body'],r['case'],r['law'],r['shaft']
    def get(scope):return csvin(f'28_{study}_{scope}_peaks.csv')
    baseline={index(q):q for q in csvin(f'26_{study}_core_peaks.csv') if q['arm']=='K'and q['n']=='2048'}
    comp=[];summary=[]
    cases=csvin(folder28(study)/'settings.csv')
    tables=[]
    for run in ('all','fine'):
        rows=get(run);db=defaultdict(list);table={}
        targets=sorted({r['body']for r in rows})
        for r in rows:
            key=(r['source'],r['body'],r['case'],r['region'],r['law'],float(r['Hz']))
            db[key].append(r)
            table[key+(r['shaft'],)]=r
        if run=='all':
            a=[r for r in rows if r['source']==r['body']and float(r['Hz'])==5]
            err=max(abs(float(r['peak'])-float(baseline[index(r)]['peak']))for r in a)
            assert len(a)==len(baseline)and err<1.e-6
            print('Overlap',len(a),'error',err)
        tables.append(table)
        assert all(len(x)==2 for x in db.values())
        p={k:max(float(u['peak'])for u in pair)for k,pair in db.items()}
        for b in targets:
            for source in ('own','S15')if b!='S15'else('own',):
                for h in BANDS:
                    tag=dict(study=study,grid=run,source=source,body=b,Hz=h)
                    group=[]
                    for q in cases:
                        c=q['case']
                        ref=[];test=[]
                        for j,l in CELLS:
                            a='S15','S15',c,j,l,h
                            d=b if source=='own'else source,b,c,j,l,h
                            if a not in p or d not in p:break
                            ref.append(p[a]);test.append(p[d])
                        if len(ref)<4:continue
                        ratio=np.array(test)/ref
                        rec=dict(**tag,case=c,block=q['block'],test=max(test),base=max(ref),
                             whole=max(test)/max(ref),worst=max(ratio),thigh=max(ratio[:2]),shank=max(ratio[2:]),
                             joint=int(max(ratio)<1.),safe=int(max(test)<=100.),safe_S=int(max(ref)<=100.))
                        group.append(rec);comp.append(rec)
                    def v(k):return np.array([r[k]for r in group])
                    summary.append(dict(**tag,N=len(cases),observed=len(group),lower=sum(v('joint')),safe=sum(v('safe')),
                           safe_S=sum(v('safe_S')),median_ratio=np.median(v('whole')),median_worst=np.median(v('worst')),
                           median_MPa=np.median(v('test')),min_MPa=min(v('test')),max_MPa=max(v('test')),
                           median_S_MPa=np.median(v('base')),thigh=sum(v('thigh')<1),shank=sum(v('shank')<1),
                           distance_to_100_MPa=min(abs(v('test')-100)),distance_to_equal=min(abs(v('worst')-1.))))
    assert set(tables[0])==set(tables[1])
    conv=[]
    for h in BANDS:
        keys=[k for k in tables[0]if k[-2]==h]
        diff=np.array([[float(t[k]['peak'])for k in keys]for t in tables])
        def index2(q):return q['body'],q['source'],q['case']
        a,b=[{index2(q):q for q in comp if q['grid']==g and q['Hz']==h}for g in ('all','fine')]
        assert set(a)==set(b)
        conv.append(dict(study=study,Hz=h,series=len(keys),maximum_relative=max(abs(diff[0]/diff[1]-1)),
                   max_abs_MPa=max(abs(diff[0]-diff[1])),joint_change=sum(a[k]['joint']!=b[k]['joint']for k in a),
                   threshold_change=sum(a[k]['safe']!=b[k]['safe']for k in a)))
    csvout(f'28_{study}_convergence.csv',conv);csvout(f'28_{study}_cases.csv',comp)
    csvout(f'28_{study}_summary.csv',summary)
    for r in summary:
        if r['body']in ('R25','F27')and r['grid']=='fine' and r['source']=='own':
            print(r['body'],r['Hz'],'relative',r['lower'],'absolute',r['safe'],'medians %.1f %.1f MPa'%(r['median_S_MPa'],r['median_MPa']))
    print('Largest spatial relative change',max(r['maximum_relative']for r in conv))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=int,choices=[25,27])
    p.add_argument('mode',choices=['pilot','all','fine','summary'])
    a=p.parse_args()
    if a.mode=='summary':summarize28(a.study)
    else:collect28(a.study,a.mode,a.mode=='pilot')
