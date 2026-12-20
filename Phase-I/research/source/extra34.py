"""Sensitivity only. The prediction is always scored with the predeclared d mesh."""
from solid33 import *
from time26 import batch26
import check_forces as ck
from statistics import median
def recompute(study,grid,selection):
    label='34_'+str(study)+'_'+grid
    folder=OUT/('live'+str(study))
    meta=[jread(folder/'runs'/q['trial']/'meta.json')for q in jread(folder/'lock.json')['jobs']if q['arm']=='K']
    rows=[];cost=[];started=time.perf_counter()
    with Meter(label,.8)as meter:
        for b in selection:
            sec={j:fe.fmt29(b,j,grid)for j in (5,3)}
            for batch in range(1,9 if study==31 else 17,4):
                v=[r for r in meta if r['body']==b and batch<=r['block']<batch+4]
                assert len(v)==32 and all(q['converged']and q['two_seconds']for q in v)
                a,w=batch26(folder,v,b,'K')
                assert a==v
                for window in ((2,)if study==31 else(2,10)):
                    if window==10:
                        a=[q for q in v if q['comparable']]
                        w=[np.load(mt.cache33()/(r['trial']+'.npy'),mmap_mode='r')for r in a]
                        assert all(hashlib.sha256(memoryview(x)).hexdigest()==r['filtered_sha']for r,x in zip(a,w))
                    if not a:continue
                    for j in (5,3):
                        meter.stage=b+'_'+REGIONS[j]+'_'+str(window)
                        z,F=sec[j];ids,X=fe.load29(a,w,j)
                        out,t=fe.temporal(X,F,200,True)
                        info=dict(study=study,grid=grid,source=b,body=b,window=window,region=REGIONS[j])
                        for i,(r,k)in enumerate(ids):
                            h={field:data[i]for field,data in out.items()}
                            u=z[h['site']]
                            rows.append(dict(**info,case=r['case'],block=r['block'],law=r['law'],shaft=k,x=u.real,y_canonical=u.imag,**h,
                                **dict(zip(['F','Mx','My','T','Vx','Vy'],X[i,h['step']-1])),load_sha=r['load_sha']))
                        t['cells']=t.pop('grid');cost.append(dict(**info,start=batch,**t))
                        del X
            print(study,grid,b,len(rows),round(time.perf_counter()-started,1),flush=True)
            csvout(label+'_peaks.csv',rows);csvout(label+'_cost.csv',cost)
    print('recomputed',len(rows),'visits',sum(q['visits']for q in cost))
def report():
    combined=[];sums=[];tests=[]
    for n in [31,33]:
        if n==31:
            prior=[dict(arm='K',hz=5,window=2,**q)for q in ck.read('29_31_cases.csv')if q['loads']=='own'and q['grid']=='d']
        else:
            prior=[q for q in ck.read('33_cases.csv')if q['arm']=='K'and q['loads']=='own'and q['observed']=='1'and q['hz']=='5']
        lut={(q['body'],q['case'],int(q['window'])):q for q in prior}
        bank={}
        for grid in ['e','f']:
            name=f'34_{n}_{grid}_peaks.csv'
            if not (OUT/name).exists():continue
            raw,k,err=ck.collapse(ck.read(name),grid)
            tests.append(dict(study=n,grid=grid,peak_records=k,error_MPa=err))
            lines=ck.getseries(n,raw,grid)
            for q in lines:
                key=(q['body'],q['case'],q['window'])
                p=lut[key];ep=float(p['test'])
                q.update(baseline_grid_d=ep,d_lower=int(p['lower']),d_safe=int(p['safe']),d_both=int(p['both']),diff_MPa=q['test']-ep,
                        rel=q['test']/ep-1.)
                bank[key,grid]=q
            combined+=lines
            for b,t in sorted({(r['body'],r['window'])for r in lines}):
                group=[q for q in lines if q['body']==b and q['window']==t]
                assert len(group)==sum(key[0]==b and key[2]==t for key in lut)
                v=[q['test']for q in group]
                row=dict(study=n,grid=grid,body=b,window=t,matched=len(group),lower=sum(q['lower']for q in group),
                      safe=sum(q['safe']for q in group),joint=sum(q['both']*q['clear']for q in group),median_MPa=median(v),
                      ratio=median(q['whole']for q in group),minimum=min(v),maximum=max(v),
                      peak_delta_d=max(abs(q['diff_MPa'])for q in group),relative_delta_d=max(abs(q['rel'])for q in group),
                      nearest=min(abs(vv-100.)for vv in v),switched_safe=sum(q['safe']!=q['d_safe']for q in group),
                      switched_lower=sum(q['lower']!=q['d_lower']for q in group),concordant3='',peak_delta_e='',overlap3='')
                if grid=='f':
                    peers=[bank[(b,q['case'],t),'e']for q in group]
                    row.update(concordant3=sum(q['d_safe']==q['safe']==r['safe']for q,r in zip(group,peers)),
                         peak_delta_e=max(abs(q['test']-r['test'])for q,r in zip(group,peers)),
                         overlap3=sum(q['d_both']*q['both']*r['both']for q,r in zip(group,peers)))
                sums.append(row)
                print(n,grid,b,t,'n',len(group),'lower',row['lower'],'absolute',row['safe'],'median',round(row['median_MPa'],3))
    csvout('34_cases.csv',combined);csvout('34_summary.csv',sums);csvout('34_checks.csv',tests)
if __name__=='__main__':
    if sys.argv[1]=='summary':report()
    else:recompute(int(sys.argv[1]),sys.argv[2],sys.argv[3:])
