"""Fixed-command challenge. Process every complete batch, no tuning."""
from study40 import *
import read25 as reader
import time29 as fe
from time26 import batch26
def adapt():
    bind40()
    reader.DATA25=DATA40;reader.DESIGNS=DESIGNS40;reader.path25=path40
    reader.fixed25=fixed31
    reader.settings25=settings40
    reader.csvout=lambda name,rows:csvout(name.replace('25b_','40_'),rows)
    reader.Meter=lambda name,seconds:Meter(name.replace('25b_','40_'),seconds)
    reader.polar25.cache_clear()
def solid():
    t0=time.perf_counter();rows=[];cost=[];pending=[]
    jobs=jread(DATA40/'lock.json')['jobs']
    with Meter('40_fields',.85)as meter:
        for b in DESIGNS40:
            fields={j:fe.fmt29(b,j,'d')for j in (5,3)}
            for arm in 'KSRV':
                for start in (1,5):
                    tile=f'{b}_{arm}_{start}'
                    meter.stage=tile;d=DATA40/'solid'/tile;d.mkdir(parents=True,exist_ok=True)
                    pk=d/'peaks.csv';tm=d/'cost.csv';stamp=d/'ok.json'
                    group=[r for r in jobs if r['body']==b and r['arm']==arm and start<=r['block']<start+4]
                    assert len(group)==32
                    if not all((DATA40/'runs'/r['trial']/'meta.json').exists()for r in group):
                        pending.append(tile);continue
                    if stamp.exists():
                        q=jread(stamp)
                        assert q['script']==sha(__file__) and q['solver']==sha(fe.__file__)and q['lock']==sha(DATA40/'lock.json')
                        if q['count']:
                            assert sha(pk)==q['peaks'] and sha(tm)==q['cost']
                            rows+=csvin(pk);cost+=csvin(tm)
                        continue
                    v=[jread(DATA40/'runs'/j['trial']/'meta.json')for j in group]
                    assert all(all(r[k]==x for k,x in job.items())for r,job in zip(v,group))
                    records=[];stats=[]
                    for window in ((2,10)if arm!='V'else(2,)):
                        use=[r for r in v if r['converged']and not r['route']and(r['two_seconds']if window==2 else r['comparable'])]
                        if not use:continue
                        if window==10:
                            w=[np.load(cache40()/(r['trial']+'.npy'),mmap_mode='r')for r in use]
                            assert all(hashlib.sha256(memoryview(x)).hexdigest()==r['filtered_sha'] for r,x in zip(use,w))
                        else:
                            a,w=batch26(DATA40,use,b,arm)
                            assert a==use
                        for j in (5,3):
                            z,F=fields[j];ids,X=fe.load29(use,w,j)
                            for alpha in ([1,0]if b!='S15'else[1]):
                                if not alpha:X[:,:,4:]=0.
                                out,t=fe.temporal(X,F,200,True)
                                info=dict(arm=arm,body=b,source=b,region=REGIONS[j],window=window,hz=5,alpha=alpha,us=50)
                                for i,(r,k)in enumerate(ids):
                                    h={f:y[i]for f,y in out.items()}
                                    zz=z[h['site']]
                                    records.append(dict(**info,case=r['case'],block=r['block'],law=r['law'],shaft=k,x=zz.real,y_canonical=zz.imag,**h,
                                     **dict(zip(['F','Mx','My','T','Vx','Vy'],X[i,h['step']-1])),load_sha=r['load_sha'],full_sha=r['filtered_sha']))
                                stats.append(dict(**info,start=start,**t))
                            del X
                    if records:csvout(pk,records);csvout(tm,stats)
                    djson(stamp,dict(script=sha(__file__),solver=sha(fe.__file__),lock=sha(DATA40/'lock.json'),count=len(records),
                        peaks=sha(pk) if records else '',cost=sha(tm)if records else ''))
                    rows+=records;cost+=stats
                    print(tile,len(records),round(time.perf_counter()-t0,2),flush=True)
    if pending:print('Still pending:',pending)
    else:
        csvout('40_peaks.csv',rows);csvout('40_cost.csv',cost)
        print('All groups complete',len(rows),'rows',sum(int(x['visits'])for x in cost),'field evaluations')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['solid','audit','paths']);p.add_argument('--jobs',type=int,default=8)
    args=p.parse_args();adapt()
    if args.task=='solid':solid()
    if args.task=='audit':reader.repairs25()
    if args.task=='paths':reader.paths25(args.jobs)
