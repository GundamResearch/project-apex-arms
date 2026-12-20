"""Prospective series 33. Apply the same converged d-mesh influence matrices to
uncropped 5 Hz six-component histories. Keep accepted and censored denominators.
CPU re-evaluates every winning site and at least five complete spatial fields
per batch. Temporary *.npy histories can be rebuilt by study33.py --jobs N.
"""
from study33 import *
import read25 as reader
import time29 as fe
from functools import lru_cache
from scipy.signal import butter,sosfilt
from collections import defaultdict
from time29 import NAMES
def adapt():
    bind33()
    reader.DATA25=DATA33
    reader.DESIGNS=DESIGNS33
    reader.path25=path33
    reader.fixed25=fixed31
    reader.settings25=settings33
    reader.csvout=lambda name,rows:csvout(name.replace('25b_','33_'),rows)
    reader.Meter=lambda name,seconds:Meter(name.replace('25b_','33_'),seconds)
    reader.polar25.cache_clear()
def get33(job):
    folder=DATA33/'runs'/job['trial']
    r=jread(folder/'meta.json')
    assert all(r[k]==x for k,x in job.items())
    assert sha(folder/'loads.npz')==r['load_sha']
    with np.load(folder/'loads.npz')as f:w=f['wrench']
    short=mt.filt(w,r['us'])
    if r['comparable']:
        x=np.load(mt.cache33()/(job['trial']+'.npy'),mmap_mode='r')
        assert x.shape==(10000000//r['us'],4,6)
        assert hashlib.sha256(memoryview(x)).hexdigest()==r['filtered_sha']
        assert np.array_equal(x[:len(short)],short)
    else:x=None
    return r,w,short,x
@lru_cache(10)
def influence(b,j):
    return fe.fmt29(b,j,'d')
def run33group(subset,folder):
    t=time.perf_counter();rows=[];stats=[]
    kind=sorted({q['arm'] for q in subset})
    assert len(kind)==1
    arm=kind[0]
    for src in DESIGNS33:
        items=[r for r in subset if r['body']==src]
        with ThreadPoolExecutor(4)as pool:allx=list(pool.map(get33,items))
        us=items[0]['us'];stride=10000//us
        for window,freq in ([(2,5),(10,5)]+([(2,4),(2,6),(2,10)]if arm=='K'else[])):
            ok=[(r,w,v,x)for r,w,v,x in allx if r['converged']and(r['two_seconds']if window==2 else r['comparable'])]
            if not ok:continue
            records=[h[0]for h in ok]
            if window==10:wrenches=[h[3]for h in ok]
            elif freq==5:wrenches=[h[2]for h in ok]
            else:
                coeff=butter(2,freq,fs=1.e6/us,output='sos')
                wrenches=[sosfilt(coeff,h[1],axis=0)for h in ok]
            targets=[src]
            if arm=='K'and window==2 and freq==5:
                if src=='S15':targets=list(DESIGNS33)
                if src=='X31':targets+=['F27','Z31']
                if src in ('F27','Z31'):targets+=['X31']
            for j in (5,3):
                ids,X=fe.load29(records,wrenches,j)
                assert X.shape[1]==window*1000000//us
                for b in targets:
                    z,F=influence(b,j)
                    out,cost=fe.temporal(X,F,stride,True)
                    meta=dict(arm=arm,source=src,body=b,region=REGIONS[j],window=window,hz=freq,us=us)
                    for i,(r,k)in enumerate(ids):
                        rec={q:h[i] for q,h in out.items()}
                        pos=z[rec['site']]
                        rows.append(dict(**meta,case=r['case'],block=r['block'],law=r['law'],shaft=k,x=pos.real,y_canonical=pos.imag,
                            **rec,**dict(zip(['F','Mx','My','T','Vx','Vy'],X[i,rec['step']-1])),load_sha=r['load_sha'],full_sha=r['filtered_sha']))
                    stats.append(dict(**meta,**cost))
                del X
        print(folder.name,src,len(rows),'peaks',sum(h['visits']for h in stats),'visits',round(time.perf_counter()-t,2),'s',flush=True)
        del allx
    folder.mkdir(exist_ok=True,parents=True)
    csvout(folder/'cost.csv',stats)
    csvout(folder/'peak.csv',rows)
    djson(folder/'checked.json',dict(count=len(rows),source=sha(__file__),kernel=sha(fe.__file__),manifest=sha(DATA33/'lock.json'),peaks=sha(folder/'peak.csv'),cost=sha(folder/'cost.csv')))
def solid33(parts):
    jobs=jread(DATA33/'lock.json')['jobs']
    complete=True;tab=[];cost=[]
    with Meter('33_solid_'+parts,.8)as meter:
        for arm in ('K','U'):
            for start in range(1,17,4):
                key=arm+str(start//4+1)
                d=DATA33/'solid'/key
                group=[r for r in jobs if r['arm']==arm and start<=r['block']<start+4]
                assert len(group)==(160 if arm=='K'else 40)
                meter.stage=key
                if not (d/'checked.json').exists()and(parts=='all'or key in parts.split(',')):
                    run33group(group,d)
                if not (d/'checked.json').exists():
                    complete=False;continue
                info=jread(d/'checked.json')
                assert info['source']==sha(__file__)and info['kernel']==sha(fe.__file__)and info['manifest']==sha(DATA33/'lock.json')
                assert sha(d/'peak.csv')==info['peaks']and sha(d/'cost.csv')==info['cost']
                out=csvin(d/'peak.csv')
                assert len(out)==info['count']
                tab.extend(out)
                cost.extend(dict(chunk=key,**r)for r in csvin(d/'cost.csv'))
    if complete:
        csvout('33_solid_peaks.csv',tab);csvout('33_solid_cost.csv',cost)
    print('All groups complete',complete,'peaks',len(tab),'site visits',sum(int(x['visits'])for x in cost))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=['solid','paths','audit'])
    p.add_argument('--jobs',type=int,default=10)
    p.add_argument('--parts',default='all')
    args=p.parse_args();adapt()
    if args.task=='solid':solid33(args.parts)
    if args.task=='paths':reader.paths25(args.jobs)
    if args.task=='audit':reader.repairs25()
