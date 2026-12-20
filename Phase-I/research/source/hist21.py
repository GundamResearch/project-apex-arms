"""Read-only retrieval of the 384 filtered, ordered, hash-checked wrench records."""
from shape21 import *
from scipy.signal import butter,sosfilt
from concurrent.futures import ThreadPoolExecutor
FILTER=butter(2,5.,fs=10000.,output='sos')
CASES=['%s%02d'%(c,i)for c in 'PQ' for i in range(1,33)]
@lru_cache(None)
def sources():
    a={}
    for r in csvin(PUB/'R18_fields.csv'):
        if float(r['pitch_mm'])!=.625:continue
        k=(r['case'],r['body'],r['law'])
        if k in a:assert a[k]==r['force_sha']
        a[k]=r['force_sha']
    assert len(a)==384
    return a
def record(k):
    c,b,l=k
    trial=f'N_{c}_{b}_{l}_local'
    paths=[ROOT/'results'/d/'runs'/trial/'loads.npz' for d in ('smooth17','scale18')]
    p,=[v for v in paths if v.is_file()]
    assert sha(p)==sources()[k]
    with np.load(p)as z:
        a=z['wrench']
        assert list(z['order'])==[s.replace('Thigh','MidThigh').replace('Shank','MidShank')+'Joint'for s in NAMES.values()]and a.shape==(20000,4,4)and np.isfinite(a).all()
    return k,sosfilt(FILTER,a,axis=0)
def loadhist(cases=CASES,bodies='SBL',jobs=6):
    sources()
    with ThreadPoolExecutor(max_workers=jobs)as pool:
        return dict(pool.map(record,itertools.product(cases,bodies,LAWS)))
def matrix21(hist,body,j):
    series=[];keys=[]
    for (case,b,l),values in sorted(hist.items()):
        if b!=body:continue
        for i,k in enumerate(NAMES):
            if k!=j and k!=j-3:continue
            x=values[:,i,:].copy()
            if k<3:x[:,1]*=-1 # y reflection changes one bending coefficient
            series.append(x)
            keys.append((case,l,k))
    return keys,np.stack(series)
if __name__=='__main__':
    t=time.perf_counter()
    h=loadhist()
    print(len(h),'histories',time.perf_counter()-t,'seconds')
    for b in 'SBL':
        for j in REGIONS:
            keys,X=matrix21(h,b,j)
            print(b,j,X.shape,abs(X).max((0,1)))
