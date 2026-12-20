"""Re-find series 33 S15 P01 thigh extrema. CPU, NumPy, no pruning or supplied peak times.
Requires NumPy. About 100 MB of temporary arrays with --chunk 256.
The retained matrices are the same d finite-element response, not a fresh FE solution.
"""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import numpy as np
import math,csv,time,sys,argparse
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
def read(name):
    return np.loadtxt(DATA/('43_'+name+'.csv.gz'),delimiter=',',skiprows=1)
def filtered(v):
    # Explicit bilinear two-pole Butterworth, 5 Hz, sampling at 20,000 Hz.
    w=math.tan(math.pi*5./20000)
    h=1/(1+math.sqrt(2)*w+w*w)
    b=w*w*h;a1=2*(w*w-1)*h;a2=(1-math.sqrt(2)*w+w*w)*h
    r=np.zeros_like(v);z1=z2=0.
    for i,x in enumerate(v):
        y=b*x+z1
        z1=2*b*x+z2-a1*y
        z2=b*x-a2*y
        r[i]=y
    return r
def basis(S):
    # From unweighted Cauchy stresses; make an explicit bilinear form.
    x,y,z,s,t,u=S.transpose(1,0,2)
    a=np.stack([x-y,y-z,z-x,s,t,u],1)
    H=a.transpose(0,2,1)@(a*np.array([.5,.5,.5,3.,3.,3.])[None,:,None])
    return H
def stress(z):
    x,y,w,a,b,c=z
    return math.sqrt(.5*((x-y)**2+(x-w)**2+(y-w)**2)+3*(a*a+b*b+c*c))
def direct(b,P,W,chunk):
    start=time.perf_counter()
    i,j=np.triu_indices(6)
    coef=np.ascontiguousarray((P[:,i,j]*np.where(i==j,1.,2.)).T)
    product=np.ascontiguousarray(W[:,i]*W[:,j])
    top=-1.;pair=None
    slab=np.empty((chunk,len(P)))
    for step in range(0,len(W),chunk):
        v=product[step:step+chunk];work=slab[:len(v)]
        np.matmul(v,coef,out=work)
        k=np.argmax(work)
        val=work.ravel()[k]
        if val>top:
            top=val;pair=step+k//len(P),k%len(P)
    n,m=pair
    return int(n+1),int(m),float(math.sqrt(top)),time.perf_counter()-start
def run(chunk):
    start=time.perf_counter();peaks=[]
    for b in ('F27','X31'):
        raw=read(b)
        assert raw.shape==(16000,38)
        S=raw[:,2:].reshape(-1,6,6)
        P=basis(S)
        for law in ('box','disk'):
            V=filtered(read(law)).reshape(-1,2,6)
            assert V.shape==(40000,2,6)
            for k,shaft in enumerate((2,5)):
                X=V[:,k].copy()
                if shaft==2:X[:,[1,3,5]]*=-1
                for alpha in (1,0):
                    if alpha==0:X[:,4:]=0
                    t,pos,y,seconds=direct(b,P,X,chunk)
                    d=abs(stress(S[pos]@X[t-1])-y)
                    assert d<1.e-7
                    peaks.append(dict(body=b,law=law,shaft=shaft,alpha=alpha,step=t,site=pos,peak=y,
                         seconds=seconds,check=d,x=raw[pos,0],y=raw[pos,1],entries=len(P)*len(X)))
                    print(b,law,shaft,alpha,t,pos,round(y,7),round(seconds,3),flush=True)
    # No archived peak table is read until all 16 full scans are finished.
    if '--build'in sys.argv and ROOT.name=='research':
        with (DATA/'43_unprompted.csv').open('w',encoding='utf8',newline='')as f:
            w=csv.DictWriter(f,fieldnames=peaks[0]);w.writeheader();w.writerows(peaks)
    with (DATA/'41_peaks.csv').open(encoding='utf-8-sig',newline='')as f:
        ref={(q['body'],q['law'],int(q['shaft']),int(q['alpha'])):q for q in csv.DictReader(f)
             if q['case']=='P01'and q['kind']=='point'and q['mesh']=='d'}
    errors=[];hits=0
    for p in peaks:
        r=ref[p['body'],p['law'],p['shaft'],p['alpha']]
        errors.append(abs(float(r['peak'])-p['peak']))
        hits+=int(int(r['step'])==p['step']and int(r['site'])==p['site'])
    assert len(peaks)==len(ref)==16 and max(errors)<1e-5
    print('Independent search completed. Time and location matches',hits,'of',len(ref))
    print('Maximum absolute difference',max(errors),'MPa. Evaluated',sum(p['entries']for p in peaks),'time-site pairs in',round(time.perf_counter()-start,2),'seconds.')
    for b in ('F27','X31'):
        q=[max(r['peak']for r in peaks if r['body']==b and r['alpha']==a)for a in (0,1)]
        print(b,'off/on',*(round(t,5)for t in q),'MPa')
    return dict(entries=sum(p['entries']for p in peaks),matched=hits,error=max(errors),time_s=time.perf_counter()-start)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--chunk',type=int,default=256);p.add_argument('--build',action='store_true')
    args=p.parse_args();assert 1<=args.chunk<=4096
    run(args.chunk)
