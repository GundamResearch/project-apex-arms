"""FP64 elimination of never-maximal material points and exact quadratic overlay in tan(theta/2)."""
from pathlib import Path
import sys,os
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import *
from monitor import Meter
import math,functools,argparse
import cupy as cp
Z=RES/'azimuth15'
DATA=Z/'runs';DEST=Z/'envelopes';CU=Path(__file__).with_suffix('.cu')
LABELS=('shank','thigh');KNOTS=np.tan(np.deg2rad(np.linspace(-30,30,49))*.5)
R=float(KNOTS[-1]);TOL=2.e-8
@functools.lru_cache(None)
def functions():
    src=cp.RawModule(code=CU.read_text('utf8'),options=('--std=c++14','--fmad=false'))
    return tuple(src.get_function(v)for v in ('expand','winners','prune'))
def gpu(streams):
    fn,top,test=functions()
    groups=[];pre=[]
    for name,v,k,j in streams:
        n=len(v)*len(k)*2
        groups.append((name,v,k,j,n))
        pre.append((cp.asarray(v),cp.asarray(k)))
    size=sum(q[-1]for q in groups)
    assert 0<size<20000000
    P=cp.empty((size,3),dtype=cp.float64);cur=0
    knots=cp.asarray(KNOTS);m=len(knots)-1
    nb=max(1,min(128,(size+1023)//1024))
    tmp=cp.empty((m,nb),dtype=cp.int32);flag=cp.empty(size,dtype=cp.uint8)
    tic,toc=cp.cuda.Event(),cp.cuda.Event();tic.record()
    for (name,v,k,j,n),(x,y)in zip(groups,pre):
        if n:fn(((n+255)//256,),(256,),(x,y,P[cur:],np.int32(n),np.int32(len(k))))
        cur+=n
    top((nb,m),(256,),(P,knots,tmp,np.int32(size)))
    ref=P[tmp]
    t=(knots[:-1,None]+knots[1:,None])*.5
    q=ref[:,:,0]+t*(ref[:,:,1]+t*ref[:,:,2])
    rid=tmp[cp.arange(m),cp.argmax(q,axis=1)]
    anchor=P[rid]
    test(((size+255)//256,),(256,),(P,knots,anchor,np.int32(size),np.int32(m),np.float64(TOL),flag))
    select=cp.nonzero(flag)[0]
    winner=P[select]
    toc.record();toc.synchronize()
    keys=cp.asnumpy(select);out=cp.asnumpy(winner)
    return keys,out,float(cp.cuda.get_elapsed_time(tic,toc)),groups,size
def load_record(folder,label):
    r=readj(folder/'summary.json');streams=[]
    with np.load(folder/'force.npz')as z:
        for p in sorted(k for k in z.files if k.startswith('s')and int(k[1])%3==(0 if label==0 else 2)):
            streams.append((p,np.ascontiguousarray(z[p]),np.ascontiguousarray(z['k'+p].T),z['j'+p]))
    assert len(streams)==4
    return streams,r
def coeff(z,k):
    f=z[0]*k[0];a=z[1]*k[1]+z[2]*k[2];b=z[1]*k[2]-z[2]*k[1]
    return f+a,2*b,f-a
def cpu(streams):
    data=[]
    for key,v,k,j in streams:
        F=v[:,0,None]*k[:,0]
        A=v[:,1,None]*k[:,1]+v[:,2,None]*k[:,2]
        B=v[:,1,None]*k[:,2]-v[:,2,None]*k[:,1]
        raw=np.stack([F+A,B*2,F-A],axis=2).reshape(-1,3)
        data.append(np.stack([raw,-raw],axis=1).reshape(-1,3))
    p=np.vstack(data);v=np.zeros(len(p),bool)
    for x,y in zip(KNOTS,KNOTS[1:]):
        t=(x+y)/2
        best=p[np.argmax(p[:,0]+t*(p[:,1]+t*p[:,2]))]
        a,b,c=(p-best).T
        v|=(a+x*(b+c*x)>=-TOL)|(a+(x+y)*b/2+x*y*c>=-TOL)|(a+y*(b+c*y)>=-TOL)
    return np.flatnonzero(v),p[v]
def source(ind,groups):
    for name,v,k,j,n in groups:
        if ind<n:
            row,pt=divmod(ind//2,len(k))
            s=1 if ind%2==0 else -1
            return dict(shaft=int(name[1]),axis=int(name[3]),step=int(j[row])+1,point=int(pt),sign=s,
                  F=v[row],K=k[pt])
        ind-=n
    raise AssertionError('bad index')
def value(row,x):return row[0]+x*(row[1]+x*row[2])
def roots(a,b,c):
    if c==0:return []if b==0 else [-a/b]
    d=b*b-4.*a*c
    if d<0:return []
    u=-.5*(b+math.copysign(math.sqrt(d),b))
    if not u:return [0.]
    return [u/c,a/u]
def pieces(rows):
    def combine(A,B):
        i=j=0;out=[]
        while i<len(A)and j<len(B):
            a,b,k=A[i];u,v,l=B[j]
            start=max(a,u);stop=min(b,v)
            h,g,q=rows[k];x,y,z=rows[l]
            D=(h-x,g-y,q-z)
            inner=sorted(t for t in roots(*D)if start<t<stop)
            for L,H in zip([start]+inner,inner+[stop]):
                if H<=L:continue
                mark=k if value(D,(L+H)/2)>=0. else l
                if out and out[-1][2]==mark:out[-1]=(out[-1][0],H,mark)
                else:out.append((L,H,mark))
            if b<=v:i+=1
            if v<=b:j+=1
        assert out[0][0]==-R and out[-1][1]==R
        return out
    reg=[[(-R,R,j)]for j in range(len(rows))]
    while len(reg)>1:
        reg=[combine(*reg[i:i+2])if i+1<len(reg)else reg[i]for i in range(0,len(reg),2)]
    return reg[0]
def evaluate(folder,idx,check):
    streams,r=load_record(folder,idx)
    t0=time.perf_counter()
    ids,p,elapsed,gr,n=gpu(streams)
    total=time.perf_counter()-t0
    extra={}
    if check:
        t0=time.perf_counter();ind,array=cpu(streams);cpu_s=time.perf_counter()-t0
        assert np.array_equal(ids,ind),(len(ids),len(ind))
        err=np.max(abs(array-p))
        assert err<1.e-10
        extra=dict(cpu_s=cpu_s,gpu_s=total,gpu_ms=elapsed,abs=float(err),n=n,active=len(ids))
    seg=pieces(p.tolist());peak=0.;lines=[];margin=0.
    # Verify the computed overlay directly, including the stationary point
    # of each difference on the interval, and rederive each active coefficient.
    for L,H,w in seg:
        a,b,c=(p-p[w]).T
        u=-.5*b/np.where(c<0.,c,1.)
        u=np.where(c<0.,np.clip(u,L,H),L)
        calc=np.maximum(a+u*(b+u*c),np.maximum(a+L*(b+L*c),a+H*(b+H*c)))
        margin=max(margin,float(calc.max()))
        raw=source(int(ids[w]),gr)
        assert abs(np.asarray(coeff(raw['F'],raw['K']))*raw['sign']-p[w]).max()<1e-10
        lines.append(dict(lo=L,hi=H,poly=p[w],**raw))
    assert margin<1.e-7,(folder,idx,margin)
    angular={}
    for j,i,degree,v in r['checks']:
        if (j%3==0)!=(idx==0):continue
        degree=round(degree)
        angular[degree]=max(angular.get(degree,0.),v)
    assert len(angular)==7
    for degree,v in angular.items():
        t=math.tan(math.radians(degree)*.5)
        u=max(value(q['poly'],t)for q in lines)/(1.+t*t)
        peak=max(peak,abs(u-v))
    assert peak<2.e-7,(folder.name,idx,peak)
    return dict(label=LABELS[idx],gpu_ms=elapsed,timer_s=total,checked=extra,signed=n,candidates=len(ids),terms=len(lines),
                endpoint_error=peak,dominance_error=margin,outputs=angular,segments=lines)
def run(maximum):
    reference=sha(CU)+':'+sha(__file__)
    jobs=sorted((p.parent for p in DATA.glob('*/summary.json')),key=lambda d:d.name)
    if not maximum:assert len(jobs)==640
    else:jobs=jobs[:maximum]
    # Warm up on actual data. No physical integration is run by this script.
    v,r=load_record(jobs[0],0);gpu(v);gpu(v)
    tic=time.perf_counter();results=[]
    with Meter('bend_probe'if maximum else'bend_cuda',.35)as meter:
        meter.stage='FP64'
        for j,d in enumerate(jobs):
            f=DEST/(d.name+'.json')
            source_key=dict(sensor=sha(d/'summary.json'),load=sha(d/'force.npz'),script=reference)
            assert source_key['load']==readj(d/'summary.json')['loads']
            if f.is_file()and (pack:=readj(f))['identity']==source_key:
                units=pack['bends']
            else:
                cross=d.name.startswith('N_P01_')and d.name.endswith('box')
                units=[evaluate(d,i,cross)for i in range(2)]
                writej(f,dict(identity=source_key,bends=units))
            results.extend(units)
            if j<2 or (j+1)%64==0:print('CUDA',j+1,[(x['signed'],x['candidates'],x['terms'],round(x['gpu_ms'],4),x['endpoint_error'])for x in units],round(time.perf_counter()-tic,2),flush=True)
    checked=[r['checked']for r in results if r['checked']]
    summary=dict(n=len(jobs),envelopes=len(results),gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
       device=cp.cuda.Device().compute_capability,kernels=[x.attributes for x in functions()],script=reference,bench=checked,
       endpoint_error=max(q['endpoint_error']for q in results),dominance_error=max(q['dominance_error']for q in results),
       **{k:sum(q[k]for q in results)for k in ['signed','candidates','terms','gpu_ms','timer_s']})
    print('Processed',summary['envelopes'],'bounds,',len(checked),'independent timing pairs',summary['endpoint_error'],summary['dominance_error'],flush=True)
    if not maximum:
        assert summary['signed']==readj(Z/'summary.json')['remained']
        writej(Z/'gpu_summary.json',summary);checkpoint('angle15_overlay',stages=len(results),terms=summary['terms'])
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--sample',type=int)
    run(a.parse_args().sample)