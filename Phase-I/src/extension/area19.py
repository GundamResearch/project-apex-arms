"""Area19. Observe changing Q4 meshes through an unchanged 2.5 mm measuring square."""
from scale18 import *
A=RES/'area19'
CU=Path(__file__).with_suffix('.cu')
KERNEL=cp.RawKernel(CU.read_text('utf8'),'gauge_g',options=('--std=c++17',))
@lru_cache(None)
def partition(b,j,h):
    w,xy,phi,_=field(b,j,h)
    w0,origin,_,_=field(b,j,2.5)
    centres=origin.reshape(-1,4,2).mean(1)
    lower=centres.min(0)-.00125
    ix=np.floor((xy-lower)/.0025).astype('i8')
    assert np.all(ix>=0)
    numbers=ix[:,0]+ix[:,1]*int(ix[:,0].max()+1)
    unique,index=np.unique(numbers,return_inverse=True)
    index=index.ravel()
    patches=len(unique);r=int(round(2.5/h))
    n=4*r*r
    assert patches==len(centres)and min(np.bincount(index))==max(np.bincount(index))==n
    assert np.max(abs(centres[index]-xy))<.00125
    U=np.ascontiguousarray(phi.T);x,y,z,t=U
    terms=[x*x,y*y,z*z,2*x*y,2*x*z,2*y*z,3*t*t]
    avg=np.zeros((patches,8))
    for m,v in enumerate(terms):avg[:,m]=np.bincount(index,weights=v)/n
    # Independent analytic integrals directly from the coarse squares.
    wgt=.0025**2;a=len(centres)*wgt
    v=np.c_[centres[:,1],-centres[:,0]]
    matrix=wgt*(v.T@v)+np.eye(2)*a*.0025**2/12
    inv=np.linalg.inv(matrix)
    g=np.array([1/a,inv[0,0],inv[1,1],0.,0.,2*inv[0,1],3/w['J']])/a
    calc=avg[:,:7].mean(0)
    sc=np.sqrt(g[0]*g[1])
    dev=np.max(abs(calc-g)/np.maximum(abs(g),sc))
    assert dev<1.e-9,(b,j,h,g,calc,dev)
    return (cp.asarray(avg),avg,phi,centres,index,n,g,dev)
def summarize(key,top):
    c,b,l=key.split('_');src=inputs(key);path=A/'observations'/(key+'.json')
    if path.is_file():
        v=readj(path)
        assert v['script']==sha(__file__)and v['cu']==sha(CU)and v['source']==sha(src)
        return v['rows']
    with np.load(src)as f:X=sosfilt(butter(2,5.,fs=10000.,output='sos'),f['wrench'],axis=0)
    rows=[]
    for i,j in enumerate([0,2,3,5]):
        v=np.ascontiguousarray(X[:,i,:]);d=cp.asarray(v)
        x,y,z,t=v.T;B=np.c_[x*x,y*y,z*z,x*y,x*z,y*z,t*t]
        for h in (2.5,1.25,.625):
            p,coef,phi,centres,index,n,g,dev=partition(b,j,h)
            m=len(centres);out=cp.empty(len(v),'f8');st=cp.cuda.Event();en=cp.cuda.Event()
            st.record()
            KERNEL((len(v),),(256,),(d,p,out,np.int32(len(v)),np.int32(m)))
            en.record();en.synchronize()
            ms=cp.cuda.get_elapsed_time(st,en);series=out.get()
            assert np.isfinite(series).all()
            at=int(series.argmax());peak=series[at]*1.e-6
            entire=np.sqrt(B@g)*1.e-6;who=int(entire.argmax())
            assert np.all(entire<=series*1.e-6+1.e-8)
            ref=top[c,b,l,j,h];assert peak<=float(ref['combined_MPa'])+1.e-8
            times={0,len(v)-1,at,who}
            err=0.;patch=None;anyerr=0.
            for step in sorted(times):
                raw=vm_points(v[step],phi)
                mean=np.sqrt(np.bincount(index,weights=raw**2)/n)*1.e-6
                err=max(err,abs(mean.max()-series[step]*1.e-6))
                anyerr=max(anyerr,abs(np.sqrt(np.mean(raw**2))*1.e-6-entire[step]))
                if step==at:patch=int(mean.argmax())
            assert max(err,anyerr)<1.e-7
            rows.append(dict(case=c,body=b,law=l,shaft=j,pitch_mm=h,load=ref['force_sha'],points=len(phi),
                squares=m,each=n,visits=len(v)*m,checks=len(times),error=err,whole_error=anyerr,identity=dev,
                gpu_ms=ms,square=peak,at_step=at+1,patch=patch,cx=centres[patch,0],cy=centres[patch,1],whole=entire[who],time_whole=who+1,
                **{f'q{k}':v for k,v in enumerate(coef[patch,:7])},**{f'g{k}':v for k,v in enumerate(g)},
                **{f'p{k}':u for k,u in enumerate(v[at])},**{f'w{k}':u for k,u in enumerate(v[who])}))
    writej(path,dict(script=sha(__file__),cu=sha(CU),source=sha(src),rows=rows))
    return rows
def main():
    (A/'observations').mkdir(exist_ok=True,parents=True)
    record=A/'plan.json';spec=ROOT/'docs/Area19.md'
    x=dict(rule=sha(spec),kernel=sha(CU),method=sha(__file__),source=sha(H/'maxima.csv'),base=sha(D/'equivalent.csv'))
    if not record.exists():
        writej(record,x);checkpoint('Area19_spec',sha=sha(spec),record=sha(record))
    else:assert x==readj(record)
    orig=readtab(D/'equivalent.csv')+readtab(H/'maxima.csv')
    top={(r['case'],r['body'],r['law'],int(r['shaft']),float(r['pitch_mm'])):r for r in orig}
    assert len(top)==4608
    keys=sorted({'_'.join((r['case'],r['body'],r['law']))for r in orig})
    assert len(keys)==384
    rows=[];t0=time.perf_counter()
    with Meter('area19',.5)as meter:
        for i,k in enumerate(keys):
            meter.stage='RMS'
            rows+=summarize(k,top)
            if (i+1)%32==0:print('patch',i+1,round(time.perf_counter()-t0,1),flush=True)
    assert len(rows)==4608
    file=A/'squares.csv';table(file,rows)
    info=dict(rows=len(rows),visits=sum(x['visits']for x in rows),checks=sum(x['checks']for x in rows),
        max_error=max(x['error']for x in rows),max_whole=max(x['whole_error']for x in rows),
        identity=max(x['identity']for x in rows),gpu_ms=sum(x['gpu_ms']for x in rows),elapsed=time.perf_counter()-t0,sha=sha(file))
    writej(A/'summary.json',info);checkpoint('Area19_done',**info);print(info)
if __name__=='__main__':main()