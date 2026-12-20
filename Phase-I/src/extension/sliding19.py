"""Translated discrete Q4 windows of constant physical width. All placements and times."""
from area19 import *
J=A/'sliding'
def integral(a,w):
    z=np.pad(a,((1,0),(1,0))).cumsum(1).cumsum(0)
    return z[w:,w:]+z[:-w,:-w]-z[:-w,w:]-z[w:,:-w]
@lru_cache(None)
def windows(b,j,h):
    re,xy,phi,_=field(b,j,h);step=h*.001
    side=round(5./h);assert side in (2,4,8)
    origin=xy.min(0)-step*.5*(1.-1./np.sqrt(3.))
    i=np.floor((xy-origin)/step*2.).astype('i8');si=i.max(0)+1;ix=(i[:,0],i[:,1])
    assert min(i.ravel())==0
    heat=np.zeros(si);heat[ix]=1
    assert heat.sum()==len(xy)
    use=np.where(integral(heat,side)==side**2)
    tot=len(use[0])
    rr=np.flatnonzero((use[0]%side==0)&(use[1]%side==0))
    assert len(rr)==len(phi)//side**2
    x,y,z,t=phi.T
    vals=[x*x,y*y,z*z,2*x*y,2*x*z,2*y*z,3*t*t]
    coef=np.zeros((tot,8))
    for n,v in enumerate(vals):
        heat[ix]=v
        coef[:,n]=integral(heat,side)[use]/side**2
    return cp.asarray(coef),coef,ix,tuple(si),use,phi,side
def trial(key,ref):
    c,b,l=key.split('_');src=inputs(key);file=J/(key+'.json')
    if file.is_file():
        z=readj(file);assert z['script']==sha(__file__)and z['load']==sha(src)
        return z['rows']
    with np.load(src)as f:X=sosfilt(butter(2,5.,fs=10000.,output='sos'),f['wrench'],axis=0)
    rows=[]
    for idx,j in enumerate([0,2,3,5]):
        v=np.ascontiguousarray(X[:,idx,:]);d=cp.asarray(v)
        for h in (2.5,1.25,.625):
            p,avg,ix,size,use,phi,w=windows(b,j,h)
            st=cp.cuda.Event();en=cp.cuda.Event();out=cp.empty(len(v),'f8')
            st.record();KERNEL((len(v),),(256,),(d,p,out,np.int32(len(v)),np.int32(len(avg))))
            en.record();en.synchronize()
            ms=cp.cuda.get_elapsed_time(st,en);series=out.get();at=int(series.argmax())
            peak=series[at]*1e-6
            assert np.isfinite(series).all()
            times={0,len(v)-1,at}
            unit=np.zeros(size);err=0.
            for tt in sorted(times):
                raw=vm_points(v[tt],phi)
                unit[ix]=(raw*1.e-6)**2
                scores=integral(unit,w)[use]/w**2
                err=max(err,abs(np.sqrt(scores.max())-series[tt]*1.e-6))
                if tt==at:
                    best=int(scores.argmax());r=use[0][best];s=use[1][best]
                    direct=np.sqrt(unit[r:r+w,s:s+w].mean())
                    err=max(err,abs(direct-peak))
            assert err<1.e-6,err
            mn,mx=ref[c,b,l,j,h];assert mn-1.e-6<=peak<=mx+1.e-6,(mn,peak,mx)
            rows.append(dict(case=c,body=b,law=l,shaft=j,pitch_mm=h,peak=peak,at=at+1,mask_x=int(r),mask_y=int(s),w=w,
                count=len(avg),visits=len(v)*len(avg),checks=len(times),error=err,gpu_ms=ms,load=sha(src),
                **{'q'+str(i):a for i,a in enumerate(avg[best,:7])},**{'p'+str(i):a for i,a in enumerate(v[at])}))
    writej(file,dict(script=sha(__file__),load=sha(src),rows=rows))
    return rows
def main():
    J.mkdir(exist_ok=True)
    spec=ROOT/'docs/Slide19.md';lock=J/'spec.json'
    plan=dict(rule=sha(spec),method=sha(__file__),kernel=sha(CU),first=sha(A/'squares.csv'),second=sha(A/'hottest.csv'))
    if not lock.exists():writej(lock,plan);checkpoint('Slide19_spec',sha=sha(spec),plan=sha(lock))
    else:assert readj(lock)==plan
    key=lambda r:(r['case'],r['body'],r['law'],int(r['shaft']),float(r['pitch_mm']))
    a={key(q):float(q['square'])for q in readtab(A/'squares.csv')}
    z={key(q):float(q['hottest'])for q in readtab(A/'hottest.csv')}
    assert len(a)==len(z)==4608
    ref={k:(v,z[k])for k,v in a.items()}
    keys=sorted({'_'.join(k[:3])for k in a});assert len(keys)==384
    t0=time.perf_counter();rows=[]
    with Meter('sliding19',1.)as m:
        for i,name in enumerate(keys):
            m.stage='sliding'
            rows.extend(trial(name,ref))
            if (i+1)%16==0:print('Sliding',i+1,len(rows),round(time.perf_counter()-t0,2),flush=True)
    dst=A/'sliding.csv';table(dst,rows)
    report=dict(n=len(rows),visits=sum(r['visits']for r in rows),checks=sum(r['checks']for r in rows),
        error=max(r['error']for r in rows),gpu_ms=sum(r['gpu_ms']for r in rows),elapsed=time.perf_counter()-t0,sha=sha(dst))
    writej(A/'sliding_summary.json',report);checkpoint('Slide19_result',**report);print(report)
if __name__=='__main__':main()