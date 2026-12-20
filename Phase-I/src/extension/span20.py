"""Span20. Profile the effect of observation width without modifying any earlier result."""
from sliding19 import *
Z=RES/'span20'
SPEC=ROOT/'docs/Span20.md'
COMBOS=[(h,k*.625) for h in (.625,1.25,2.5) for k in range(1,9) if k!=4 and k*.625%h==0]
assert len(COMBOS)==11
def make(b,j,h,width):
    info,xy,phi,_=field(b,j,h);step=h*.001
    side=round(2*width/h);assert side>=2 and side%2==0
    origin=xy.min(0)-step*.5*(1.-1./np.sqrt(3.))
    i=np.floor((xy-origin)/step*2.).astype('i8');si=i.max(0)+1;ix=(i[:,0],i[:,1])
    heat=np.zeros(si);heat[ix]=1;assert heat.sum()==len(xy)
    use=np.where(integral(heat,side)==side**2)
    tot=len(use[0]);assert tot>0
    x,y,z,t=phi.T
    coef=np.zeros((tot,8))
    for n,v in enumerate([x*x,y*y,z*z,2*x*y,2*x*z,2*y*z,3*t*t]):
        heat[ix]=v
        coef[:,n]=integral(heat,side)[use]/side**2
    return cp.asarray(coef),coef,ix,tuple(si),use,phi,side
def trial(cfg,c,b,l,j,h,width,src,v,ref):
    p,avg,ix,size,use,phi,w=cfg
    d=cp.asarray(v)
    st=cp.cuda.Event();en=cp.cuda.Event();out=cp.empty(len(v),'f8')
    st.record();KERNEL((len(v),),(256,),(d,p,out,np.int32(len(v)),np.int32(len(avg))))
    en.record();en.synchronize()
    ms=cp.cuda.get_elapsed_time(st,en);series=out.get();at=int(series.argmax())
    peak=series[at]*1e-6;assert np.isfinite(series).all() and peak>0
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
    assert err<1.e-6 and peak<=ref+1.e-6,(err,peak,ref)
    return dict(case=c,body=b,law=l,shaft=j,pitch_mm=h,width_mm=width,peak=peak,at=at+1,mask_x=int(r),mask_y=int(s),w=w,
        count=len(avg),visits=len(v)*len(avg),checks=len(times),error=err,gpu_ms=ms,load=src,
        **{'q'+str(i):a for i,a in enumerate(avg[best,:7])},**{'p'+str(i):a for i,a in enumerate(v[at])})
def experiment():
    target=Z/'chunks';target.mkdir(exist_ok=True,parents=True)
    lock=Z/'spec.json'
    plan=dict(rule=sha(SPEC),method=sha(__file__),kernel=sha(CU),source=sha(A/'sliding.csv'),combos=[list(q) for q in COMBOS])
    if not lock.exists():writej(lock,plan);checkpoint('Span20_spec',sha=sha(SPEC),plan=sha(lock))
    else:assert readj(lock)==plan
    orig=readtab(D/'equivalent.csv')+readtab(H/'maxima.csv')
    top={(r['case'],r['body'],r['law'],int(r['shaft']),float(r['pitch_mm'])):r for r in orig};assert len(top)==4608
    t0=time.perf_counter();rows=[]
    with Meter('span20',1.)as m:
        for b in 'SBL':
            cache=[]
            for c,_,l in sorted({k[:3]for k in top if k[1]==b}):
                src=inputs('_'.join((c,b,l)))
                hs=sha(src);assert top[c,b,l,0,2.5]['force_sha']==hs
                with np.load(src)as f:X=sosfilt(butter(2,5.,fs=10000.,output='sos'),f['wrench'],axis=0)
                cache.append((c,l,hs,X))
            assert len(cache)==128
            for idj,j in enumerate([0,2,3,5]):
                for h,width in COMBOS:
                    tag=f'{b}_{j}_{h}_{width}';path=target/(tag+'.json')
                    m.stage=tag
                    if not path.exists():
                        cfg=make(b,j,h,width)
                        chunk=[trial(cfg,c,b,l,j,h,width,hs,np.ascontiguousarray(X[:,idj,:]),float(top[c,b,l,j,h]['combined_MPa'])) for c,l,hs,X in cache]
                        writej(path,dict(sha=sha(lock),rows=chunk));del cfg
                    rec=readj(path);assert rec['sha']==sha(lock)and len(rec['rows'])==128
                    rows+=rec['rows']
                    print(tag,len(rows),round(time.perf_counter()-t0,2),flush=True)
            del cache;field.cache_clear()
    dst=Z/'windows.csv';table(dst,rows);assert len(rows)==16896
    report=dict(n=len(rows),visits=sum(r['visits']for r in rows),checks=sum(r['checks']for r in rows),
        error=max(r['error']for r in rows),gpu_ms=sum(r['gpu_ms']for r in rows),elapsed=time.perf_counter()-t0,sha=sha(dst))
    writej(Z/'summary.json',report);checkpoint('Span20_result',**report);print(report)
if __name__=='__main__':experiment()
