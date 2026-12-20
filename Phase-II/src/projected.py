"""Independent tests of the finite-contact reduction and its primal witnesses."""
from projection_ref import *
from moments import cpu,gpu,ct,cp,ptr,sync,SOURCE,Meter,model
from functools import lru_cache
@lru_cache(maxsize=4)
def classifier(device):
    code=(SOURCE/'types.h').read_text()+'\n'+(SOURCE/'projected.h').read_text()
    if device:return gpu(code,['testprojection'])[0]
    f=cpu(code).testprojection;f.restype=None
    return f
def form0(z):
    n=len(z['caps'])
    return np.ascontiguousarray(np.c_[z['coordinates'].reshape(n,9),z['inward'].reshape(n,9),
               z['caps'],z['joint'][:,0].reshape(n,9),z['cap']],dtype='f8')
def apply(x,side='axial',mu=1.,device=True):
    f=classifier(device);n=len(x)
    d=np.r_[sc.DIRECTION[side][[0,2]],mu].astype('f8')
    x=np.ascontiguousarray(x,dtype='f8');assert x.shape==(n,33)
    if device:
        y=cp.empty((n,13),'f8')
        f(((n+63)//64,),(64,),(cp.asarray(x),cp.asarray(d),y,np.int32(n)))
        return y.get()
    y=np.empty((n,13),'f8')
    f(ptr(x),ptr(d),ptr(y),ct.c_int(n))
    return y
def lift(x,y,side,mu):
    ok=y[:,2]==1.
    if not ok.any():return np.zeros(5)
    v=x[ok];f=y[ok,4:].reshape(-1,3,3)
    normals=v[:,9:18].reshape(-1,3,3)
    fn=np.einsum('nij,nij->ni',normals,f)
    ft=np.linalg.norm(f-normals*fn[:,:,None],axis=2)
    cap=v[:,[18,18,19]]/v[:,20:21]
    trq=np.einsum('nij,nj->ni',v[:,21:30].reshape(-1,3,3),f[:,2])
    r=v[:,:9].reshape(-1,3,3)
    # Build physical bilateral locations and forces before summation.
    def reflect(a):return np.concatenate([a,a*[1,-1,1]],axis=1)
    force=reflect(f)*.5
    loss=force.sum(1)+sc.DIRECTION[side][:3]*1.000002
    moment=np.cross(reflect(r),force).sum(1)
    errors=np.array([abs(loss).max(),abs(moment).max(),(ft-mu*fn).max(),(fn-cap).max(),(abs(trq)-2.*v[:,30:]).max()]).clip(min=0.)
    assert errors.max()<1.e-7,errors
    return errors
def review(fraction=1,device=True):
    d,z=read();data=form0(z)[::fraction].copy()
    f=BT/'reference.npz'
    hdr=get(f.with_suffix('.json'))
    assert sha(f)==hdr['sha'] and sha(LIVE/'tape.npz')==hdr['tape']
    with np.load(f) as a:x=a['data'][::fraction]
    t=perf_counter();out=[];q=[]
    for j,side in enumerate(('axial','rise')):
        warm=apply(data[:32],side,1.,device)
        start=perf_counter()
        y=apply(data,side,1.,device);dt=perf_counter()-start
        assert np.isfinite(y).all()
        residual=lift(data,y,side,1.)
        for k,key in enumerate(('teeth','all')):
            ref=x[:,2*j+k,:]
            score=y[:,k*2];route=y[:,k*2+1]
            conflict=((score==0)&(ref[:,0]>1.000001))|((score==1)&(ref[:,1]<.999999))
            r=dict(device=device,name=side,key=key,n=len(ref),neg=int((score==0).sum()),pos=int((score==1).sum()),
                   unknown=int((score<0).sum()),wrong=int(conflict.sum()),time_both=dt,
                   passes_mean=route.mean(),passes_max=route.max(),largest=residual.max())
            print(r,flush=True)
            if conflict.any():print(np.flatnonzero(conflict)[:10])
            q.append(r)
        out.append(y)
    return np.stack(out,1),q
def alltest():
    with Meter(.4) as log:
        log.active='gpu';z,a=review(1)
        log.active='cpu';x,b=review(1,False)
    y=np.array(a+b)
    masks=(z[:,:,[0,2]]!=x[:,:,[0,2]])
    diff=float(np.max(abs(z[:,:,4:]-x[:,:,4:])))
    assert not any(r['wrong'] for r in a+b)
    checkpointer(BT/'numerics.npz',dict(report=a+b,decision_differences=int(masks.sum()),force_diff=diff,
        reference=sha(BT/'reference.npz'),device=model(),log=log.stats()),dict(gpu=z,cpu=x))
    print('done',int(masks.sum()),diff,flush=True)
if __name__=='__main__':alltest()
