"""BF5. Full-pose witnesses, including a uniform clearance check in arm length."""
from volume_atlas import *
from volume_audit import planes
from moments import cpu,gpu,source,ptr,ct
from reach import pose
from tempfile import NamedTemporaryFile
W=BF/'witness'
def row(case):return W/(case+'.npz')
def clear_link(point,O,rr,faces):
    # p(t) = O+t*v, t in [.5,2.5]. A single support plane suffices for each test.
    # This independently brackets links through the entire homologous length sweep.
    v=point-O
    ok=np.zeros(len(v),bool)
    lateral=np.maximum(O[1]+.5*v[:,1]+rr*np.sqrt(.5),O[1]+2.5*v[:,1]+rr*np.sqrt(2.5))
    negative=v[:,1]<0.
    z=np.where(negative,-rr/(2*np.minimum(v[:,1],-1.e-10)),0.)
    q=negative&(z>=np.sqrt(.5))&(z<=np.sqrt(2.5))
    lateral[q]=np.maximum(lateral[q],O[1]+z[q]*z[q]*v[q,1]+rr*z[q])
    for f in faces:
        idx=np.flatnonzero(~ok)
        if len(idx)==0:break
        a=v[idx]@f[:3];b=O@f[:3]+f[3]
        # a*r² - rr*r + b with r=sqrt(t)
        y=np.where(a>0,np.clip(rr/(2*np.maximum(a,1.e-10)),np.sqrt(.5),np.sqrt(2.5)),np.sqrt(2.5))
        ok[idx[(a*y*y-rr*y+b)>2.e-6]]=True
    return ok&(lateral< -2.e-6)
def bank(name):
    a,t=tiered(name)
    table,data=pose(a,1.,name,True)
    O=geom(name)[0];J,K,D=[data[k] for k in ('J','K','D')]
    good=np.ones(len(t),bool)
    f=hull(name)
    for pt,rr in zip([(O+J)*.5,J,(J+K)*.5,K,(K+D)*.5,D],[.062,.057,.047,.043,.044,.022]):
        good&=clear_link(pt,O,rr,f)
    def rel(P):return (P-O)*[1.,-1.,-1.]
    return np.ascontiguousarray(np.column_stack([rel(J),rel(K),rel(D),data['margin'],R[t],good])),t
@lru_cache(maxsize=4)
def certify_bank(name):
    with np.load(W/(name+'_arm.npz')) as d:return d['pose'],d['tier']
@lru_cache
def kern():
    code=(ROOT/'src'/'witness.cu').read_text(encoding='utf-8')
    k=cp.RawKernel(code,'witness',options=('-std=c++17','--fmad=false'))
    k.compile()
    return k
def index_grid(tab,case,l,xyz,chunk=8192):
    g=kern()
    a,_,z=ell(case)
    p=[cp.asarray(np.ascontiguousarray(tab[k],dtype='f4')) for k in ['body','elbow','wrist','finger']]
    tier=cp.asarray(tab['tier'])
    q=cp.asarray(np.ascontiguousarray(np.column_stack([xyz,allowance(xyz[:,1])]),dtype='f4'))
    r=cp.empty((len(xyz),len(R)),dtype='i4')
    s=[np.float32(1./a),np.float32(1./z),np.float32(np.sqrt(l)),np.float32(1./min(a,1.,z))]
    for i in range(0,len(xyz),chunk):
        c=min(chunk,len(xyz)-i)
        g((c,),(128,),(*p,tier,np.int32(len(tier)),q[i:],*s,r[i:]))
    return r.get()
def remap(poses,tier,l):
    # Drop poses that do not have a uniform separability certificate.
    ids=np.flatnonzero(poses[:,11]>.5)
    O=geom()[0]
    v=np.zeros((len(ids),4),'f4')
    t=dict(body=np.array([[0.,-O[1],0.,0.]],'f4'),tier=tier[ids].astype('i4'),idx=ids)
    for k,i in [('elbow',0),('wrist',3),('finger',6)]:
        q=v.copy()
        q[:,:3]=poses[ids,i:i+3]*l
        # x and drop are shoulder-relative. y is measured from the midline.
        q[:,1]-=O[1]
        q[:,3]=poses[ids,9]
        t[k]=q
    return t
def atlas(case,log):
    f=row(case)
    if f.exists() and f.with_suffix('.json').exists() and get(f.with_suffix('.json')).get('frame')=='midline':
        assert sha(f)==get(f.with_suffix('.json'))['sha'];return
    name=CONFIG[case][0]
    now=perf_counter();log.active=case+'_prepare'
    g=W/(name+'_arm.npz')
    if not g.exists():
        u,t=bank(name)
        print(name,'uniform',int(np.sum(u[:,11])),len(t),flush=True)
        with g.with_suffix('.tmp').open('wb') as fh:np.savez_compressed(fh,pose=u,tier=t.astype('i4'))
        g.with_suffix('.tmp').replace(g)
    else:u,t=certify_bank(name)
    z=np.zeros(SIZES,dtype='i4')
    xyz,g0,cut=centres(case);inds=np.flatnonzero(g0.ravel());cent=xyz[g0]
    stats=[]
    for i,l in enumerate(L):
        tab=remap(u,t,l)
        m=filter_sites(case,tab,cent)
        v=cent[m]
        log.active=case+'_gpu'
        sync();before=perf_counter()
        ix=index_grid(tab,case,l,v);sync()
        sec=perf_counter()-before;log.active=case+'_prepare'
        val=np.where(ix<0,0,tab['idx'][ix]+1).astype('i4')
        z[i].reshape(-1,len(R))[inds[m]]=val
        stats.append(dict(length=float(l),n_sites=len(v),gpu_s=sec,upper_bound_pairs=len(v)*len(tab['idx'])))
    log.active=case+'_write'
    with f.with_suffix('.tmp').open('wb') as o:np.savez_compressed(o,winner=z,plane=planes(case))
    f.with_suffix('.tmp').replace(f)
    h=dict(case=case,arm=name,frame='midline',sha=sha(f),bank_sha=sha(g),seconds=perf_counter()-now,eligible=int(u[:,11].sum()),total=len(t),positive=int(np.sum(z>0)),stats=stats)
    put(f.with_suffix('.json'),h)
    print(case,'compressed MB',round(f.stat().st_size/1e6,2),'elapsed',round(h['seconds'],2),flush=True)
def run():
    W.mkdir(exist_ok=True,parents=True)
    with Meter(.25) as log:
        for c in CONFIG:
            atlas(c,log)
            if log.records:dump(W/('device_'+log.stamp.replace(':','-')+'.csv'),log.records)
    put(W/'hardware.json',dict(model=model(),stats=log.stats()))
if __name__=='__main__':run()