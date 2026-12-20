"""BW2 matched objects. Alpha is a geometric tangent, not a prescribed prop."""
from handsweep import *
MASS_GRID=[25.,40.,60.,80.,100.,120.,140.,160.,180.,9.*MASS/335.,10.5*MASS/335.,12.*MASS/335.]
CONDITIONS={'budget':{},'fixed':{'mode':'fixed'},'proportional':{'mode':'free'},'no_load':{'kg':0.},
     'mass20':{'kg':20.},'mass50':{'kg':50.},'mass90':{'kg':90.},'mass180':{'kg':AM},
     'friction05':{'mu':.5},'friction15':{'mu':1.5},'friction20':{'mu':2.},
     'force05':{'force':.5},'force15':{'force':1.5},'torque05':{'torque':.5},'torque15':{'torque':1.5},
     'all_low':{'torque':.5,'force':.5},'all_high':{'torque':1.5,'force':1.5},
     'robust':{'mu':.5,'kg':20.},'stress':{'mu':.5,'kg':50.,'force':.75,'torque':.75}}
def condition(b,mode='equal',mu=1.,kg=BASEM,force=1.,torque=1.):
    m=b.mass(kg,mode!='fixed')
    if mode=='equal' and kg>0:m=m*kg/m.sum()
    return np.r_[mu,650.,torque,force,m]
def weights_b(b):
    return np.stack([condition(b,**r) for r in CONDITIONS.values()])
def header():
    config=(f'#define NROM {len(HINGES)}\n#define REF335 {S335:.17g}\n#define BLOCK {BATCH}\n'
        f'#define SLO {np.sin(np.deg2rad(-55.)):.17g}\n#define SHI {np.sin(np.deg2rad(70.)):.17g}\n'
        f'#define FLOOR0 {-HIPS+.04:.17g}\n')
    v=(ROOT/'src/tangent.h').read_text()
    return preamble()+config+(ROOT/'src/pinch.h').read_text().split('ENTRY void pinch')[0]+'\n'+v[v.index('INLINE P3v site'):v.index('ENTRY void tangent')]+'\n'+(ROOT/'src/matched.h').read_text()
@lru_cache
def matched_kernels(device):
    code=header()
    if device:return gpu(code,['find_sites','support_price','reduce_sites'])
    lib=cpu(code);k=[lib.find_sites,lib.support_price]
    for f in k:f.restype=None
    return k
def operate(dev,i,n,*args):
    f=matched_kernels(dev)[i]
    if dev:f(((n+127)//128,),(128,),tuple(np.int32(x) if isinstance(x,int) else x for x in args)+(np.int32(n),))
    else:f(*(ct.c_int(x) if isinstance(x,int) else ptr(x) for x in args),ct.c_int(n))
def static_terms(name,b,ix=None):
    ang=geometry(name)[1]
    f,g=allowed(name,b)
    t=np.searchsorted(HINGES,excursion()).astype('i4')
    if ix is not None:ang,f,g,t=ang[ix],f[ix],g[ix],t[ix]
    _,v,a=populate(b,ang)
    gr=np.ascontiguousarray((a/TO[None,:,None]).reshape(-1,9))
    return v,f.astype('i4'),g.astype('i4'),t,gr
def object_data(shape,kg=MASS_GRID):
    a,c=map(float,SIZES[shape]);origin=geom()[0]
    Y=np.array([np.r_[origin,a,c,(m/(4.*np.pi*950*a*c/3.))**(1/3),m*G0,m] for m in kg])
    p=hull('narrow')
    window=np.c_[p[:,[0,2]],p[:,3]-.04,np.linalg.norm(p[:,:3]*[a,1.,c],axis=1)]
    return np.ascontiguousarray(Y),np.ascontiguousarray(window)
def post(cpu,log,ids,seg,tier,core,n,nm,no):
    out=np.zeros((2,len(HINGES),no,nm,5),'d')
    out[...,1]=-1
    for obj in range(no):
        for k,h in product((0,1),range(len(HINGES))):
            x=np.arange(seg[obj],seg[obj+1])
            pick=ids[x]%n
            x=x[(tier[pick]<=h)&((core[pick]>0)|(not k))]
            if not len(x):continue
            d=log[:,x]
            m=d.max(1)
            out[k,h,obj]=np.stack([m,np.where(m>0,x[d.argmax(1)],-1),np.full(nm,len(x)),(d>=1.).sum(1),(d>=S335).sum(1)],axis=1)
    return out
def gather(name,b,shape,book,body0,dev=True,raw=False,goals=MASS_GRID):
    xp=cp if dev else np
    weights=weights_b(b);nm=len(weights);no=len(goals)
    vec,eligible,core,tier,gravity=body0
    n=len(vec);nt=n*2*no
    target,window=object_data(shape,goals)
    args=[xp.asarray(x,order='C') for x in (vec,hull(name),window,target,hand()[0],connected_edges(),*book,eligible)]
    row=xp.empty((14,nt),'f8')
    code=xp.empty(nt,'i4')
    operate(dev,0,nt,*args,row,code,n)
    ids=xp.flatnonzero(code>0).astype('i4')
    num=len(ids)
    entries=xp.ascontiguousarray(row[:,ids]);del row
    log=xp.empty((nm,num),'f8')
    u=[xp.asarray(x,order='C') for x in (gravity,weights)]
    if num:operate(dev,1,nm*num,entries,ids,args[3],*u,log,n,num)
    start=xp.searchsorted(ids,xp.arange(no+1,dtype='i4')*(2*n)).astype('i4')
    if dev:
        g,x=[cp.asarray(q) for q in (tier,core)]
        a=cp.empty((2,len(HINGES),no,nm,5),'f8')
        matched_kernels(True)[2]((2*len(HINGES)*nm*no,),(BATCH,),(log,ids,start,g,x,a,np.int32(n),np.int32(num),np.int32(nm),np.int32(no)))
        out=a.get()
    else:out=post(False,log,ids,start,tier,core,n,nm,no)
    best=out[...,1].astype('i4');maxima=best>=0
    sites=np.zeros(out.shape[:-1]+(8,),dtype='d')
    sites[...,0]=-1
    if maxima.any():
        ipt=xp.asarray(best[maxima])
        ix=ids[ipt]
        posed=xp.stack([ix%n,(ix//n)%2,*entries[8:14,ipt]],axis=1)
        sites[maxima]=posed.get() if dev else posed
        assert (sites[...,0][maxima]>=0.).all()
    rate=xp.stack([xp.sum(code==j) for j in (-3,-2,-1,0,1,2)])
    info=rate.get() if dev else rate
    if raw:
        return out,sites,info,[(x.get() if dev else x) for x in [ids,entries,log,code]]
    assert (out[...,3]<=out[...,4]).all() and (out[...,4]<=out[...,2]).all()
    assert ((out[...,0]>=1.)==(out[...,3]>0.)).all()
    assert ((out[...,0]>=S335)==(out[...,4]>0.)).all()
    assert (np.diff(out[...,0],axis=1)>=0).all()
    assert (out[0,...,0]>=out[1,...,0]).all()
    return out,sites,info
def checked():
    rng=np.random.default_rng(325947)
    trials=[];t=perf_counter()
    for name,b in [('basis',Shift()),('basis',Shift(step=50)),('shift',Shift(step=-20)),('shift',Shift(increase=100,fraction=1.,L=1+100./(P+Q+R),tag='add'))]:
        ix=rng.integers(0,COUNT,4096)
        book=surface_bank(geometry(name)[0][ix],False)
        w=static_terms(name,b,ix)
        for shape in SIZES:
            q,best,i,r=gather(name,b,shape,book,w,False,True)
            u,v,j,s=gather(name,b,shape,book,w,True,True)
            np.testing.assert_array_equal(i,j)
            err=0.
            for a,k in zip([q,best,*r],[u,v,*s]):
                np.testing.assert_allclose(a,k,atol=1.e-10,rtol=1.e-10)
                if a.size:err=max(err,float(abs(a-k).max()))
            trials.append(dict(name=name,case=b.key,shape=shape,checks=int(i.sum()),surface=int(i[4:].sum()),effort=r[2].size,error=err))
            print(name,b.key,shape,i,err,round(perf_counter()-t,1),flush=True)
    dump(BW2/'match_tests.csv',trials)
if __name__=='__main__':checked()