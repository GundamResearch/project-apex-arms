"""Diffuse accessibility on the lower-resolution display mesh, for shading only.
Moving arm components are shaded separately. No source coordinates are changed.
"""
from gallery_planet import save_js,LIB,WEB,blob
from skeletal_bvh import Tree
from device_log import cp,sync
from io_apex import put,sha,ROOT
import numpy as np,json,base64,math,time
def load_skeleton():
    raw=(WEB/'specimen.js').read_text(encoding='utf8')
    p=json.loads(raw.split('=',1)[1].strip().rstrip(';'))
    tape=base64.b64decode(p['buffer'])
    for i,item in enumerate(p['items']):
        n=item['nv'];idx=item['offset']
        v=np.frombuffer(tape,'<f4',3*n,idx).reshape(-1,3)
        f=np.frombuffer(tape,'<u'+str(item['bytes']),3*item['nf'],idx+12*n).reshape(-1,3)
        yield i,item,v,f
def assemble(items):
    u=[];y=[];base=0
    for i,z,x,g in items:
        u.append(x);y.append(g.astype('i4')+base);base+=len(x)
    v=np.concatenate(u);f=np.concatenate(y)
    a,b,c=v[f].astype(float).transpose(1,0,2)
    normal=np.cross(b-a,c-a)
    n=np.stack([np.bincount(f.ravel(),weights=np.repeat(normal[:,k],3),minlength=len(v)) for k in range(3)],1)
    norm=np.linalg.norm(n,axis=1)
    n[norm<1.e-12]=[0.,0.,1.]
    n/=np.linalg.norm(n,axis=1)[:,None]
    return v,f,n
def brute(points,normals,rays,v,limit):
    # Independent sparse float64 check using a full triangle scan.
    ua,ub,uc=v.astype(float).transpose(1,0,2)
    U=ub-ua;V=uc-ua
    perp=np.cross(U,V)
    results=[]
    for p,n in zip(points,normals):
        u=np.cross(n,[0,0,1.] if abs(n[2])<.9 else [1.,0,0]);u/=np.linalg.norm(u);w=np.cross(n,u)
        source=p+n*.00004;h=ua-source
        # Local cull by distance to the axis-aligned box, independently of the rendered BVH.
        mask=(abs(np.minimum(0.,v.max(1)-source)+np.maximum(0.,v.min(1)-source))**2).sum(1)<=limit**2
        D=h[mask];E=U[mask];F=V[mask];planes=perp[mask]
        support=(planes*D).sum(1)
        cross1=np.cross(D,F);cross2=np.cross(E,D)
        B=np.stack((u,w,n))
        val=[]
        for vec in rays@B:
            with np.errstate(invalid='ignore',divide='ignore'):
                det=planes@vec
                a=-(cross1@vec)/det;b=-(cross2@vec)/det
                t=support/det
                ok=(t>1.2e-5)&(t<limit)&(a>=0)&(b>=0)&(a+b<=1.)
                val.append(np.min(t[ok],initial=limit)/limit)
        z=np.array(val);results.append((z*(2-z)).mean())
    return np.array(results)
def bake():
    start=time.perf_counter();n=192
    p=(np.arange(n)+.5)/n
    ang=2.*np.pi*np.arange(n)/((1.+np.sqrt(5))*.5)
    rays=np.c_[np.sqrt(p)*np.cos(ang),np.sqrt(p)*np.sin(ang),np.sqrt(1.-p)]
    kernel=cp.RawKernel((ROOT/'src/gallery_ao.cu').read_text(encoding='utf8'),'gather')
    kernel.compile()
    records=list(load_skeleton());values={};jobs=[]
    random=np.random.default_rng(571098)
    for group in (-1,0,1,2):
        items=[r for r in records if r[1]['arm']==group]
        v,f,norm=assemble(items)
        nt=len(f);nv=len(v)
        tree=Tree(v[f],['object'],np.zeros(nt,'i4'));assert tree.offset<=2**21
        args=[cp.asarray(x,'f4',order='C') for x in [v,norm,tree.v,tree.b,rays]]
        y=cp.empty(nv,'f4');limit=.44 if group==-1 else .13
        kernel((nv,),(128,),(*args,np.int32(tree.offset),np.int32(n),np.float32(limit),y))
        result=y.get().astype('d')
        assert np.isfinite(result).all() and result.min()>=0 and result.max()<=1.00001
        selected=random.integers(0,nv,12)
        test=brute(v[selected].astype('d'),norm[selected],rays,tree.v,limit)
        delta=abs(test-result[selected])
        assert delta.mean()<.003,(delta,test,result[selected])
        stat=dict(group=group,faces=nt,vertices=nv,samples=n,limit=limit,mean=float(result.mean()),
                  fp64_check=len(test),max_difference=float(delta.max()),mean_difference=float(delta.mean()))
        print(stat,flush=True);jobs.append(stat)
        k=0
        for i,a,q,_ in items:
            values[i]=np.clip(result[k:k+len(q)],0,1);k+=len(q)
    packed=np.rint(np.concatenate([values[i] for i in range(len(values))])*255.).astype('u1')
    rec=save_js(WEB/'access.js','APX_SHADE',dict(count=len(packed),values=blob(packed)))
    put(LIB/'Validation/access.json',dict(file=rec,groups=jobs,form='Display luminosity only. Cosine hemisphere accessibility, quadratic distance rolloff.',
          source=sha(WEB/'specimen.js'),seconds=time.perf_counter()-start))
    print(rec,flush=True)
if __name__=='__main__':bake()
