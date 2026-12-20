"""CO2A continuous rigid surface separation. Numpy + python-flint.
No candidate is accepted or removed by floating point tests.
Dynamic quantities in integer nanometres; raw source in micrometres.
"""
from functools import lru_cache
from pathlib import Path
from fractions import Fraction
import hashlib,zipfile,re
import numpy as np
from flint import arb as A,ctx
from time import perf_counter
ctx.prec=128
SHA='89dd85e668cbf012e0aca76e344cae4b03e5be6e3bbdcb75ea79b1b904ab54b1'
PIN=np.array([1440670,-400676,2499780],'i8')
BASE=['0.029557099839617226','0.8051339956311764','-0.5923559967857569']
@lru_cache
def compact(source):
    with open(source,'rb') as h:assert hashlib.file_digest(h,'sha256').hexdigest()==SHA
    with zipfile.ZipFile(source) as z:
        def read(body,part):
            b=z.read(next(k for k in z.namelist() if k.endswith('/'+body+'.obj')))
            if part is not None:
                i=list(re.finditer(rb'^o +([^ \r\n]+)',b,re.M))
                s=i[part].start();offset=b[:s].count(b'\nv ')
                b=b[s:i[part+1].start()]
                assert b.startswith(b'o scap_corcoid_Cube')
            else:offset=0
            v=re.findall(rb'^v +(-?\d+\.\d{6} +-?\d+\.\d{6} +-?\d+\.\d{6})\s*$',b,re.M)
            assert len(v)==len(re.findall(rb'^v ',b,re.M))
            V=np.fromstring(b' '.join(v).replace(b'.',b''),sep=' ',dtype='i8').reshape(-1,3)
            fs=re.findall(rb'^f +(.+)$',b,re.M)
            F=np.fromstring(re.sub(rb'/[^ \r\n\t]*',b'',b' '.join(fs)),sep=' ',dtype='i8').reshape(-1,3)-1-offset
            assert len(F)==len(fs) and F.min()==0 and F.max()==len(V)-1
            return V,F
        av,af=read('RightArm',None);bv,bf=read('AxialSkeleton',83)
    assert [len(q) for q in (av,af,bv,bf)]==[4493,8982,37930,75860]
    return av,af,bv,bf
def side(data,left):
    av,af,bv,bf=data
    x=av-PIN
    if left:bv=bv*[1,-1,1]
    y=(bv-PIN)*1000
    assert abs(x).max()<410000 and ((x*x).sum(1)<410000**2).all()
    assert abs(y).max()<1300000000
    return x,af,y,bf
def cross(a,b):return [a[i]*b[j]-a[j]*b[i] for i,j in [(1,2),(2,0),(0,1)]]
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def normalize(a):
    s=dot(a,a).sqrt()
    return [x/s for x in a]
def rad(num):
    q=Fraction(num)
    return A.pi()*q.numerator/(180*q.denominator)
def axis(d,az=320):
    x=normalize([-A(v) for v in BASE])
    y=normalize([A(int(i==2))-x[2]*x[i] for i in range(3)])
    z=cross(x,y)
    t=rad(d);p=rad(az)
    w=[t.cos()*a+t.sin()*(p.cos()*b+p.sin()*c) for a,b,c in zip(x,y,z)]
    assert dot(w,w).contains(1)
    return w
@lru_cache(maxsize=2048)
def coefficients(d,t,precision):
    assert ctx.prec==precision
    a=axis(*d) if isinstance(d,tuple) else axis(d)
    u=rad(t);c=u.cos();s=u.sin()
    M=[]
    for j in range(3):
        x=[A(int(i==j)) for i in range(3)]
        q=[c*f+s*g+(1-c)*h*a[j] for f,g,h in zip(x,cross(a,x),a)]
        M.append([])
        for y in q:
            w=y*10**10
            n=int((w+A('.5')).mid().floor().unique_fmpz())
            assert abs(w-n)<1 and abs(n)<=10000000001
            M[-1].append(n)
    return np.array(M,dtype='i8')
def rotated(v,d,t):
    # Matrix error per entry <1e-10. With |x_i| <0.41 m the total
    # Euclidean error after rounding to nm is < sqrt(3)*(.123+.5) nm.
    # The whole decimal shoulder+hip pin differs from PIN by <1e-12 m;
    # both transformations change the answer by <2e-12 m. Use 2 nm.
    M=coefficients(d,Fraction(t),ctx.prec)
    assert v.dtype=='i8' and abs(v).max()<410000
    r=(v@M+5000000)//10000000
    assert abs(r).max()<411000000
    return r
def error(width):
    # Interpolation at radius <= .411 m. h²/8 remainder.
    u=(rad(width)**2*411000000/8).upper()
    return 2+int(u.ceil().unique_fmpz())
def order(b):
    q=b.mean(1)
    v=np.floor(1023*(q-q.min(0))/np.maximum(1,np.ptp(q,axis=0))).astype('i8')
    key=np.zeros(len(v),'i8')
    for j in range(10):
        for k in range(3):key|=((v[:,k]>>j)&1)<<(3*j+k)
    return np.argsort(key,kind='stable')
class Divide:
    # Build a hierarchy of exact endpoint boxes. Padded leaves repeat
    # the last triangle, so that no invalid children need to be pruned.
    def __init__(self,b):
        self.ids=order(b)
        assert np.array_equal(np.sort(self.ids),np.arange(len(b)))
        self.b=b[self.ids]
        boxes=[(self.b.min(1),self.b.max(1))]
        while len(boxes[-1][0])>1:
            l,u=boxes[-1]
            if len(l)%2:l=np.vstack([l,l[-1]]);u=np.vstack([u,u[-1]])
            boxes.append((np.minimum(l[::2],l[1::2]),np.maximum(u[::2],u[1::2])))
        self.boxes=boxes[::-1]
    def candidates(self,a,gap):
        assert 0<gap<20000000
        lower=a.min(1);upper=a.max(1)
        k=np.arange(len(a));j=np.zeros(len(a),'i8')
        tests=0
        for n,(v,w) in enumerate(self.boxes):
            if n:
                j=(j[:,None]*2+[0,1]).ravel()
                k=k.repeat(2)
                ok=j<len(v)
                j=j[ok];k=k[ok]
            tests+=len(j)
            # Only square <= gap + 1 in each component, no overflow.
            sep=np.clip(np.maximum(v[j]-upper[k],lower[k]-w[j]),0,gap+1)
            ok=(sep*sep).sum(1)<=gap**2
            j=j[ok];k=k[ok]
        return k,self.ids[j],tests


def norm2(a):return np.einsum('ij,ij->i',a,a)
def closest(a,b,weights=False):
    # Provides candidate barycentric coordinates and normals only.
    a=a.astype('f8');b=b.astype('f8')
    size=len(a);dist=np.full(size,np.inf)
    w=np.empty((size,3));wa=np.empty_like(w);wb=np.empty_like(w)
    eye=np.eye(3)
    def improve(r,u,v,ok=None):
        q=norm2(r)
        good=q<dist
        if ok is not None:good&=ok
        if good.any():
            dist[good]=q[good];w[good]=r[good]
            if weights:
                wa[good]=u if u.ndim==1 else u[good]
                wb[good]=v if v.ndim==1 else v[good]
    def ip(r,s):return np.einsum('ij,ij->i',r,s)
    for k,(x,y) in enumerate(((a,b),(b,a))):
        r=y[:,1]-y[:,0];s=y[:,2]-y[:,0]
        n=np.cross(r,s)
        z=norm2(n)
        assert (z>0).all()
        for j in range(3):
            d=x[:,j]-y[:,0]
            u=ip(np.cross(d,s),n)/z
            v=ip(np.cross(r,d),n)/z
            p=d-r*u[:,None]-s*v[:,None]
            t=np.stack([1.-u-v,u,v],1) if weights else None
            ok=(u>=0)&(v>=0)&(u+v<=1)
            if k:improve(-p,t,eye[j],ok)
            else:improve(p,eye[j],t,ok)
            for m in range(3):
                l=(m+1)%3
                delta=x[:,j]-y[:,m]
                g=y[:,l]-y[:,m]
                h=(ip(delta,g)/norm2(g)).clip(0,1)[:,None]
                t=(1-h)*eye[m]+h*eye[l] if weights else None
                p=delta-h*g
                if k:improve(-p,t,eye[j])
                else:improve(p,eye[j],t)
    for j in range(3):
        jj=(j+1)%3
        r=a[:,jj]-a[:,j]
        for k in range(3):
            kk=(k+1)%3
            s=b[:,kk]-b[:,k]
            n=np.cross(r,s)
            z=norm2(n);z[z==0]=np.inf
            d=b[:,k]-a[:,j]
            u=ip(np.cross(d,s),n)/z
            v=ip(np.cross(d,r),n)/z
            ta=eye[j]+(eye[jj]-eye[j])*u[:,None] if weights else None
            tb=eye[k]+(eye[kk]-eye[k])*v[:,None] if weights else None
            improve(r*u[:,None]-s*v[:,None]-d,ta,tb,(u>=0)&(v>=0)&(u<=1)&(v<=1))
    return (w,wa,wb) if weights else w
def test(a,b,gap,normal):
    # All products and differences exact. |v|_inf<1.3e9 nm.
    u=normal/np.sqrt(norm2(normal)).clip(1e-20)[:,None]
    assert np.isfinite(u).all()
    n=np.rint(u*100000000).astype('i8')
    assert abs(n).max()<=100000000 and ((n*n).sum(1)<=100000001**2).all()
    assert abs(a).max()<500000000 and abs(b).max()<1300000000
    s=(a*n[:,None]).sum(2).min(1)
    t=(b*n[:,None]).sum(2).max(1)
    return s-t>gap*100000001
def prove_side(data,left,d,stop,shift_nm,gap_nm,levels=32,cap=23):
    t=perf_counter()
    x,fa,y,fb=side(data,left)
    b=y[fb];T=Divide(b)
    p=0;calls=0;deep=0;total=0;near_pairs=0;initial=0
    shift=np.array(shift_nm,dtype='i8')
    assert abs(shift).max()<=10000000 and shift[1]==0
    stop=Fraction(stop)
    assert 0<stop<=60
    @lru_cache(maxsize=128)
    def matrix(q):return rotated(x,d,q)+shift
    stack=[(0,k,None,None) for k in reversed(range(levels))]
    failed=[]
    while stack:
        deep=max(deep,stack[-1][0]);total+=1
        k,j,r,s=stack.pop()
        dt=stop/(levels<<k)
        lo=j*dt;hi=(j+1)*dt
        thick=gap_nm+error(dt)
        assert 0<thick<20000000
        if r is None:
            a=np.concatenate([matrix(lo)[fa],matrix(hi)[fa]],axis=1)
            r,s,m=T.candidates(a,thick)
            calls+=m;near_pairs+=len(r)
            initial+=1
        if not len(r):continue
        for q in (hi,lo,(lo+hi)/2):
            p+=len(r)
            u=fa[r]
            points=np.concatenate([matrix(lo)[u],matrix(hi)[u]],axis=1)
            w=closest(matrix(q)[u],b[s])
            keep=~test(points,b[s],thick,w)
            r,s=r[keep],s[keep]
            if len(r)==0:break
        if not len(r):continue
        if k>=cap:
            failed.append(dict(depth=k,block=j,n=len(r),source=int(r[0]),fixed=int(s[0])))
            if len(failed)>4:break
            continue
        stack.extend([(k+1,j*2+1,r,s),(k+1,j*2,r,s)])
    if not failed:assert initial==levels
    return dict(shift_nm=shift.tolist(),tilt=(list(d) if isinstance(d,tuple) else int(d)),left=bool(left),goal_nm=gap_nm,stop=str(stop),
      parents=initial,total=total,pending=len(stack),failed=failed,depth=deep,box_tests=calls,root_pairs=near_pairs,
      directions=p,seconds=perf_counter()-t,prec=ctx.prec)


SCALE=100000000
def bary(w):
    r=np.floor(w.clip(0,1)*SCALE).astype('i8')
    r[r.argmax()]+=SCALE-r.sum()
    return r.tolist()
def material(a,b,entry):
    i,j,wa,wb=entry
    assert 0<=i<len(a) and 0<=j<len(b)
    for w in (wa,wb):
        assert len(w)==3 and all(isinstance(q,int) and q>=0 for q in w) and sum(w)==SCALE
    v=np.array(wa,'i8')@a[i]-np.array(wb,'i8')@b[j]
    return list(map(int,v))
def close_at_all(v,R,cap):
    x,y,z=v
    l,r,u,w=R
    return max((x+SCALE*l)**2,(x+SCALE*r)**2)+y*y+max((z+SCALE*u)**2,(z+SCALE*w)**2)<((cap-2)*SCALE)**2
def binary(R):
    l,r,u,w=R
    a=(l+r)//2;b=(u+w)//2
    if r-l>=w-u:
        assert l<a<r
        return [l,a,u,w],[a,r,u,w]
    assert u<b<w
    return [l,r,u,b],[l,r,b,w]
def roof(data,goal,tilt=6,degree=60,left=True,limit=10000000,source=None):
    x,fa,y,fb=side(data,left)
    a=rotated(x,tilt,degree)[fa]
    b=y[fb]
    assert abs(a).max()<500000000 and abs(b).max()<1300000000
    cache=[];points=[];trace=[]
    if source is not None:
        cache=source['points']
        points=[material(a,b,q) for q in cache]
    else:
        T=Divide(b)
        def candidate(s,t):
            p=a+[s,0,t]
            i,j,m=T.candidates(p,goal+1)
            if not len(i):return None
            w,wa,wb=closest(p[i],b[j],True)
            k=np.argmin(norm2(w))
            e=[int(i[k]),int(j[k]),bary(wa[k]),bary(wb[k])]
            v=material(a,b,e)
            if not close_at_all(v,[s,s,t,t],goal):return None
            cache.append(e);points.append(v)
            return len(cache)-1
    stack=[([-limit,limit,-limit,limit],0)]
    depth=0;volume=0
    while stack:
        r,k=stack.pop();depth=max(depth,k)
        if source is None:
            candidates=[i for i,v in enumerate(points) if close_at_all(v,r,goal)]
            idx=-1
            if candidates:idx=candidates[0]
            else:
                # Add a support point at the most difficult (posterior) edge.
                l,m,u,w=r
                i=candidate(l,(u+w)//2)
                if i is not None and close_at_all(points[i],r,goal):idx=i
        else:idx=source['tree'][len(trace)]
        if idx!=-1:
            assert 0<=idx<len(points) and close_at_all(points[idx],r,goal)
            volume+=(r[1]-r[0])*(r[3]-r[2])
        else:
            assert k<50 and len(trace)<20000,(k,r,len(trace))
            c,d=binary(r)
            stack.extend([(c,k+1),(d,k+1)])
        trace.append(idx)
    assert volume==(limit*2)**2
    if source is not None:assert len(source['tree'])==len(trace)
    return dict(tilt=tilt,degree=str(degree),left=left,goal=goal,limit=limit,
        points=cache,tree=trace,nodes=len(trace),depth=depth,rectangles=(len(trace)+1)//2)
