"""Enclose the area, shape, torsion and bending of finite annulus maps.

No numerical libraries, quadrature assumptions, cached fields or simulation
inputs. A finite Laurent series defines each shape and is its own model.
All degree conditions are literal bounds on these polynomials.
"""
from enclose23 import *
from pathlib import Path
import json,sys,hashlib,time

def multiply(x,y):return [mul(a,b)for a,b in zip(x,y)]
def prod(x,y):return mean0(multiply(x,y))
def minus(x,y):return [sub(a,b)for a,b in zip(x,y)]
def plus(x,y):return [add(a,b)for a,b in zip(x,y)]
def constant(x,t):return [mul(a,t)for a in x]
def dsq(x):return [sq(a)for a in x]
def exponents(v,k,n,op):
    # v given in FFT indexing up to degree k. op takes (coefficient, signed index)
    out=[Z]*n
    for j in range(-k,k+1):out[j]=op(v[j],j)
    return out
def check_origin(s):
    # Rouché on the rim: turning number around the Laurent origin is +1.
    assert maglo(s[1])>sum(mag(x)for i,x in enumerate(s)if i!=1)
def rims(obj,n,D):
    k=len(obj['inner'])
    assert len(obj['outer'])==k and n>4*k
    r=fraction(obj['radius'],D)
    assert 0<lo(r) and hi(r)<ONE
    powers=[E]
    for _ in range(2*k):powers.append(mul(powers[-1],r))
    a=[Z]*n;b=[Z]*n
    for i in range(1,k+1):
        a[i]=pair(obj['outer'][i-1],D);b[i]=mul(a[i],powers[i])
        b[-i]=pair(obj['inner'][i-1],D);a[-i]=mul(b[-i],powers[i])
    loops=[]
    for s in (a,b):
        check_origin(s)
        # u=log |w|. z_t=i z_u, so Re(conj(z)*z_u)=cross(z,z_t).
        z=evaluate(s)
        zu=evaluate(exponents(s,k,n,times))
        g=[dot0(x,y)for x,y in zip(z,zu)]
        ll=lower_periodic(g,2*k)
        assert ll>0,'polar angle not certified strictly increasing'
        rr=[norm2(x)for x in z]
        loops.append(dict(z=z,zu=zu,g=g,rr=rr,R=spectrum(rr),degree=k,
                         speed=coefficient_norm(s,1),angular_min=ll))
    # Closed torsion problem. Constant part of H is arbitrary. No log term
    # is admissible since the warping around a closed circuit is single-valued.
    Ro,Ri=[u['R']for u in loops]
    Co=[Z]*n;Ci=[Z]*n
    for j in range(-2*k,2*k+1):
        if not j:continue
        i=abs(j);v=powers[i];w=sq(v);den=times(sub(E,w),2)
        u=add(E,w);d=times(v,2)
        Co[j]=div(times(sub(mul(d,Ri[j]),mul(u,Ro[j])),i),den)
        Ci[j]=div(times(sub(mul(u,Ri[j]),mul(d,Ro[j])),i),den)
    for q,h in zip(loops,(Co,Ci)):
        q['G']=plus(q['g'],[re(x)for x in evaluate(h)])
    return loops
def area_data(obj,A,center,n,D):
    loops=rims(obj,n,D)
    # The integrals below are products of finite polynomials of degree <=4K.
    # Their means on n>4K equispaced nodes are algebraically exact.
    def integral(fn):return sub(fn(loops[0]),fn(loops[1]))
    for q in loops:
        q['x']=[re(t)for t in q['z']];q['y']=[im(t)for t in q['z']]
    area=mul(PI,integral(lambda q:mean0(q['g'])))
    assert lo(area)>0
    f=root(div(num(A),area))
    center0=div(times(mul(PI,integral(lambda q:prod(q['z'],q['g']))),2),times(area,3))
    def covariance(i,j):
        m=integral(lambda q:prod(multiply(q[i],q[j]),q['g']))
        return over(mul(PI,m),2)
    X,Y,P=covariance('x','x'),covariance('y','y'),covariance('x','y')
    rawJ=sub(mul(PI,integral(lambda q:prod(q['rr'],q['G']))),add(X,Y))
    J=mul(sq(sq(f)),rawJ)
    assert lo(J)>0
    def transform(I,fn,gn):
        central=sub(I,mul(area,mul(fn(center0),gn(center0))))
        return add(mul(sq(sq(f)),central),times(mul(fn(center),gn(center)),A))
    Ixx=transform(Y,im,im);Iyy=transform(X,re,re);Ixy=transform(P,re,im)
    off=sub(center,mul(f,center0))
    for q in loops:
        q['metric']=[norm2(t)for t in q['zu']]
        q['denom']=q['metric']
        q['numshear']=constant(dsq(q['G']),sq(f))
        q['zmm']=[add(off,mul(f,t))for t in q['z']]
        q['origin']=off
        q['scale']=f
        # Disk enclosing each continuous arc of width 2*pi/n centred on a node.
        q['pad']=ceildiv(hi(PI)*hi(f)*q['speed'],n*ONE**2)+max(p[2]for p in q['zmm'])
    return dict(area=A,origin=off,f=f,rawArea=area,center=center,Ixx=Ixx,Iyy=Iyy,Ixy=Ixy,J=J,loops=loops)
def separated(a,b,atleast):
    """Exact all-pairs separation, rejecting far grid boxes before comparison."""
    dist=atleast*ONE+a['pad']+b['pad']
    w=dist*dist;bins={}
    for x,y,e in a['zmm']:
        bins.setdefault((x//dist,y//dist),[]).append((x,y))
    for x,y,e in b['zmm']:
        i=x//dist;j=y//dist
        for u in (i-1,i,i+1):
            for v in (j-1,j,j+1):
                for p,q in bins.get((u,v),()):
                    assert (x-p)**2+(y-q)**2>w,'wall, gap or topology check'
def outside(a,b):
    """A separating projection for b's polar centre versus a's full outer curve."""
    v=sub(b['origin'],a['origin'])
    vv=mag(v)
    assert min(lo(dot0(v,sub(b['origin'],p)))for p in a['zmm'])*ONE>vv*a['pad']
def topology(parts,design):
    for p in parts:
        o,i=p['loops']
        separated(o,i,15 if design else 0)
    # Each rim surrounds f_0, polar angle increasing exactly once. Positive
    # signed area difference orders these disjoint Jordan curves. The argument
    # principle then gives multiplicity one in the annular image, zero outside.
    if len(parts)==2:
        a,b=[q['loops'][0]for q in parts]
        separated(a,b,5 if design else 0)
        outside(a,b);outside(b,a)
def model(spec,D,design=False,n=None):
    k=max(len(x['outer'])for x in spec['maps'])
    if not n:n=4096 if design else 2048 if k>128 else 1024
    assert n&(n-1)==0
    areas=spec['areas']
    assert areas in ([22050],[15900,6725])
    assert len(areas)==len(spec['maps'])
    if len(areas)==1:ct=[Z]
    else:
        t=pair(spec['center'],D)
        ct=[t,over(times(t,-areas[0]),areas[1])]
    parts=[area_data(m,A,c,n,D)for m,A,c in zip(spec['maps'],areas,ct)]
    topology(parts,design)
    Ixx,Iyy,Ixy,J=[isum([p[key]for p in parts]) for key in ('Ixx','Iyy','Ixy','J')]
    det=sub(mul(Ixx,Iyy),sq(Ixy))
    assert lo(det)>0 and lo(J)>0
    loops=[]
    norm=div(num(10**6),det)
    shear=div(num(10**12),sq(J))
    for p in parts:
        for q in p['loops']:
            x=[re(t)for t in q['zmm']];y=[im(t)for t in q['zmm']]
            px=constant(minus(constant(y,Iyy),constant(x,Ixy)),norm)
            py=constant(minus(constant(y,Ixy),constant(x,Ixx)),norm)
            Q=constant(q['numshear'],shear)
            den=q['metric']
            q['field']=[den,multiply(px,den),multiply(py,den),Q]
            loops.append(q)
    return dict(loops=loops,parts=parts,J=J,Ixx=Ixx,Iyy=Iyy,Ixy=Ixy,n=n)
def read_contours(path):
    raw=path.read_bytes()
    spec=json.loads(raw)
    D=spec['scale']
    assert D==10**12
    return spec['sections'],D,hashlib.sha256(raw).hexdigest()
def default_file():
    return Path(__file__).resolve().parents[1]/'data'/'23_contours.json'
if __name__=='__main__':
    sections,D,sha=read_contours(default_file())
    t=time.perf_counter()
    for k,x in sections.items():
        m=model(x,D,k.startswith('C'))
        print(k,fmt(m['J']),fmt(m['Ixx']),m['J'][2]/ONE,'elapsed',round(time.perf_counter()-t,2),flush=True)
