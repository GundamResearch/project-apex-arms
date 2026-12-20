"""Verify two explicit common-moment load certificates for PROJECT APEX.

Run python -S proof23.py. Dependencies: Python 3.10+ standard library, the
adjacent enclose23.py and certmap23.py, and the two named data files. The
checker performs all acceptance arithmetic on Python integers. It does not
run a convex hull solver or trust the generator of the triangle indices.
"""
from certmap23 import *
import gzip
SNAP=10**8
R0=4*SNAP//10    # reference downward hull contains [-.4,.4]^2 x {.4}
BETA=101          # amplified points: 101/100
Q=100
FACTORS={'thigh':105,'shank':120}
NREF=512
NGRID=4096
def corners():
    return [(a,b,R0)for a in (-R0,R0)for b in (-R0,R0)]
def snap(a):
    """Deterministic rounded point and a checked componentwise enclosure."""
    x,y,e=a
    assert y==0
    p=(x*SNAP+ONE//2)//ONE
    assert abs(x*SNAP-p*ONE)+e*SNAP<=ONE
    return p
def reference(m):
    # Only a finite subset of the reference is needed for a sufficient test.
    ref=[]
    for loop in m['loops']:
        d,*t=loop['field']
        assert len(d)%NREF==0
        for i in range(0,len(d),len(d)//NREF):
            ref.append(tuple(snap(div(x[i],d[i]))for x in t))
    return ref
def cubic(x,i,n):
    """Homogeneous Bezier controls for four-point cubic Lagrange interpolation.
    Common denominator 18 cancels when coordinates are divided by the metric.
    """
    a,b,c,d=x[i-1],x[i],x[(i+1)%n],x[(i+2)%n]
    return (times(b,18),
            add(add(times(b,15),times(c,6)),add(times(a,-2),neg(d))),
            add(add(times(c,15),times(b,6)),add(times(d,-2),neg(a))))
def remainder(v,k):
    # degree at most 4k, hence all coefficients recovered with n>8k.
    n=len(v);assert n>8*k
    spec=spectrum(v)
    M4=coefficient_norm(spec,4)
    # max |(t+1)t(t-1)(t-2)| / 4! = 3/128 on [0,1].
    return ceildiv(3*M4*(2*hi(PI))**4,128*n**4*ONE**4)
def controls(m,region,fac=None,unit=Q,beta=BETA,grid=NGRID):
    if fac is None:fac=FACTORS[region]
    factors=[E,fraction(fac,unit),fraction(fac,unit),fraction(fac**2,unit**2)]
    pts=[];pads=[]
    for q in m['loops']:
        V=[constant(x,y)for x,y in zip(q['field'],factors)]
        n=len(V[0]);assert n==grid
        R=[remainder(x,q['degree'])for x in V]
        maximum=[0]*3
        minimum=None
        for i in range(n):
            # Right endpoint of a cubic is the left endpoint of the next.
            for den,*a in zip(*(cubic(x,i,n)for x in V)):
                low=lo(den)//18
                assert low>0
                minimum=low if minimum is None else min(minimum,low)
                point=[]
                for j,v in enumerate(a):
                    c=div(v,den)
                    maximum[j]=max(maximum[j],mag(c))
                    point.append(snap(over(times(c,beta),unit)))
                pts.append(tuple(point))
        assert minimum>R[0]
        # A cubic quotient is in the convex hull of the CONTROL quotients:
        # its weights are the Bernstein basis times positive control denominators.
        # Enclose each exact continuous quotient around that cubic quotient.
        pad=max(ceildiv(R[j+1]*ONE+maximum[j]*R[0],minimum-R[0])for j in range(3))
        pads.append(pad)
    return pts,pads
def determinants(p,q,r):
    return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0])
def triangle(ref,t,ind):
    # Exact integer barycentric signs in the p-plane and a one-sided q check.
    assert len(ind)==3 and all(type(i)is int and 0<=i<len(ref) for i in ind)
    a,b,c=(ref[i]for i in ind)
    A=determinants(a,b,c)
    if A==0:return False
    x=determinants(t,b,c);y=determinants(a,t,c);z=A-x-y
    if min(A*x,A*y,A*z)<0:return False
    return (a[2]*x+b[2]*y+c[2]*z-t[2]*A)*A>=0
def check_error(pad,beta=BETA,unit=Q):
    # For any v=(v1,v2,v3), v3>=0, write h for the snapped reference support.
    # Corners give h >= R0/SNAP ||v||_1. True support >= h-||v||_1/SNAP.
    # Candidate support <= (h+||v||_1/SNAP) Q/BETA + pad/ONE ||v||_1.
    # The strict comparison below is just the common-denominator version.
    lhs=(beta+unit)*ONE+beta*pad*SNAP
    rhs=(beta-unit)*R0*ONE
    assert lhs<rhs,'analytical interpolation or rounding margin exhausted'
    return rhs-lhs
def verify(contours=None,ticket=None,verbose=True):
    f=contours or default_file()
    g=ticket or f.with_name('23_witnesses.json.gz')
    specs,D,sha=read_contours(f)
    obj=json.loads(gzip.decompress(g.read_bytes()))
    assert obj['sha256']==sha and obj['factors']==FACTORS
    assert obj['snap']==SNAP and obj['beta']==BETA and obj['N']==NGRID and obj['ref']==NREF
    out=[];t0=time.perf_counter()
    for region in ('thigh','shank'):
        ident='C_'+region
        a=model(specs[ident],D,True,NGRID)
        pts,pads=controls(a,region)
        pad=max(pads);slack=check_error(pad)
        query=corners()+pts
        for b in ('S5','S15'):
            k=b+'_'+region
            assert specs[k]['areas']==specs[ident]['areas']==([22050]if region=='thigh'else[15900,6725])
            z=model(specs[k],D)
            ref=reference(z)
            triples=obj['triples'][k]
            assert len(query)==len(triples)
            for idx,(point,tri)in enumerate(zip(query,triples)):
                assert triangle(ref,point,tri),(k,idx,'invalid barycentric certificate')
            rec=dict(region=region,base=b,ratio100=FACTORS[region],ref_stations=len(ref),
                   segments=len(pts)//3,triangles=len(query),interpolation_pad_nano=ceildiv(pad*10**9,ONE),
                   slack_nano=slack*10**9//(SNAP*ONE*BETA),digits=BITS)
            out.append(rec)
            if verbose:print('PASS',rec,flush=True)
    if verbose:print('PASS',len(out),'certificates,',sum(q['triangles']for q in out),'integer triangles.',round(time.perf_counter()-t0,2),'s',flush=True)
    return out
if __name__=='__main__':
    verify()
