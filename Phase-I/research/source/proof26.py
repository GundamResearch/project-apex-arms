"""Outward-enclosed counterexample to extending the four-input result.

One connected thigh. Homogeneous prismatic Saint-Venant flexure, free sidewall,
Poisson ratio 3/10, transverse force (40000,90000) N at the centroid. All
three applied moments and axial force are zero. The angle was deliberately
chosen after a numerical scan. This calculation is independent of the scan.
Run python -S proof26.py. No numerical libraries or external packages.
"""
from certmap23 import *
NU=fraction(3,10)
DIVISOR=times(add(E,NU),2)
VX,VY=40000,90000
def length2(x,y):return add(sq(x),sq(y))
def complex0(x,y):
    assert x[1]==y[1]==0
    return (x[0],y[0],x[2]+y[2])
def ii(a):return -a[1],a[0],a[2]
def abs_bounds(z):return maglo(z),mag(z)
def force_derivative(m):
    X,Y,P=m['Ixx'],m['Iyy'],m['Ixy']
    det=sub(mul(X,Y),sq(P))
    a=div(sub(times(X,VX),times(P,VY)),det)
    b=div(sub(times(Y,VY),times(P,VX)),det)
    return a,b
def zero_twist(z,a,b):
    # Vector e = (-a x²,-b y²) - (nu/2) (a-i b) z².
    x,y=re(z),im(z)
    p=complex0(neg(mul(a,sq(x))),neg(mul(b,sq(y))))
    return sub(p,over(mul(NU,mul(complex0(a,neg(b)),sq(z))),2))
def evaluate_flex(spec,D,ref=False):
    assert spec['areas']==[22050]
    m=model(spec,D,not ref,4096)
    n=m['n'];fo,fi=m['loops'];K=fo['degree']
    assert n>12*K # D degree 2K, tangential shear numerator degree 3K
    a,b=force_derivative(m)
    for q in (fo,fi):
        u=constant(q['zu'],q['scale'])
        e=[zero_twist(z,a,b) for z in q['zmm']]
        q['U']=u
        q['e']=e
        q['metric_mm']=[norm2(v)for v in u]
        q['C']=spectrum([neg(dot0(v,p))for v,p in zip(u,e)])
    # The radial Neumann data have equal means by force compatibility.
    # The possible log mode drops out of the boundary tangential derivative.
    assert maglo(sub(fo['C'][0],fi['C'][0]))==0
    r=fraction(spec['maps'][0]['radius'],D)
    eta=E
    To=[Z]*n;Ti=[Z]*n
    for j in range(1,3*K+1):
        eta=mul(eta,r)
        w=sq(eta);den=sub(E,w)
        v=add(E,w);p=times(eta,2)
        for k in (j,-j):
            g,h=fo['C'][k],fi['C'][k]
            To[k]=times(ii(div(sub(mul(v,g),mul(p,h)),den)),1 if k>0 else -1)
            Ti[k]=times(ii(div(sub(mul(p,g),mul(v,h)),den)),1 if k>0 else -1)
    for q,T in zip((fo,fi),(To,Ti)):
        q['B']=[div(add(dot0(ii(v),e),re(h)),DIVISOR)for v,e,h in zip(q['U'],q['e'],evaluate(T))]
        q['R2']=[norm2(z)for z in q['zmm']]
        q['Curl']=[div(mul(NU,sub(mul(re(z),b),mul(im(z),a))),add(E,NU))for z in q['zmm']]
        # Integral of r² curl via Euler identity for the homogeneous cubic.
        q['P']=[mul(c,dot0(z,v)) for c,z,v in zip(q['Curl'],q['zmm'],q['U'])]
    def term(q):return prod(q['R2'],[sub(x,over(y,5))for x,y in zip(q['B'],q['P'])])
    moment=mul(PI,sub(term(fo),term(fi)))
    rate=neg(div(moment,m['J']))
    for q in (fo,fi):
        q['shear_num']=plus(q['B'],constant(q['G'],mul(rate,sq(q['scale']))))
    return (fo,fi),a,b,r,moment
def upper(spec,D):
    loops,a,b,r,moment=evaluate_flex(spec,D,True)
    limit=fraction(1015,100)
    speed2=0
    for q in loops:
        margin=minus(constant(q['metric_mm'],sq(limit)),dsq(q['shear_num']))
        assert lower_periodic(margin,6*q['degree'])>0,'failed rim majorant'
        speed2=max(speed2,-lower_periodic([neg(x)for x in q['metric_mm']],2*q['degree']))
    # In u=log |w| the physical Laplacian is (d_uu+d_tt)/|z_u|².
    # The vector shear has constant Laplacian -(a,b)/(1+nu).
    # Max modulus controls |z_u| by its boundary value. Compare every unit
    # projection to a parabola over a strip of width L=-log r. Convexity of
    # 1/x gives L <= (1-r)(1+1/r)/2 (integral trapezoid).
    L=over(mul(sub(E,r),add(E,div(E,r))),2)
    forcing=div(root(length2(a,b)),add(E,NU))
    pad=over(mul(mul(forcing,(speed2,0,0)),sq(L)),8)
    assert hi(add(limit,pad))*100<1057*ONE
    return dict(name='S15',side='upper',MPa100=1057,boundary100=1015,interior_pad_micro=ceildiv(hi(pad)*10**6,ONE),
                moment_Nmm=moment[0]//ONE)
def lower(spec,D,label,cents):
    loops,a,b,r,moment=evaluate_flex(spec,D)
    peak=None
    # At least one certified site suffices, including a hole-side boundary.
    for k,q in enumerate(loops):
        for i,(v,d)in enumerate(zip(q['shear_num'],q['metric_mm'])):
            t=lo(sub(sq(v),mul(sq(fraction(cents,100)),d)))
            if peak is None or t>peak[0]:peak=(t,k,i)
    assert peak[0]>0
    return dict(name=label,side='lower',MPa100=cents,loop=peak[1],node=peak[2],n=4096,moment_Nmm=moment[0]//ONE)
def verify():
    f=default_file()
    g=f.with_name('25_contours.json')
    x,D,s=read_contours(f);y,e,t=read_contours(g)
    assert s=='63f3ffaae2c6cf5f53c9bf38ecaa69931317b1e41c2e9118db38649152131ae1'
    assert t=='e024062bf55b4391977368f4e609758232502b8ad0e9ec08d1afb22fd27b49da'
    result=[upper(x['S15_thigh'],D)]
    for k,cents in [('C',1658),('T25',1926),('R25',2030)]:
        result.append(lower((x if k=='C'else y)[k+'_thigh'],D,k,cents))
    for v in result:print('PASS',v)
    print('Strict opposite ranking under the selected transverse force. No organism-wide implication.')
    return result
if __name__=='__main__':verify()
