"""Independent CP3c review. Requires Python 3.12 and python-flint 0.9.0."""
import json,sys,hashlib
from pathlib import Path
from fractions import Fraction as F
from flint import arb,arb_mat,ctx
from time import perf_counter
def f(a):
    x=F(str(a))
    return arb(x.numerator)/x.denominator
def a(x):return f(x)*arb.pi()/180
def vec(row):return arb_mat([[f(y)] for y in row])
def identity(n):return arb_mat([[int(i==j) for j in range(n)] for i in range(n)])
def length(x):return sum(z*z for z in x.entries()).sqrt()
def unit(x):return x/length(x)
def skew(x):
    i,j,k=x.entries()
    return arb_mat([[0,-k,j],[k,0,-i],[-j,i,0]])
def circle(pins,item,cap):
    o=-unit(vec(pins['axes']['Shoulder']))
    k=vec((0,0,1))
    u=unit(k-o*o.transpose()*k)
    ang=a(item['az'])
    axis=o*a(cap).cos()+(u*ang.cos()+skew(o)*u*ang.sin())*a(cap).sin()
    assert abs(length(axis)-1)<f('1e-40')
    t=a(item['t'])/2;S=skew(axis)*t.sin()
    rota=identity(3)+S*(2*t.cos())+S*S*2
    return o,rota
def matrices(pins,s,z):
    p,q,w=[vec(pins['pins'][h]) for h in ('Shoulder','Elbow','Wrist')]
    o,U=circle(pins,z,s['cap']);n=U.transpose()*vec([0,1,0])
    r=f(s['r_mm'])/1000
    bs=[unit(vec(k))*r for k in z['directions']]
    assert length(q-p)>2*r and length(w-q)>2*r and r>0 and z['sign'] in (1,-1)
    y=(q+bs[1])-(p+bs[0]);zq=(w+bs[2])-(q+bs[1])
    k=f('0.14')
    v=(y+zq)/2;h=(unit(zq)-unit(y))*k
    return o,U,n,r,bs,(length(q-p),length(w-q)),(y,zq),k,v,h
def check(A):
    for n in range(1,A.nrows()+1):
        assert arb_mat([[A[i,j] for j in range(n)] for i in range(n)]).det()>0
    return A.nrows()
def forms(pins,s,z):
    o,U,n,r,b,l,ch,k,v,w=matrices(pins,s,z)
    I=identity(3);e=vec([0,1,0]);d=z['sign']
    # Use the negative square of the cross product operator as the tangent projector.
    B=[xx for xx in (skew(unit(x)) for x in ch)]
    m0=I*d/2+B[0]*B[0]*(k/length(ch[0]))
    m1=I*d/2-B[1]*B[1]*(k/length(ch[1]))
    der=[-m0,m0-m1,m1]
    g=[D.transpose()*n for D in der]
    slope=[length(t)/r for t in g]
    E=sum(length(g[i]+b[i]*slope[i]) for i in range(3))*2*r
    D=arb_mat([[-1,1,0],[0,-1,1]])
    H=arb_mat([[slope[i]/2 if i==j else 0 for j in range(3)] for i in range(3)])
    bound=[k/arb(3).sqrt()/(t-2*r)**2 for t in l]
    J=H-D.transpose()*arb_mat([[bound[0],0],[0,bound[1]]])*D
    count=check(J)
    # Eliminate the entire 9 x 9 block using J ⊗ I before testing the Schur complement.
    C=f(z['C']);B=I*C;A=J.inv()
    for i in range(3):
        for j in range(3):
            B-=der[i]*der[j].transpose()*(A[i,j]/4)
    count+=check(B)
    vec0=v*d+w+n*(2*C);m=f(s['margin_mm'])/1000+2*C+E
    for (i,j),pair in zip([(60,60),(60,72),(72,72)],z['lambda_nu'],strict=True):
        x=(a(i)/2).tan();y=(a(j)/2).tan()
        lm,nu=map(f,pair);assert nu>=0
        A0=(e*vec0.transpose()+vec0*e.transpose())*(x*y)+I*lm
        L=(skew(vec0)*e*(x+y)-o*nu)/2
        c=(e.transpose()*vec0)[0,0]*(1-x*y)-m*(1+x*y)+nu*a(s['cap']).cos()-lm
        Q=[row+[L[i,0]] for i,row in enumerate(A0.tolist())]
        Q.append(L.entries()+[c])
        count+=check(arb_mat(Q))
    return count
def run(path,bits=192):
    t0=perf_counter();ctx.prec=bits
    pins=json.loads((path/'pins.json').read_text(encoding='utf-8'),parse_float=str)
    raw=(path/'records.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==pins['records_sha256']
    claims=json.loads(raw)
    n=0;intervals=[];tests=0;bad=0
    for pos,neg in zip(claims['positive'],claims['witness'],strict=True):
        s,t=pos['spec'],neg['spec']
        assert [z['sign'] for z in pos['proposals']]==[1,-1]
        assert s['cap']==t['cap'] and F(s['margin_mm'])>=0
        n+=sum(forms(pins,s,z) for z in pos['proposals'])
        pt=neg['point'];assert 60<=pt['t']<=72
        _,U,_,_,_,_,_,_,scale,exch=matrices(pins,t,pt)
        delta=1000*((U*exch)[1,0]-abs((U*scale)[1,0]))
        if 'upper_mm' in t:
            assert F(t['upper_mm'])-F(s['margin_mm'])==F(1,1000)
            assert t['r_mm']==s['r_mm'] and delta<f(t['upper_mm'])
            assert delta>f(s['margin_mm'])
        else:
            assert F(t['r_mm'])-F(s['r_mm'])==F(1,10000)
            assert delta<0 and F(s['margin_mm'])==0
            intervals.append([s['cap'],s['r_mm'],t['r_mm']])
        tests+=1
        print(s['cap'],s['r_mm'],s['margin_mm'],str(delta)[:17],flush=True)
    assert tests==10 and [s[0] for s in intervals]==[20,25,30]
    rec=dict(bits=bits,leading_minors=n,sign_proofs=tests*2,explicit=tests,thresholds_mm=intervals,runtime=perf_counter()-t0)
    print('PASS',rec)
    return rec
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    run(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent)
