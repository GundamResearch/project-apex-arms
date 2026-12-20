"""Independent checker, requires only Python and python-flint with real balls."""
from pathlib import Path
import json,zlib,sys,hashlib
from decimal import Decimal
from fractions import Fraction as F
from time import perf_counter
from flint import arb as A,arb_mat,ctx
def value(x):
    f=F(str(x))
    return A(f.numerator)/f.denominator
def angle(x):return A.pi()*value(x)/180
def plus(*vec):return tuple(sum(w) for w in zip(*vec))
def mult(v,k):return tuple(x*k for x in v)
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def div(v):return mult(v,1/dot(v,v).sqrt())
def cross(a,b):
    i,j,k=a;x,y,z=b
    return (j*z-k*y,k*x-i*z,i*y-j*x)
def apply(v,t,u):
    # Quaternion action, using the half angle in a two-cross-product update.
    h=t/2;r=mult(u,h.sin());q=cross(r,v)
    return plus(v,mult(q,2*h.cos()),mult(cross(r,q),2))
def frame(info):
    p,q,r=[tuple(map(value,info['pins'][k])) for k in ['Shoulder','Elbow','Wrist']]
    x,y=[div(tuple(map(value,info['axes'][k]))) for k in ['Shoulder','Elbow']]
    u=mult(x,-1)
    v=div(plus((0,0,1),mult(u,-u[2])))
    w=cross(u,v)
    return plus(q,mult(p,-1)),plus(r,mult(q,-1)),y,u,v,w
def dual(t,e,equal,which):
    p,q,h=t[:3]
    y=apply(q,e,h)
    z=plus(p,y);v=plus(mult(y,1/dot(q,q).sqrt()),mult(div(p),-1))
    if equal:
        if not dot(z,z)>0 or not dot(v,v)>0:return None
        z=div(z);v=div(v)
    else:z=mult(z,A('.5'));v=mult(v,A('.14'))
    if which=='exchange':return [plus(v,z),plus(v,mult(z,-1))]
    if which=='scale':return [mult(plus(v,z),-1),plus(v,mult(z,-1))]
    raise KeyError(which)
def make_matrix(x,t1,t2,margin,w,axis):
    # Polarization of the shoulder half-angle quadratic at its two arguments.
    # Compare the signs of the leading principal minors, not LDL pivots.
    i=(t1/2).tan();j=(t2/2).tan()
    lam,nu=map(value,w)
    assert nu>=0
    row=[[A(0) for _ in range(4)] for __ in range(4)]
    row[3][3]=x[1]*(1-i*j)-value(margin)*(1+i*j)+nu*angle(20).cos()-lam
    for k in range(3):
        row[k][k]+=lam
        row[k][1]+=i*j*x[k];row[1][k]+=i*j*x[k]
        c=(-x[2],0,x[0])[k]
        row[k][3]=row[3][k]=((i+j)*c-nu*axis[k])/2
    return row
def positive(row):
    return all(arb_mat([x[:n] for x in row[:n]]).det()>0 for n in range(1,5))
def proof(basis,spec,lo,hi,pairs):
    lo0,hi0=angle(lo),angle(hi)
    e=(lo0+hi0)/2+A(0,((hi0-lo0)/2).upper())
    q=dual(basis,e,spec['unit'],spec['winner'])
    if q is None:return False
    l,r=map(angle,spec['shoulder'])
    i=0
    for x in q:
        for t1,t2 in [(l,l),(l,r),(r,r)]:
            if not positive(make_matrix(x,t1,t2,spec['margin'],pairs[i],basis[3])):return False
            i+=1
    assert i==len(pairs)==6
    return True
def challenge(basis,spec,az):
    lo,hi=map(F,spec['elbow']);assert lo==hi
    origin,d,e=basis[3:]
    t=angle(az);r=angle(20)
    a=plus(mult(origin,r.cos()),mult(plus(mult(d,t.cos()),mult(e,t.sin())),r.sin()))
    assert abs(dot(a,a)-1)<value('1e-32')
    values=dual(basis,angle(lo),spec['unit'],spec['winner'])
    left,right=map(F,spec['shoulder'])
    # Direct interval quaternion evaluation on the entire shoulder interval.
    todo=[(left,right)];count=0
    while todo:
        l,h=todo.pop()
        theta=angle((l+h)/2)+A(0,angle((h-l)/2).upper())
        if all(apply(v,theta,a)[1]>value(spec['margin']) for v in values):count+=1
        else:
            assert h-l>F(1,10**12)
            m=(l+h)/2
            todo.extend([(l,m),(m,h)])
    return count
def read_info(path):
    with (path/'pins.json').open(encoding='utf-8') as f:j=json.load(f,parse_float=Decimal)
    assert j['angles_sha256']==hashlib.sha256((path/'angles.bin').read_bytes()).hexdigest()
    return j,json.loads(zlib.decompress((path/'angles.bin').read_bytes()))
def run(path,bits=192):
    ctx.prec=bits;t0=perf_counter()
    j,records=read_info(path)
    basis=frame(j);cells=split=checks=explicit=0
    assert len(records)==27
    for z in records:
        k=z['universal'];s=k['spec'];tag=s['label']
        start,end=map(F,s['elbow']);a=start
        assert 0<=start<=end<=F(135,2)
        p,q=map(F,s['shoulder']);assert 0<=p<=q<=72
        for l,r,w in k['cells']:
            assert a==F(l) and a<=F(r)<=end
            todo=[(a,F(r))];cells+=1
            while todo:
                u,v=todo.pop()
                if proof(basis,s,u,v,w):checks+=1
                else:
                    assert v-u>F(1,10**14),(u,v,tag)
                    h=(u+v)/2;todo.extend([(u,h),(h,v)]);split+=1
            a=F(r)
        assert a==end and k['cells']
        if z['witness']:
            spec=z['witness']['spec']
            assert spec['winner']!=s['winner'] and s['unit']==spec['unit']
            if tag.startswith('early'):
                assert F(spec['shoulder'][0])-q==F(1,100000)
                spec['shoulder'][1]='72'
            elif tag.startswith('late'):
                assert p-F(spec['shoulder'][1])==F(1,100000)
                assert F(spec['elbow'][1])==end
            else:
                assert F(spec['elbow'][1])-end==F(1,100000)
                assert F(spec['shoulder'][0])==p
            explicit+=challenge(basis,spec,z['witness']['az'])
        print(tag,s['winner'],str(s['shoulder']),str(s['elbow']),s['margin'],flush=True)
    out=dict(bits=bits,bins=cells,extra=split,certificates=6*checks,minors=24*checks,
             opposite_bins=explicit,seconds=perf_counter()-t0)
    print('PASS',out)
    return out
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use Python without -O to enable assertions')
    run(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent)
