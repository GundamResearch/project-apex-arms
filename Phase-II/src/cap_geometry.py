"""CO7b. Continuous bilateral sweep with two transverse movement errors."""
from bone_envelope import *
from itertools import product
from math import comb
def frame(d,q,x,y):
    u=axis(d+x,q)
    # A right-handed azimuthal tangent, at fixed azimuth.
    v=cross(axis(0,0),axis(90,q))
    c=rad(y).cos();s=rad(y).sin()
    a=[f*c+g*s for f,g in zip(u,v)]
    assert dot(v,v).contains(1) and dot(u,v).contains(0) and dot(a,a).contains(1)
    return a
@lru_cache(maxsize=8192)
def coefficients3(d,q,x,y,t,prec):
    assert prec==ctx.prec
    a=frame(d,q,x,y)
    u=rad(t);c=u.cos();s=u.sin()
    M=[]
    for j in range(3):
        v=[A(int(i==j)) for i in range(3)]
        values=[c*f+s*g+(1-c)*h*a[j] for f,g,h in zip(v,cross(a,v),a)]
        row=[]
        for j0 in values:
            w=j0*10**10
            n=int((w+A('.5')).mid().floor().unique_fmpz())
            assert abs(w-n)<1 and abs(n)<=10000000001
            row.append(n)
        M.append(row)
    return np.array(M,dtype='i8')
def padwidth(w):
    # Euclidean interpolation bound sequential in each variable. The weights
    # of earlier interpolation operators are nonnegative and sum to one.
    z=(rad(w[2])**2+3*(rad(w[0])**2+rad(w[1])**2))*411000000/8
    return 2+int(z.upper().ceil().unique_fmpz())
def sweep(data,left,d,q,h,stop,move,gap,levels=32,cap=18,width=None,skip_outside=True):
    t0=perf_counter()
    d,q,h,stop=map(Fraction,(d,q,h,stop))
    assert 0<h<2 and 0<=d<=20-h and 0<stop<=60
    x,fa,y,fb=side(data,left)
    shift=np.array(move,'i8')
    assert abs(shift).max()<=10000000 and shift[1]==0
    b=y[fb];T=Divide(b)
    @lru_cache(maxsize=1024)
    def local(z):
        return coefficients3(d,q,*z,ctx.prec)
    @lru_cache(maxsize=192)
    def matrix(z):
        v=(x@local(z)+5000000)//10000000
        assert abs(v).max()<411000000
        return v+shift
    if width is None:width=((-h,h),(-h,h))
    pairs=[tuple(Fraction(j) for j in a) for a in width]
    assert all(-h<=a<b<=h for a,b in pairs)
    stack=[(0,pairs+[(stop*j/levels,stop*(j+1)/levels)],None,None) for j in reversed(range(levels))]
    checked=0;tests=0;projections=0;branches=0;deep=0;root=0;discard=0;pruned=0
    def center(p):return tuple((a+b)/2 for a,b in p)
    def alt(p):return [(a if a>0 else b if b<0 else Fraction(0)) for a,b in p[:2]]
    while stack:
        g,p,i,j=stack.pop()
        checked+=1;deep=max(deep,g)
        if skip_outside and g>=2:
            u,v=alt(p)
            if rad(u).cos()*rad(v).cos()<rad(h).cos():discard+=1;continue
        verts=list(product(*p))
        dt=[r-l for l,r in p]
        margin=gap+padwidth(dt)
        assert 0<margin<20000000
        if i is None:
            # AABB of all corners enlarged for the exact 3D cell.
            z=np.concatenate([matrix(w)[fa] for w in verts],axis=1)
            i,j,m=T.candidates(z,margin)
            tests+=m;root+=1
        if not len(i):continue
        u=fa[i]
        corners=np.concatenate([matrix(w)[u] for w in verts],axis=1)
        for pos in [center(p),verts[-1],verts[0],*verts[1:-1]]:
            projections+=len(i)
            v=closest(matrix(pos)[fa[i]],b[j])
            keep=~test(corners,b[j],margin,v)
            i,j=i[keep],j[keep]
            if not len(i):break
            corners=corners[keep]
        if not len(i):continue
        if g>=cap:
            return dict(complete=False,pending=len(stack),depth=g,left=left,bounds=[[str(f) for f in z] for z in p],upper=int(i[0]),girdle=int(j[0]))
        k=int(np.argmax([float(dt[0])*1.73,float(dt[1])*1.73,float(dt[2])]))
        a,c=p[k];m=(a+c)/2
        for sub in [(m,c),(a,m)]:
            v=p.copy();v[k]=sub
            stack.append((g+1,v,i,j))
        branches+=1
    assert root==levels and checked==2*branches+levels
    return dict(complete=True,checked=checked,roots=root,left=left,branch=branches,tests=tests,projections=projections,
                depth=deep,discard=discard,seconds=perf_counter()-t0,prec=ctx.prec,
                deg=[str(w) for w in (d,q,h,stop)],width=[[str(i) for i in z] for z in width],gap=gap)
