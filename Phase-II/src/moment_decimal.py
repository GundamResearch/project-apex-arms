"""100-decimal, stdlib-only check of the finite-panel equalities.
No binary floating-point arithmetic in the verification.
"""
from decimal import Decimal as F,localcontext
from math import prod
from io_apex import OUT,dump
R=OUT/'repeats'
def angle(x):
    k=0;t=x;s=x
    while abs(t)>F('1e-114'):
        k+=1;t*=-x*x;s+=t/(2*k+1)
    return s
def trig(x,is_sin):
    k=1 if is_sin else 0
    t=x if is_sin else F(1)
    s=t
    while abs(t)>F('1e-114'):
        k+=2;t=-t*x*x/(k*(k-1));s+=t
    return s
def check(n,inside=False):
    with localcontext() as c:
        c.prec=100
        pi=16*angle(F(1)/5)-4*angle(F(1)/239)
        co=trig(pi/(2*n),False)
        e=trig(pi/(4*n),True)/trig(pi/(4*n),False)/(4*n)
        t=F('.70') if inside else F(1)
        p=[t*(trig(pi*j/n,False)+co)/(co+1) for j in range(n)]
        w=[(-1)**(n-1)/(x*x*prod(x-v for v in p if v!=x)) for x in p]
        w=[a/sum(map(abs,w)) for a in w]
        m=sum(abs(a)*b*b for a,b in zip(w,p))/sum(abs(a)*b for a,b in zip(w,p))
        q=[m*4/9,m*8/9,m*12/9] if inside else [F(0),F('.5'),F(1)]
        contrast=[]
        for u,a in zip(w,p):
            for v,b in zip((1,-2,1),q):contrast.append((u*v/2,a,b))
        d1=sum(abs(u)*a*b*(a-b) for u,a,b in contrast if u>0)
        d2=sum(abs(u)*a*b*(a-b) for u,a,b in contrast if u<0)
        maxerr=F(0)
        for i in range(n+1):
            for j in range(n-i+1):
                k=sum(u*a**i*((a*b)**j if j else F(1)) for u,a,b in contrast)
                maxerr=max(maxerr,abs(k))
        gap=abs(d2-d1-e*t*(q[-1]-q[0])**2)
        assert gap<F('1e-90') and maxerr<F('1e-90')
        if inside:assert d1<0<d2 and abs(d1+d2)<F('1e-90')
        return dict(n=n,interior=int(inside),moments=(n+1)*(n+2)//2,precision=100,moment_error=str(maxerr),width_error=str(gap),left=str(d1),right=str(d2))
def run():
    rows=[check(n,inside) for n in [2,3,4,5,6,7,8,10,12,16,20,24,32,40,64] for inside in [False,True]]
    R.mkdir(exist_ok=True)
    dump(R/'decimal.csv',rows)
    print(sum(r['moments'] for r in rows),max(F(r['moment_error']) for r in rows),max(F(r['width_error']) for r in rows))
if __name__=='__main__':run()
