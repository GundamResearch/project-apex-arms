"""Standalone rigid-path audit. All inputs are hexadecimal binary64 numbers."""
from flint import acb,arb,acb_poly,ctx
from pathlib import Path
from time import perf_counter
import gzip,json,hashlib,sys,math
I=acb(0,1)
def exact(q):
    u=float.fromhex(q);assert math.isfinite(u)
    n,d=u.as_integer_ratio()
    return arb(n)/d
def segment(s,act,H,tip,N=36):
    center,v,omega,yaw=s
    a,b=act
    alpha=omega*H;beta=b*H*H
    c=[(I*yaw).exp()]
    c.append(I*alpha*c[-1])
    for j in range(2,N+1):
        c.append(I*(alpha*c[-1]+beta*c[-2])/j)
    R=arb(4)
    rem=((R*abs(alpha)+R*R*abs(beta)/2).exp()/(R**N*(R-1))).upper()
    speed=max(abs(v),abs(v+a*H)).upper()
    # triangle estimates also work for a sign change of velocity.
    speed=(abs(v)+H*abs(a)).upper()
    yaw_rate=(abs(omega)+H*abs(b)).upper()
    shift=(acb_poly(c)*acb_poly([H*v,H**2*a])).integral()
    center_error=arb(0,(rem*H*speed).upper())
    end=(center+shift(1)+acb(center_error,center_error),v+a*H,omega+b*H,yaw+alpha+beta/2)
    point_error=arb(0,(rem*(H*speed+abs(tip))).upper())
    curve=shift+tip*acb_poly(c)+center+acb(point_error,point_error)
    # Full acceleration of the leading point, in physical seconds.
    acceleration=abs(a)+speed*yaw_rate+abs(tip)*(abs(b)+yaw_rate**2)
    return curve,end,acceleration
def inspect(control,n=36):
    h,L,R,x,y,yaw,v,w,seconds=map(exact,control['initial'])
    assert h>0 and R>0 and L>0 and h*len(control['steps'])==seconds
    p=(acb(0),v,arb(0),arb(0));q=(acb(L+R+x,y),w,arb(0),yaw)
    tested=0;worst=math.inf;pos=None;depth=0;minimum=math.inf
    def right(u,s):return u.real*s.real+u.imag*s.imag
    def cover(arc,x,y,p,q,k):
        nonlocal tested,worst,depth,pos
        tested+=1;depth=max(k,depth)
        if abs(p)<R:
            pos=[float(h*(i+x)),float((abs(p)-R).upper())]
            return True
        if abs(q)<R:
            pos=[float(h*(i+y)),float((abs(q)-R).upper())]
            return True
        # The floating estimate proposes a separating direction only.
        u=complex(p.mid());v=complex(q.mid());e=v-u
        z=u+max(0.,min(1.,-(e.conjugate()*u).real/abs(e)**2))*e if abs(e)>1e-80 else u
        if abs(z)>0:
            a=acb(z.real,z.imag)
            T=R+(ah+aq)*((y-x)*h)**2/8
            slack1=right(p,a)/abs(a)-T
            slack2=right(q,a)/abs(a)-T
            if slack1>0 and slack2>0:
                worst=min(worst,float(slack1.lower()),float(slack2.lower()))
                return False
        if k>=65:raise ValueError(('unresolved',i,x,y))
        m=(x+y)/2;A=arc(m)
        return cover(arc,x,m,p,A,k+1) or cover(arc,m,y,A,q,k+1)
    for i,t in enumerate(control['steps']):
        a,b,c,d=map(exact,t)
        G,p,ah=segment(p,(a,b),h,L,n)
        H,q,aq=segment(q,(c,d),h,arb(0),n)
        minimum=min(minimum,float(p[1].lower()),float(q[1].lower()))
        Y=G-H
        if cover(Y,arb(0),arb(1),Y(0),Y(1),0):break
    result=dict(hit=int(pos is not None),visited=tested,depth=depth,bounds_m=pos[1] if pos else worst,seconds=pos[0] if pos else None,
                minimum_signed_speed=minimum)
    assert (result['bounds_m']<0)==bool(pos)
    return result
def main(source,precision=192):
    if not __debug__:raise ValueError('Assertions required')
    ctx.prec=precision
    t=perf_counter();seen=0
    data=json.loads(gzip.decompress(Path(source).read_bytes()))
    for record in data:
        item=inspect(record['control'])
        assert item['hit']==record['verdict']
        print(record['world'],item);seen+=1
    print('PASS',seen,perf_counter()-t)
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('controls.json.gz'))
