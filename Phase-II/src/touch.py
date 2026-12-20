"""CO8. A low-force contact can supply a missing measurement in this model."""
from cap_positive import *
from io_apex import dump,put
def probe(bits):
    report=check('partial_steady','19.9','314','.1',30,80,10,bits=bits,load_fraction=F(1,10))
    assert report['complete'] and report['partial']=='1/10'
    return report
def independent():
    # Any angle and every axis, any force in the declared rectangle. The
    # approach and the unloaded return are included in the same conservative bound.
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parent/'referee'))
    bits=wh.ctx.prec
    from model import Rig,squares,minus,plus,deg,H
    wh.ctx.prec=bits
    r=Rig();rt=plus(r.O,r.lever(13278));out=[]
    mmax=H(80);z=mmax*H('9.80665')/20;y=H(45);gamma=deg(2)
    total=(y*y+z*z).sqrt()
    assert total<60 and y>z*deg(47).tan()*H('1.025')
    nmin=y*gamma.cos()-z*gamma.sin()
    smax=y*gamma.sin()+z*gamma.cos()
    assert smax<nmin and nmin>0
    for j,cap in enumerate([360,189,54]):
        own=squares(r.selfgravity(j)).sqrt()
        lever=squares(minus(rt,r.J[j])).sqrt()
        overall=own+lever*total
        assert overall<cap
        out.append(dict(joint=j,own=bound_text(own),lever=bound_text(lever),total=bound_text(overall),cap=cap))
    return dict(moment=out,normal=bound_text(nmin),tangential=bound_text(smax),y=bound_text(y),z=bound_text(z))
def sharp_at(mass,degree=F(199,10),az=314,h=F(1,10),cells=64):
    # Exact analytic root on a square over the entire error cap.
    a=Alternate(degree,az)
    e0=cg.axis(0,0);e1=cg.axis(90,az);e2=cg.cross(e0,e1)
    w=-wh.radius(mass)*a.co-a.p.o[1]-a.v[1]
    assert w>0
    def edges(i):return (h*F(2*i-cells,cells),h*F(2*i+2-cells,cells))
    def turn(x,y):
        s=interval_of(y)*A.pi()/180;t=rad(degree)+interval_of(x)*A.pi()/180
        b=add(mul(s.cos(),add(mul(t.cos(),e0),mul(t.sin(),e1))),mul(s.sin(),e2))
        B=a.v[1]-dot(a.v,b)*b[1];C=cross(b,a.v)[1]
        assert B<0 and C>0
        return 2*(w/(C+(C*C-(2*B+w)*w).sqrt())).atan()*180/A.pi()
    mn=10**15;mx=0;count=0
    for i,j in product(range(cells),repeat=2):
        x=edges(i);y=edges(j)
        if not_needed((x,y),h):continue
        t=turn(x,y)
        mn=min(mn,floor(t*10**9));mx=max(mx,ceiling(t*10**9));count+=1
    return dict(kg=mass,ndeg_min=mn,ndeg_max=mx,checked=count,skipped=cells*cells-count,cells=cells)
def run(bits=192):
    clear(bits)
    report=probe(bits);f=independent()
    assert wh.ctx.prec==bits
    n=128 if bits>160 else 96
    rows=[sharp_at(m,cells=n) for m in [70,73]]
    print(bits,f,rows,flush=True)
    lo=rows[1]['ndeg_max'];hi=rows[0]['ndeg_min']
    assert lo<hi
    border=46450000000;error=200000000
    assert lo+error<border<hi-error
    # Symmetric fractional density ambiguity at identical physical dimensions.
    # Equality of m/rho suffices at all common command directions.
    contrast=F(3,143)
    assert F(70)/(1-contrast)==F(73)/(1+contrast)
    assert F(70)/(1-contrast)==F(143,2)
    extra=dict(caps=f,probed=rows,rule='if observed degree >= border keep small, else change to large',
        border_ndeg=border,error_ndeg=error,margin_ndeg=min(hi-border,border-lo)-error,
        same_volume_density_contrast=str(contrast),density_limits=[str(950*(1+z*contrast)) for z in [-1,1]],
        actions=['partial_steady','control_small','control_large'],bits=bits)
    put(BASE/f'touch_{bits}.json',extra)
    return extra
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 192)
