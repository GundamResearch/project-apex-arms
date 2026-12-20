"""BX1. Build a table of low-speed handling opportunities. Shoulder pulse only."""
from hold import *
import arc_clearance as arc
BX=allocation.BW/'niche'
PERCENT=list(range(90,141,5))
DELTA=list(range(-70,71,10))
LOADS=list(range(20,211,10))
SCALES=[.55,.70,.85,1.,1.20]
NORMALS=[2.,6.,10.]
PEAK=72.
def build_parcel(percent,d):
    z=(P+Q)*(percent/100.-1.)
    return Shift(step=d,increase=z,L=1.+z/(P+Q+R))
def types():
    for i,(s,d) in enumerate(product(PERCENT,DELTA)):
        yield i,s,d,build_parcel(s,d)
def arcfile(i):return BX/'clear'/f'k{i:03d}.json'
def side(b,stop):
    V,J,U,C=position(b,0.)
    y=[-(projection(v-J[0],-U[0],EY,0.,np.deg2rad(stop))+J[0,1]).max() for v in V]
    x=[-(projection(v-J[0],-U[0],[-1.,0.,0.],0.,np.deg2rad(stop))-J[0,0]).max() for v in V]
    assert min(y)>0. and min(x)>.52
    m=condition(b)[4:];u=m/m.sum()
    D=np.stack([np.sum(np.cross(U[j],C[j:]-J[j])*u[j:,None],axis=0) for j in range(3)])
    grav=G0*np.maximum(projection(D,-U[0],EZ,0.,np.deg2rad(stop)),projection(D,-U[0],-EZ,0.,np.deg2rad(stop)))
    return dict(y=y,x=x,weight=u.tolist(),self_moment=grav.tolist())
def design():
    return dict(scales=PERCENT,shift=DELTA,loads=LOADS,shape=SCALES,normal=NORMALS,shoulder=PEAK,guard=arc.SAFE,
             builds=[dict(index=i,percent=p,delta=k,length=b.lengths.tolist(),al=b.L) for i,p,k,b in types()])
def coverall():
    t=perf_counter()
    arcfile(0).parent.mkdir(exist_ok=True,parents=True)
    file=BX/'design.json'
    a=design()
    if file.exists():assert get(file)==a
    else:put(file,a)
    key=sha(file)
    data=[]
    with Meter(.7) as log:
        for i,p,d,b in types():
            f=arcfile(i)
            if f.exists():
                z=get(f);assert z['index']==i and z['design']==key
            else:
                now=perf_counter()
                log.active=f.stem
                checks=arc.set_fixed(b,arc.SAFE)
                assert not any(checks),(b,checks)
                details=[arc.cover(b,np.deg2rad(PEAK),j,mir) for j,mir in product(range(3),[False,True])]
                z=dict(index=i,design=key,checks=checks,sweeps=details,seconds=perf_counter()-now,**side(b,PEAK))
                put(f,z)
            data.append(dict(index=i,sha=sha(f),seconds=z['seconds'],tests=sum(s['cells'] for s in z['sweeps'])))
            if i%5==4 or i==0:print(i+1,p,d,data[-1]['tests'],round(perf_counter()-t,2),flush=True)
    dump(BX/'clearance.csv',data)
    put(BX/('device_'+log.stamp.replace(':','-')+'.json'),dict(model=model(),stats=log.stats()))
if __name__=='__main__':coverall()
