"""BW2. Distinct directions of forearm allocation, same total or increased span."""
from shaft_geometry import *
from shaft_effort import tier_check
import allocation
BW2=allocation.BW/'matched'
P,Q,R=np.linalg.norm(geom()[1:4],axis=1)*1000
DIST=Q/(P+Q)
REFERENCE_NUMBER=173./(385.+173.)
@dataclass(frozen=True)
class Shift(Build):
    step:int=0
    increase:int=0
    fraction:float=DIST
    tag:str='swap'
    @property
    def lengths(self):
        v=self.step+self.increase*self.fraction
        q,p=1.+v/Q,1.+(self.increase-v)/P
        assert min(q,p)>.5
        return np.array([p,q,1.])
    @property
    def key(self):
        return f'{self.tag}_{round(self.step):+04d}_{self.increase:03d}_{round(1000*self.fraction):03d}_g{self.gap:02d}'
def shifts():
    a=[Shift(step=t) for t in (-80,-60,-50,-40,-30,-20,-10,0,10,20,30,40,50,60,70,80,90,100)]
    a+=[Shift(increase=k,fraction=z,L=1+k/(P+Q+R),tag='add') for k,z in product((20,50,100),(0.,DIST,.50,.62,.75,1.))]
    a+=[Shift(gap=g,step=k) for k,g in product((-50,-20,0,20,50),(17,22,32))]
    d=(P+Q)*REFERENCE_NUMBER-Q
    a+=[Shift(step=z+d,tag='ratio') for z in (-50,-20,0,20,50)]
    assert len(set(b.key for b in a))==len(a)
    return a
def run():
    BW2.mkdir(exist_ok=True,parents=True)
    builds=shifts();candidates=[]
    for b in builds:
        h,k,_=b.lengths
        candidates.append(dict(key=b.key,**vars(b),upper=P*h,lower=Q*k,chord=P*h+Q*k+R,share=Q*k/(P*h+Q*k)))
    dump(BW2/'shapes.csv',candidates)
    r=[];t=perf_counter()
    with Meter(.7) as log:
        for name,b in product(['basis','shift'],builds):
            log.active=name+'_'+b.key
            d=store_clear(name,b);tier_check(name,b)
            r.append({k:d[k] for k in ('name','key','static','connected','components','checked','seconds')})
            print(len(r),name,b.key,d['static'],d['connected'],round(perf_counter()-t,1),flush=True)
            if log.records:dump(BW2/('device_'+log.stamp.replace(':','-')+'.csv'),log.records)
    dump(BW2/'gates.csv',r)
    put(BW2/'audit_shape.json',dict(checked=len(r),device=model(),stats=log.stats()))
if __name__=='__main__':run()