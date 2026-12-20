"""CO4. Smaller and larger repertoires under a bilateral clearance limit."""
from registration_test import *
import bone_envelope as env
from shoulder_certificate import MOVE,verify_geometry
from ray_joint import pair,rays,flip,transform,report
from pathlib import Path
from io_apex import RAW
from scipy.spatial.transform import Rotation
ACTION={
 'light':(20,307,'30','74.2'),
 'heavy':(6,336,'67.8','80'),
 'bridge':(7.25,330,'62','79'),
 'middle':(8,321,'63.5','78.5'),
 'broad':(6,346,'69.75','80'),
 'near':(20,308,'30','74')}
SAVE=JG/'decision'
class Alternate(Family):
    def __init__(self,d,q,reserve='1.025'):
        super().__init__(d)
        # Only the squeeze multiplier changes from CN2; centres, normal and contact path stay fixed.
        if reserve!='1.025':self.p=Pair(squeeze=reserve)
        self.u=u=ball_axis(rad(d),rad(q));v=self.v;p=self.p
        self.b=v[1]-dot(v,u)*u[1]
        self.c=cross(u,v)[1]
        assert self.c>0 and self.b<0
        g=cross(p.n,u)
        self.speed=dot(p.a,g)-integer_hull(neg(g))
        assert self.speed>0
        self.bases=(neg(u),*self.bases[1:])
    def contact(self,m):
        p=self.p
        r=wh.radius(m)
        w=-r*self.co-p.o[1]-self.v[1]
        H=self.c*self.c-(2*self.b+w)*w
        t=2*(w/(self.c+H.sqrt())).atan()
        assert w>0 and 0<t<p.stop
        return t*180/A.pi()
def load_cover(spec,ax,move,reserve='1.025'):
    d,q,lo,hi=spec
    r=Alternate(d,q,reserve);a=val(lo);h=val(hi)-a
    cells=[];causes=Counter()
    # Check the full control, including all forces and moments, on each interval.
    stack=[(0,0)]
    while stack:
        k,j=stack.pop()
        m=interval(a+h*j/(1<<k),a+h*(j+1)/(1<<k))
        v=r.item(m,ax)
        if isinstance(v,str):
            if k>=24 or len(cells)>20000:raise ArithmeticError((spec,k,j,m,v))
            causes[v]+=1
            stack.extend([(k+1,2*j+1),(k+1,2*j)])
        else:
            v['translated']=bound_target(v,move,ax)
            cells.append(dict(depth=k,cell=j,**v))
    assert sum(Fraction(1,1<<t['depth']) for t in cells)==1
    t=r.contact(lo)
    return dict(splits=dict(causes),cover=cells,theta=bound_text(t),final=bound_text(r.contact(hi)),
        axial=min(x['translated']['axial'] for x in cells),envelope=min(x['translated']['narrow'] for x in cells),
        effort=max(abs(float(y)) for x in cells for y in x['torque'][1]),stop=ceiling(t*10**6)/1.e6,
        pressure=max(float(x['pressure'][1]) for x in cells),speed=min(float(x['speed'][0]) for x in cells))
def surface(k,d,q,move,theta):
    # A mirror of the arm against the original girdle is equivalent to the
    # original arm against a reflected girdle with reversed triangle winding.
    from ray_joint import Bone,unit,axial
    A,G=pair()
    v,faces,c,_=axial()
    J=ref()[1]
    Bleft=Bone(v*[1,-1,1],faces[c==83,::-1],unit(J[1]-J[0]),'girdle')
    frames=np.stack([transform(d,q,t,np.array(move)/1e6) for t in np.linspace(0,theta,121)])
    out=[]
    for mirror,B in enumerate([G,Bleft]):
        for x,y,t in [(A,B,frames),(B,A,flip(frames))]:
            for mode in ['smooth','flat']:
                z=rays(x,y,t,mode,True)
                for w in report(x,y,t,mode,z):
                    w['mirror']=mirror;w['action']=k;w['fraction']=np.arange(len(w))/120.
                    w['angle_deg']=w['fraction']*theta
                    out.append(w)
    data=pd.concat(out,ignore_index=True)
    data.to_csv(SAVE/(k+'_rays.csv.gz'),index=False)
def verify(k,spec,ax,mesh,move=MOVE,spacing=10010000,casts=True,reserve='1.025'):
    start=perf_counter()
    d,q,lo,hi=spec
    a=turnvector(d,q);b=build_parcel(100,0)
    v=np.array(move)/1.e9
    load=load_cover(spec,ax,move,reserve)
    print(k,d,q,'theta',load['theta'],'cover',len(load['cover']),'elbow',load['effort'],flush=True)
    stop=Fraction(str(load['stop']))
    assert stop<=60
    sweeps=[]
    for left in (True,False):
        r=env.prove_side(mesh,left,(d,q),stop,move,spacing,levels=32,cap=16)
        assert not r['failed'] and not r['pending'],r
        sweeps.append(r)
    V,J,U,C,W=ref()
    def pos(v0,s):return float((projection(v0-J[0],a,s,0.,np.deg2rad(60.))+J[0]@s).max())
    y=[-pos(V0,EY) for V0 in V]
    x=[-pos(V0,-np.array([1.,0.,0.]))+v[0] for V0 in V]
    assert min(y[:2])>float(wh.radius(hi).upper())+.0001 and min(y)>.1 and min(x)>.52
    checks=[shifted(b,a,j,m,v) for j,m in product(range(3),[False,True])]
    hulls=shells(d,v,q)
    assert min(x['lower'] for x in hulls if x['shell']=='basis')>.05
    if casts:surface(k,d,q,move,float(stop))
    meta=dict(action=k,delta=d,azimuth=q,kg_min=lo,kg_max=hi,offset=move,clearance_nm=spacing,squeeze=reserve,
        leaves=len(load['cover']),elbow=load['effort'],axial=load['axial'],target=load['envelope'],
        theta_upper=load['stop'],seconds=perf_counter()-start,precision=wh.ctx.prec)
    put(SAVE/(k+'.json'),dict(summary=meta,load=load,spacing=sweeps,thorax=hulls,collision=checks,x=x,y=y))
    print(k,'complete',round(meta['seconds'],2),flush=True)
    return meta
def run(keys=None):
    SAVE.mkdir(parents=True,exist_ok=True)
    wh.ctx.prec=160
    verify_geometry()
    mesh=env.compact(arm.source_default())
    ax=Axial()
    summary=[]
    for k in (keys or ACTION):
        summary.append(verify(k,ACTION[k],ax,mesh))
    if not keys:dump(SAVE/'actions.csv',summary)
if __name__=='__main__':run()
