"""BV5C. Compute joint and centroid loads with an actual external support contact."""
from shaft_geometry import *
from dataclasses import asdict
from io_apex import put
from scipy.spatial.transform import Rotation
from functools import lru_cache
from itertools import product
EFFORT=TRIADS/'effort'
BASEM=float(np.sum(body.BASE[12:15]))
AM=float(get(TRAITS/'arm_facts.json')['arm_actuators_kg_if1060'])
S335=(335./MASS)**(1/3)
BATCH=256
GOAL=['effort','fraction_band','payload_adult','payload_juvenile']
RULES={'nominal':{},'weightless':{'kg':0.},'fixed':{'grow':False},'m20':{'kg':20.},
    'm50':{'kg':50.},'m90':{'kg':90.},'actuator_stress':{'kg':AM},
    'dry':{'mu':.5},'rough':{'mu':1.5},'very_rough':{'mu':2.},
    'lever':{'lever':True},'torque_half':{'torque':.5},'torque_doubled':{'torque':2.},
    'low':{'grip':.5},'high':{'grip':1.5},'strong':{'grip':1.5,'torque':1.5},
    'weak':{'grip':.5,'torque':.5},'strong20':{'grip':1.5,'torque':1.5,'kg':20.},
    'm20_rough':{'kg':20.,'mu':1.5},'m20_dry':{'kg':20.,'mu':.5}}
def model_row(b,mu=1.,kg=BASEM,grow=True,lever=False,torque=1.,grip=1.):
    return np.r_[mu,650.,torque*(b.L if lever else 1.),grip,b.mass(kg,grow)]
def parameter_rows(b,rules):return np.stack([model_row(b,**RULES[k]) for k in rules])
@lru_cache()
def functions_effort(dev):
    hdr=(f'#define NFACE {len(hull("basis"))}\n#define PHI {len(PHASE)}\n'
         f'#define NROM {len(HINGES)}\n#define BLOCK {BATCH}\n#define REF335 {S335:.17g}\n')
    text=(ROOT/'src/types.h').read_text()+'\n'+hdr+(ROOT/'src/pinch.h').read_text().split('ENTRY void pinch')[0]+'\n'
    text+=(ROOT/'src/tangent.h').read_text().split('INLINE P3v site')[1].split('ENTRY void tangent')[0].join(['INLINE P3v site','\n'])
    text+=(ROOT/'src/shaft_effort.h').read_text()
    if dev:return gpu(text,['place_arm','expense_arm','consolidate'])
    lib=cpu(text);f=[lib.place_arm,lib.expense_arm]
    for k in f:k.restype=None
    return f
def launch_effort(dev,k,n,*args):
    g=functions_effort(dev)[k]
    if dev:
        g(((n+127)//128,),(128,),tuple(np.int32(x) if isinstance(x,int) else x for x in args)+(np.int32(n),))
    else:
        g(*(ct.c_int(x) if isinstance(x,int) else ptr(x) for x in args),ct.c_int(n))
def condense(records,tier,core,dev):
    _,s,n=records.shape
    if dev:
        grid=(2,len(HINGES),s,4,4)
        out=cp.empty(grid,'f8')
        fn=functions_effort(dev)[2]
        fn((grid[0]*grid[1]*s,),(BATCH,),(records,tier,core,out,np.int32(n),np.int32(s)))
        return out.get()
    a=np.zeros((2,len(HINGES),s,4,4),'f8')
    a[:,:,:,:,1:3]=-1
    for il in range(2):
        for h in range(len(HINGES)):
            ids=np.flatnonzero((tier<=h)&((core>0)|(il==0)))
            if ids.size==0:continue
            for j,m in product(range(s),range(4)):
                y=records[2*m,j,ids]
                z=int(y.argmax());dst=a[il,h,j,m]
                dst[3]=np.sum(records[8+m,j,ids])
                if y[z]>0.:dst[:3]=y[z],ids[z],records[2*m+1,j,ids[z]]
    return a
def panel_inputs(name,b,shape,ids,idx=None,rules=tuple(RULES)):
    base=fields(name,1.,shape,idx)
    _,vec,a=populate(b,geometry(name)[1] if idx is None else geometry(name)[1][idx])
    free,core=allowed(name,b)
    if idx is not None:
        free=free[idx];core=core[idx]
    mask=hull('narrow')
    ax=np.r_[base[4][1],1.,base[4][2]]
    object_mask=np.c_[mask[:,[0,2]],mask[:,3]-.04,np.linalg.norm(mask[:,:3]*ax,axis=1)]
    assert len(object_mask)==len(base[1])
    args=(vec,base[1],object_mask,*base[3:5],base[6],ids,free.astype('i4'))
    weights=np.ascontiguousarray((a/TO[None,:,None]).reshape(-1,9))
    tiers=np.searchsorted(HINGES,excursion(idx)).astype('i4')
    return args,weights,parameter_rows(b,rules),tiers,core.astype('i4')
def score(inp,dev,large=False):
    args,weights,params,tiers,core=inp
    n=len(weights);m=len(params)
    xp=cp if dev else np
    a=[xp.asarray(x,order='C') for x in args]
    v,c,q,u=[xp.asarray(x,order='C') for x in (weights,params,tiers,core)]
    obj=xp.empty((7,len(PHASE),n),'f8')
    rec=xp.empty((12,m,n),'f8')
    launch_effort(dev,0,n,*a,obj)
    launch_effort(dev,1,m*n,obj,a[3],v,c,rec,n,m)
    raw=(int(xp.count_nonzero(obj[0])),int(xp.sum(a[-1])))
    condensed=condense(rec,q,u,dev)
    if large:return condensed,raw,(rec.get() if dev else rec)
    return condensed,raw
def checks():
    EFFORT.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(29116169)
    rows=[]
    cases=[('basis',Build()),('basis',Build(1.5)),('shift',Build(1.25,18,'lower')),('basis',Build(1.,22))]
    for name,b in cases:
        for shape in SIZES:
            ids=rng.integers(0,COUNT,size=2048)
            f=fields(name,1.,shape,ids)
            v=support(f,False)
            args=panel_inputs(name,b,shape,v,ids)
            a,y,r=score(args,False,True)
            u,z,t=score(args,True,True)
            assert y==z
            np.testing.assert_allclose(r,t,atol=1.e-10,rtol=1.e-10)
            np.testing.assert_allclose(a,u,atol=1.e-10,rtol=1.e-10)
            assert (a[:,0,:,:,3]<=a[:,-1,:,:,3]).all()
            q=dict(name=name,build=b.key,shape=shape,n=len(ids)*len(PHASE),poses=len(ids),tasks=len(RULES),clear=y[0],movement=y[1],effort_error=abs(r-t).max(),reduction=abs(a-u).max())
            print(q,flush=True);rows.append(q)
    dump(EFFORT/'cpu.csv',rows)
def tier_check(name,b):
    f,c=allowed(name,b)
    t=excursion()
    for r in HINGES:
        m=(f&(t<=r)).reshape(SHAPEGRID);lab,_=label(m)
        check=m&(lab==lab[0,0,20])
        np.testing.assert_array_equal(check.ravel(),(t<=r)&c)
if __name__=='__main__':checks()