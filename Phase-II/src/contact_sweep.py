"""BT3. Check all 92,049 saved poses against independent geometry and force inputs."""
from projected import *
from mouth_check import bs,angular,vol,OUTLINES,BOTTOM,split
import chord
from scipy.spatial.transform import Rotation
def constants_bt():
    raw=chord.option(DENSE)
    angles=[]
    for b in bs.BENDS[:,1]:
        w=bs.D0+bs.D1*np.exp(1j*(bs.THETA+np.linspace(-b,b,21)))
        angles.extend(w/abs(w))
    raw+='JCONST R cervical[63][2]={'+','.join('{'+chord.real(x.real)+','+chord.real(x.imag)+'}' for x in angles)+'};\n'
    raw+=f'#define CLOUD_UP {len(OUTLINES["upper_xyz"])}\n#define CLOUD_END {len(OUTLINES["upper_xyz"])+len(BOTTOM)}\n'
    raw+='#define ARM_Y '+chord.real(vol.geom('basis')[0,1])+'\n'
    raw+='#define RAW_RADIUS '+chord.real(max(np.linalg.norm(split(DENSE)[2],axis=1)))+'\n'
    return raw
def base_bt():
    return '\n'.join([(SOURCE/'types.h').read_text(),constants_bt(),(SOURCE/'projected.h').read_text(),
                       (SOURCE/'contact_sweep.h').read_text()])
@lru_cache(maxsize=4)
def produce(device):
    code=base_bt()
    if device:return gpu(code,['form_actual'])[0]
    f=cpu(code).form_actual;f.restype=None
    return f
@lru_cache(maxsize=2)
def inputs_bt(device):
    pivot=split(DENSE)[0]
    lo=BOTTOM.copy();lo[:,[0,2]]-=pivot
    cloud=np.ascontiguousarray(np.vstack([OUTLINES['upper_xyz'],lo]),dtype='f8')
    O,u,v,w,a,b,e,f=vol.geom('basis')
    arr=angular('basis')
    A,B,T=[Rotation.from_rotvec(k[:,None]*axis) for k,axis in zip(arr.T,[a,b,e])]
    D=A*B
    J=A.apply(u);K=J+D.apply(v);r=K+(D*T).apply(w)
    bone=np.ascontiguousarray(np.c_[J,K,r,np.broadcast_to(a,J.shape),A.apply(b),D.apply(e)])
    assert bone.shape==(len(arr),18)
    if device:return cp.asarray(bone),cp.asarray(cloud)
    return bone,cloud
def populate(d,z):
    idx=z['posture'][:,4];n=len(d)
    assert set(map(lambda x:vol.CONFIG[x][0],d['case'].unique()))=={'basis'}
    factor=d.hand.to_numpy()/(1300.*d.linear.to_numpy()**2*d.score.to_numpy()*d.gain.to_numpy())
    q=np.c_[z['x'],d.bend,np.arange(n),idx,d.linear,d.length,factor,z['caps'],z['guard']]
    assert q.shape==(n,29)
    return np.ascontiguousarray(q)
def full(q,device=True):
    f=produce(device);p,c=inputs_bt(device);n=len(q)
    if device:
        z=cp.empty((n,42),'f8')
        f(((n+127)//128,),(128,),(cp.asarray(q),p,c,z,np.int32(n)))
        return z.get()
    z=np.empty((n,42),'f8')
    f(ptr(q),ptr(p),ptr(c),ptr(z),ct.c_int(n))
    return z
def comparison(d,z,y):
    expected=form0(z)
    err=np.max(abs(y[:,:33]-expected),axis=0)
    names=['upper_ray','lower_ray','open_ray','neck_gap','arm_side','distance']
    distance=np.max(abs(y[:,[33,34,35,36,39,40]]-d[names].to_numpy()),axis=0)
    flags=np.c_[d.arm_neck>.15,d.arm_skull>0,d.strict,d.tight]
    mismatch=np.c_[y[:,37]>0,y[:,38]>0,y[:,41]>0,y[:,41]>1]!=flags
    print('capacities',np.max(err[:9]),np.max(err[9:18]),np.max(err[18:21]),np.max(err[21:30]),np.max(err[30:]))
    print('guard',distance,'flags',mismatch.sum(0),flush=True)
    if mismatch.any():print(np.flatnonzero(mismatch.any(1))[:20])
    return dict(max_form=err.tolist(),max_guard=distance.tolist(),flags=mismatch.sum(0).tolist())
def verify_bt():
    d,z=read();q=populate(d,z)
    results={};x={}
    with Meter(.25) as meter:
        for dev in (True,False):
            meter.active='gpu' if dev else 'cpu'
            full(q[:10],dev)
            t=perf_counter()
            y=full(q,dev)
            elapsed=perf_counter()-t
            x[dev]=y
            print(dev,elapsed,flush=True)
            results[str(dev)]=comparison(d,z,y)|dict(seconds=elapsed)
    report=dict(n=len(d),device=model(),stats=meter.stats(),results=results,discrepancy=abs(x[True]-x[False]).max(0).tolist(),
       source=sha(LIVE/'tape.npz'),form='form0 33, upper ray, lower ray, initial ray, neck gap, arm-neck flag, arm-braincase flag, lateral margin, correction, level')
    checkpointer(BT/'rebuild.npz',report,dict(gpu=x[True],cpu=x[False]))
    for r in results.values():
        assert max(r['max_form']+r['max_guard'])<1.e-9 and max(r['flags'])==0
    assert max(report['discrepancy'])<1.e-9
if __name__=='__main__':verify_bt()
