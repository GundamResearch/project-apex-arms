"""Actual-pose detection filter for the BP4 contact ledger."""
from grasp_record import *
from moments import source,cpu,gpu,real,ptr,ct,cp,sync
from bite_law import generated
from math import pi
from functools import lru_cache
import json
OCC=bs.BP/'articulation'
OUTLINES=get(bs.T/'jaw_hulls.json')
PIVOT=np.array(OUTLINES['pins'][2]['pin'])
UP=np.array(OUTLINES['skull'])
DOWN=np.array(OUTLINES['lower'])
HIT=np.array(OUTLINES['upper_xyz'])[bs.SETS[15]]
BOTTOM=np.array(OUTLINES['lower_xyz'])
SWEEP=np.deg2rad(np.arange(-8.,24.01,2.))
BASE=('central',0.,0.,31,2)
def split(h):
    tag,x,y,n,delta=h
    pivot=PIVOT+[x,y]
    points=BOTTOM[next(c['idx'] for c in OUTLINES['lower_choice'] if c['count']==n)].copy()
    points[:,[0,2]]-=pivot
    low=DOWN-pivot
    limits=np.deg2rad(np.arange(-8.,24.001,delta))
    return pivot,points,low,limits
def define(h=BASE):
    p,teeth,lower,angles=split(h)
    lower_step=np.max(np.linalg.norm(lower,axis=1))*2.*np.sin((angles[1]-angles[0])/4)
    names=dict(N_UPPER=len(UP),N_LOWER=len(lower),N_GAPES=len(angles),N_TIPS=len(teeth))
    src=generated()+''.join('#define '+k+' '+str(v)+'\n' for k,v in names.items())
    src+=''.join('#define '+n+' '+real(v)+'\n' for n,v in dict(PIN_X=p[0],PIN_Y=p[1],MOVEMENT=lower_step+1.e-7).items())
    for key,a in [('upper_outline',UP),('lower_outline',lower),('gapes',bs.phase(angles)),('upper_y',HIT[:,1]),('lower_tips',teeth)]:
        def tray(v):return real(v) if np.isscalar(v) else '{'+','.join(tray(u) for u in v)+'}'
        src+='JCONST R '+key+''.join('['+str(j)+']' for j in a.shape)+'='+tray(a)+';\n'
    return src
@lru_cache(maxsize=10)
def implementation(setup=BASE,device=True):
    s=source(('occlusion.h',),False,define(setup))
    if device:return gpu(s,['articulate'])[0]
    lib=cpu(s);lib.articulate.restype=None
    return lib.articulate
def probe(v,mode=2,pad=0.,setup=BASE,device=True):
    x=np.ascontiguousarray(v,dtype='d')
    f=implementation(setup,device)
    if device:
        a=cp.asarray(x)
        z=cp.empty_like(a)
        f(((len(a)+127)//128,),(128,),(a,np.int32(mode),z,cp.asarray([pad],dtype='d'),np.int32(len(a))))
        return z.get()
    y=np.empty_like(x)
    extra=np.array([pad],dtype='d')
    f(ptr(x),ct.c_int(mode),ptr(y),ptr(extra),ct.c_int(len(x)))
    return y
def ledger(name):
    p=BGATE/(name+'.npz');h=get(p.with_suffix('.json'))
    assert sha(p)==h['sha'] and h['book']==sha(BGATE/'design.json')
    with np.load(p) as z:
        return {k:z[k] for k in z.files}
def test():
    x=ledger('trunk')['query'][::7]
    for j in (1,2,3):
        t=perf_counter()
        y=probe(x,j)
        print(len(x),j,round(perf_counter()-t,3),np.bincount(y[:,0].astype(int),minlength=6),flush=True)
        a=probe(x[:320],j,device=False)
        b=y[:320]
        np.testing.assert_array_equal(a[:,:6],b[:,:6])
        print('residue',abs(a-b).max(),flush=True)
if __name__=='__main__':test()
