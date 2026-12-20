"""BW4. Conservative FP64 swept triangular surface test.
A point on the moving triangle changes by at most r*h within the half-interval
of h radians about its midpoint, where r bounds the distance to the pivot.
Each failure triggers bisection of that entire interval.
"""
from matched_panel import *
from skeletal_bvh import axis,relative,limb
import textwrap
PATH=allocation.BW/'approach'
EXAMPLES=[(50,60.,59.3,410.),(20,80.,59.9,404.)]
SAFE=1.e-6
def source_arc():
    # Generate a swept test using the validated BV4C triangle SAT and BVH.
    s=(ROOT/'src/skeletal_bvh.h').read_text().split('ENTRY void object_test')[0]
    p=(ROOT/'src/types.h').read_text()+'\n'+(ROOT/'src/mesh_margin.h').read_text().split('ENTRY void margins')[0]+'\n'
    assert s.count('Point c,Point u,Point v,Point w)')==2
    s=s.replace('Point c,Point u,Point v,Point w)','Point c,Point u,Point v,Point w,R pad)')
    s=s.replace(',a,b,c,u,v,w)',',a,b,c,u,v,w,pad)')
    s=s.replace('vector3(w+6))','vector3(w+6),pad)')
    s=s.replace('int *n_pair,int nt','const R *clearance,int *n_pair,int nt')
    s=s.replace('int p=i/nt;','int p=i/nt;R pad=clearance[p];')
    s=s.replace('1.e-11','pad')
    assert s.count('pad')==16
    return p+s
@lru_cache
def arc_kernel(dev):
    if dev:return gpu(source_arc(),['skeletal'])[0]
    f=cpu(source_arc()).skeletal;f.restype=None
    return f
def obstructed(a,b,frames,upper,dev=True,chunk=192):
    xp=cp if dev else np
    f=arc_kernel(dev)
    v=a.device[0] if dev else a.v
    y,d=b.device if dev else (b.v,b.b)
    n=len(v);res=[]
    for l in range(0,len(frames),chunk):
        p=xp.asarray(frames[l:l+chunk],dtype='d',order='C')
        h=xp.asarray(upper[l:l+chunk],dtype='d',order='C')
        out=xp.empty((len(p),n,2),'i4')
        z=len(p)*n
        if dev:f(((z+127)//128,),(128,),(v,y,d,p,h,out,np.int32(n),np.int32(b.offset),np.int32(z)))
        else:f(*(ptr(x) for x in [v,y,d,p,h,out]),ct.c_int(n),ct.c_int(b.offset),ct.c_int(z))
        bad=xp.sum(out[:,:,0],axis=1)
        res.append(bad.get() if dev else bad)
    return np.concatenate(res)
def at_swing(b,t):
    x=np.array(t)
    return forward(b,np.stack([-x,x*0.,x*0.],axis=1))[0]
def set_fixed(b,margin):
    tr=at_swing(b,[0.])[0]
    # One fixed motion for the three segments. Intra-arm interference is constant.
    checks=[]
    for j,k in [(1,0),(2,0),(2,1)]:
        frame=relative(tr[j:j+1],tr[k:k+1])
        a=tissue(j,b);y=tissue(k,b)
        result=obstructed(a,y,frame,np.array([margin]),False)
        np.testing.assert_array_equal(result,obstructed(a,y,frame,np.array([margin])))
        checks.append(int(result[0]))
    return checks
def cover(b,angle,j,mirrored=False,margin=SAFE):
    a=tissue(j,b);y=axis()
    m=at_swing(b,[0.])[0,j]
    x=outer(j,b).get()@m[:,:3].T+m[:,3]-geom()[0]
    r=float(np.linalg.norm(x,axis=1).max()+1.e-6)
    tape=[];depth=6;starts=np.arange(1<<depth,dtype=np.int64)
    while len(starts):
        n=1<<depth
        mid=(starts+.5)/n
        tr=at_swing(b,mid*angle)[:,j].copy()
        if mirrored:tr[:,1]*=-1.
        eps=margin+r*.5*angle/n
        bad=obstructed(a,y,tr,np.full(len(tr),eps))
        sample=np.unique(np.linspace(0,len(tr)-1,5,dtype=int))
        z=obstructed(a,y,tr[sample],np.full(len(sample),eps),False)
        np.testing.assert_array_equal(bad[sample],z)
        tape.extend(dict(level=depth,cell=int(i),count=int(k),halo=eps) for i,k in zip(starts,bad))
        if depth>22 or len(starts)>1024:raise ArithmeticError((b,j,margin,depth,len(starts)))
        refine=starts[bad>0]
        starts=np.ravel(np.c_[2*refine,2*refine+1]);depth+=1
    assert sum(1/(1<<v['level']) for v in tape if v['count']==0)==1.
    return dict(radius=r,triangle_count=len(a.v),cells=len(tape),depth=depth-1,decisions=tape)
def run():
    PATH.mkdir(exist_ok=True,parents=True)
    t=perf_counter();records=[]
    with Meter(.25) as u:
        for d,kg,stop,grip in EXAMPLES:
            b=Shift(step=d)
            margin=SAFE;checks=set_fixed(b,margin)
            print(d,'neutral',checks,flush=True)
            assert not any(checks)
            for j,k in product(range(3),range(2)):
                u.active=f'{d}_{j}_{k}'
                record=cover(b,np.deg2rad(stop),j,bool(k),margin)
                print(d,j,k,record['cells'],record['depth'],round(perf_counter()-t,2),flush=True)
                records.append(dict(mm=d,kg=kg,stop=stop,grip=grip,segment=j,mirror=k,guard=margin,tidy=checks)|record)
    put(PATH/'triangles.json',dict(segments=records,seconds=perf_counter()-t,stats=u.stats()))
if __name__=='__main__':run()