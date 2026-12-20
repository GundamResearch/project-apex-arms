"""CO2B. Transfer the two positive force certificates to a rigidly offset mount."""
from pair_intervals import *
from steer_arm import swing,obstructed,tissue,SAFE
from scipy.spatial import ConvexHull
from shoulder_certificate import GOALS,JG
def time_of_contact(d,m):
    f=Family(d);p=f.p
    r=(val(m)*3/(4*A.pi()*950*val('.49'))).root(3)
    w=-r*f.co-p.o[1]-f.v[1]
    H=f.c*f.c-(2*f.b+w)*w
    t=2*(w/(f.c+H.sqrt())).atan()
    assert f.b<0 and f.c>0 and w>0 and 0<t<p.stop
    return t*180/A.pi()
def range_proof():
    o=GOALS[-1]
    out=[]
    for d,u in zip(o['tilts'],o['stops']):
        # y(t) increasing and target y(m) decreasing. Largest rotation at lower endpoint.
        t=time_of_contact(d,PANEL[d][0])
        assert t<val(u)
        if d==6:assert t>val(o['fixed'])
        out.append(dict(tilt=d,lo=PANEL[d][0],degrees=bound_text(t)))
    return out
def bound_target(row,v,ax):
    R=interval(*map(val,row['r']))
    C=[interval(*map(val,c))+val(w)/10**9 for c,w in zip(row['C'],v)]
    assert (C[0]-.7*R>1.2 and C[0]+.7*R<3.65 and C[2]-.7*R>-val(HIPS)+val('.04') and C[2]+.7*R< -val('.12'))
    m=ax.check(C,R)
    assert m>0
    ans=dict(kg=row['kg'],axial=m)
    for name in ['narrow','basis']:
        h=hull(name);b=h[:,:3]
        corners=np.array([[float(i.lower())-1e-9,float(i.upper())+1e-9] for i in C])
        q=(np.where(b>0,corners[:,0],corners[:,1])*b).sum(1)+h[:,3]
        gap=float((q-np.linalg.norm(b*[.7,1.,.7],axis=1)*(float(R.upper())+1e-9)).max())
        assert gap>.04001
        ans[name]=gap
    return ans
def shifted(b,a,part,mirror,offset,budget=1.e-6):
    # A whole-trajectory test at this translation with a positive padding budget.
    V,J,U,C,W=ref()
    h=np.linalg.norm(np.cross(V[part]-J[0],a),axis=1).max()+1.e-6
    limb=tissue(part,b);ax=axis()
    depth=5;active=np.arange(32)
    trace=[];checks=0
    while len(active):
        width=1<<depth;positions=60*(active+.5)/width
        f=swing(b,positions,a,0)[:,part].copy()
        f[:,:,3]+=offset
        if mirror:f[:,1]*=-1
        pad=h*.5*np.deg2rad(60.)/width+SAFE+budget
        bad=obstructed(limb,ax,f,np.full(len(f),pad))
        take=np.unique(np.linspace(0,len(f)-1,4,dtype=int))
        cpu=obstructed(limb,ax,f[take],np.full(len(take),pad),False)
        np.testing.assert_array_equal(bad[take],cpu)
        checks+=len(take)
        trace.extend(dict(level=depth,cell=int(i),pad=pad,pairs=int(n)) for i,n in zip(active,bad))
        active=(active[bad>0,None]*2+np.array([0,1])).ravel()
        if depth>23 or len(active)>512:raise ArithmeticError((part,mirror,depth,len(active)))
        depth+=1
    assert sum(2.**-item['level'] for item in trace if item['pairs']==0)==1.
    return dict(part=part,mirror=mirror,guard=SAFE,extra=budget,max_depth=depth-1,radius=h,cpu_cases=checks,faces=len(limb.v),trace=trace)
def shells(d,v,azimuth=320):
    # Whole-arc separating support in 32 subintervals. Also record any static
    # vertices inside the *filled* outer polyhedron that includes the girdle.
    V,J,U,C,W=ref();out=[]
    a=turnvector(d,azimuth)
    M=Rotation.from_rotvec(np.deg2rad(np.linspace(0.,60.,33))[:,None]*a).as_matrix()
    for j,x in enumerate(V):
        views=[(0,np.arange(len(x)))]
        if j==0:
            f=arm.bones()[0][1]
            for mm in [80,100,120,150]:
                # Faces with any vertex inside omitted from this distal diagnostic.
                mask=np.linalg.norm(x-J[0],axis=1)>=mm*.001
                views.append((mm,np.unique(f[mask[f].all(1)])))
        for name in ['narrow','basis']:
            h=hull(name);b=h[:,:3]
            assert np.max(abs(np.linalg.norm(b,axis=1)-1))<1.e-12
            for mm,ids in views:
                y=x[ids]-J[0]
                verts=y[ConvexHull(y).vertices]
                r=np.linalg.norm(y,axis=1).max()+1e-6
                C=M@verts.T+(J[0]+v)[None,:,None]
                worst=(b@C).min(2)+h[:,3]
                curv=np.deg2rad(60./32)**2*r/8.+1e-8
                lower=np.minimum(worst[1:],worst[:-1]).max(1).min()-curv
                sample=[]
                for rot in [M[0],M[-1]]:
                    pos=y@rot.T+J[0]+v
                    q=(pos@b.T+h[:,3]).max(1)
                    sample.append(dict(minimum=float(q.min()),inside=int((q<0).sum()),n=len(q)))
                out.append(dict(part=j,shell=name,cut_mm=mm,lower=float(lower),samples=sample))
    return out
def run():
    wh.ctx.prec=192
    print(range_proof(),flush=True)
    ax=Axial()
    b=build_parcel(100,0)
    for d in [6,20]:
        q=get(HERE/(str(d)+'.json'))
        a=turnvector(d,320)
        for o in GOALS[1:]:
            v=np.array(o['shift'])*1.e-9
            assert not v[1] and min(q['motion']['x'])+v[0]>.52
            targets=[bound_target(r,o['shift'],ax) for r in q['cover']]
            traces=[] if o['name']=='reference' else [shifted(b,a,i,m,v) for i,m in product(range(3),[False,True])]
            hulls=shells(d,v)
            put(JG/('shift_'+o['name']+'_'+str(d)+'.json'),dict(times=range_proof(),offset=o['shift'],tilt=d,
                target=targets,traces=traces,hulls=hulls))
            print(d,o['name'],'gap',min(t['axial'] for t in targets),min(t['narrow'] for t in targets),
                'sweeps',sum(len(t['trace']) for t in traces),'torso',[(x['part'],x['cut_mm'],round(x['lower'],4)) for x in hulls if x['shell']=='narrow'],flush=True)
if __name__=='__main__':run()
