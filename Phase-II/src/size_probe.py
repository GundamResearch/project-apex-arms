"""CR3. No mass observation. Evaluate a supported command before weight transfer."""
from cap_positive import *
from touch import independent
from io_apex import dump
def check(name,d,q,h,lo,hi,gap=10,force='1.025',mode='all',bits=192,load_fraction=F(1)):
    now=perf_counter()
    d,q,h,lo,hi,gap=map(exact,(d,q,h,lo,hi,gap))
    assert 0<=d and 0<h<2 and d+h<=20 and 30<=lo<hi<=80
    clear(bits)
    goal=gap*10**6;assert goal.denominator==1
    g=int(goal);ax=axial_data()
    key=BASE/f'{name}_{bits}.json'
    checks=dict(name=name,half_deg=str(h),d=str(d),q=str(q),low=str(lo),high=str(hi),move=MOVE,
                gap_nm=g,force=force,precision=bits)
    assert (load_fraction==1) != name.startswith('partial_')
    if load_fraction!=1:checks['partial']=str(load_fraction)
    if key.exists():
        old=get(key)
        assert all(old[k]==v for k,v in checks.items())
        print(name,'already covered')
        return old
    cv=covering(name,d,q,h,lo,hi,force,ax,load_fraction=load_fraction)
    print(name,cv,flush=True)
    checks['positive']=cv
    if not cv['complete'] or mode=='force':return checks
    stop,stats=stop_bound(d,q,h,lo)
    checks.update(angle=stats,stop=str(stop))
    reports=[]
    for left in (True,False):
        r=cg.sweep(meshdata(),left,d,q,h,stop,MOVE,g,levels=32,cap=21)
        reports.append(r)
        print(name,r,flush=True)
        if not r['complete']:return dict(**checks,spacing=reports)
    checks['spacing']=reports
    if mode=='noaxial':return checks
    V,J,U,C,W=ref()
    a=turnvector(float(d),float(q));offset=np.array(MOVE)*1e-9
    # For any arc angle <=60°, a change of axis by h moves each point by at
    # most 2 sin(t/2) |a-a0| radius <= rad(h) radius. Verify radius numerically.
    rmax=max(np.linalg.norm(x-J[0],axis=1).max() for x in V)
    assert rmax<1.19999
    margin=1.2*np.deg2rad(float(h))+1.e-6
    def maximum(v0,s):return float((projection(v0-J[0],a,s,0.,np.deg2rad(60.))+J[0]@s).max())
    # The proximal link has a much smaller proved radius (env.side).
    # For a 10% exploratory touch the global 1.2 m overestimate was inconclusive.
    if load_fraction==1:
        y=[-maximum(V0,EY)-margin for V0 in V]
    else:
        assert np.linalg.norm(V[0]-J[0],axis=1).max()<.411
        env.side(meshdata(),True)
        y=[-maximum(V0,EY)-(.411*np.deg2rad(float(h))+1.e-6 if j==0 else margin) for j,V0 in enumerate(V)]
    x=[-maximum(V0,-np.array([1.,0.,0.]))+offset[0]-margin for V0 in V]
    # A pure y separation for the proximal bone is inconclusive by 0.60 mm.
    # A fixed oblique supporting plane separates the entire swept humerus.
    # Sagittal translation cancels since it is shared by both bodies.
    r80=float(wh.radius(hi).upper())
    assert y[1]>r80+.0001 and min(y)>.1 and min(x)>.52
    vec=np.array([.5,1.,0.])
    top=maximum(V[0],vec)+.000725*np.linalg.norm(vec)
    assert .000725>.411*np.deg2rad(float(h))+1.e-6
    center=-maximum(V[2][13278:13279],np.array([-1.,0.,0.]))-margin
    gap=.5*center-top-r80*np.hypot(.7*.5,1.)
    assert gap>.10
    checks['separation']=dict(normal=vec.tolist(),min_center=center,max_humerus=top,slack=gap)
    b=build_parcel(100,0)
    checks.update(radius=rmax,margin=margin,x=x,y=y)
    checks['sweep']=[shifted(b,a,j,m,offset,budget=margin) for j,m in product(range(3),[False,True])]
    checks['shells']=shells(float(d),offset,float(q))
    assert min(r['lower'] for r in checks['shells'] if r['shell']=='basis')>.05+margin
    checks['seconds']=perf_counter()-now
    checks['complete']=True
    print(name,'passed',round(checks['seconds'],2),flush=True)
    put(key,checks)
    return checks

def run():
    for b in (144,224):
        r=check('partial_size_l','19.9','307.5','.1',30,80,10,bits=b,load_fraction=F(1,10))
        assert r['complete'] and r['partial']=='1/10'
        proof=independent()
        put(BASE/f'partial_45_{b}.json',proof)
        print(b,proof,flush=True)
if __name__=='__main__':run()
