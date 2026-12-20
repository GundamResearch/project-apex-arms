"""CA1. Certify a prefix of an axis-tilted movement for each arm type."""
from parcels import *
from steer_arm import swing,turnvector,BZ
from arc_clearance import obstructed,SAFE
import json,zlib
CA=BZ/'evolving'
ANGLES=list(range(-20,21,4))
PHI=320.
MASS_GRID=list(range(20,211,10))
ASPECTS=[.55,.70,1.]
TILTS=[2.]
PIXELS=11
def motion(tilt):return turnvector(tilt,PHI)
def record(i,h):return CA/'sweeps'/f'arm{i:03d}_{h:+03d}.bin'
def read_file(path):return json.loads(zlib.decompress(path.read_bytes()))
def full_table():
    return dict(angles=ANGLES,azimuth=PHI,loads=MASS_GRID,scales=ASPECTS,normal=TILTS,
             base=design(),depth=PIXELS,implementation=sha(ROOT/'src'/'motor_cover.py'))
def block(b,a,part,mirror,radius,hi,inspect):
    # Certify at most 2^PIXELS cells on a fixed 72 degree arc.  Keep all points
    # to the left of the first unclassified cell, including shared boundaries.
    leaf=tissue(part,b);ax=axis()
    depth=6;index=np.arange(int(np.ceil(hi/PEAK*64)))
    trace=[];tested=0;bound=hi
    while len(index):
        n=1<<depth;x=PEAK/n
        idx=index[index*x<bound]
        if not len(idx):break
        mid=(idx+.5)*x
        T=swing(b,mid,a,0.)[:,part].copy()
        if mirror:T[:,1]*=-1.
        sep=SAFE+radius*.5*np.deg2rad(x)
        count=obstructed(leaf,ax,T,np.full(len(T),sep))
        if inspect:
            j=np.unique(np.linspace(0,len(idx)-1,3,dtype=int))
            c=obstructed(leaf,ax,T[j],np.full(len(j),sep),False)
            np.testing.assert_array_equal(count[j],c);tested+=len(j)
        trace.append([depth,idx.tolist(),count.tolist(),sep])
        fail=idx[count>0]
        if not len(fail):break
        if depth>=PIXELS:
            bound=min(bound,x*fail[0]);break
        # Unpadded tests at the first failed midpoint are diagnostics for
        # speed only. Discard the rest if even the central position fails.
        j=np.flatnonzero(count>0)
        if len(j)>=3:
            exact=obstructed(leaf,ax,T[j],np.full(len(j),SAFE))
            if (exact>0).any():
                pos=j[exact>0][0]
                bound=min(bound,float(mid[pos]))
        index=np.ravel(fail[:,None]*2+np.array([0,1]))
        depth+=1
    passed=np.zeros(1<<PIXELS,'i4')
    for n,idx,counts,halo in trace:
        width=1<<(PIXELS-n)
        for j,h in zip(idx,counts):
            if h==0:passed[j*width:(j+1)*width]+=1
    m=int(round(bound/PEAK*(1<<PIXELS)))
    assert abs(m*PEAK/(1<<PIXELS)-bound)<1.e-10 and (passed[:m]==1).all()
    return bound,dict(part=part,mirror=mirror,radius=radius,log=trace,checked=tested)
def assess(i,h,b,inspect=False):
    meta=get(arcfile(i))
    assert meta['index']==i and not any(meta['checks'])
    V,J,U,C=position(b,0.);a=motion(h)
    O=J[0];U[0]=a
    w=condition(b)[4:];w/=w.sum()
    D=np.stack([np.sum(np.cross(U[j],C[j:]-J[j])*w[j:,None],axis=0) for j in range(3)])
    bound=PEAK;tests=[]
    for part,m in product(range(3),[False,True]):
        # Radius of the swept set bounds the velocity in m/radian of all face vertices.
        r=float(np.linalg.norm(np.cross(V[part]-O,a),axis=1).max()+1.e-6)
        bound,trace=block(b,a,part,m,r,bound,inspect);tests.append(trace)
        if bound==0.:break
    def gap(stop):
        t0=np.deg2rad(stop)
        y=[-(projection(v-O,a,EY,0.,t0)+O[1]).max() for v in V]
        x=[-(projection(v-O,a,[-1.,0.,0.],0.,t0)-O[0]).max() for v in V]
        return min(y),min(x)
    y,x=gap(bound)
    if y<SAFE or x<.52:
        v=0.;u=bound
        for j in range(20):
            z=(v+u)/2
            if min(np.array(gap(z))-[SAFE,.52])>0:v=z
            else:u=z
        bound=v;y,x=gap(bound)
    assert y>0. and x>.52
    t=np.deg2rad(bound)
    grav=G0*np.maximum(projection(D,a,EZ,0.,t),projection(D,a,-EZ,0.,t))
    if not h:
        assert bound==PEAK
        np.testing.assert_allclose(grav,meta['self_moment'],rtol=1.e-13,atol=1.e-13)
    return dict(index=i,axis=h,stop=bound,x=x,y=y,self_moment=grav.tolist(),tests=tests,
        cpu=sum(s['checked'] for s in tests),count=sum(len(z[1]) for s in tests for z in s['log']))
def run():
    t=perf_counter();record(0,0).parent.mkdir(exist_ok=True,parents=True)
    spec=CA/'design.json'
    if spec.exists():assert get(spec)==full_table()
    else:put(spec,full_table())
    sig=sha(spec)
    rows=[];bank=[];n=0
    with Meter(.7) as meter:
        for i,p,d,b in types():
            for h in ANGLES:
                f=record(i,h);meter.active=f.stem
                if f.exists():
                    m=read_file(f)
                    assert m['design']==sig and m['index']==i and m['axis']==h
                else:
                    m=assess(i,h,b,i%23==0)
                    m['design']=sig
                    tmp=f.with_suffix('.tmp')
                    tmp.write_bytes(zlib.compress(json.dumps(m).encode(),5))
                    tmp.replace(f);n+=1
                r={k:v for k,v in m.items() if k not in ('tests','design','self_moment')}
                r.update(sha=sha(f),roof0=m['self_moment'][0],roof1=m['self_moment'][1],roof2=m['self_moment'][2])
                rows.append(r)
            if i%5==0:print(i+1,len(rows),round(min(k['stop'] for k in rows),2),round(perf_counter()-t,2),flush=True)
        if meter.records:dump(CA/('sweep_'+meter.stamp.replace(':','-')+'.csv'),meter.records)
    df=pd.DataFrame(rows);df.to_csv(CA/'arcs.csv',index=False)
    print(df.groupby('axis').stop.agg(['min','mean','max']))
    put(CA/'arcs.json',dict(n=len(df),cpu=int(df.cpu.sum()),cells=int(df['count'].sum()),seconds=perf_counter()-t,
         fresh=n,device=meter.stats(),design=sig))
if __name__=='__main__':run()
