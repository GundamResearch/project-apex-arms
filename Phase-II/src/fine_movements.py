"""CP2. Dense angular and growth grid with swept-surface screening, retaining CA's mount."""
import motor_cover as ca
from motor_cover import *
from collections import defaultdict
import sys
FINE=BZ/'experience/dense'
S=tuple(i*.5 for i in range(180,281,5))
D=tuple(range(-70,71,5))
H=tuple(range(-20,21))
OTHER=(290,350)
def profiles():
    for i,(s,d) in enumerate(product(S,D)):
        j=PERCENT.index(s)*15+DELTA.index(d) if s in PERCENT and d in DELTA else -1
        yield i,s,d,j,build_parcel(s,d)
def menu(j):
    return [(320,h) for h in H]+([] if j<0 else [(p,h) for p,h in product(OTHER,ANGLES)])
def file(i):return FINE/'motions'/f'b{i:04d}.bin'
def define():
    return dict(percent=list(S),delta=list(D),azimuth=320,angles=list(H),crossing=list(OTHER),supplement=ANGLES,
        reference=sha(CA/'arcs.csv'),depth=PIXELS,guard=SAFE,
        source={k:sha(ROOT/'src'/k) for k in ('fine_movements.py','parcels.py','motor_cover.py','arc_clearance.py','steer_arm.py','skeletal_bvh.h','mesh_margin.h')})
def trial(i,h,b,phi,inspect=False):
    V,J,U,C=position(b,0.);a=turnvector(h,phi)
    O=J[0];U[0]=a
    w=condition(b)[4:];w/=w.sum()
    deriv=np.stack([np.sum(np.cross(U[j],C[j:]-J[j])*w[j:,None],axis=0) for j in range(3)])
    bound=PEAK;tests=[]
    for part,m in product(range(3),[False,True]):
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
    grav=G0*np.maximum(projection(deriv,a,EZ,0.,t),projection(deriv,a,-EZ,0.,t))
    if not h:
        assert bound==PEAK
        np.testing.assert_allclose(grav,side(b,PEAK)['self_moment'],rtol=1.e-13,atol=1.e-13)
    return dict(index=i,axis=h,stop=bound,x=x,y=y,self_moment=grav.tolist(),tests=tests,
        cpu=sum(s['checked'] for s in tests),count=sum(len(z[1]) for s in tests for z in s['log']))
def batch(i,b,j,sig,existing):
    checks=arc.set_fixed(b,SAFE)
    assert not any(checks),(i,checks)
    rows=[]
    for phi,h in menu(j):
        old=j>=0 and h in ANGLES and (phi==320 or h==0)
        fresh=not old or (phi==320 and j in (0,82,164))
        if old:
            f=record(j,h);assert sha(f)==existing[(j,h)]
            q=read_file(f)
            assert q['index']==j and q['axis']==h
        if fresh:
            a=trial(i,h,b,phi,inspect=(i%31==0 and h in (-20,-3,0,9,20)) or old)
            if old:
                for k in ('stop','x','y','self_moment','count'):
                    np.testing.assert_allclose(a[k],q[k],rtol=5.e-13,atol=2.e-13)
                assert len(a['tests'])==len(q['tests'])
                for u,v in zip(a['tests'],q['tests']):
                    assert u['log']==v['log']
            a.update(az=phi,fromCA=False);rows.append(a)
        else:
            rows.append(dict(index=i,axis=h,az=phi,fromCA=existing[(j,h)],stop=q['stop'],x=q['x'],y=q['y'],
                             self_moment=q['self_moment'],count=0,cpu=0))
    return dict(design=sig,index=i,original=j,cross=checks,actions=rows)
def run(limit=0):
    assert PHI==320 and len(S)==21 and len(D)==29
    file(0).parent.mkdir(exist_ok=True,parents=True)
    spec=FINE/'sweeps.json';tag=define()
    if spec.exists():assert get(spec)==tag
    else:put(spec,tag)
    sig=sha(spec);t=perf_counter()
    old={(v.index,v.axis):v.sha for v in pd.read_csv(CA/'arcs.csv').itertuples(index=False)}
    logs=[];fresh=0
    with Meter(2.) as meter:
        allrows=list(profiles());allrows.sort(key=lambda x:(x[3]==-1,x[0]))
        for k,(i,p,d,j,b) in enumerate(allrows):
            if limit and k>=limit:return
            f=file(i);meter.active=f.stem
            if not f.exists():
                v=batch(i,b,j,sig,old)
                tmp=f.with_suffix('.tmp');tmp.write_bytes(zlib.compress(json.dumps(v).encode(),7));tmp.replace(f);fresh+=1
            else:v=read_file(f)
            assert v['index']==i and v['original']==j and v['design']==sig and not any(v['cross'])
            assert [(q['az'],q['axis']) for q in v['actions']]==menu(j)
            checksum=sha(f)
            for a in v['actions']:
                z={s:t for s,t in a.items() if s not in ('tests','self_moment')}
                logs.append(z|dict(percent=p,delta=d,original=j,sha=checksum,roof0=a['self_moment'][0],
                              roof1=a['self_moment'][1],roof2=a['self_moment'][2]))
            if k<3 or k%3==2:print('motion',k+1,len(logs),i,round(perf_counter()-t,2),flush=True)
        if meter.records:dump(FINE/('device_'+meter.stamp.replace(':','-')+'.csv'),meter.records)
    a=pd.DataFrame(logs).sort_values(['index','az','axis'])
    assert len(a)==21*29*41+2*165*11 and not a.duplicated(['index','az','axis']).any()
    a.to_csv(FINE/'arcs.csv',index=False)
    print(a.groupby('az').stop.describe(),flush=True)
    put(FINE/'arcs.json',dict(count=len(a),builds=len(allrows),fresh=fresh,reused=int(a.fromCA.astype(bool).sum()),
           cpu=int(a.cpu.sum()),cells=int(a['count'].sum()),wall=perf_counter()-t,device=meter.stats(),spec=sig))
if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 0)
