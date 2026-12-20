"""CN2. Convert the proof's measured pose into reusable rig and solver inputs."""
import gallery_motion as gm
from pair_intervals import *
from scipy.spatial import ConvexHull
def trial(d,k):
    assert float(PANEL[d][0])<=k<=float(PANEL[d][1])
    u=turnvector(d,320)
    b=assess_c(d,320,k,extra=1.025,cert=True)
    assert b['stop']<60. and b['hull']==0
    v,j,x,c,w=ref()
    o=j[0];r=gm.radius(k)
    pt=o+Rotation.from_rotvec(u*np.deg2rad(float(b['stop']))).apply(v[2][13278]-o)
    g=np.deg2rad(2.)
    n=np.array([0.,np.cos(g),-np.sin(g)])
    z=.5*k*G0;y=1.025*z*(n[1]-n[2])/(n[1]+n[2])
    offset=.49*pt[1]*np.tan(g)
    R=gm.radius(k)
    assert abs(pt[1]+R/np.hypot(1.,.7*np.tan(g)))<1.e-13
    base=dict(id=f't{d:02d}_{int(10*k)}',tilt=d,step=0.,extra=0.,wrist=0.,azimuth=320.,axis=u.tolist(),
      provenance='CN2',kg=k,sign=-1,center=[pt[0],0.,pt[2]+offset],stop=float(b['stop']),sourcepoint=pt.tolist(),
      normal=n.tolist(),offset=offset,squeeze=y,torque=[float(b[x]) for x in ['t0','t','t2']],shoulder_total=float(b['norm']))
    return gm.make(base,(None,None,None))
def sources():
    assembly=gm.get(gm.ENGINE/'cabinet.json')
    v,j,u,c,w=ref()
    b=build_parcel(100,0)
    t,_,_,_=forward(b,np.zeros(3))
    raw=gm.source.bones()[2][0]
    assert len(raw)==14881 and np.linalg.norm(raw[13278]-geom()[0]-geom()[1]-geom()[2]-v[2][13278]+j[2])<1e-11
    screen=[HERE/'regions.csv',HERE/'counterpairs.csv',HERE/'grid_lower.csv',CN/'transfer/summary.csv']
    assert all(f.exists() for f in screen)
    data=dict(method='CN2',angle=list(PANEL),steer=[turnvector(d,320).tolist() for d in PANEL],azimuth=320,
      panel={str(d):list(map(float,p)) for d,p in PANEL.items()},density=950,normal=2.,mu=1.,extra=1.025,
      ratio=[.70],hull=raw[ConvexHull(raw).vertices].tolist(),contacts=[assembly['geometry']['contact']],
      supports=[raw[13278].tolist()],arm=dict(shift=0.,lengths=b.lengths.tolist(),raw=[P,Q,R],distribution=w.tolist(),
      centres=c.tolist(),axes=u.tolist(),origins=j.tolist(),matrices=t[0].tolist()),
      inputs={f.relative_to(ROOT).as_posix():sha(f) for f in screen})
    gm.load_script('APX_COVER',data,gm.WEB/'cover.js')
    return data
def run():
    sources()
    trials=[];rays=[];d={}
    for m,k in [(20,30),(6,80),(20,70),(6,70),(8,74),(4,80)]:
        y,arrays=trial(m,k)
        trials.append(y)
        for f,x in arrays.items():d[y['id']+'_'+f]=x
        for i,l in enumerate(y['path']):
            rays.append(dict(id=y['id'],kg=k,tilt=m,frame=i,**dict(zip(gm.PATH,l))))
        print('position',y['id'],y['stop'],y['torque'],flush=True)
    dump(HERE/'stages.csv',rays)
    put(gm.ENGINE/'two_axes.json',dict(cases=trials,columns=gm.PATH,weight_per_arm=sum(trials[0]['arm_kg'])))
    np.savez_compressed(gm.ENGINE/'two_axes.npz',**d)
    trial_data=[]
    for m,bounds0 in PANEL.items():
        lo,hi=[int(round(float(a)*10)) for a in bounds0]
        for v in range(lo,hi+1):
            k=v/10.;u=assess_c(m,320,k,extra=1.025,cert=True)
            assert u['hull']<1.e-13
            trial_data.append(dict(kg=k,tilt=m,stop=float(u['stop']),shoulder=float(u['t0']),elbow=float(u['t']),wrist=float(u['t2']),
               norm=float(u['norm']),clear=int(u['stop']<60 and u['peak']<1. and u['norm']<360.)))
    assert all(w['clear'] for w in trial_data)
    dump(HERE/'screen.csv',trial_data)
    print(len(trial_data),'masses')
if __name__=='__main__':run()