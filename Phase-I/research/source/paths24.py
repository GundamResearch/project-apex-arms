"""Read-only muscle crossing checks for C and S15 at identical articulated poses.
Uses only a local cut plane, centreline crossings and the filled outer rims.
This is not surface contact, full volumes, or newly optimized muscle routing.
"""
from motion24 import *
import path_audit as pa
import post24
from concurrent.futures import ThreadPoolExecutor
from scipy.spatial import cKDTree
from scipy.interpolate import CubicSpline
PATHS=LIVE/'paths'
@lru_cache(None)
def rims24(b,j):
    result=[]
    for pair in fixed(b,j)['sec']:
        q=pair[0]
        center=q.c[len(q.c)//2]
        z=q.grid(16384,0)[0]
        u=np.angle(z-center)%(2*np.pi)
        k=np.argsort(u)
        # Confirm strict monotonicity from the certified star-shaped maps.
        assert np.all(np.diff(np.unwrap(np.angle(z-center)))>0.)
        tree=cKDTree(xy(z[::8]))
        result.append((center,u[k],abs(z[k]-center),tree,z))
    return result
def rim_distance(b,j,x):
    dist=np.full(len(x),np.inf)
    for o,angle,r,tree,z in rims24(b,j):
        delta=x-o
        inside=abs(delta)<np.interp(np.angle(delta),angle,r,period=2*np.pi)
        # Refine a coarse nearest node to adjacent fine arcs. Include both neighbours.
        k=tree.query(xy(x))[1]*8
        best=np.full(len(x),np.inf)
        for shift in (0,-4,4,-2,2,-1,1):
            idx=(k+shift)%len(z)
            e=x-z[idx]
            d=e.real*e.real+e.imag*e.imag
            m=d<best
            best[m]=d[m];k[m]=idx[m]
        for s in (-1,1):
            a=z[k];d=z[(k+s)%len(z)]-a
            p=x-a
            v=p-d*np.clip(dot(p,d)/abs(d)**2,0.,1.)
            best=np.minimum(best,v.real*v.real+v.imag*v.imag)
        dist=np.minimum(dist,np.sqrt(best)*np.where(inside,-1.,1.))
    return dist
def one(r,arc=48):
    source=path24(r['stem']).parent;dest=LIVE/'runs'/r['trial']
    file=PATHS/(r['trial']+f'_{arc}.json')
    if file.exists():
        data=jread(file)
        assert data[0]['trace']==r['trace_sha'] and data[0]['script']==sha(__file__)
        return data
    assert sha(dest/'trace.npz')==r['trace_sha']
    js,z,ids,hit,a,poly=pa.capture((source,dest),arc,False)
    T=len(z['time'])
    arc_err=abs(a[:,:,1]/a[:,:,0]-1.).max()
    assert abs(a[:,:,2:4]).max()<2.e-9
    # All radii below 175 mm. Points beyond the +-235 mm box cannot be inside.
    near=hit[(hit[:,5:7].min(1)>.030)&(np.max(abs(hit[:,3:5]),axis=1)<=.235)]
    rows=[]
    for idx,j in [(0,5),(1,3)]:
        h=near[(near[:,2].astype(int)%3)==idx]
        t=h[:,0].astype(int);mus=h[:,1].astype(int)
        x=h[:,3]*1000+1j*np.where(h[:,2]<3,h[:,4],-h[:,4])*1000
        old=rim_distance('S15',j,x);new=rim_distance('C',j,x)
        prev=(old<=0.)
        lost=(old>0.)&(new<=0.)
        deep=prev&(old-new>5.)
        novel=(old>5.)&(new< -5.)
        affected=lost|deep
        ambiguous=((old>=-.02)&(new<=.02)&(old<=.02))|((old>0.)&(abs(new)<.02))|(
                    prev&(abs(old-new-5.)<.04))
        for stop in (2,10):
            selected=z['time'][t]<=stop+1.e-10
            if not selected.any():raise ValueError((r['trial'],stop))
            ix=np.flatnonzero(selected)
            peak=ix[np.argmin(new[ix])]
            n=lambda q:len(np.unique(t[selected&q]))
            names=lambda q:'|'.join(sorted({ids[k]for k in np.unique(mus[selected&q])}))
            rows.append(dict(arm=r['arm'],case=r['case'],body=r['body'],law=r['law'],arc=arc,region=REGIONS[j],
              horizon=stop,frames=int(np.sum(z['time']<=stop+1.e-10)),achieved=int(r['two_seconds']if stop==2 else r['complete']),
              crossings=len(ix),intrude_S=n(old<0.),intrude_C=n(new<0.),
              severe_S=n(old< -5.),severe_C=n(new< -5.),lost=n(lost),deeper=n(deep),novel=n(novel),affected=n(affected),
              ambiguous=n(ambiguous),lost_paths=names(affected),min_S=old[ix].min(),min_C=new[ix].min(),
              deeper_mm=(old-new)[selected&prev].max(initial=0.),path=ids[mus[peak]],at_s=z['time'][t[peak]],
              max_arc_error=arc_err,trace=r['trace_sha'],script=sha(__file__)))
    djson(file,rows)
    return rows
def tablepaths(rows):
    for b in BODIES:
        for t in (2,10):
            sel=[r for r in rows if r['body']==b and r['horizon']==t and r['arc']==48]
            if not sel:continue
            print(b,t,len(sel),'rows',sum(x['affected']>0 for x in sel),'changed',sum(x['ambiguous']>0 for x in sel),
                  'ambiguous. deepest C',min(x['min_C']for x in sel),'maximum increase',max(x['deeper_mm']for x in sel))
def main(jobs,partial):
    PATHS.mkdir(exist_ok=True,parents=True)
    M=post24.metadata(partial)
    plan=[(r,arc)for r in M.values()for arc in (48,96)if arc==48 or r['position']==1 and r['arm']=='N']
    t=time.perf_counter();out=[]
    stage='24_paths_partial'if partial else'24_paths'
    with Meter(stage,.63)as meter,ThreadPoolExecutor(max_workers=jobs)as pool:
        meter.stage='paths'
        for i,rows in enumerate(pool.map(lambda a:one(*a),plan),1):
            out.extend(rows)
            if i%36==0:print(i,'of',len(plan),'elapsed',round(time.perf_counter()-t,2),'s',flush=True)
    print('paths',len(plan),'sets',len(out),'rows',time.perf_counter()-t,'seconds')
    tablepaths(out)
    if not partial:
        assert len(plan)==576
        csvout('24_paths.csv',out)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--jobs',type=int,default=10);p.add_argument('--partial',action='store_true')
    a=p.parse_args();main(a.jobs,a.partial)
