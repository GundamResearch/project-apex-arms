"""Static substitution of the absolute-clearance shells at the held motion poses.
One-dimensional radii are used only to assign signs, never as gap magnitudes.
"""
from sweep25 import *
from paths24 import pa,post24,PATHS,base,LIVE,Meter,path24,BODIES
from concurrent.futures import ThreadPoolExecutor
CAPS25=(1.2,1.35)
POSES=OUT/'poses25'
@lru_cache(None)
def surfaces25(j,cap):
    sec=use25(j,cap)
    rims=[]
    for pair in sec:
        q=pair[0];n=8192
        z=q.grid(n,0)[0]
        c=q.c[len(q.c)//2]-np.conj(q.c[len(q.c)//2+2])
        # A radial Fourier curve has the same centre for both walls.
        u=np.exp(2j*np.pi*np.arange(n)/n)
        assert max(abs(((z-c)/u).imag))<1.e-8 and np.min(((z-c)/u).real)>0.
        assert np.max(abs(z.real))<230 and np.max(abs(z.imag))<230
        r=abs(z-c)
        # True distance to the continuous rim differs by no more than the
        # maximum distance to the nearest sampled parameter.
        gap=sum(abs(q.k*q.c))*np.pi/n
        dr=abs(deriv(r)).max()*np.pi/n
        rims.append((c,r,gap,dr,cKDTree(xy(z))))
    return rims
def signed(z,rims):
    out=np.full(len(z),np.inf)
    pad=0.
    for center,r,eps,dr,tree in rims:
        val=z-center
        idx=np.rint(np.angle(val)*len(r)/(2*np.pi)).astype(int)%len(r)
        dist=tree.query(xy(z))[0]
        out=np.minimum(out,np.where(abs(val)<r[idx],-dist,dist))
        pad=max(pad,eps+dr)
    return out,pad
def one25(r):
    path=POSES/(r['trial']+'.json')
    if path.exists():
        u=jread(path)
        assert u[0]['trace']==r['trace_sha']and u[0]['script']==sha(__file__)
        return u
    source=path24(r['stem']).parent;dest=LIVE/'runs'/r['trial']
    assert sha(dest/'trace.npz')==r['trace_sha']
    js,z,ids,hit,a,poly=pa.capture((source,dest),48,False)
    valid=hit[(hit[:,5:7].min(1)>.030)&(np.max(abs(hit[:,3:5]),axis=1)<=.235)]
    rows=[]
    for idx,j in [(0,5),(1,3)]:
        h=valid[(valid[:,2].astype(int)%3)==idx]
        t=h[:,0].astype(int);mus=h[:,1].astype(int)
        x=h[:,3]*1000+1j*np.where(h[:,2]<3,h[:,4],-h[:,4])*1000
        for cap in CAPS25:
            d,pad=signed(x,surfaces25(j,cap))
            for window in (2,10):
                sel=z['time'][t]<=window+1e-10
                ids1=np.flatnonzero(sel)
                k=ids1[np.argmin(d[ids1])]
                rows.append(dict(trial=r['trial'],arm=r['arm'],case=r['case'],body=r['body'],law=r['law'],region=REGIONS[j],
                     cap=cap,horizon=window,achieved=int(r['two_seconds']if window==2 else r['complete']),
                     crossings=len(ids1),frames=int(np.sum(z['time']<=window+1.e-10)),
                     inside=len(np.unique(t[sel&(d<0.)])),ambiguous=len(np.unique(t[sel&(abs(d)<=pad)])),
                     closest_mm=d[k],pad_mm=pad,lower_mm=d[k]-pad,path=ids[mus[k]],at=z['time'][t[k]],
                     trace=r['trace_sha'],script=sha(__file__)))
    djson(path,rows)
    return rows
def run25p():
    POSES.mkdir(exist_ok=True)
    M=post24.metadata()
    for j,cap in itertools.product(REGIONS,CAPS25):surfaces25(j,cap)
    t=time.perf_counter();rows=[]
    with Meter('25_poses',.34)as m,ThreadPoolExecutor(max_workers=11)as pool:
        m.stage='imposed_poses'
        for i,r in enumerate(pool.map(one25,M.values()),1):
            rows.extend(r)
            if i%64==0:print(i,'of',len(M),'elapsed',time.perf_counter()-t,flush=True)
    csvout('25_poses.csv',rows)
    for j,cap in itertools.product(REGIONS,CAPS25):
        u=[q for q in rows if q['cap']==cap and q['horizon']==10 and q['region']==REGIONS[j]]
        print(j,cap,'records',len(u),'lowest',min(t['lower_mm']for t in u),'affected',sum(t['inside']>0 for t in u),'ambiguous',sum(t['ambiguous']>0 for t in u))
if __name__=='__main__':run25p()
