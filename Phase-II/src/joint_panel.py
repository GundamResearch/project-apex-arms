"""CO1. Frozen panel of shoulder rotations and translations."""
from ray_joint import *
from itertools import product
def motion():
    t=pd.read_csv(CN/'continuous_mass/regions.csv')
    for i,r in t.iterrows():
        for side,m in [('lo',r.kg_low),('hi',r.kg_high)]:
            stop=float(assess_c(r.tilt,r.phi,m,extra=1.025)['stop'])
            assert 0.<stop<60.
            for active in (1,0):
                key='d%d-%s'%(r.tilt,side)
                yield key,active,m,r.tilt*active,r.phi,stop
def cases(which):
    if which=='approach':
        for q,v,m,d,p,th in motion():
            for k in range(121):yield q,v,m,d,p,th*k/120.,k,0,0,0
    elif which=='cone':
        yield 'neutral',0,0,0,320,0,0,0,0,0
        for d in range(0,21,2):
            for p in ([320] if not d else range(0,360,10)):
                for th in range(1,73):yield 'grid',1,0,d,p,th,th,0,0,0
    elif which=='drift':
        for q,v,m,d,p,th in [('neutral',0,0,0,320,0),*motion()]:
            for k,x in enumerate(product(range(-9,10,3),repeat=3)):
                yield q,v,m,d,p,th,k,*x
def panel(which):
    d=pd.DataFrame(cases(which),columns='task tilted mass delta phi rot frame x y z'.split())
    d['pose']=np.arange(len(d))
    t=np.stack([transform(r.delta,r.phi,r.rot,(r.x,r.y,r.z)) for r in d.itertuples()])
    return d,t
def output_iter(t,offset,h,s,write=False):
    for a,b,u in [(h,s,t),(s,h,flip(t))]:
        for normal in ('smooth','flat'):
            z=rays(a,b,u,normal,True)
            if write:
                # Keep per-ray gaps and angles at nine instants for each path.
                j,gap,alpha=hitinfo(a,b,u,normal,z)
                i=np.flatnonzero((np.arange(offset,offset+len(z))%121)%15==0)
                if len(i):
                    np.savez_compressed(CO/'traces'/('%s_%s_%05d.npz'%(a.name,normal,offset)),poses=i+offset,source=a.tr.ids[a.sel],
                        target=np.where(j[i]<0,-1,b.tr.ids[j[i]]),gap=gap[i],alpha=alpha[i],area=a.area[a.sel])
            for r in report(a,b,u,normal,z):
                r['pose']=r.index+offset
                yield r
def run(which,chunk=192):
    h,s=pair()
    t0=perf_counter()
    d,t=panel(which)
    path=CO/(which+'.csv.gz')
    tmp=CO/(which+'.tmp.gz')
    import gzip
    with Meter(.25) as meter,gzip.open(tmp,'wt',compresslevel=5,encoding='utf-8',newline='') as f:
        total=0;invalid=0
        for k in range(0,len(t),chunk):
            u=t[k:k+chunk]
            meter.active='collision'
            n=contact(h.tr,s.tr,u)
            meter.active='normal rays'
            out=pd.concat(output_iter(u,k,h,s,which=='approach'),ignore_index=True)
            out['hits_bone']=n[out.pose-k,0]
            out.to_csv(f,index=False,header=(k==0))
            total+=len(out);invalid+=int(sum(n[:,0]>0))
            if k==0 or (k//chunk)%12==0:print(which,k,len(d),total,invalid,'sec',round(perf_counter()-t0,2),flush=True)
    assert total==24*len(d)
    tmp.replace(path)
    d.to_csv(CO/(which+'.csv'),index=False)
    meta=dict(poses=len(t),rows=total,intersect=invalid,
         rays=int(len(t)*2*(len(h.sel)+len(s.sel))),sha256=sha(path),seconds=perf_counter()-t0,device=meter.stats())
    put(CO/(which+'.json'),meta);print(which,'complete',meta['rays'],invalid,round(meta['seconds'],2),flush=True)
if __name__=='__main__':
    (CO/'traces').mkdir(parents=True,exist_ok=True)
    put(CO/'meshes.json',[f.record for f in pair()])
    for k in ['approach','drift','cone']:run(k)
