"""BS4b. Adaptive force-direction oracle with mean-free translations at zero moment."""
from error_score import *
from polygon_check import polygon_program
from scipy.spatial import ConvexHull
ROOT4=STRESS/'sphere'
TOL=1.e-6
def bracket(R,rays):
    ok=(R[:,2:5].max(1)<=TOL)&(R[:,6:].sum(1)>0)
    assert ok.all()
    r=np.maximum(0.,np.minimum(R[:,0],R[:,1])-TOL)
    w=np.maximum(R[:,0],R[:,1])+TOL
    j=int(np.argmin(w));best=rays[j]
    if r.min()==0.:
        return 0.,float(w[j]),best,best
    g=ConvexHull(r[:,None]*rays[:,:3])
    k=int(g.equations[:,3].argmax())
    x=g.equations[k,:3]
    propose=sc.wrench(x)
    return max(0.,-g.equations[k,3]/np.linalg.norm(x)),float(w[j]),propose,best
def adapt(z,j,raw,deg,check):
    G,c=sc.load_case(z,j);b=limits(G,z['joint'][j],z['cap'][j]);lines=axes()
    def offer(line):
        if deg==0:return sc.solve(G,1.,c,line,limits=b)
        return robust.solve(G,c,line,deg,b)
    if deg:R=np.stack([offer(t) for t in lines])
    else:R=raw
    logs=[]
    for i in range(256):
        a,h,t,bad=bracket(R,lines)
        assert a<h
        if h<1. or a>1.:break
        value=offer(t)
        ll=rr=err=0.
        if check and not deg:
            # Validate the extra direction brackets in independent world coordinates.
            points=sc.reflect(z['coordinates'][j]);normals=sc.reflect(z['inward'][j])
            bound=(z['joint'][j],z['cap'][j])
            (ll,rr),err=polygon_program(points,normals,c,1.,t,96,bound)
            if max(ll-value[1],value[0]-rr)>TOL:raise ArithmeticError((j,ll,rr,value[:2]))
        logs.append(dict(iteration=i,x=t[0],y=t[1],z=t[2],a=a,b=h,lower=ll,upper=rr,lp_error=err)|dict(zip(METRIC,value)))
        R=np.vstack((R,value));lines=np.vstack((lines,t))
    a,h,t,bad=bracket(R,lines)
    return dict(lower=a,upper=h,count=len(R),decision=int(a>1)-int(h<1),peak=R[:,2:5].max(),
       x=bad[0],y=bad[1],z=bad[2]),logs,R
def pack(z,items):
    results=[];records=[];original=[]
    for k,(j,raw,deg) in enumerate(items):
        base=dict(index=j,tilt=deg)
        a,logs,array=adapt(z,k,raw,deg,True)
        results.append(base|a)
        records.extend([base|n for n in logs])
        if deg:original.append((j,array[:len(axes())]))
    return results,records,original
def run():
    ROOT4.mkdir(exist_ok=True,parents=True)
    d,z=current()
    source=pd.read_csv(STRESS/'placements.csv.gz',index_col='condition')
    rec,meta=load(d);idx,raw=rec['directions']
    a=source.loc[idx]
    needed=(~a.ball_inner)&a.ball_outer
    cases=[(int(j),r,0) for j,r in zip(idx[needed],raw[needed])]+[(int(j),None,10) for j in idx[a.axial_ten_full]]
    workers=int(os.environ.get('APEX_JOBS',5))
    t=perf_counter();out=[];report=[];orig=[]
    with ProcessPoolExecutor(workers) as pool:
        jobs=[]
        for i in range(0,len(cases),20):
            block=cases[i:i+20];ids=[j[0] for j in block]
            jobs.append(pool.submit(pack,{k:z[k][ids] for k in ['coordinates','inward','joint','cap','caps']},block))
        for job in as_completed(jobs):
            c,u,r=job.result()
            out+=c;report+=u;orig+=r
    f=pd.DataFrame(out).sort_values(['tilt','index'])
    q=pd.DataFrame(report).sort_values(['tilt','index','iteration'])
    f.to_csv(ROOT4/'margins.csv',index=False);q.to_csv(ROOT4/'directions.csv',index=False)
    orig.sort(key=lambda v:v[0])
    ids,v=zip(*orig)
    z0=pd.read_csv(STRESS/'placements.csv.gz',index_col='condition')
    z0['nominal_final']=z0.ball_inner.astype(int)
    z0['tilt_final']=0
    for col,deg in [('nominal_final',0),('tilt_final',10)]:
        y=f[f.tilt==deg]
        z0.loc[y['index'],col]=(y.decision==1).astype(int).to_numpy()
    assert (z0.tilt_final<=z0.nominal_final).all()
    counts=z0.groupby(['cell','arm'])[['nominal_final','tilt_final']].sum().reset_index()
    base=pd.read_csv(STRESS/'counts.csv')
    table=base[['id','cell','arm','intercept','axial_full','axial_ten_full','ball_inner','ball_outer']].merge(counts,on=['cell','arm'],how='left').fillna(0)
    table.to_csv(ROOT4/'counts.csv',index=False)
    z0.query("axial_full").to_csv(ROOT4/'final.csv.gz',compression=dict(method='gzip',mtime=0))
    summary=dict(additional=int(sum(f['count'])-len(axes())*sum(f.tilt==0)),workers=workers,
        check=sha(STRESS/'placements.csv.gz'),elapsed=perf_counter()-t,initial=int(needed.sum()),extra=len(q),
        remaining=int((f.decision==0).sum()),primal_dual=float(f.peak.max()),lp_error=float(q.lp_error.max()))
    checkpointer(ROOT4/'robust.npz',summary,dict(index=np.array(ids),capacity=np.stack(v)))
    print(summary)
    print(table.groupby('arm')[['axial_full','ball_inner','ball_outer','nominal_final','tilt_final']].sum())
    print(f.groupby(['tilt','decision'])['count'].agg(['size','max']))
if __name__=='__main__':run()
