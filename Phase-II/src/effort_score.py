"""BV5D. Independent contact solve plus brute force triangle rechecks on extrema."""
from effort_validation import *
def tessellated(b,w,dev=True):
    f,v,q=mesh.compiled(dev)
    arr=np.concatenate([b.bone(j,z[0]) for j,z in enumerate(arm.bones())])
    if dev:
        m=cp.asarray(w);v=cp.asarray(arr)
        out=cp.empty((len(w),3),'f8')
        f((len(w),),(128,),(m,v,q,out,np.int32(len(w))))
        return out.get()
    out=np.empty((len(w),3),'f8')
    f(ptr(w),ptr(arr),ptr(q),ptr(out),ct.c_int(len(w)))
    return out
def postcheck(d,b):
    d=d.reset_index(drop=True)
    ang=np.deg2rad(d[['theta1','theta2','theta3']].values)
    t,j,a,c=forward(b,ang)
    # Exclude mirror crossings and nonlocal interference anew, without the lookup table.
    status=np.zeros(len(d),int)
    for i in range(3):
        link=tissue(i,b)
        for j in range(i):
            status+=contact(link,tissue(j,b),relative(t[:,i],t[:,j]))[:,0]
        g=t[:,i].copy()
        for k in (1,-1):
            g[:,1]*=k
            status+=contact(link,axis(),g)[:,0]
        p=outer(i,b).get()@t[:,i,1,:3].T+t[:,i,1,3]
        assert p.max()<=-.002+1.e-10
    assert not status.any()
    centre=np.c_[d.x,np.zeros(len(d)),d.z]
    scale=np.array([[float(SIZES[r][0]),1.,float(SIZES[r][1])] for r in d['shape']])
    t[:,:,:,3]-=centre[:,None,:]
    tr=np.ascontiguousarray(t/scale[:,None,:,None])
    r=tessellated(b,tr)
    chosen=np.unique(np.linspace(0,len(d)-1,11,dtype=int))
    z=tessellated(b,tr[chosen],False)
    np.testing.assert_allclose(r[chosen,:2],z[:,:2],rtol=1.e-12,atol=1.e-13)
    d['mesh_gap']=r[:,0]-d.b
    d['vertex_gap']=r[:,1]-d.b
    d['hit']=mesh.components()[2][r[:,2].astype(int)]
    d['self']=status
    d=pd.concat([d,inspect_object(d)],axis=1)
    return d
def render(*args):
    summary,winners=manifest()
    summary.to_csv(EFFORT/'comparisons.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    winners.to_csv(EFFORT/'selection.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    t=perf_counter()
    solved=verify_instances(winners)
    solved.to_csv(EFFORT/'equilibria.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    report=confirm(summary,winners,solved)
    report['equilibrium_seconds']=perf_counter()-t
    print(report,flush=True)
    v=solved.drop_duplicates(KEY)
    meshes=[];configs={b.key:b for b in settings()}
    fields1=KEY+['theta1','theta2','theta3','x','z','b']
    with Meter(.4) as log:
        for build,d in v.groupby('build',sort=False):
            log.active=build
            p=postcheck(d[fields1],configs[build])
            meshes.append(p)
            print(build,len(p),abs(p.mesh_gap).max(),p.axis_clear.min(),round(perf_counter()-t,2),flush=True)
    table=pd.concat(meshes,ignore_index=True)
    table.to_csv(EFFORT/'replay.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    report.update(mesh_error=abs(table.mesh_gap).max(),vertex_error=abs(table.vertex_gap).max(),
        axial_margin=table.axis_clear.min(),crossings=int(table.self.sum()),runtime=perf_counter()-t,meter=log.stats())
    put(EFFORT/'qa.json',report)
    assert report['crossings']==0 and report['mesh_error']<1.e-11 and report['axial_margin']>0.
    base=summary.query("name=='basis' and shape=='wide' and connected==1 and condition=='nominal'")
    print(base.pivot_table(values='top',index='build',columns='motion').round(4).to_string())
if __name__=='__main__':render()