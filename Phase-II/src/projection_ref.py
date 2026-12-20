"""BT. External 3D capacity references for the sagittal reduction."""
from swept_load import *
BT=LIVE/'projection'
STUDY0=[('axial',False),('axial',True),('rise',False),('rise',True)]
def supplement(z,j):
    out=[]
    for i in range(len(z['caps'])):
        G,c=sc.load_case(z,i,2)
        out.append(sc.solve(G,1.,c,sc.DIRECTION['rise']))
    return j,np.array(out)
def add_rise():
    BT.mkdir(exist_ok=True,parents=True)
    d,z=read();archive=LIVE/'force.npz'
    m=get(archive.with_suffix('.json'));assert sha(archive)==m['sha'] and m['names']==DIAGNOSTICS
    t=perf_counter()
    with np.load(archive) as a:
        x=a['values'][:,[0,1,0,5]].copy()
    jobs=[];nw=int(os.environ.get('APEX_JOBS',3))
    with ProcessPoolExecutor(nw) as p:
        for j in range(0,len(d),512):
            seg={k:z[k][j:j+512] for k in ('coordinates','inward','caps')}
            jobs.append(p.submit(supplement,seg,j))
        for f in as_completed(jobs):
            start,y=f.result()
            x[start:start+len(y),2]=y
    halo=(x[...,0]<=1.000001)&(x[...,1]>=.999999)
    err=x[...,2:5].max((0,1))
    meta=dict(new=len(d),src=m['sha'],tape=sha(LIVE/'tape.npz'),metrics=METRIC,conditions=STUDY0,
              seconds=perf_counter()-t,nw=nw,unresolved=int(halo.sum()),residual=err.tolist())
    checkpointer(BT/'reference.npz',meta,dict(data=x))
    print(meta,flush=True)
    for j,k in enumerate(('axial','rise')):
        print(k,'extra utility',int(((x[:,j*2+1,0]>1.)&(x[:,j*2,0]<=1.)&d.strict).sum()))
if __name__=='__main__':add_rise()
