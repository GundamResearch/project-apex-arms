"""Synthetic stress with no use of a fossil pose as test input."""
from projected import *
KEY=174124951
GROUPS=[('axial',.2),('fore',.5),('dive',.5),('rise',1.),('axial',1.),('reverse',1.),('rise',2.),('axial',2.)]
SIZE=8192
def generate():
    r=np.random.Generator(np.random.Philox(KEY))
    n=len(GROUPS)*SIZE
    rlog=lambda a,b,k: np.exp(r.uniform(np.log(a),np.log(b),k))
    a=rlog(.5,2.7,(n,1,3))
    x=sc.direction(r.normal(size=(n,3,3)))
    x[::21,:,1]=0.;x[::47,:,1]*=1.e-7;x=sc.direction(x)
    x[:,:,1]=abs(x[:,:,1])
    pos=x*a
    nrm=sc.direction(sc.direction(-x/a)+r.normal(size=x.shape)*r.uniform(0.,.42,(n,1,1)))
    nrm[::21,:,1]=0.;nrm[::47,:,1]*=1.e-7
    nrm=sc.direction(nrm)
    joint=sc.direction(r.normal(size=x.shape))*rlog(.03,1.95,(n,3,1))
    joints=np.stack([joint,joint*[1,-1,1]],axis=1)
    return dict(coordinates=pos,inward=nrm,caps=rlog(.1,7.,(n,3)),joint=joints,cap=rlog(.005,2.,(n,3)))
def ground(j,z,side,mu):
    start=perf_counter()
    data=[]
    for i in range(len(z['coordinates'])):
        G,c=sc.load_case(z,i)
        w=limits(G,z['joint'][i],z['cap'][i])
        f=sc.DIRECTION[side]
        data.append([sc.solve(G[:,:12],mu,c[:4],f),sc.solve(G,mu,c,f,limits=w)])
    return j,np.array(data),perf_counter()-start
def reference_stress(z):
    out=BT/'stress.npz'
    if out.exists() and out.with_suffix('.json').exists():
        m=get(out.with_suffix('.json'))
        assert m['sha']==sha(out) and m['key']==KEY and m['conditions']==json.loads(json.dumps(GROUPS))
        with np.load(out) as a:return a['ref']
    n=len(z['caps']);nw=int(os.environ.get('APEX_JOBS',4))
    data=np.zeros((n,2,len(METRIC)))
    t=perf_counter();tot=0.;jobs=[]
    with ProcessPoolExecutor(nw) as p:
        for j in range(0,n,512):
            sd,mu=GROUPS[j//SIZE]
            zz={k:a[j:j+512] for k,a in z.items()}
            jobs.append(p.submit(ground,j,zz,sd,mu))
        for f in as_completed(jobs):
            j,d,time=f.result()
            data[j:j+len(d)]=d;tot+=time
    assert np.isfinite(data).all()
    m=dict(key=KEY,n=n,conditions=GROUPS,metrics=METRIC,w=nw,total_s=tot,wall=perf_counter()-t,
         peaks=data[...,2:5].max((0,1)).tolist(),exceptions=int((data[...,2:5].max(2)>1.e-6).sum()))
    print(m,flush=True)
    checkpointer(out,m,dict(ref=data))
    return data
def grade(x,ref,key,side,mu,amount):
    if amount is not None:
        mask=(ref[:,0]>=.02)&(ref[:,0]<=50.)
        factor=ref[mask,0]*(1.+amount)
        ref=ref[mask].copy()
        ref[:,:2]/=factor[:,None]
        x=x[mask].copy()
        x[:,20]*=factor
        x[:,30:]/=factor[:,None]
    y=apply(x,side,mu)
    yc=apply(x,side,mu,False)
    e=lift(x,y,side,mu)
    ec=lift(x,yc,side,mu)
    n=len(x)
    a=y[:,2*key];b=yc[:,2*key]
    stable=(ref[:,2:5].max(1)<=1.e-6)&(ref[:,6:].sum(1)>0.)
    positive=(ref[:,0]>1.000001)&stable
    negative=(ref[:,1]<.999999)&stable
    wrong=((a==1)&negative)|((a==0)&positive)
    report=dict(side=side,mu=mu,pairs=key+2,spacing='plain' if amount is None else str(amount),n=n,
       stable=stable.sum(),posref=int(positive.sum()),negref=int(negative.sum()),cpu_gpu=int((a!=b).sum()),
       wrong=int(wrong.sum()),fallback=int((a<0).sum()),indeterminate=int(((a<0)&(negative|positive)).sum()),
       positive=int((a==1).sum()),negative=int((a==0).sum()),largest=max(ec.max(),e.max()),force=np.max(abs(y[:,4:]-yc[:,4:])))
    if wrong.any():print(report, np.flatnonzero(wrong)[:10])
    return report
def run():
    z=generate();r=reference_stress(z);x=form0(z)
    rows=[]
    with Meter(.2) as log:
        for j,(side,mu) in enumerate(GROUPS):
            sl=slice(j*SIZE,(j+1)*SIZE)
            for cut in [None,.001,-.001,.00001,-.00001,0.]:
                for k in (0,1):
                    rows.append(grade(x[sl],r[sl,k],k,side,mu,cut))
    d=pd.DataFrame(rows)
    d.to_csv(BT/'stress.csv',index=False)
    print(d.groupby('spacing')[['n','posref','negref','stable','cpu_gpu','wrong','fallback','indeterminate','positive','negative']].sum().to_string())
    print(d[['largest','force']].max())
    if d.wrong.sum():raise ArithmeticError('solver mismatch')
if __name__=='__main__':run()
