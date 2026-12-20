"""AX. Recentered food paths, stationary pairs, a continuous route check and other worlds."""
from access import *
from scipy.signal import find_peaks
from scipy.optimize import brentq
def context(j):
    w=envelope(3,SEEDS[j//8])[j%8]
    a=spec(w)
    z,y,_=check(a)
    row=dict(world=j,ok=z['valid'])
    if not z['valid']:return row
    cap=cap_at(a,z['f']);row['f']=z['f']
    for h in HS:
        for name,theta in [('base',0.),('leg',.02),('head',.02)]:
            p,g,v=test_one(a,h,y,cap,.02,.01,theta,name)
            for m,n in [('p','probability'),('worst','worst'),('rate','target'),('err','residual')]:
                row[h.shape+'_'+name+'_'+m]=p[n]
    row.update(both=int(min(row['low_base_rate'],row['high_base_rate'])>0.),
        ratio=row['high_base_p']/row['low_base_p'],leg=row['low_leg_p']/row['low_base_p'],head=row['low_head_p']/row['low_base_p'])
    return row
def fast(a,H,y,cap,tab=None):
    sim=engine(a,H,False)
    if tab is None:tab=table(a)[None,:]
    k=len(tab)
    pay=resident(a,y,tab,cap)[1]
    def f(v):return logfit(a,sim.m.evaluate(np.ascontiguousarray(v))[:,:2*a.n+2],y,pay,k)
    return f
def maxscan(f,a=-2.75,b=1.25,n=801,side=1.,detail=False):
    x=np.linspace(a,b,n)
    vals=side*f(x)
    js=find_peaks(vals)[0]
    peaks=[(x[0],vals[0]),(x[-1],vals[-1])]
    for j in js:
        r=minimize_scalar(lambda q:-side*f(np.atleast_1d(q))[0],bounds=(x[j-1],x[j+1]),method='bounded',options={'xatol':5.e-10})
        peaks.append((r.x,-r.fun))
    p=max(peaks,key=lambda t:t[1])
    return (p[0],p[1]*side,peaks,x,vals*side) if detail else (p[0],p[1]*side)
def band(b):
    a=spec(style=Food() if b==0. else Food(11,float(b)))
    z,y,cap=anchor(a)
    row=dict(bridge=b,intermediate=cap[1:-1].sum()/cap.sum(),f=z['f'])
    for h in HS:
        g=fast(a,h,y,cap)
        f=lambda x:g(route(-x))
        x,q=maxscan(f,-2.75,-.60,861)
        row[h.shape+'_x']=x;row[h.shape+'_peak']=q;row[h.shape+'_target']=f(np.array([-D]))[0]
    return row
def profiles():
    curves=[];meta=[];res=[];det=[];targets=[];qstates={}
    for form in STYLES:
        a=spec(style=form)
        z,y,cap=anchor(a)
        for h in HS:
            tag=form+'_'+h.shape
            g=fast(a,h,y,cap)
            f=lambda x:g(route(-x))
            x,q,pks,u,w=maxscan(f,n=16001,detail=True)
            roots=[]
            for j in np.where((w[:-1]>0)!=(w[1:]>0))[0]:
                if min(abs(u[j:j+2]))<.0001:continue
                roots.append(brentq(lambda v:f(np.array([v]))[0],u[j],u[j+1],xtol=1.e-11))
            t0,t1=maxscan(f,-D,-.00001,8001,side=-1.)
            others=[(v,sc) for v,sc in pks if abs(v)>.001 and v<-.60]
            far=max(others,key=lambda e:e[1])
            for endpoint in [False,True]:
                cur=dict(style=form,law=h.shape,ecology='two' if endpoint else 'one')
                if endpoint and far[1]<=1.e-8:continue
                if not endpoint:
                    V=f
                    qstates[tag+'_one']=y
                else:
                    qstate=pairfield(a,h,far[0],y,cap)
                    result,co=qstate
                    res.append(dict(**cur,**result))
                    if co is None:continue
                    uu=co[:2];tab=spread(a,h,uu)
                    eval2=fast(a,h,co[2:],cap,tab)
                    V=lambda x:eval2(route(-x))
                    qstates[tag+'_two']=co
                    x1,w1,p1,u1,y1=maxscan(V,n=16001,detail=True)
                    res[-1]['maximum_log_rate']=w1
                    res[-1]['observed_maxima']=sum(w>-1.e-7 for x,w in p1)
                axis=np.linspace(-2.75,1.25,1601)
                for t,v in zip(axis,V(axis)):curves.append(dict(**cur,x=t,kg=M0*np.exp(t),log_rate=v))
            meta.append(dict(style=form,law=h.shape,f=z['f'],peak_x=x,peak_rate=q,peak_kg=M0*np.exp(x),
                  distant_x=far[0],distant_rate=far[1],min_x=t0,min_rate=t1,target=f(np.array([-D]))[0],roots=' '.join('%.11f'%r for r in roots)))
            if form=='ends':
                for axis in ['leg','head']:
                    for A in [-.04,-.02,-.01,0.,.005,.01,.02,.04]:
                        yr=lambda t:g(route(t,A,axis))
                        x0,t=maxscan(yr,.00001,D,12001,side=-1.)
                        g0=z['gz'] if axis=='leg' else -z['gh']
                        slope=-z['gradient']+g0*np.pi*A/D
                        det.append(dict(law=h.shape,path=axis,bend=A,nearest=.00001,far=D,min_x=-x0,minimum=t,
                         slope=slope,positive=int(t>0. and slope>0.)))
                        for x,v in zip(np.linspace(0.,D,601),yr(np.linspace(0.,D,601))):
                            targets.append(dict(law=h.shape,path=axis,bend=A,x=-x,kg=M0*np.exp(-x),log_rate=v))
                    if axis=='leg' and h==HS[0]:
                        def calc(A):
                            return maxscan(lambda t:g(route(t,A,axis)),.02,D,5001,side=-1.)
                        if calc(0.)[1]<0.<calc(.04)[1]:
                            r=brentq(lambda A:calc(A)[1],0.,.04,xtol=5.e-11)
                            x0,v=calc(r)
                            put(AX/'bend.json',dict(threshold=r,coordinate=-x0,kg=M0*np.exp(-x0),clear=v,search=[.02,D]))
    for name,t in [('profiles',curves),('peaks',meta),('stationary',res),('route_check',det),('routes',targets)]:
        pd.DataFrame(t).to_csv(AX/(name+'.csv'),index=False)
    np.savez_compressed(AX/'equilibria.npz',**qstates)
    print(pd.DataFrame(meta).round(6).to_string(index=False))
    print(pd.DataFrame(res).T.to_string())
def pairfield(a,H,x,y,cap):
    v0=np.array([x,0.])
    b=spread(a,H,v0)
    s=point(a,b,cap,np.r_[.12,y[0],y[1:]])
    if s is None:return dict(ok=0),None
    def field(t,p,d=.00008,full=False):
        q=spread(a,H,t);u,pay,r=resident(a,p,q,cap)
        d0=np.array([-2,-1,1,2])*d
        probe=(t[:,None]+d0).ravel()
        slope=logfit(a,spread(a,H,probe),p,pay,k=2).reshape(2,4)@np.array([1,-8,8,-1])/(12*d)
        return np.r_[slope,r-1.,u[2:]-p[2:]] if full else slope
    def objective(t):return field(t[:2],t[2:],full=True)
    q=root(objective,np.r_[v0,s],options={'xtol':5.e-10,'maxfev':240})
    err=max(abs(q.fun))
    if err>2.e-8 or np.min(q.x[2:])<=0:return dict(ok=0,err=err),None
    t,p=q.x[:2],q.x[2:]
    tab=spread(a,H,t)
    pay=resident(a,p,tab,cap)[1]
    radius=max(abs(np.linalg.eigvals(eco_jac(a,p,tab,cap))))
    def stationary(u):
        state=point(a,spread(a,H,u),cap,p)
        if state is None:raise ValueError('no perturbed stationary')
        return field(u,state)
    def jac(h):
        return np.array([(stationary(t+b)-stationary(t-b))/(2*h) for b in np.eye(2)*h]).T
    j0=jac(.00025);j1=jac(.000125);weights=p[:2]/sum(p[:2])
    d=.00002
    r=abs(field(t,p,d)).max()
    grads=[]
    for i in (1,2):
        b=np.zeros((1,3));b[0,i]=d
        loc=t[:,None]*X
        v=H.full(a,np.vstack([loc+b,loc-b]))[:,:2*a.n+2]
        g=logfit(a,v,p,pay,k=2)
        grads.extend((g[:2]-g[2:])/(2*d))
    k=p.copy();k[:2]*=[1.20,.80]
    for step in range(4000):
        k=resident(a,k,tab,cap)[0]
        if np.max(abs(k-p))<1.e-9:break
    row=dict(ok=1,err=err,small=t[0],large=t[1],small_kg=M0*np.exp(t[0]),large_kg=M0*np.exp(t[1]),
        small_density=p[0],large_density=p[1],small_share=weights[0],lo_h=grads[0],hi_h=grads[1],lo_z=grads[2],hi_z=grads[3],
        radius=radius,slope_check=r,j_error=np.max(abs(j1-j0)),max_real=max(np.real(np.linalg.eigvals(j1))),
        weighted_real=max(np.real(np.linalg.eigvals(weights[:,None]*j1))),steps=step+1,return_error=abs(k-p).max())
    return row,q.x
def summary(transfer,b):
    a=pd.read_csv(AX/'grid.csv')
    v=pd.read_csv(AX/'detours.csv')
    t=pd.read_csv(AX/'route_check.csv')
    r=pd.read_csv(AX/'integral.csv').set_index('test')
    fixed=transfer.query('ok==1')
    good=fixed[fixed.both.eq(1.)]
    x=t.query("law=='low' and 0.<bend<=.04")
    main=v.query("style=='ends' and law=='low' and metric=='mass'").merge(x,left_on=['where','bend'],right_on=['path','bend'])
    base=r.loc['straight','left']
    out=dict(AX1=bool(r.loc['straight','gain']>=1000.),AX2=bool(((main.positive==1)&(main.probability>=100.*base)).any()),
         AX3=bool(r.loc['straight','mid_fraction']>.5),root=len(fixed),both=len(good),ratio_median=float(good.ratio.median()) if len(good) else None,
         highest=int((good.ratio>1000.).sum()),leg_100=int((good.leg>100.).sum()),head_100=int((good['head']>100.).sum()),
         leg_reverse=int(((good.leg>good.ratio)!=(1.>good.ratio)).sum()),head_reverse=int(((good['head']>good.ratio)!=(1.>good.ratio)).sum()),
         max_relative=float(a.scalar_relative.max()),max_residual=float(a.residual.max()))
    put(AX/'decisions.json',out)
    print(out)
    print(pd.DataFrame(b).round(6).to_string(index=False))
def main_scope():
    with ProcessPoolExecutor(int(os.getenv('APEX_JOBS',4))) as pool:
        tr=pd.DataFrame(pool.map(context,range(64)))
        tr.to_csv(AX/'worlds.csv',index=False)
        print('worlds',len(tr),flush=True)
        sample=pd.DataFrame(pool.map(band,np.linspace(0.,1.,101)))
        sample.to_csv(AX/'filling.csv',index=False)
        print('food',len(sample),flush=True)
    roots=[]
    for column in ('low_peak','high_peak','low_target','high_target'):
        v=sample[column].values
        for i in np.where(v[:-1]*v[1:]<0.)[0]:
            z=brentq(lambda r:band(r)[column],sample.bridge.iloc[i],sample.bridge.iloc[i+1],xtol=2.e-8)
            roots.append(dict(key=column,**band(z)))
    dump(AX/'thresholds.csv',roots)
    profiles()
    summary(tr,roots)
if __name__=='__main__':main_scope()
