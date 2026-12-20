"""BV2. A global obstruction on weight held in two hands, independent of prey size."""
from ground_ranges import *
import contact_socp as sc
from scipy.optimize import minimize_scalar
LIFT=OUTBV/'lift'
MU=('.25','.5','1','1.5','2')
TOL={'zero':('0','0'),'half':('.0225','.0125'),'full':('.045','.025')}
S0=(val(335)/M).root(3)
G=val('9.80665')
def force(u,c,mu):
    r=(1-u*u).sqrt()
    v=(1+(c*c-1)*u*u).sqrt()
    return (r+mu*c*u)/v
def derivative(u,c,mu,t):
    x=force(u,c,mu)
    g=(mu*c-c*c*u/(1-u*u).sqrt())/((1+(c*c-1)*u*u).sqrt()**3)
    return (u+t)*g+3*x
def simple(c,mu,t):
    def objective(x):
        h=min(np.sqrt(1-x*x)/np.sqrt(1+(c*c-1)*x*x),1/np.sqrt(1+mu*mu))
        return -(h+mu*np.sqrt(1-h*h))*(x+t)**3
    res=minimize_scalar(objective,bounds=(0.,1.),method='bounded',options={'xatol':1.e-12})
    return res.x,-res.fun
def extremum(c,mu,t):
    assert (mu>0 and c>0 and c<=2 and t>=0)
    left=mu/(mu*mu+c*c).sqrt();right=val(1)
    for _ in range(72):
        s=(left+right)/2
        d=derivative(s,c,mu,t)
        if d>0:left=s
        elif d<0:right=s
        else:break
    assert right-left<val('1e-16')
    assert derivative(left,c,mu,t)>0 and derivative(right,c,mu,t)<0
    return left,right,force(left,c,mu)*(left+t)**3,force(left,c,mu)*(right+t)**3
def upper(x,digits=9):
    # Upward rational decimal bound. For CSV values use one guard digit.
    if not x>0:raise ValueError('positive rational bound required')
    n=int(float(x.upper())*10**digits)+2
    y=n/10**digits
    while not x<val(y):y=float(np.nextafter(y,np.inf))
    return y
@lru_cache(maxsize=100)
def certified(c,m,t):
    k,u,s=val(c),val(m),val(t)
    if k>2:
        return (1+s)**3*(1+u*u).sqrt()
    return extremum(k,u,s)[3]
def check_optimum():
    data=[]
    for axis,m,t in product(sorted(set(x for v in SIZES.values() for x in v)|{'2'}),MU,[x[1] for x in TOL.values()]):
        c,mu,d=val(axis),val(m),val(t)
        if c>2:continue
        lo,hi,L,U=extremum(c,mu,d)
        x,y=float((lo+hi).mid())/2,float((L+U).mid())/2
        xx,yy=simple(float(axis),float(m),float(t))
        assert abs(xx-x)<2.e-7 and abs(yy-y)<2.e-12
        if t=='0' and axis=='1':
            # 3−4u²+4μu sqrt(1−u²)=0; choose the larger squared root.
            B=6+4*mu*mu
            C=4+4*mu*mu
            exact=((B+(B*B-9*C).sqrt())/(2*C)).sqrt()
            assert exact>lo and exact<hi
        # Realize both opposed normal contacts in 3D. Normalize to a unit b radius.
        height=-float(c)*np.sqrt(1.-x*x)
        sites=np.array([[0.,x,height],[0.,-x,height]])
        normal=sc.direction(-sites/[1.,1.,float(c)**2])
        r=sc.solve(sc.basis(sites,normal),float(m),np.ones(2),-sc.DIRECTION['rise'])
        assert np.isfinite(r).all() and max(r[2:5])<1.e-6 and r[6:].sum()>0
        ext=r[:2]*.5*(x+float(t))**3
        if np.max(abs(ext-y))>1.e-6:raise ValueError(r)
        data.append(dict(c=axis,mu=m,t=t,ustar=x,bracket=str(hi-lo),Klo=rounddown(L,13),Khi=upper(U,13),
             gap=str(U-L),direct_abs=abs(yy-y),x_delta=abs(xx-x),socp_primal=ext[0],socp_dual=ext[1],
             socp_err=max(abs(ext-y)),residual=max(r[2:5]),closed_form=int(t=='0' and axis=='1')))
    dump(LIFT/'optimum.csv',data)
    return dict(optima=len(data),analytic=sum(x['closed_form'] for x in data),
            numerical=max(k['direct_abs'] for k in data),conic=max(k['socp_err'] for k in data))
def arbitrary():
    # Direct evaluations of upper forces on translated, noncoincident, asymmetric pairs.
    # The two tangent directions are optimized independently, with no moment constraints.
    # Every datum supplies its own admissible minimum tip separation, no rejection of hard cases.
    n=2**18
    u=qmc.Sobol(13,seed=838241,scramble=True).random_base2(18)
    aa=.12+2.95*u[:,0];cc=.08+1.92*u[:,1]
    mu=.04+3.98*u[:,2]
    b=.12+1.88*u[:,3]
    V=np.column_stack((aa,np.ones(n),cc))
    yaw=2*np.pi*u[:,4:6]
    z=u[:,6:8]*2-1.
    p=np.stack((np.cos(yaw)*np.sqrt(1.-z*z),np.sin(yaw)*np.sqrt(1.-z*z),z),axis=-1)
    local=lambda q:np.linalg.norm(q,axis=-1)
    raw=-p/V[:,None,:]
    normal=raw/local(raw)[:,:,None]
    bound=np.maximum(0.,normal[:,:,2]+mu[:,None]*np.sqrt(np.maximum(0.,1.-normal[:,:,2]**2)))
    h=bound.mean(1)
    assert np.max(h-np.sqrt(1+mu**2))<1.e-10
    t=u[:,8]*.035;d=u[:,9]*.08
    # Transverse component of the contact-to-tip vector in any allowed direction.
    tip=p[:,:,1]*b[:,None]+(d+t*b)[:,None]*(2*u[:,10:12]-1.)
    dist=u[:,12]*np.abs(tip[:,0]-tip[:,1])*.5
    x=np.maximum(0.,(dist-d)/b-t);assert np.max(x)<=1.
    F=np.where(x<mu/np.sqrt(mu**2+cc**2),np.sqrt(1.+mu**2),
             (np.sqrt(1.-x*x)+cc*mu*x)/np.sqrt(1.+(cc**2-1.)*x*x))
    assert np.max(h-F)<1.e-12
    # Separate near-tight symmetric sweep.
    cx=np.linspace(.05,2.,101);a=np.linspace(.001,.999,512);mx=-np.inf
    for m in [.2,.7,1.,2.,4.]:
        y=cx[:,None]
        cap=np.where(a<m/np.sqrt(m*m+y*y),np.sqrt(1.+m*m),(np.sqrt(1.-a*a)+m*y*a)/np.sqrt(1.+(y*y-1.)*a*a))
        mx=max(mx,np.diff(cap,n=2,axis=1).max())
    assert mx<1.e-12
    return dict(sobol=n,valid_width=int((dist>d).sum()),largest_excess=float((h-F).max()),concavity_rise=mx)
def table():
    records=[]
    for s in raw():
        if s['angle']!=0:continue
        name,r=s['name'],s['rom']
        for length,h,shape,m,mode,direction in product(LENGTH,['0.75','1','1.25'],SIZES,MU,TOL,['up','forward']):
            a,c=SIZES[shape]
            axis=c if direction=='up' else a
            coef=4*A.pi()*950*val(a)*val(c)/3
            d,t=TOL[mode]
            w=val(h)*W+val(length)*val(s['lo'])
            obstruction=w-val(d)
            u=dict(kind=name,mobility=r,L=length,shoulder=h,body=shape,mu=m,allowance=mode,axis=direction,norm_only=int(float(axis)>2))
            if obstruction>0:
                k=certified(axis,m,t)
                R0=val(1300)*k/(G*coef*obstruction**3)
                kg=M*(R0**3)
                B=obstruction/(1+val(t))
                lower=coef*B**3/M
                save=dict(finite=True,minimum_ratio=rounddown(lower),R_at_stan=upper(R0),R_at_335=upper(R0/S0),
                     critical_kg=upper(kg,5),
                     full_fail_stan=bool(R0<1),half_fail_stan=bool(R0<val('.5')),full_fail_335=bool(R0<S0))
            else:save=dict(finite=False)
            records.append(u|save)
    df=pd.DataFrame(records)
    df.to_csv(LIFT/'loads.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    std=df[(df.kind=='basis')&(df.mobility=='1')&(df.shoulder=='1')&(df.axis=='up')&df.L.isin(['1','1.50'])]
    std.to_csv(LIFT/'reference.csv',index=False)
    print(std[(std.mu=='1')&(std.allowance=='full')].to_string(index=False))
    cases=[]
    for v in std[std.allowance.isin(['zero','full'])].to_dict('records'):
        for gain,frac in product([.5,1.,2.],[.1,.25,.5,1.]):
            cases.append({k:v[k] for k in ('body','L','mu','allowance')}|dict(target=frac,force=gain,
                 fail_at_stan=v['R_at_stan']*gain<frac,fail_at_335=v['R_at_335']*gain<frac,
                 limit_kg=v['critical_kg']*(gain/frac)**3))
    dump(LIFT/'prices.csv',cases)
    return len(df),len(cases)
def solve():
    LIFT.mkdir(exist_ok=True,parents=True)
    audit=check_optimum()|arbitrary()
    print(audit)
    audit['contracts'],audit['tested']=table()
    put(LIFT/'qa.json',audit)
if __name__=='__main__':solve()
