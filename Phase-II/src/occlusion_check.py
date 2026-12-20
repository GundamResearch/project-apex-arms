"""Independent 3R, hull and trajectory checks of BP4 certificates."""
from occlusion_panel import *
import shapely as sh
def xy(v):return v[...,0]+1j*v[...,1]
def coords(z):return np.stack([z.real,z.imag],axis=-1)
def clearance(p,x,pad=0.,margin=0.):
    scale=x[:,[7,8]]
    scaled=coords(p)*scale[:,None,:]
    poly=sh.polygons(scaled)
    dist=sh.distance(poly,sh.Point(0.,0.))
    floor=np.min(p.imag,1)+x[:,9]-x[:,3]
    assert (floor>=pad+margin-1.e-9).all()
    assert (dist>=x[:,4]+(pad+margin)*np.maximum(1.,scale.max(1))-1.e-9).all()
def audit(v,y,mode,pad,h):
    ok=y[:,0].astype(int)
    assert (ok>=1).all()
    phi=bs.BENDS[mode-1]
    idx=y[:,1:4].astype(int)
    order=bs.SETS[15][idx[:,0]]
    step=np.linspace(-phi[1],phi[1],21)[idx[:,1]]
    M=y[:,8]+1j*y[:,9]
    centre=v[:,2]-1j*v[:,3]
    atl=M+centre
    bearing=np.angle(atl-xy(bs.Q[0]))
    mid=bs.D0+bs.D1*np.exp(1j*(bs.THETA+step))
    a=bs.angle(bearing-np.angle(mid)-bs.R0)
    theta=np.angle(y[:,6]+1j*y[:,7])
    d=bs.angle(theta-a-step)
    assert np.all(np.abs(a)<=phi[0]+2.e-10)
    assert np.all(np.abs(d)<=phi[2]+2.e-10)
    f=bs.forward(np.c_[order,a,step,d],v[:,5],v[:,6])
    X=f[:,0];z=f[:,1]
    err=abs(((X-v[:,2])*v[:,7])**2+((z+v[:,3])*v[:,8])**2+(v[:,6]*HIT[idx[:,0],1])**2-v[:,4]**2)
    delta=abs(X-v[:,0])
    rot=np.exp(1j*theta)
    link=xy(bs.Q[0])+np.exp(1j*(a+bs.R0))*v[:,5]*mid
    e=max(err.max(),delta.max(),abs(link-atl).max())
    if e>1.e-9:raise ValueError(e)
    h0=v[:,6]
    use=ok>=2
    if np.any(use):
        p=M[use,None]+rot[use,None]*(UP[None,:,0]+1j*h0[use,None]*UP[None,:,1])
        clearance(p,v[use],pad)
    pivot,tips,low,angles=split(h)
    q=M+rot*(pivot[0]+1j*h0*pivot[1])
    use=ok>=3
    if np.any(use):
        x=v[use];corner=y[use,5].astype(int)
        w=np.exp(1j*(theta[use]+angles[corner]))
        p=q[use,None]+w[:,None]*(low[None,:,0]+1j*h0[use,None]*low[None,:,1])
        clearance(p,x,pad)
    return float(e),q,theta


def audit_closure(x,y,p,q,pad,h):
    pivot,tips,low,angles=split(h)
    code=y[:,0].astype(int)
    i=y[:,5].astype(int);j=y[:,4].astype(int)
    assert (i>0).all() and (j>=0).all()
    tip=tips[j,0]+1j*x[:,6]*tips[j,2]
    transverse=tips[j,1]*x[:,6]
    def signed(deg):
        z=p+tip*np.exp(1j*(q+deg))
        return (abs(z.real)*x[:,7])**2+(abs(z.imag)*x[:,8])**2+transverse**2-x[:,4]**2
    a=angles[i-1];b=angles[i]
    assert (signed(a)>0.).all() and (signed(b)<=0.).all()
    for _ in range(50):
        c=(a+b)*.5
        f=signed(c)
        a=np.where(f>0.,c,a)
        b=np.where(f>0.,b,c)
    u=abs(signed(b))
    assert u.max()<1.e-11
    # Independent endpoint displacement bound for every lower convex hull vertex.
    radial=np.sqrt(low[None,:,0]**2+(x[:,6:7]*low[None,:,1])**2).max(1)
    margin=2.*radial*np.sin(np.diff(angles).max()/4.)
    for k,alpha in enumerate(angles):
        test=(i>=k)&((code==5)|(i<=k+1))
        if test.any():
            rotation=np.exp(1j*(q[test]+alpha))
            hull=p[test,None]+rotation[:,None]*(low[None,:,0]+1j*x[test,6,None]*low[None,:,1])
            clearance(hull,x[test],pad,margin[test])
    return u,b


def run():
    src=sha(OCC/'design.json')
    result=[];points=[]
    for case in CASES:
        data=ledger(case);v=data['query']
        for tag,mode,pad,h in SPECS:
            name=OCC/f'{case}__{tag}.npz'
            hdr=get(name.with_suffix('.json'))
            assert sha(name)==hdr['sha'] and hdr['design']==src
            with np.load(name) as z:ids=z['ids'];g=z['guards'];level=z['level']
            peers=np.arange(7,len(v),max(1,len(v)//127))[:127]
            si=probe(v[peers],mode,pad,h,False)
            np.testing.assert_array_equal(si[:,0],level[peers])
            np.testing.assert_array_equal(level[ids],g[:,0])
            assert (g[:,0]>=3).sum()==(level>=3).sum()
            m=me=0.
            for start in range(0,len(g),2048):
                u=ids[start:start+2048]
                y=g[start:start+2048];x=v[u]
                error,piv,orient=audit(x,y,mode,pad,h)
                m=max(m,error)
                pos=y[:,0]>=4
                if pos.any():
                    err,rad=audit_closure(x[pos],y[pos],piv[pos],orient[pos],pad,h)
                    me=max(me,err.max())
                    for ii,ord1,d in zip(u[pos],y[pos,0],np.rad2deg(rad)):
                        k,l,t,j,a=data['labels'][ii]
                        points.append(dict(case=case,tag=tag,index=ii,id=SETTINGS[k//2],arm=k%2,life=l,tick=t,
                             guild=j,pose=a,level=int(ord1),delta_degrees=d))
            result.append(dict(case=case,tag=tag,cpu=len(peers),witnesses=len(ids),lower=int((level>=3).sum()),root=int((level>=4).sum()),maximum=m,root_max=me))
    df=pd.DataFrame(result)
    df.to_csv(OCC/'verification.csv',index=False)
    pd.DataFrame(points).to_csv(OCC/'crossings.csv',index=False)
    print(df[['cpu','witnesses','lower','root']].sum().to_dict(),df[['maximum','root_max']].max().to_dict())
if __name__=='__main__':run()
