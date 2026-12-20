"""Compare the design fields to a different boundary parameterization/solver."""
from read31 import NewSix
from freeze31 import *
from scipy.interpolate import CubicSpline
def match31(row):
    j=5 if row['region']=='thigh'else 3
    kg=int(row['kg']);body=row['body'];uid=row['source']
    folder=AIR if body=='H30' else COUPLED
    data=jread(folder/(uid+'.json'))
    x=np.array(data['info']['x'])
    F=custom(j,3,kg,2)
    a=F.evaluate(x)
    T,_=force31(F,a)
    n=8192
    q=NewSix(body,j,.3,n)
    z,b=q.matrices([0.,1.])
    fit=np.zeros_like(T)
    largest=0.;normal=0.
    for i,sl in enumerate(F.slices):
        for k,s in enumerate(sl):
            g=slice((2*i+k)*n,(2*i+k+1)*n)
            X=z[g];centre=fixed31(body,j)['sec'][i][0].c[896]
            t=np.unwrap(np.angle(X-centre))
            assert np.min(np.diff(t))>0
            def interp(v):
                return CubicSpline(np.r_[t,t[0]+2*np.pi],np.concatenate([v,v[:1]]),bc_type='periodic')(
                    (np.angle(a['z'][s]-centre)-t[0])%(2*np.pi)+t[0])
            largest=max(largest,max(abs(interp(X)-a['z'][s])))
            P=interp(b[g])
            V=P[:,2::2]+1j*P[:,3::2]
            unit=a['d'][s]/abs(a['d'][s])
            fit[s]=dot(V,unit[:,None])*1000.
            normal=max(normal,abs(P[:,:2]*1000.-a['p'][s]).max())
    e=abs(fit-T).max(0)/abs(T).max(0)
    print(uid,'max radial gap %.5f mm'%largest,'T,Vx,Vy',e,flush=True)
    return dict(body=body,j=j,uid=uid,gap=largest,normal_abs=normal,T=e[0],Vx=e[1],Vy=e[2])
if __name__=='__main__':
    rows=[match31(r)for r in csvin('31_maps.csv')]
    csvout('31_match.csv',rows)
