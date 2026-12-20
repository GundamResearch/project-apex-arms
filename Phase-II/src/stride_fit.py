"""CK. Directional quantile surfaces for the already filtered Wilson et al. records."""
from stride_source import *
from scipy.optimize import minimize
from functools import lru_cache
from time import perf_counter
from dataclasses import dataclass
POWERS={'circle':0.,'diamond':1.,'p1.5':1.5,'ellipse':2.,'p3':3.,'p4':4.,'p8':8.,'box':np.inf}
PARAMS=[(.98,True,.010),(.98,True,.030),(.98,False,.010),(.95,True,.010),(.90,True,.010)]
VARY=['speed','flat']
def features(x):
    return x[['ID','speed','tang_acc','centrip_acc']].to_numpy('d')
def weightedquantile(v,w,q):
    p=np.argsort(v,kind='stable')
    return np.interp(q,(w[p].cumsum()-.5*w[p])/w.sum(),v[p])
def weights(ids,equal=True):
    # Assign equal total training weight to every individual.
    if not equal:return np.full(ids.shape,1./len(ids))
    _,j,n=np.unique(ids,return_inverse=True,return_counts=True)
    return (1./len(n))/n[j]
def pinball(yhat,y,tau):
    v=y-yhat
    return np.maximum(tau*v,(tau-1.)*v)
@dataclass
class Surface:
    x:np.ndarray
    w:np.ndarray
    vmax:float
    vary:bool
    q:float
    eps:float
    def __post_init__(self):
        ids,v,acc,norm=self.x.T
        r=np.hypot(acc,norm)
        self.plus=acc>=0
        self.r=r
        self.c=np.abs(acc)/r;self.s=norm/r
        self.v=v/self.vmax
        self.knots=3 if self.vary else 1
        if self.vary:
            down=np.maximum(0.,1.-2*self.v)
            up=np.clip(2*self.v-1.,0.,1.)
            self.tent=np.ascontiguousarray(np.stack([down,1-down-up,up],0))
            assert np.allclose(self.tent.sum(0),1.)
        else:self.tent=np.ones((1,len(v)))
    def predict(self,z,p):
        J=z.reshape((-1,self.knots))
        scale=np.exp(J@self.tent)
        if p==0.:return scale[0],None
        a=np.where(self.plus,scale[0],scale[1]);b=scale[2]
        x=self.c/a;y=self.s/b
        if np.isinf(p):
            R=1./np.maximum(x,y)
            u=(x>y).astype('d')+.5*(x==y)
        else:
            if p==2.:xp=x*x;yp=y*y
            elif p==1.:xp=x;yp=y
            else:xp=np.power(x,p);yp=np.power(y,p)
            den=xp+yp;u=xp/den
            R=1./np.sqrt(den) if p==2. else np.power(den,-1./p)
        return R,u
    def objective(self,z,p):
        R,u=self.predict(z,p)
        v=self.r-R
        y=np.sqrt(v*v+self.eps**2)
        value=self.w@((self.q-.5)*v+.5*y)
        der=-self.w*R*(self.q-.5+.5*v/y)
        if p==0.:grad=self.tent@der
        else:
            x=u*der
            a=self.tent@(x*self.plus)
            grad=np.r_[a,(self.tent@x)-a,self.tent@(der-x)]
        return value,grad
    def initial(self,p):
        v=weightedquantile(self.r,self.w,self.q)
        if p==0.:return [np.full(self.knots,np.log(v*adj)) for adj in (1.,.85)]
        hi=[]
        for u in [self.plus,~self.plus,np.ones(len(self.r),dtype=bool)]:
            val=self.r*(self.s if len(hi)==2 else self.c)
            hi.append(weightedquantile(val[u],self.w[u],self.q))
        return [np.full(3*self.knots,np.log(v)),np.log(np.repeat(hi,self.knots))]
    def opt(self,p):
        z0=self.initial(p)
        low,high=np.log(.5),np.log(40.)
        runs=[minimize(self.objective,z,args=(p,),method='L-BFGS-B',jac=True,
              bounds=[(low,high)]*len(z),
              options={'gtol':2.e-7,'ftol':1.e-12,'maxiter':175,'maxls':45}) for z in z0]
        best=min(runs,key=lambda r:r.fun)
        err=max(r.fun for r in runs)-best.fun
        assert np.isfinite(best.x).all()
        x=best.x
        pg=x-np.clip(x-best.jac,low,high)
        return x,dict(objective=best.fun,restart=float(err),iterations=best.nit,converged=int(best.success),
                projected=max(abs(pg)),clamped=int((abs(x-low)<1.e-7).sum()+(abs(x-high)<1.e-7).sum()))
def bins(hold,predicted):
    direction=np.where(hold.c<.5,'side',np.where(hold.plus,'speedup','brake'))
    velocity=np.where(hold.v<.5,'slow',np.where(hold.v<1.,'fast','outside'))
    return {f'{k}_{v}':a for k,values in [('action',direction),('v',velocity)]
             for v in (['side','speedup','brake'] if k=='action' else ['slow','fast','outside'])
             for a in [values==v]}
@lru_cache(maxsize=1)
def load_data():
    frame=read_strides()
    return {s:features(d) for s,d in frame.groupby('species')}
def settings():
    d=load_data()
    for scenario,(tau,eq,e) in enumerate(PARAMS):
        for species in ANIMALS:
            for who in [0]+sorted(set(d[species][:,0].astype(int))):
                for curve in VARY:
                    yield int(scenario),species,int(who),curve
def perform(setting):
    i,s,who,form=setting
    raw=load_data()[s];test=raw[:,0]==who
    a=raw[~test];b=raw[test] if who else a
    tau,eq,e=PARAMS[i]
    w=weights(a[:,0],eq)
    vmax=weightedquantile(a[:,1],w,.98)
    train=Surface(a,w,vmax,form=='speed',tau,e)
    val=Surface(b,weights(b[:,0]),vmax,form=='speed',tau,e)
    rows=[];above=[];pred=[]
    for label,p in POWERS.items():
        if i==1 and label not in ('box','ellipse'):continue
        coeff,meta=train.opt(p)
        f,_=val.predict(coeff,p)
        loss=pinball(f,val.r,tau);r=(val.r<=f)
        item=dict(scenario=i,animal=s,omit=who,form=form,shape=label,speed98=vmax,train=len(a),n=len(b),q=tau,balanced=eq,
               smooth=e,loss=loss.mean(),coverage=r.mean(),violations=(~r).sum(),speed_above=(val.v>1.).sum(),
               absolute=np.abs(f-val.r).mean(),minimum=f.min(),maximum=f.max(),
               axes=' '.join(format(v,'.12g') for v in np.exp(coeff)))|meta
        rows.append(item)
        if who and i==0:
            cell={k:item[k] for k in ['scenario','animal','omit','form','shape']}
            for k,d in bins(val,f).items():
                if d.any():above.append(cell|dict(group=k,n=int(d.sum()),loss=float(loss[d].mean()),coverage=float(r[d].mean())))
            pred.append(f)
    return rows,above,np.array(pred)
def grad_test():
    rows=[]
    for animal,x in load_data().items():
        a=x[::9]
        weights0=weights(a[:,0])
        for fixed in VARY:
            f=Surface(a,weights0,15.,fixed=='speed',.98,.01)
            for l,p in POWERS.items():
                z=f.initial(p)[-1]+.05
                r,g=f.objective(z,p);delta=np.eye(len(z))*1.e-6
                fd=np.array([(f.objective(z+t,p)[0]-f.objective(z-t,p)[0])/2.e-6 for t in delta])
                err=max(abs(fd-g)/np.maximum(1.,abs(g)))
                bound=np.maximum(1.e-6,0.)
                assert err<bound,(l,err)
                R,_=f.predict(z,p)
                scale=np.exp(z.reshape(-1,f.knots)@f.tent)
                if p:
                    x=f.c*R/np.where(f.plus,scale[0],scale[1]);y=f.s*R/scale[2]
                    rhs=np.maximum(x,y) if np.isinf(p) else (x**p+y**p)**(1/p)
                    np.testing.assert_allclose(rhs,1.,atol=5.e-15,rtol=0.)
                rows.append(dict(animal=animal,form=fixed,shape=l,gradient_error=err))
    dump(CK/'gradient.csv',rows)
    print('gradient',len(rows),max(a['gradient_error'] for a in rows))
if __name__=='__main__':grad_test()
