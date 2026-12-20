"""CK2. Stable smooth limit, derivative-free optimisation, favourable test leakage bound."""
from stride_fit import *
from scipy.special import expit
from concurrent.futures import ProcessPoolExecutor
class Limit(Surface):
    def predict(self,z,p):
        if p<16 or np.isinf(p):return super().predict(z,p)
        logs=z.reshape(3,3)@self.tent
        x=self.cx-np.where(self.plus,logs[0],logs[1])
        y=self.cy-logs[2]
        t=p*(x-y)
        top=np.maximum(x,y)
        v=np.exp(-top-np.log1p(np.exp(-abs(t)))/p)
        return v,expit(t)
def follow(case):
    species,who,label,original,objective,oldloss=case
    x=load_data()[species];mask=x[:,0]==who;a=x[~mask];b=x[mask]
    w=weights(a[:,0]);vmax=weightedquantile(a[:,1],w,.98)
    train=Limit(a,w,vmax,True,.98,.01)
    hold=Limit(b,weights(b[:,0]),vmax,True,.98,.01)
    with np.errstate(divide='ignore'):
        train.cx=np.log(train.c);train.cy=np.log(train.s)
    z0=np.log(np.fromstring(original,sep=' '))
    p=POWERS[label]
    low,hi=np.log(.5),np.log(120.)
    bounds=[(low,hi)]*9
    attempts=[]
    def accept(z,kind,ok,niter,k):
        f=train.objective(z,p)[0]
        h,_=hold.predict(z,p)
        err=pinball(h,hold.r,hold.q).mean()
        approx=train.objective(z,k)[0]
        if np.isfinite(k) and np.isinf(p):
            x0=train.predict(z,p)[0]
            x1=train.predict(z,k)[0]
            assert np.all(x1<=x0+1.e-12)
            assert np.max((x0-x1)/x0)<-np.expm1(-np.log(2.)/k)+1.e-12
            upper=(train.w@x0)*(-np.expm1(-np.log(2.)/k))
            assert abs(approx-f)<=upper+1.e-12
        attempts.append(dict(animal=species,omit=who,shape=label,method=kind,ok=int(ok),iterations=niter,loss=err,
            train=f,smooth=approx,largest=float(np.max(np.exp(z))),clamp=int(np.max(z)>hi-1.e-8),
            axes=' '.join(format(a,'.12g') for a in np.exp(z))))
    accept(z0,'initial',True,0,p)
    assert abs(attempts[0]['train']-objective)<1.e-10 and abs(attempts[0]['loss']-oldloss)<1.e-10
    # Powell's implementation receives no gradient.
    def fn(z):return train.objective(z,p)[0]
    pool=[z0,train.initial(p)[1]]
    for j,init in enumerate(pool):
        r=minimize(fn,init,method='Powell',bounds=bounds,options={'maxiter':50,'ftol':1.e-8,'xtol':1.e-5})
        accept(r.x,f'Powell_{j}',r.success,r.nit,p)
    for j,start in enumerate([train.initial(p)[0],pool[1],z0]):
        z=start
        for k in ([16.,128.,2048.,65536.] if np.isinf(p) else [p]):
            r=minimize(train.objective,z,args=(k,),bounds=bounds,jac=True,method='L-BFGS-B',
                       options={'maxiter':350,'gtol':1.e-7,'ftol':1.e-14,'maxls':80})
            z=r.x
            accept(z,'B'+str(j)+'_'+str(int(k)),r.success,r.nit,k)
    return attempts
def run_check():
    d=pd.read_csv(CK/'fits.csv')
    s=d[(d.scenario==0)&(d.form=='speed')&(d.omit>0)&(d['shape'].isin(['ellipse','box'])|(d.clamped>0))]
    data=[tuple(r) for r in s[['animal','omit','shape','axes','objective','loss']].to_numpy()]
    rows=[];t=perf_counter()
    with ProcessPoolExecutor(int(os.environ.get('APEX_JOBS',10))) as pool:
        for i,w in enumerate(pool.map(follow,data)):
            rows+=w
            if i%8==0:print(i,len(data),round(perf_counter()-t,1),flush=True)
    dump(CK/'restarts.csv',rows)
    z=pd.DataFrame(rows)
    changes=[];challenge=[]
    for (species,who),g in z.groupby(['animal','omit']):
        def cell(label):
            f=g[(g['shape']==label)&(g.ok==1)]
            norm=f.loc[f.train.idxmin()]
            other=f[f.train<=norm.train+1.e-5]
            return dict(selected=norm.loss,initial=f.iloc[0].loss,training=norm.train,
              within=other.loss.max(),oracle=f.loss.min(),powell=f.loc[f[f.method.str.startswith('Powell')].train.idxmin()].loss)
        ell,box=cell('ellipse'),cell('box')
        stat=dict(species=species,individual=who)
        for key in ['selected','initial','powell']:
            stat[key+'_E']=ell[key];stat[key+'_B']=box[key]
            stat[key]=1.-ell[key]/box[key]
        stat.update(optimistic_B=box['oracle'],adverse_E=ell['within'],adverse=1.-ell['within']/box['oracle'])
        challenge.append(stat)
    dump(CK/'numerical.csv',challenge)
    c=pd.DataFrame(challenge)
    res=dict(warnings=int((z.ok!=1).sum()),clamps=int(z.clamp.sum()),evaluated=len(z),time=perf_counter()-t)
    for k in ['initial','selected','powell','adverse']:
        b=c.groupby('species').mean(numeric_only=True)
        l,r=(('adverse_E','optimistic_B') if k=='adverse' else (k+'_E',k+'_B'))
        res[k]=dict(wins=int((c[k]>0.).sum()),mean_gain=float((1.-b[l]/b[r]).mean()),each=(1.-b[l]/b[r]).to_dict())
    put(CK/'numerical.json',res);print(res,flush=True)
if __name__=='__main__':run_check()
