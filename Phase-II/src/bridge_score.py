"""BC/BD. Shared populations and schedules. Regimes are not independent samples."""
from io_apex import *
from bridge_alt import DRIVERS
import numpy as np,pandas as pd,bridge as b,itertools,sys
TARGET=OUT/'transfer'
def read(name):
    b.select(name)
    store=[];logs=[]
    for food,c in itertools.product(b.FOODS,[1,8,32]):
        arrays=[]
        for i in range(0,len(b.WORLDS),8):
            f=b.DEST/f'{food}_{i:02d}_{c:02d}.npz'
            u=get(f.with_suffix('.json'))
            assert sha(f)==u['sha256'] and (food,i,c)==(u['food'],u['world0'],u['clock'])
            logs.append(dict(driver=name,**{k:v for k,v in u.items() if type(v) in (str,float,int)}))
            with np.load(f) as z:arrays.append(z['obs'])
        A=np.concatenate(arrays,0).reshape(-1,8,2,3,4,6,len(b.COLS))
        assert A.shape[0]==96
        store.append(A)
    return np.stack(store).reshape(2,3,*store[0].shape),pd.DataFrame(logs)
def divide(a,b):return a/b if b else np.nan
def percentiles(x):
    a=x[np.isfinite(x)]
    return np.quantile(a,[0,.05,.5,.95,1]) if len(a) else [np.nan]*5
def binary(x,h=.02):return (x>h).astype('i1')-(x<(-h)).astype('i1')
def agreement(x,y,h=.02):
    valid=np.isfinite(x+y)
    a=binary(x[valid],h);b=binary(y[valid],h)
    n=(a!=0).sum();m=(b!=0).sum()
    same=(a*b==1).sum();flip=(a*b<0).sum()
    return dict(n=x.size,paired=a.size,initial=n,later=m,common=same+flip,positive=(b>0).sum(),negative=(b<0).sum(),same=same,flip=flip,loss=n-same-flip,new=m-same-flip,
        f_initial=divide(n,a.size),f_later=divide(m,a.size),f_same=divide(same,n),f_flip=divide(flip,n),f_retained=divide(same+flip,n),
        f_same_all=divide(same,a.size),f_flip_all=divide(flip,a.size),
        median_change=np.nanmedian(abs(x-y)),p95_change=np.nanquantile(abs(x-y),.95))
def report(name,U):
    # [food,clock,world,region,sign,centre,route,readout,field]
    L=[];R=[];H=[];M=[];A=[]
    for f,c in itertools.product(range(2),range(3)):
        v=U[f,c];w=dict(driver=name,food=list(b.FOODS)[f],clock=[1,8,32][c])
        for route in range(4):
            x=v[...,route,:,:]
            for t,z in enumerate(b.SITES):
                y=x[...,t,:].reshape(-1,len(b.COLS))
                r=dict(**w,route=b.META[route][3],t=z,n=y.shape[0],depleted=int(y[:,-1].sum()))
                for k,n in enumerate(b.COLS[:-1]):
                    for tag,q in zip(('min','q05','median','q95','max'),percentiles(y[:,k])):r[n+'_'+tag]=q
                M.append(r)
        for alt in (1,2,3):
            d=v[...,0,:,:]-v[...,alt,:,:]
            r=dict(**w,rival=b.META[alt][3])
            y=d[...,1]
            for t,z in enumerate(b.SITES):
                a=y[...,0];k=y[...,t]
                x=dict(**r,t=z,**agreement(a,k))
                for q,n in zip((k,abs(k),abs(d[...,t,2]),abs(d[...,t,3]),abs(d[...,t,4]),abs(d[...,t,10])),('signed','abs','kg_abs','h_abs','z_abs','defence_abs')):
                    for u,m in zip(('min','q05','median','q95','max'),percentiles(q)):x[n+'_'+u]=m
                L.append(x)
                if alt!=1:continue
                for region,base in enumerate(b.KEYS):
                    H.append(dict(**r,t=z,region=base,**agreement(a[:,region],k[:,region])))
                    for l,center in enumerate(b.CENTERS):
                        p=d[0,region,:,l,t]
                        R.append(dict(**r,t=z,region=base,center=center,minus=p[0,1],plus=p[1,1],minus_kg=p[0,2],plus_kg=p[1,2],
                            both=np.all(abs(p[:,1])>.02),same=np.prod(binary(p[:,1]))==1,**{'fwd_minus_'+n:v[0,region,0,l,0,t,i] for i,n in enumerate(b.COLS)},**{'fwd_plus_'+n:v[0,region,1,l,0,t,i] for i,n in enumerate(b.COLS)}))
                for h in (.01,.02,.05,.10):
                    A.append(dict(**r,t=z,threshold=h,**agreement(a,k,h)))
    for tag,data in [('order',L),('reference',R),('regional',H),('endpoint',M),('threshold',A)]:
        pd.DataFrame(data).to_csv(TARGET/f'{tag}_{name}.csv',index=False)
    print(name,pd.DataFrame(L).query('rival=="prefix" and t==264')[['food','clock','paired','initial','later','same','flip','abs_median','abs_max']].round(3).to_string(index=False),sep='\n')
def effects(u):return u[...,0,:,1]-u[...,1,:,1]
def run(all_drivers=False):
    TARGET.mkdir(exist_ok=True,parents=True)
    history=[];joint=[];x={}
    for name in (['environment',*DRIVERS] if all_drivers else ['environment']):
        U,logs=read(name);history.append(logs)
        report(name,U);x[name]=effects(U).copy()
        del U
    summary=pd.concat(history)
    summary.to_csv(TARGET/'log.csv',index=False)
    print(summary.groupby('driver')[['histories','capacity_steps','kernel','batch_s']].sum().round(1))
    def append(key,x,y,driver,food,clock):
        for i,t in enumerate(b.SITES):
            joint.append(dict(test=key,driver=driver,food=food,clock=clock,t=t,**agreement(x[...,i],y[...,i])))
    for name,u in x.items():
        for c,clock in enumerate([1,8,32]):
            append('ends_to_full',u[0,c],u[1,c],name,'both',clock)
            for f,food in enumerate(b.FOODS):
                append('neg_to_pos',u[f,c,:,:,0],u[f,c,:,:,1],name,food,clock)
                if all_drivers and name!='seasonal':
                    append('seasonal_to',x['seasonal'][f,c],u[f,c],name,food,clock)
        for f,food in enumerate(b.FOODS):
            for a,cl in [(0,1),(2,32)]:append('8_to',u[f,1],u[f,a],name,food,cl)
    pd.DataFrame(joint).to_csv(TARGET/'cross_checks.csv',index=False)
if __name__=='__main__':run('--all' in sys.argv)