"""AP. The missing middle. Re-entry of an intermediate type in coupled equilibrium."""
from invasion import *
from scipy.optimize import brentq
import warnings
OUTDIR=OUT/'middle'
HS=[Hidden(.25,.25,shape) for shape in ['low','high']]
def anchor(a,rho=.25):
    z,y,cache=check(a,rho)
    if y is None or not z['valid']:raise ValueError('anchor missing')
    return z,y,cap_at(a,z['f'])
def log_invasion(a,t_mut,t_res,H,cap,y):
    u,v=spread(a,H,[t_mut,t_res])
    one=point(a,v[None,:],cap,y)
    if one is None:return np.nan
    return logfit(a,u[None,:],one,resident(a,one,v[None,:],cap)[1])[0]
def data(z):
    B=z['feedback'];delta=z['high_right']-z['high_left']
    pi=.5-delta/(8.*B)
    return dict(pi0=pi,plus_inv=-2*B+delta*.5,minus_inv=-2*B-delta*.5,
           slow=-4*pi*(1-pi)*B,delta=delta)
def limits(l1,l2,e=.05):
    # Stable formula for (sqrt(rate1)-sqrt(rate2))^2.
    b=np.exp(l1)*np.expm1((l2-l1)*.5)**2
    if not np.isfinite(b):return [np.nan]*3
    if not b:return [0.,np.inf,np.inf]
    return b,-np.log(4*e*(1-e))/b,-2*np.log(2*e)/b
def discrimination(t,x,y):
    lab={'minus_invades':'ab','plus_invades':'ba','mid':'middle','minus_focal':'lower','plus_focal':'upper','asymmetric':'asym'}
    z=dict(step=t)
    for field,k in lab.items():
        if field not in x or field not in y:continue
        i,j=x[field],y[field];b,lo,hi=limits(i,j)
        z.update({k+'_gap':j-i,k+'_b':b,k+'_necessary':lo,k+'_sufficient':hi})
    z['best_b']=max(z.get('ab_b',0.),z.get('ba_b',0.))
    if 'middle_b' in z and z['best_b']>0.:
        z['ratio']=z['middle_b']/z['best_b']
        z['guaranteed']=min(z['ab_necessary'],z['ba_necessary'])/z['middle_sufficient']
    return z
def scale_test():
    rows=[];power=[]
    for key,w in [('ordinary',BASELINE),('smooth',replace(BASELINE,injury=0.,heat=0.))]:
        a=spec(w);z,y,cap=anchor(a)
        p=data(z)
        for t in [.0025,.00375,.005,.0075,.01,.0125,.0175,.025,.0375,.05,.075,.10,.125,.15,.175,.20]:
            vals=[]
            for H in HS:
                v=pair(a,H,y,cap,t)
                v['asymmetric']=log_invasion(a,t,-.5*t,H,cap,y)
                vals.append(v)
                if not v['coexist']:raise ValueError((key,H,t))
                A=z[H.shape+'_left'];D=z[H.shape+'_right']
                b=dict(mode=key,**v,**p,A_left=A,A_right=D,pred_mid=-(D+A)/4.,
                    pred_left=-(3*A+D)/4.,pred_right=(3*D+A)/4.,
                    observed_left=v['minus_g']/t,observed_right=v['plus_g']/t,observed_mid=v['mid']/t**2,
                    observed_slow=(1.-v['radius'])/t**2,observed_pi=v['plus_count']/(v['minus_count']+v['plus_count']),
                    observed_plus=v['plus_invades']/t**2,observed_minus=v['minus_invades']/t**2)
                rows.append(b)
            power.append(dict(mode=key,**discrimination(t,*vals)))
    d=pd.DataFrame(rows);e=pd.DataFrame(power)
    d.to_csv(OUTDIR/'limits.csv',index=False);e.to_csv(OUTDIR/'counts.csv',index=False)
    print(d.query('step==.0025')[['law','mode','pi0','observed_pi','pred_mid','observed_mid','slow','observed_slow','pred_left','observed_left','pred_right','observed_right']].round(8).to_string(index=False))
    print(e.query("mode=='ordinary' & step in [.005,.01,.025,.05,.1]")[['step','middle_gap','ab_gap','ba_gap','asym_gap','middle_necessary','middle_sufficient','ratio','guaranteed']].to_string(index=False))
def pip():
    # Direct incidence surface. A row corresponds to the resident, a column to a rare invader.
    a=spec();z,y,cap=anchor(a)
    m=np.linspace(-.45,.45,361);R=[]
    out=dict(x=m,f=z['f'])
    for H in HS:
        tab=spread(a,H,m)
        states=[];pay=[];rho=[]
        for v in tab:
            S=point(a,v[None,:],cap,y)
            if S is None:raise ArithmeticError('no monomorph')
            states.append(S)
            pay.append(resident(a,S,v[None,:],cap)[1])
            rho.append(max(abs(np.linalg.eigvals(eco_jac(a,S,v[None,:],cap)))))
        t=H.shape
        s=logfit(a,tab,np.array(states),np.array(pay))
        err=max(abs(np.diag(s)))
        assert err<2.e-9
        out[t]=s;out[t+'_states']=np.array(states);out[t+'_radius']=np.array(rho)
        R.append(dict(arm=t,n=len(s),counts=s.size,own=err,unstable=sum(r>=1 for r in rho),max_radius=max(rho)))
    np.savez_compressed(OUTDIR/'invasion.npz',**out)
    dump(OUTDIR/'surface.csv',R)
def scope():
    a=spec();z,y,cap=anchor(a)
    rows=[]
    # Retain the same ecological state search grid for direction and variance changes.
    cache=None
    for rho in [.1,.25,.4,.55]:
        for h in [-.12,-.06,0.,.06,.12]:
            for l in [-.08,-.04,0.,.04,.08]:
                v=np.array([1.,h,l]);meta,env,cache=check(a,rho,v,cache)
                rows.append(dict(rho=rho,h=h,z=l,**meta))
    t=pd.DataFrame(rows)
    t.to_csv(OUTDIR/'shape.csv',index=False)
    print(t[t.valid==1].groupby('rho').agg(n=('pair','size'),robust=('pair',lambda x:(x>.005).sum()),feasible=('possible',lambda x:(x>.005).sum())).to_string())
def bridge(b):
    food=Food() if b==0. else Food(11,float(b))
    a=spec(style=food)
    meta,y,_=check(a)
    if y is None:raise ValueError(b)
    cap=cap_at(a,meta['f'])
    return dict(bridge=float(b),intermediate=cap[1:-1].sum()/cap.sum(),**meta)
def one_pair(a,y,cap,t,H):
    u=spread(a,H,[-t,t])
    k=point(a,u,cap,np.r_[.5*y[0],.5*y[0],y[1:]])
    if k is None:return None
    v,pay,q=resident(a,k,u,cap)
    s=logfit(a,table(a)[None],k,pay,k=2)[0]
    r=max(abs(np.linalg.eigvals(eco_jac(a,k,u,cap))))
    return k,s,r
def food_block(x):
    a=spec()
    x0=np.load(DEST/'anchor.npz')
    f0=float(x0['f']);y0=x0['state']
    results=[]
    for j in x:
        f=f0+j*.000025
        cap=cap_at(a,f);y=point(a,table(a)[None],cap,y0)
        if y is None:raise ValueError(j)
        pay=resident(a,y,table(a)[None],cap)[1]
        for t in [.05,.10]:
            v=dict(f=f,offset=j*.000025,step=t,N=y[0])
            for H in HS:
                foc=logfit(a,spread(a,H,[-t,t]),y,pay)
                v.update({H.shape+'_smaller':foc[0],H.shape+'_larger':foc[1]})
                u=one_pair(a,y,cap,t,H)
                v[H.shape+'_valid']=int(u is not None and u[2]<1.)
                v[H.shape+'_mid']=u[1] if u is not None else np.nan
                v[H.shape+'_freq']=u[0][1]/sum(u[0][:2]) if u is not None else np.nan
            results.append(v)
    return results
def crossings(i):
    w=envelope(3,SEEDS[i//8])[i%8]
    a=[]
    for style in ['ends','partial']:
        q=spec(w,style)
        z,y,_=check(q)
        for t in [.025,.05]:
            r=dict(world=i,style=style,step=t,valid=z['valid'])
            if z['valid']:
                h=cap_at(q,z['f'])
                x,b=[pair(q,H,y,h,t) for H in HS]
                ok=int(x.get('coexist_ST',0) and b.get('coexist_ST',0))
                r.update(f=z['f'],conditional=z['pair'],both=ok,coexist_first=x['coexist'],coexist_second=b['coexist'],
                      first_mid=x.get('mid',np.nan),second_mid=b.get('mid',np.nan),
                      mutual=int(x.get('mutual',0) and b.get('mutual',0)))
                r.update(discrimination(t,x,b))
            a.append(r)
    return a
def windows(frame,col):
    x=frame.sort_values('f')
    mask=x[col].values
    runs=np.where(np.diff(np.r_[0,mask*1,0])!=0)[0].reshape(-1,2)
    return [dict(criterion=col,begin=x.f.iloc[i],end=x.f.iloc[j-1],span=x.f.iloc[j-1]-x.f.iloc[i],
                 n=j-i,edge=int(i==0 or j==len(x))) for i,j in runs]
def panel():
    start=perf_counter()
    with ProcessPoolExecutor(int(os.getenv('APEX_JOBS',4))) as pool:
        xx=np.unique(np.r_[np.arange(0,201)*.001,np.arange(21,101)*.01])
        b=pd.DataFrame(pool.map(bridge,xx))
        b.to_csv(OUTDIR/'bridge.csv',index=False)
        print('bridge',len(b),round(perf_counter()-start,2),flush=True)
        food=pd.DataFrame([v for t in pool.map(food_block,np.array_split(np.arange(-800,801),81)) for v in t])
        food['focal']=(food.low_smaller<0.)&(food.low_larger<0.)&(food.high_smaller>0.)&(food.high_larger>0.)
        food['paired']=(food.low_valid==1)&(food.high_valid==1)
        food['middle']=food.paired&(food.low_mid>0.)&(food.high_mid<0.)
        food.to_csv(OUTDIR/'supply.csv',index=False)
        output=pd.DataFrame([dict(step=t,**v) for t,y in food.groupby('step') for name in ['paired','focal','middle'] for v in windows(y,name)])
        output.to_csv(OUTDIR/'windows.csv',index=False)
        print(output.to_string(index=False),flush=True)
        p=pd.DataFrame([v for x in pool.map(crossings,range(64)) for v in x])
        p['better']=(p.both==1)&(p.ratio>1)
        p['strong']=(p.both==1)&(p.guaranteed>1)
        p['switch']=(p.both==1)&(p.first_mid>0)&(p.second_mid<0)
        p.to_csv(OUTDIR/'crossover.csv',index=False)
        s=p.groupby(['style','step']).agg(total=('valid','size'),root=('valid','sum'),coexist=('both','sum'),
            mutual=('mutual','sum'),better=('better','sum'),guaranteed=('strong','sum'),opposite=('switch','sum'))
        s.to_csv(OUTDIR/'transfer.csv')
        print(s.to_string())
    roots=[]
    for k,th in [('pair',0.),('pair',.005),('possible',0.),('possible',.005),('upper_right',0.),('upper_left',0.)]:
        y=b[k].values-th
        for j in np.where(y[1:]*y[:-1]<=0.)[0]:
            t=brentq(lambda x:bridge(x)[k]-th,b.bridge.iloc[j],b.bridge.iloc[j+1],xtol=3.e-8)
            v=bridge(t)
            roots.append(dict(target=k,margin=th,**v))
    h=pd.DataFrame(roots);h.to_csv(OUTDIR/'roots.csv',index=False)
    print(h[['target','margin','bridge','intermediate','f','pair','possible']].round(7).to_string(index=False))
if __name__=='__main__':
    OUTDIR.mkdir(exist_ok=True)
    scale_test();pip();scope();panel()
