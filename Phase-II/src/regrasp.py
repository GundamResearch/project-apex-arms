"""BF3. Direct counterfactual on identical objects and positions, paired by index."""
from volume import *
from mechanics import H0
SEED=741284
GROUND=H0+geom()[0,2]
MASSES=[250,750,1500,3000,4500,6500,9000,12800]
GAPS=[1.35,1.85,2.25]
VARIANTS=[(1.,1.),(.75,1.),(1.25,1.),(1.5,1.),(1.75,1.),(2.,1.),(1.5,1.35)]
P=BF/'paired'
def tests(case,pow=12,seed=SEED):
    a,_,z=ell(case)
    rows=[]
    for j,mass in enumerate(MASSES):
        b=(mass*3/(4*np.pi*950*a*z))**(1/3)
        for k,gap in enumerate(GAPS):
            w,d=qmc.Sobol(2,seed=seed+3*j+k).random_base2(pow).T
            u=1.7*w-.85;drop=1.10*d-.25
            h=drop+z*b*np.sqrt(1-u*u)
            x=gap-a*b*u
            mask=b<=limit(case,x,h)
            height=h+z*b<=GROUND
            jaw=np.hypot(gap,drop)<=2.60
            valid=mask&height&jaw
            rows.append(pd.DataFrame(dict(case=case,mass=mass,gap=gap,u=u,drop=drop,x=x,b=b,h=h,thorax=mask,ground=height,jaw=jaw,valid=valid)))
    v=pd.concat(rows,ignore_index=True)
    v['id']=v.index
    return v
def pattern(name,r,q=0):
    # Main grid at least as dense as the upper half of the atlas.
    if q==0:return angles(r,(65,73,33),name)
    if q==1:
        v=angles(r,(83,91,41),name).reshape(83,91,41,3)
        return np.ascontiguousarray(((v[:-1,:-1,:-1]+v[1:,1:,1:])*.5).reshape(-1,3))
    return angles(r,(97,109,49),name)
@lru_cache(maxsize=4)
def engine(wide):
    code='\n'.join((ROOT/'src'/k).read_text(encoding='utf8') for k in ['object.cu','matched.cu'])
    k=cp.RawKernel(code,'paired',options=('-std=c++17','--fmad=false')+(('-DDOUBLE=1',) if wide else ()))
    k.compile()
    return k
def pairs(tab,case,length,xyz,ref,wide=True,chunk=4096):
    g=engine(wide)
    typ=np.float64 if wide else np.float32
    a,_,z=ell(case)
    p=[cp.asarray(np.ascontiguousarray(tab[k],dtype=typ)) for k in ['body','elbow','wrist','finger']]
    q=cp.asarray(np.ascontiguousarray(np.column_stack([xyz,allowance(xyz[:,1])]),dtype=typ))
    d=cp.asarray(np.ascontiguousarray(ref,dtype=typ))
    u=cp.empty((len(xyz),4),dtype=cp.uint64)
    s=[typ(1./a),typ(1./z),typ(np.sqrt(length)),typ(1./min(a,1.,z))]
    for i in range(0,len(xyz),chunk):
        c=min(chunk,len(xyz)-i)
        g((c,),(128,),(*p,np.int32(len(tab['finger'])),q[i:],*s,d[i:],u[i:]))
    r=u.get()
    ix=~r.astype('i4');val=(r>>32).astype('u4').view('f4')
    return val,ix
def cpu_pair(tab,case,l,xyz,ref):
    # Independent exhaustive reference, no quantized grid lookup.
    free,pick=evaluate(tab,case,l,xyz,True)
    ans=[free[:,0,-1]]
    for k in range(1,4):
        x=[]
        for M,p in zip(xyz,ref):
            if p[3]<=0:x.append(0.);continue
            delta=np.sum(((tab['finger'][:,:3]-p[:3])/WINDOW)**2,axis=1)
            sel=delta<(4. if k==3 else 1.)
            t={n:(v[sel] if n!='body' else v) for n,v in tab.items()}
            if k==2:t['finger'][:,3]*=(1.-delta[sel])**2
            x.append(evaluate(t,case,l,M[None,:])[0,0,-1])
        ans.append(x)
    return np.stack(ans,axis=1)
def reduce_df(df,start,y):
    n=len(start);q=start>.2
    U,H,S,D=y.T
    sc=(U>0)
    assert len(y)==n and np.all(U>=D) and np.all(D>=H) and np.all(H>=S) and np.isfinite(y).all()
    n0=start>0
    data=dict(n=n,ok=int(df.valid.sum()),pos0=int(n0.sum()),strong0=int(q.sum()),mean0=float(start.mean()),
        positive=int(sc.sum()),strong=int((U>.2).sum()),gain_from_zero=int(np.sum(sc&~n0)),strong_gain=int(np.sum((U>.2)&~q)),
        free_mean=float(U.mean()),rescue=int(np.sum(q&(U>0)&(H<=0))),rescue_strong=int(np.sum(q&(U>.2)&(H<=.2))))
    for name,v in zip(('free','held','patch','wide'),y.T):
        data[name+'_loss']=int(np.sum(q&(v<=0)))
        data[name+'_fail']=int(np.sum(q&(v<=.2)))
        data[name+'_sum']=float(v[q].sum(dtype='d'))
    return data
def run_one(case,res,log):
    # Same scrambled placements for each joint grid. Preserve the central samples in the density test.
    name=CONFIG[case][0]
    f=P/(case+f'_q{res}.npz');s=f.with_suffix('.csv');j=f.with_suffix('.json')
    if f.exists() and j.exists() and s.exists():
        h=get(j);assert h['sha']==sha(f) and h['table']==sha(s);return
    a=perf_counter()
    df=tests(case,12 if res==0 else 10)
    idx=np.flatnonzero(df.valid.to_numpy())
    X=df[['x','b','h']].values[idx]
    ref=np.zeros((len(X),4))
    all_y=[];all_best=[];obs=[];timings=[]
    g=df.groupby(['mass','gap'],sort=False).indices
    for l,r in VARIANTS:
        if res!=0 and (l,r) not in [(1.,1.),(1.5,1.)]:continue
        st=perf_counter();log.active=case+'_prepare'
        theta=pattern(name,r,res)
        table=pack(name,l,theta,np.zeros(len(theta),dtype='i4'))
        before=perf_counter()
        log.active=case+'_gpu'
        y,ids=pairs(table,case,l,X,ref)
        sec=perf_counter()-before
        log.active='test'
        if l==1.:
            same=ids[:,0]>=0
            ref[same]=table['finger'][ids[same,0]]
            ref[same,3]=1.
            y[:,:]=y[:,:1]
        if res==0 and l in (1.,1.5) and r==1.:
            subset=np.unique(np.r_[np.arange(4),np.flatnonzero(y[:,0]>.2)[:4],np.flatnonzero((ref[:,3]>0)&(y[:,1]>0))[:5],np.flatnonzero((ref[:,3]>0)&(y[:,1]==0))[:5]])
            z=cpu_pair(table,case,l,X[subset],ref[subset])
            err=abs(z-y[subset])
            if l==1.:err=err[:,:1]
            m=float(err.max())
            if m>2.e-5:raise ValueError((case,l,'FP64 check',m))
        else:m=None;subset=[]
        value=np.zeros((len(df),4),'f4');value[idx]=y
        all_y.append(value);start=all_y[0][:,0]
        best=ids[:,0]
        all_best.append(np.where(best<0,-1,table['idx'][best]).astype('i4'))
        for (mass,gap),ix in g.items():
            obs.append(dict(case=case,grid=res,mass=mass,gap=gap,L=l,R=r,**reduce_df(df.iloc[ix],start[ix],value[ix])))
        timings.append(dict(L=l,R=r,grid=res,n=len(X),poses=len(theta),admitted=len(table['finger']),grasp_s=sec,prep_s=before-st,total_s=perf_counter()-st,
            checked=len(subset),max_abs=m))
        print(case,res,l,r,len(X),round(sec,2),int((value[:,0]>.2).sum()),int((value[:,1]>.2).sum()),flush=True)
    with f.with_suffix('.tmp').open('wb') as out:
        np.savez_compressed(out,score=np.stack(all_y,0),winner=np.stack(all_best),index=idx,reference=ref,**{k:df[k].values for k in df if k not in ['case','id']})
    f.with_suffix('.tmp').replace(f);pd.DataFrame(obs).to_csv(s,index=False)
    put(j,dict(sha=sha(f),table=sha(s),elapsed=perf_counter()-a,tests=timings))
def run():
    P.mkdir(parents=True,exist_ok=True)
    with Meter(.3) as log:
        for res in range(3):
            for case in CONFIG:
                run_one(case,res,log)
                if log.records:dump(P/('gpu_'+log.stamp.replace(':','-')+'.csv'),log.records)
    put(P/'hardware.json',dict(device=model(),stats=log.stats()))
if __name__=='__main__':run()