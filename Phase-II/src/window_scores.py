"""BQ3. Paired histories with Clopper-Pearson bounds on disagreements and effects."""
from windows_apex import *
from scipy.stats import t,binomtest,beta
PRIMARY=[('whole','never'),('first32','last32'),('first32','never'),('first32','whole'),('first80','whole'),
         ('whole','off'),('whole','shuffle'),('whole','innate')]
def exactci(x,n,alpha):
    return (0. if x==0 else beta.ppf(alpha/2,x,n+1-x),1. if x==n else beta.isf(alpha/2,1+x,n-x))
def paired(a,b,q):
    n=len(a);alpha=.05/q
    assert n==len(b)
    x=a.astype(int)-b.astype(int)
    win=int(sum(x>0));loss=int(sum(x<0));discord=win+loss
    se=np.std(x,ddof=1)/np.sqrt(n)
    lo,hi=exactci(discord,n,alpha)
    low,high=exactci(win,n,alpha/2)
    l,h=exactci(loss,n,alpha/2)
    p=binomtest(win,discord).pvalue if discord else 1.
    d=x.mean();w=t.isf(alpha/2,n-1)*se
    return dict(total=n,success_a=int(sum(a)),success_b=int(sum(b)),delta=d,se=se,win=win,loss=loss,discord=discord,
        sign_p=p,adjusted=min(1.,q*p),family=q,discrepancy_lo=lo,discrepancy_hi=hi,
        exact_lo=low-h,exact_hi=high-l,simul_t_lo=d-w,simul_t_hi=d+w)
def readgroup(group):
    folder=WINDOWS/group
    form=folder/'plan.json'
    sig=sha(form);plan=get(form);rep=plan['keys']
    design,n=groups(group)
    assert plan['rows']==design and rep==n and plan['history']==TRAJECTORY
    logs=[];rows=[];curve=[];series=[];data={};initial={}
    for j,x in enumerate(plan['rows']):
        fs=[]
        for a in range(0,n,plan['width']):
            f=folder/f'p{j:03d}_{a:04d}.npz'
            h=get(f.with_suffix('.json'))
            assert sha(f)==h['sha'] and h['seed']==worlds(x,a,1)[0].seed and h['offset']==a and h['cell']==j and sig==h['design']
            logs.append(h)
            with np.load(f) as z:fs.append({k:z[k] for k in z.files})
        res={k:np.concatenate([i[k] for i in fs]) for k in fs[0]}
        count=res['census']
        assert count.shape==(n,265,4)
        for m,i in enumerate(('focal','rival','grazer','browser')):
            assert np.array_equal(count[:,-1,m],res['terminal'][:,:,m].sum(1))
            assert np.array_equal(count[:,TICKS,m],res['trend'][:,:,TRAJECTORY.index(i+'.n')])
        name,k=x['label'],x['arm']
        idx=dict(label=name,arm=k,cell=j,keys=n)
        if 'pre_census' in res:
            p=res['pre_census']
            if name in initial:np.testing.assert_array_equal(initial[name],p)
            else:initial[name]=p
            if x['warm'] in ('keep','census'):np.testing.assert_array_equal(p[:,-1,1:],count[:,0,1:])
        data[name,k]=count
        f=count[:,:,0]
        a=f>0
        assert (np.diff(a.astype('i1'))<=0).all()
        row=idx|dict(alive=a[:,-1].sum(),extinct=(~a[:,-1]).sum(),mean_alive=a[:,:-1].sum(1).mean(),
             final_size=f[:,-1].mean(),game=res['effort'][:,2].mean(),entered=f[:,:-1].sum(),
             after32=(a[:,32]&~a[:,-1]).sum(),after80=(a[:,80]&~a[:,-1]).sum())
        for jj in (1,2,3):
            row[GUILDS[jj]]=int(sum(count[:,-1,jj]>0))
            row[GUILDS[jj]+'_initial_n']=float(count[:,0,jj].mean())
        rows.append(row)
        for t0 in range(265):
            line=idx|dict(time=t0)
            for it,l in enumerate(GUILDS):
                y=count[:,t0,it];line[l+'_n']=y.mean();line[l+'_alive']=int(sum(y>0))
            curve.append(line)
        for z0,t0 in enumerate(TICKS):
            x0=res['trend'][:,z0].astype('f8')
            line=idx|dict(time=t0,expressed=int(period(k)[0]<=t0<period(k)[1] and k!='innate'))
            for e,r in enumerate(TRAJECTORY):
                guild=r.split('.')[0]
                y=x0[:,e]
                if r.endswith('.n') or guild=='food':line[r]=float(y.mean())
                else:
                    nd=x0[:,TRAJECTORY.index(guild+'.n')]
                    ok=nd>0
                    line[r]=(y[ok]/nd[ok]).mean() if ok.any() else np.nan
            series.append(line)
    stat=dict(group=group,groups=len(rows),rep=n,worlds=n*len(rows),breeders=np.sum([z['breeders'] for z in logs],0).astype('int64').tolist(),
            errors=np.max([z['max_err'] for z in logs],0).tolist(),gpu_seconds=sum(z['gpu_s'] for z in logs),
            steps=sum(i['n']*i['steps'] for i in logs),pre_steps=sum(i.get('pre_steps',0)*i['n'] for i in logs),
            pre_breeders=np.sum([i.get('pre_breeders',[0]*4) for i in logs],0).astype('int64').tolist())
    stat['decisions']=sum(stat['breeders'][:2])*24
    stat['pre_decisions']=sum(stat['pre_breeders'][:2])*24
    if group=='main':
        names=['standard']
        c='standard'
        np.testing.assert_array_equal(data[c,'never'],data[c,'innate'])
        trials=[(c,a,b) for a,b in PRIMARY]
    else:
        names=list(EXPERIMENTS.keys())
        trials=[(c,a,b) for c in names for a,b in PRIMARY[:3]]
        np.testing.assert_array_equal(initial['resident'],initial['resident_numbers'])
        np.testing.assert_array_equal(initial['resident'],initial['resident_reseed'])
        for k in ('whole','never','first32','last32','off','shuffle','first80','after32'):
            np.testing.assert_array_equal(data['cycle',k],data['resident_reset',k])
    for c in names:
        for u,v,cut in [('whole','first32',32),('whole','first80',80),('never','last32',232),('never','after32',32)]:
            np.testing.assert_array_equal(data[c,u][:,:cut+1],data[c,v][:,:cut+1])
    results=[]
    for c,u,v in trials:
        aa=data[c,u][:,:,0]>0;bb=data[c,v][:,:,0]>0
        q=paired(aa[:,-1],bb[:,-1],len(trials))
        for cut in (1,4,8,16,32,80,232):
            q['delta_'+str(cut)]=aa[:,cut].mean()-bb[:,cut].mean()
        q['delta_time']=(aa[:,:-1].sum(1)-bb[:,:-1].sum(1)).mean()
        results.append(dict(label=c,first=u,second=v)|q)
    print(stat)
    put(folder/'summary.json',stat)
    for k,tb in [('census',rows),('profiles',curve),('intermediate',series),('contrasts',results)]:
        d=pd.DataFrame(tb)
        if len(d)>1000:d.to_csv(folder/(k+'.csv.gz'),index=False,compression=dict(method='gzip',mtime=0))
        else:d.to_csv(folder/(k+'.csv'),index=False)
    print(d[['label','first','second','success_a','success_b','delta','win','loss','adjusted','exact_lo','exact_hi','discrepancy_hi']].round(5).iloc[:10].to_string(index=False))
    return data
if __name__=='__main__':readgroup('main');readgroup('extra')
