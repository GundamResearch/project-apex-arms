"""BQ4. History-level estimands, with a separate geographical decomposition."""
from founder_panel import *
from window_scores import paired
from scipy.stats import t
def mean(x):
    z=x[np.isfinite(x)]
    return z.mean() if len(z) else np.nan
def spread(x):
    z=x[np.isfinite(x)]
    return z.std(ddof=1) if len(z)>1 else np.nan
def ratio(x,y):
    return np.divide(x,y,out=np.full(x.shape,np.nan,dtype='f8'),where=(y>0))
def blocks(v,m,unit=6):
    a=v.reshape(-1,unit).mean(1)
    standard=spread(a)/np.sqrt(len(a))
    z=t.isf(.025/m,len(a)-1)*standard
    return dict(point=v.mean(),cluster_se=standard,cluster_low=v.mean()-z,cluster_high=v.mean()+z,multiplicity=m)
def read(g):
    folder=FSET/g;specimen=folder/'plan.json';ref=sha(specimen)
    h,n=group(g);plan=get(specimen)
    assert plan['cells']==h and n==plan['rep']
    rows=[];all0=[];scored=[];header=[];hashes={};daily=[];seats=[]
    for j,r in enumerate(h):
        parts=[]
        for s in range(0,n,plan['width']):
            f=folder/f'p{j:03d}_{s:04d}.npz';v=get(f.with_suffix('.json'))
            assert v['sha']==sha(f) and v['design']==ref and v['seed']==plan['firstkey'][j]+s
            header.append(v)
            key=(r['case'],r['start_n'],s)
            assert hashes.setdefault(key,v['founder_hash'])==v['founder_hash']
            with np.load(f) as a:parts.append({k:a[k] for k in ['eligible','start','census','range','adult','derived']})
        z={k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
        count=z['census'].astype('i4')
        q=z['range'].astype('f8')
        total=count.sum(2)
        valid=z['eligible']
        survive=total>0
        assert not np.any(np.diff(survive.astype('i4'),axis=1)>0)
        np.testing.assert_array_equal(valid,survive[:,0])
        np.testing.assert_array_equal(count[:,CELL_TICKS],q[...,0])
        if g!='donors':
            assert (total[:,0]==r['start_n']).all() and valid.all()
            assert ((count[:,0]>0).sum(1)==r['sites']).all()
            assert (count[:,0,:6].sum(0)==r['start_n']*n//6).all()
        alive=survive[:,-1]
        tf=total[:,-1]
        y=z['adult']
        def field(name):return y[:,FIELDS['focal.'+name]]
        size=field('n');assert np.array_equal(size,total[:,-2])
        def field_avg(name):return ratio(field(name),size)
        L=field_avg('L');A=field_avg('A');G=field_avg('G')
        low=field_avg('arm')
        v=q[:,-1]
        S=v[:,:,0]
        region=lambda k:v[:,:,REGCOL.index('focal.'+k)]
        mask=(S>0)&alive[:,None]
        pooln=np.where(alive,size,0.).sum()
        pooled=(np.where(alive,field('strong_arm'),0.).sum()/pooln if pooln else np.nan)
        rL=ratio(region('L'),S);rA=ratio(region('A'),S);rG=ratio(region('G'),S)
        share=ratio(region('strong_arm'),S)
        joint=(rL>=1.25)&(rA>=1.20)&(rG>1.)
        strong=(L>=1.25)&(A>=1.20)&(G>1.)
        split=ratio((mask*joint).sum(1),mask.sum(1))
        share_site=ratio(np.where(mask,share,0.).sum(1),mask.sum(1))
        mean_ind=field_avg('strong_arm')
        np.testing.assert_allclose(z['derived'][:,8],field('strong_arm'))
        # Variance decomposition of world-mean log-length among retained worlds.
        site_mean=ratio(region('arm'),S)
        between=ratio(np.where(mask,S*(site_mean-low[:,None])**2,0.).sum(1),size)
        var=field_avg('sq_arm')-low**2
        within=var-between
        assert not np.any(within[alive]<-1.e-5)
        shape=dict(joint_population=int(sum(strong&alive)),population_fraction=(strong&alive).mean(),
             below=int(sum((L<=.8)&alive)),region_equal=mean(split[alive]),animal_equal=mean(mean_ind[alive]),
             sites_individual=mean(share_site[alive]),pooled_animal=pooled,dispersion=spread(low[alive]),
             between_regions=mean(between[alive]),within_sites=mean(within[alive]),log_arm=mean(low[alive]))
        a=dict(cell=j,**r)
        for key in ['arm','flex','grip','arc','learn','retain','social','kg_body','carrion','neural','intercept','held','fitness']:
            if key in ['arm','flex','grip','arc','learn','retain','social']:
                shape['terminal_'+key]=mean(field_avg(key)[alive])
            else:shape[key]=mean(field_avg(key)[alive])
        s0=dict(n=n,eligible=int(sum(valid)),prior_loss=int(sum(~valid)),alive=int(sum(alive)),
            conditional=mean(alive[valid].astype(float)),present=alive.mean(),at_treatment=mean(total[valid,0]),
            loss32=int(sum(valid&~survive[:,32])),loss80=int(sum(survive[:,32]&~survive[:,80])),loss_late=int(sum(survive[:,80]&~alive)),
            final_n=tf.mean(),area=total[:,:-1].sum(1).mean(),final_conditional=mean(tf[alive]),
            final_sites=(count[:,-1]>0).sum(1).mean(),occupancy=(count>0).sum(2).mean())
        assert s0['loss32']+s0['loss80']+s0['loss_late']==sum(valid)-sum(alive)
        rows.append(a|s0|shape)
        scored.append(dict(alive=alive.astype(float),area=total[:,:-1].sum(1),final_n=tf,
            strong=(strong&alive).astype(float),valid=valid,strong_individuals=np.where(alive,mean_ind,0.),early=survive[:,32].astype(float)))
        for i in range(265):
            daily.append(a|dict(time=i,alive=int(survive[:,i].sum()),n_total=total[:,i].sum(),occupancy=int((count[:,i]>0).sum())))
        for i,region_name in enumerate(KEYS):
            seats.append(a|dict(region=region_name,n_start=int(count[:,0,i].sum()),n_end=int(count[:,-1,i].sum()),
              entered=int((count[:,:,i]>0).any(1).sum()),ending_states=int((count[:,-1,i]>0).sum()),n_arch=int(np.where(alive,S[:,i],0.).sum()),
              strong_animals=int(np.where(alive,region('strong_arm')[:,i],0.).sum()),strong_worlds=int((joint[:,i]&mask[:,i]).sum())))
    summary=dict(n=n,worlds=n*len(h),cells=len(h),updates=264*n*len(h),
        breeders=np.sum([u['breeders'] for u in header],0).astype('int64').tolist(),max_err=np.max([u['max_err'] for u in header],0).tolist(),
        histories_s=sum(u['gpu_s'] for u in header))
    if g=='donors':
        prior=[]
        for i,off in product((0,1),range(0,n,plan['width'])):
            p=folder/f'prior_{i}_{off:04d}.npz'
            meta=get(p.with_suffix('.json'))
            assert sha(p)==meta['sha'] and meta['design']==ref
            prior.append(meta)
        summary.update(prior_updates=2*n*132,prior_breeders=np.sum([c['events'] for c in prior],axis=0).astype('int64').tolist())
    summary['trials']=sum(summary['breeders'][:2])*24
    put(folder/'summary.json',summary)
    print(summary)
    df=pd.DataFrame(rows)
    df.to_csv(folder/'means.csv',index=False)
    pd.DataFrame(daily).to_csv(folder/'time.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    pd.DataFrame(seats).to_csv(folder/'regions.csv',index=False)
    return df,scored
def compare(g):
    d,y=read(g)
    rows=[];contrasts=[]
    for group,ix in d.groupby(['case','start_n','sites']).indices.items():
        k={d.iloc[i].arm:i for i in ix}
        j=k['never']
        for arm,i in k.items():
            if i==j:continue
            assert np.array_equal(y[i]['valid'],y[j]['valid'])
            contrasts.append((group,arm,i,j))
    nt=len(contrasts)
    for (case,n,s),arm,i,j in contrasts:
        a,b=y[i],y[j];valid=a['valid']
        base=dict(case=case,start_n=n,sites=s,arm=arm,cell=i,reference=j)
        for k in ['alive','area','final_n','strong','strong_individuals','early']:
            v=a[k]-b[k]
            ci=blocks(v,2*nt)
            extra={}
            if k in ('alive','strong','early'):
                extra=paired(a[k],b[k],nt)
                extra['relative_loss']=(1.-a[k].mean())/(1.-b[k].mean()) if b[k].mean()<1. else np.nan
            rows.append(base|dict(outcome=k,n=len(v),avg1=a[k].mean(),avg0=b[k].mean(),within=mean(v[valid]),eligible=sum(valid))|extra|ci)
    tab=pd.DataFrame(rows)
    tab.to_csv(FSET/g/'paired.csv',index=False)
    # Equal-count interaction. The endpoints of the spread design differ in sites, not census.
    if g=='allocation':
        differences=[]
        for (n,arm),q in tab.query("outcome=='alive'").groupby(['start_n','arm']):
            a=q.loc[q.sites==1].iloc[0]
            b=q.loc[q.sites==6].iloc[0]
            for name in ('alive','area'):
                v=y[a.cell][name]-y[a.reference][name]-y[b.cell][name]+y[b.reference][name]
                differences.append(dict(start_n=n,arm=arm,outcome=name)|blocks(v,12))
        pd.DataFrame(differences).to_csv(FSET/g/'interaction.csv',index=False)
    print(tab.query("outcome=='alive' & arm=='whole'")[['case','start_n','sites','n','avg1','avg0','point','cluster_low','cluster_high']].iloc[:15].round(4).to_string(index=False))
    return d,tab
if __name__=='__main__':
    for name in ('allocation','donors','facets'):compare(name)
