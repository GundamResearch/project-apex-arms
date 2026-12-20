"""Summaries of temporal forcing in P, always stratified by rate and spectrum.
The deterministic densities are no measure of persistence in a finite patch.
"""
from texture import *
def write(path,df):
    if path.suffix=='.gz':df.to_csv(path,index=False,compression={'method':'gzip','mtime':0,'compresslevel':5})
    else:df.to_csv(path,index=False)
def flatten(kind,j):
    raw=load(kind,j)
    names=list(profiles(.735,kind))
    risk=(raw[...,4].min(-1)<1.e-8)
    edge=np.nanmax(raw[...,7],axis=-1)>.05
    y=raw[...,TILES:,:]
    axes=pd.MultiIndex.from_product([np.arange(len(y)),STEPS,FS,names,AFTER],names=['world','updates_per_bin','f','history','lag'])
    df=pd.DataFrame(y.reshape(-1,len(METRICS)),columns=METRICS,index=axes).reset_index()
    df['spectrum']=kind;df['block']=j
    df['starve']=np.repeat(risk.ravel(),len(AFTER));df['boundary']=np.repeat(edge.ravel(),len(AFTER))
    df['max_edge']=np.repeat(np.nanmax(raw[...,7],axis=-1).ravel(),len(AFTER))
    df['min_density']=np.repeat(raw[...,4].min(-1).ravel(),len(AFTER))
    df['flag']=df.starve|df.boundary
    df['kg_geometric']=M0*np.exp(df.x)
    df['climate']=df.history.str.split('_').str[0]
    v=df[df.lag==0]
    assert v.shape[0]==len(y)*len(STEPS)*len(FS)*len(names)
    return df
KEYS=['spectrum','updates_per_bin','block','world','f','lag']
def contrasts(a):
    w=a.pivot(index=KEYS,values='x',columns='history')
    flags=a.pivot(index=KEYS,values='flag',columns='history')
    rows=[]
    for key,s,t in [
      ('opposite_link','plus_order','minus_order'),
      ('scale','scale_order','scale_reverse'),('scale_mean','scale_order','fixed'),
      *[(kind+'_'+link,link+'_order',link+'_'+kind) for link in ('plus','minus') for kind in ('reverse','permute','inside','average')]]:
        d=w[s]-w[t]
        p=pd.DataFrame(dict(comparison=key,d=d,absolute=abs(d),large_to_small=(w[s]>np.log(1.1))&(w[t]<-np.log(1.1)),
          both_ways=(np.maximum(w[t],w[s])>np.log(1.1))&(np.minimum(w[t],w[s])<-np.log(1.1)),flag=(flags[s]|flags[t])))
        rows.append(p.reset_index())
    return pd.concat(rows,ignore_index=True)
def summarize(a):
    v=a[a.block>=0]
    keep=v.dropna(subset=['d'])
    out=[]
    for unflagged in [False,True]:
        z=keep[~keep.flag] if unflagged else keep
        keys=['spectrum','updates_per_bin','lag','comparison']
        for context in [False,True]:
            cols=keys+(['f'] if context else [])
            b=z.groupby(cols,as_index=False).agg(n=('d','count'),avg=('d','mean'),mean_abs=('absolute','mean'),
                median_abs=('absolute','median'),p90_abs=('absolute',lambda x:x.quantile(.90)),both=('both_ways','sum'),
                both_frac=('both_ways','mean'),positive_first=('large_to_small','sum'),flags=('flag','sum'))
            b['unflagged']=unflagged
            out.append(b)
    return pd.concat(out,ignore_index=True)
def directions(w):
    rows=[]
    for unflagged in [False,True]:
        z=w[(w.block>=0)&w.x.notna()]
        if unflagged:z=z[~z.flag]
        z=z.assign(smaller=z.x<-np.log(1.1),larger=z.x>np.log(1.1),x_positive=z.x>0)
        keys=['spectrum','updates_per_bin','f','lag','history']
        out=z.groupby(keys,as_index=False).agg(n=('x','count'),frac_smaller=('smaller','mean'),frac_larger=('larger','mean'),
            frac_positive=('x_positive','mean'),median_x=('x','median'),median_kg=('kg','median'),median_geometric_kg=('kg_geometric','median'),
            median_h=('h','median'),median_z=('z','median'),median_sd=('sd','median'),median_density=('density','median'),
            p10_x=('x',lambda x:x.quantile(.10)),p90_x=('x',lambda x:x.quantile(.90)))
        out['unflagged']=unflagged
        rows.append(out)
    return pd.concat(rows,ignore_index=True)
def summarize_panel():
    d=pd.concat([flatten(kind,j) for kind in SPECTRA for j in [-1,*range(len(SEEDS_P))]],ignore_index=True)
    v=contrasts(d)
    aa=summarize(v)
    out=directions(d)
    write(R/'comparisons.csv',aa);write(R/'directions.csv',out)
    write(R/'anchor.csv',d[d.block==-1])
    w=d.query('block>=0 and lag==0')
    by=w.groupby(['spectrum','updates_per_bin','history'],as_index=False).agg(n=('x','size'),valid=('x','count'),flags=('flag','sum'),
        low=('starve','sum'),risk_edge=('boundary','sum'),edge=('max_edge','max'),density=('min_density','min'))
    write(R/'audit.csv',by)
    z=aa[(aa.f.isna())&~aa.unflagged&aa.lag.isin([0,160])&aa.comparison.isin(['opposite_link','inside_plus','inside_minus','reverse_plus','scale'])]
    write(R/'compact.csv',z)
    r=dict(trajectories=len(w),anchors=int(((d.block==-1)&(d.lag==0)).sum()),low=int(w.starve.sum()),edge=int(w.boundary.sum()),
        flagged=int(w.flag.sum()),valid=int(w.x.notna().sum()),cpu_audit=len(readcsv(R/'crosscheck.csv')),steps=get(R/'clock.json')['steps'])
    put(R/'report.json',r)
    print(r)
    print(z.query("comparison=='opposite_link'")[['spectrum','updates_per_bin','lag','n','mean_abs','median_abs','both_frac','flags']].round(4).to_string(index=False))
if __name__=='__main__':summarize_panel()
