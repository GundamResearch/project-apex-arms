"""Matched panel summaries. All averages here are averages over replicate worlds.
A and E refer to a reproductive adult time and the final recruited cohort.
"""
from regional import *
from scipy.special import betaincinv
from scipy.stats import t
import warnings
def safe(x,y):
    return np.divide(x,y,out=np.full_like(x+y,np.nan,dtype=float),where=np.abs(y)>1.e-15)
def exact(z,n):
    return (np.where(z==0,0.,betaincinv(z,n-z+1,.025)),np.where(z==n,1.,betaincinv(z+1,n-z,.975)))
def pack(folder,after=False,extra=()):
    keys=('adult','terminal','fate','bounds','effort')+(('derived',) if after else ())+tuple(extra)
    x=open_panel(folder,keys)
    y=x['adult'];t=x['terminal'].sum(2).astype(float)
    m=x['fate'].astype(float)
    table={}
    steps=np.array([v['label'].get('clock',1) for v in x['plan']['cells']])[:,None]*264
    turns=np.array([v['label'].get('turns',24) for v in x['plan']['cells']])[:,None]
    def col(g,k):return y[...,FIELDS[g+'.'+k]]
    for i,(name,g) in enumerate(zip(GUILDS,['F','R','S','B'])):
        p=col(name,'n')
        table[g+'_end']=t[:,:,i]
        table[g+'_persist']=(t[:,:,i]>0).astype(float)
        table[g+'_adult']=p
        table[g+'_alive_steps']=m[:,:,i,0]/steps
        table[g+'_occupied']=m[:,:,i,8]/steps
        table[g+'_east']=m[:,:,i,4]
        table[g+'_east_last']=m[:,:,i,6]
        table[g+'_east_steps']=m[:,:,i,5]/steps
        table[g+'_colonies']=m[:,:,i,2]
        table[g+'_lost_sites']=m[:,:,i,3]
        table[g+'_peak']=m[:,:,i,1]
        table[g+'_var_fec']=safe(col(name,'effective'),p)
        for k in ((AG+OBS+['L','A','J','G','coverage','strong_arm','short_arm']) if i<2 else HG+FORAGE):
            table[g+'_'+('persist_policy' if k=='persist' else k)]=safe(col(name,k),p)
        if i>=2:continue
        def get1(k):return col(name,k)
        table[g+'_matching']=safe(get1('matched'),get1('seen'))
        table[g+'_early_rate']=safe(get1('earlybest'),get1('early'))
        table[g+'_late_rate']=safe(get1('latebest'),get1('late'))
        table[g+'_abandon']=1.-safe(get1('pursue'),get1('seen'))
        table[g+'_use']=safe(get1('held'),get1('intercept'))
        table[g+'_unusable']=safe(get1('out'),get1('eligible'))
        table[g+'_success']=safe(get1('kill'),get1('pursue'))
        table[g+'_large_route']=safe(get1('large'),get1('seen'))
        table[g+'_approach']=safe(get1('indirect'),get1('seen'))
        table[g+'_clamped']=safe(get1('clipped'),get1('intercept'))
        table[g+'_routes']=safe(get1('indirect'),get1('seen'))
        table[g+'_scavenging']=safe(get1('shared'),get1('shared')+get1('fresh'))
        table[g+'_graze_food']=safe(get1('smallkg'),get1('shared')+get1('fresh'))
        table[g+'_days_at_cost']=safe(get1('need')-get1('work'),get1('daily'))
        table[g+'_surplus']=safe((get1('shared')+get1('fresh'))*an.MEAT-get1('need'),p)
        table[g+'_per24']=safe(get1('held'),p)*24./turns
        for k in AG:table[g+'_variance_'+k]=np.maximum(0.,safe(get1('sq_'+k),p)-table[g+'_'+('persist_policy' if k=='persist' else k)]**2)
    for k in ENV[:12]:table['food_'+k]=col('food',k)
    for j,label in enumerate(x['plan']['bounds']):table['edge_'+label]=np.where(t[:,:,'FRSB'.index(dict(zip(GUILDS,'FRSB'))[label.split('_')[0]])]>0,x['bounds'][:,:,j],np.nan)
    if after:
        dx=x['derived'];assert np.array_equal(dx[:,:,0],table['F_adult'])
        for j,k in enumerate(x['plan']['derived']):
            if k.startswith('world_'):table[k]=dx[:,:,j]
            elif j>0:table['joint_'+k]=safe(dx[:,:,j],dx[:,:,0])
        # Cross sums are calculated before any centring.
        for c,h,l in [('length_area','arm','flex'),('arm_head','arm','head'),('arm_neck','arm','neck'),('arm_tooth','arm','crown'),
                      ('arm_social','arm','social'),('learn_head','learn','head'),('learn_detour','learn','detour'),
                      ('learn_social','learn','social'),('mass_arm','mass','arm'),('learn_retain','learn','retain')]:
            cov=table['joint_'+c+'_prod']-table['F_'+h]*table['F_'+l]
            table['cov_'+c]=cov
            table['rho_'+c]=safe(cov,np.sqrt(table['F_variance_'+h]*table['F_variance_'+l]))
    table['E_arm']=((table['F_arm']>np.log(1.10))&(table['F_flex']>np.log(1.10))&(t[:,:,0]>0)).astype(float)
    table['E_mind']=((table['F_learn']>.30)&(table['F_retain']>.50)&(t[:,:,0]>0)).astype(float)
    table['E_held']=np.where(t[:,:,0]>0,table['F_per24'],0.)
    # Overlap uses the (grazer, browser, shared) three source fractions. It is undefined if either takes no meat.
    table['assortment']=.5*(np.abs(table['F_graze_food']-table['R_graze_food'])+np.abs(table['F_scavenging']-table['R_scavenging'])+
                np.abs(table['F_graze_food']-table['R_graze_food']+table['F_scavenging']-table['R_scavenging']))
    table['size_divergence']=table['F_mass']-table['R_mass']
    table['E_both_pred']=table['F_persist']*table['R_persist']
    table['E_all_guilds']=table['E_both_pred']*table['S_persist']*table['B_persist']
    table['gain_acc']=table['F_late_rate']-table['F_early_rate']
    assert np.array_equal(table['F_persist'],t[:,:,0]>0)
    assert np.array_equal(table['R_persist'],t[:,:,1]>0)
    assert np.array_equal(table['B_persist'],t[:,:,3]>0)
    assert np.array_equal(table['S_persist'],t[:,:,2]>0)
    assert all(np.all((v>=0)&(v<=1)) for k,v in table.items() if k.endswith('alive_steps'))
    return x,table
def means(v):
    m={}
    for key,w in v.items():
        n=np.isfinite(w).sum(axis=1)
        mu=safe(np.nansum(w,1),n)
        se=np.sqrt(safe(np.nansum((w-mu[:,None])**2,1),np.where(n>1,n*(n-1),0)))
        m[key]=mu;m['se_'+key]=se
        if key in ['F_persist','R_persist','B_persist','S_persist','E_arm','E_mind','E_all_guilds','E_both_pred']:
            count=np.nansum(w,1)
            m['lo_'+key],m['hi_'+key]=exact(count,n)
        if key in ['F_kg_body','F_L','F_A','F_held','F_learn','F_retain','S_kg_body','B_kg_body','R_kg_body','F_scavenging','assortment']:
            m['n_'+key]=n
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',category=RuntimeWarning)
                m['q05_'+key],m['q50_'+key],m['q95_'+key]=np.nanquantile(w,[.05,.5,.95],axis=1)
    return pd.DataFrame(m)
def flatten(q):
    return pd.json_normalize(q.to_dict(orient='records'))
def emit(folder,x,y):
    d=pd.concat([flatten(x['info']),means(y)],axis=1)
    d['cell']=np.arange(len(d))
    d['rep']=x['plan']['rep']
    d.to_csv(folder/'cells.csv',index=False)
    put(folder/'size.json',x['metrics'])
    return d
def rowdiff(a,b,ending1=None,ending2=None):
    u=a-b
    y=u[np.isfinite(u)];n=len(y)
    x=dict(n=n,delta=y.mean() if n else np.nan,mcse=y.std(ddof=1)/np.sqrt(n) if n>1 else np.nan,
           marginal1=np.nanmean(a) if np.isfinite(a).any() else np.nan,marginal0=np.nanmean(b) if np.isfinite(b).any() else np.nan)
    x['unpaired_difference']=x['marginal1']-x['marginal0']
    if ending1 is not None:
        keep=(ending1>0)&(ending2>0)&np.isfinite(u)
        x.update(both_alive=int(keep.sum()),recruit_difference=u[keep].mean() if keep.any() else np.nan)
    return x
def writegzip(d,path):
    d.to_csv(path,index=False,compression=dict(method='gzip',mtime=0,compresslevel=5))
