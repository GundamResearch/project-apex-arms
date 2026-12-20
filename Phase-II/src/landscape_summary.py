"""Secondary checks on the locked experiment. Loads original arrays with hashes."""
from prospective import *
from scipy.stats import spearmanr
R=OUT/'landscape'
def ftop(x):
    return FGRID[x.argmax(1)]
def at(arr,j):
    return arr[np.arange(len(arr)),j]
def area(y,x):
    return np.trapezoid(y,x=x,axis=-1)/(x[-1]-x[0])
def analyze(a,key):
    panel=divide(a)
    fixed=panel[0][:,-1]
    p=fixed[...,len(KEYS):]
    x=fixed[...,1];f=FGRID;od=logit(f)
    grad=np.abs(np.gradient(x,od,axis=1))
    im=np.abs(signed_effect(panel,0));gap=signed_effect(panel,160)
    d=abs(gap)
    idx=d.argmax(1)
    ri=im.argmax(1)
    pg=grad.argmax(1)
    static_bin=np.array([valley(COARSE.mesh()[0],r) for r in p.reshape(-1,p.shape[-1])]).reshape(*x.shape,-1)
    bn_lin=np.array([valley(COARSE.mesh()[0],r,True) for r in p.reshape(-1,p.shape[-1])]).reshape(*x.shape,-1)
    split=static_bin[...,4];deep=static_bin[...,3]
    sd=fixed[...,2]
    tv=np.abs(divide(a)[0][:,-1,:,len(KEYS):]-divide(a)[0][:,-2,:,len(KEYS):]).sum(-1)/2
    edge=a[...,10:13].max((1,3))
    marginal=np.max(a[...,10:13],axis=1)
    risks=np.max(marginal,axis=-1)
    mask=~(risks>.15)
    eligible=mask.any(1)
    clean=np.where(mask,d,-np.inf).max(1)
    xscale=fixed[...,5]
    at160=LAGS.index(160)
    m1=panel[1][:,at160,:,5];m2=panel[2][:,at160,:,5]
    mlog=abs(np.log(m1/m2))
    same=at(d,ri)
    tvlag=abs(panel[1][:,at160,:,len(KEYS):]-panel[2][:,at160,:,len(KEYS):]).sum(-1)/2
    row=dict(f_best=ftop(d),peak=d.max(1),peak_at_immediate=same,retention_same=ratio(same,im.max(1)),immediate_at_best=at(im,idx),
        signed_best=at(gap,idx),area_f=area(d,f),area_logodds=area(d,od),mean_160=d.mean(1),mean_0=im.mean(1),
        best_interior=d[:,2:-2].max(1),any_split=split.max(1),any_split_per_kg=bn_lin[...,4].max(1),peak_split=at(split,idx),split_fraction=split.mean(1),depth=deep.max(1),peak_depth=at(deep,idx),
        max_tv1200=tv.max(1),tv1200_best=at(tv,idx),tv160=at(tvlag,idx),peak_tv160=tvlag.max(1),
        sd_max=sd.max(1),max_gradient=grad.max(1),f_gradient=ftop(grad),peak_gradient=at(grad,idx),
        clean_peak=np.where(eligible,clean,np.nan),clean_count=mask.sum(1),edges=at(edge,idx),edges_predicted=at(edge,pg),
        head_edge=at(marginal[...,0],idx),leg_edge=at(marginal[...,1],idx),mass_edge=at(marginal[...,2],idx),
        ret25=(d>.25*im.max(1)[:,None]).sum(1),width50=(d>=d.max(1)[:,None]/2).sum(1),
        peak_mean_ratio=mlog.max(1),peak_abs_mean_kg=np.max(np.abs(m1-m2),1),at_x_peak_kg=at(abs(m1-m2),idx),
        relative=at(d,pg)/d.max(1),random=d.mean(1)/d.max(1),at_clip=d[:,f<=.85].max(1),
        nearzero=(d<.01).mean(1),max_kg=xscale.max(1),min_kg=xscale.min(1),
        mean_spread_kg=xscale.max(1)-xscale.min(1),predicted_static=at(x,pg),observed_static=at(x,idx),
        boundary_peak=((idx==0)|(idx==34)),boundary_gradient=((pg==0)|(pg==34)),
        decline=np.sum(np.diff(x,axis=1)<-1e-3,axis=1))
    # Signed thresholds and peak shifts. Maximum can move and even grow after return.
    lag=[]
    for h in LAGS:
        signed=signed_effect(panel,h)
        D=np.abs(signed)
        s=D.argmax(1)
        lag.append(pd.DataFrame(dict(world=np.arange(len(a)),spectrum=key,lag=h,peak=D.max(1),mean=D.mean(1),
           f_peak=ftop(D),at_initial=at(D,ri),at160best=at(D,idx),at_gradient=at(D,pg),at_mean=D.mean(1),
           yield_gradient=peak_yield(D,pg),yield_initial=peak_yield(D,ri),
           signed_160best=at(signed,idx),positive_at_peak=at(signed,s)>0,
           gain_count=np.sum((D>im+.02),axis=1),flip_count=np.sum((signed*signed_effect(panel,0)<0)&(im>.01)&(D>.01),axis=1))))
    r=pd.DataFrame(row)
    r.insert(0,'world',range(len(a)));r.insert(1,'spectrum',key)
    return r,pd.concat(lag,ignore_index=True)
def per_pair(p,t):
    a=divide(p);b=divide(t)
    x=a[0][:,-1,:,1];y=b[0][:,-1,:,1]
    da=abs(signed_effect(a));db=abs(signed_effect(b))
    ok=(p[...,10:13].max((1,3))<=.15)&(t[...,10:13].max((1,3))<=.15)
    pk=da.argmax(1);bpk=db.argmax(1)
    j=(abs(at(x,pk)[:,None]-y)).argmin(1)
    good=np.abs(at(y,j)-at(x,pk))<=.05
    r=dict(meandiff=np.mean(da-db,1),share_end_greater=(da>db).mean(1),share_loglarger_by02=(db>da+.02).mean(1),largest_reversal=(db-da).max(1),
        some_clean=ok.any(1),clean_win=np.where(ok.any(1),np.where(ok,da,-1).max(1)>np.where(ok,db,-1).max(1),False),
        matched=good,matched_end=at(da,pk),matched_other=at(db,j),matched_f=FGRID[j],
        log_larger_at_own_peak=at(da,bpk)<at(db,bpk),ends_larger_at_own_peak=at(da,pk)>at(db,pk),
        tv_gap=(np.abs(a[1][:,LAGS.index(160),:,len(KEYS):]-a[2][:,LAGS.index(160),:,len(KEYS):]).sum(-1).max(1)-np.abs(b[1][:,LAGS.index(160),:,len(KEYS):]-b[2][:,LAGS.index(160),:,len(KEYS):]).sum(-1).max(1))/2)
    return pd.DataFrame(r)
def run():
    ds=[];lags=[];pairs=[]
    for j in range(16):
        base=read_batch(R/f'block_{j:02d}','ends')
        for key in FAMILIES:
            a=base if key=='ends' else read_batch(R/f'block_{j:02d}',key)
            r,t=analyze(a,key)
            for k in (r,t):k.insert(0,'block',j)
            ds.append(r);lags.append(t)
            if key!='ends':
                u=per_pair(base,a)
                u.insert(0,'block',j);u.insert(1,'world',range(len(a)));u.insert(2,'replacement',key)
                pairs.append(u)
    v,lt,pr=[pd.concat(k,ignore_index=True) for k in (ds,lags,pairs)]
    v.to_csv(R/'diagnostics.csv',index=False)
    lt.to_csv(R/'lag.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    pr.to_csv(R/'pairs.csv',index=False)
    print(v.groupby('spectrum').median(numeric_only=True)[['peak','area_f','area_logodds','peak_tv160','width50','max_tv1200','tv1200_best','at_x_peak_kg']].round(5).to_string())
    print(v.groupby('spectrum').mean(numeric_only=True)[['any_split','any_split_per_kg','split_fraction','peak_split','boundary_peak','boundary_gradient','relative']].round(4).to_string())
    print(pr.groupby('replacement')[['share_end_greater','share_loglarger_by02','some_clean','clean_win','matched','log_larger_at_own_peak']].mean().round(4).to_string())
    reports=[]
    for style in FAMILIES:
        y=v[v.spectrum==style].set_index(['block','world'])
        original=v[v.spectrum=='ends'].set_index(['block','world'])
        for label,fn in [('all',np.ones(len(y),bool)),('interior',(~y.boundary_peak)&(~original.boundary_peak)&(y.edges<=.15)&(original.edges<=.15)),('settled',(y.tv1200_best<.005)&(original.tv1200_best<.005))]:
            t=y[fn];w=original[fn]
            if not len(t):continue
            result=dict(spectrum=style,group=label,n=len(t))
            for k in ['peak','area_f','area_logodds','peak_mean_ratio','peak_abs_mean_kg','peak_tv160','best_interior','at_clip','mean_0','mean_160','retention_same','peak_at_immediate']:
                result[k+'_smaller']=(t[k]<w[k]).mean()
                result[k+'_median']=t[k].median()
                result[k+'_pair_ratio']=np.median(w[k]/t[k])
            reports.append(result)
    pd.DataFrame(reports).to_csv(R/'sensitivity.csv',index=False)
    by=pd.read_csv(R/'by_spectrum.csv')
    sc=pd.read_csv(R/'scores.csv')
    components=[]
    for k in ('log','arithmetic','partial'):
        for m in ['gap','ratio','retention_wins','average_wins','instant_wins']:
            a=sc[k+'_'+m]
            if m=='gap':a=a>0
            if m=='ratio':continue
            blocks=a.groupby(sc.block).mean().values
            components.append(dict(metric=k+'_'+m,mean=a.mean(),std_block=blocks.std(ddof=1),se_block=blocks.std(ddof=1)/4,low_block=blocks.min(),high_block=blocks.max()))
    z=sc[sc.eligible]
    for k in ['gradient','immediate','gain','constant']:
        blocks=z.groupby('block')[k].mean().values
        components.append(dict(metric=k,mean=z[k].mean(),std_block=blocks.std(ddof=1),se_block=blocks.std(ddof=1)/4,low_block=blocks.min(),high_block=blocks.max()))
    pd.DataFrame(components).to_csv(R/'dispersion.csv',index=False)
    print(by.groupby('spectrum')[['yield_gradient','yield_fraction','yield_spread','yield_immediate','yield_constant']].mean().round(3))
if __name__=='__main__':run()
