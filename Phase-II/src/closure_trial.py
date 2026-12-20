"""Test R. Write prospective patch-area predictions for Q, then score separately."""
from closure import *
from area import R as AREA
ROOT_R=59810637
VARIANTS={'variance':('dynamic','drift'),'fixed':('fixed','drift'),'mean_only':('dynamic','counts'),'instant':('instant','drift'),
          'path':('dynamic','none'),'constant':('fixed','none'),'equilibrium':('instant','none')}
def arms(j):
    for mode,a,arr in design_q('full' if j<2 else 'mini'):
        for b in arr:yield mode,a,b
def entry(j,arm,version,mode,a,b,c,size):
    m,k,p,start=prepare(c,mode,a,b)
    t0=c.pre;h0=c.pre+c.duration
    t=[0,t0,h0,h0+20,h0+60,h0+160,len(k)]
    model,noise=VARIANTS[version]
    if noise=='none':size=1
    s=make_seed(ROOT_R,j,arm,list(VARIANTS).index(version))
    seeds=np.random.SeedSequence(s).generate_state(size,dtype=np.uint64)
    y,z,d=moment_path(m,k,p,t,start,initial_scale=c.scale,model=model,noise=noise,seeds=seeds)
    return y,d
def work(spec):
    j,arm,version,mode,a,b,c,size=spec
    s=R/f'run_{j:03d}_{arm:02d}_{version}'
    meta=s.with_suffix('.json');f=s.with_suffix('.npz')
    if f.exists() and meta.exists() and get(meta)['sha']==sha(f):return
    t=time.perf_counter()
    y,diag=entry(*spec)
    with f.with_suffix('.tmp').open('wb') as h:np.savez_compressed(h,v=y,d=diag)
    f.with_suffix('.tmp').replace(f)
    put(meta,dict(sha=sha(f),case=j,arm=arm,model=version,size=len(y),done=utc(),seconds=time.perf_counter()-t))
def plan_R():
    for j,(_,c,*_) in enumerate(atlas()):
        for arm,(mode,a,b) in enumerate(arms(j)):
            for k in VARIANTS:yield j,arm,k,mode,a,b,c,512 if j<4 else 256
def predict():
    R.mkdir(exist_ok=True,parents=True);core(has_simd());addon(has_simd());lib(has_simd())
    tasks=list(plan_R())
    put(R/'plan.json',dict(seed=ROOT_R,versions=VARIANTS,columns=MOMENTS,diagnostics=['loss','steps','mate_loss'],area_plan='src/area.py',dimensions=[list(a) for a in arms(0)],cases=len(tasks)))
    t=time.perf_counter()
    with ProcessPoolExecutor(int(os.environ.get('APEX_JOBS',2))) as pool:
        for i,_ in enumerate(pool.map(work,tasks)):
            if i%14==0 or i+1==len(tasks):print(i+1,len(tasks),round(time.perf_counter()-t,2),flush=True)
    put(R/'clock.json',dict(done=utc(),wall=time.perf_counter()-t))
def condensed():
    rows=[]
    for j,arm,version,mode,a,b,c,size in plan_R():
        stem=R/f'run_{j:03d}_{arm:02d}_{version}';meta=get(stem.with_suffix('.json'));f=stem.with_suffix('.npz')
        assert sha(f)==meta['sha']
        u=np.load(f);d=u['d'];y=u['v']
        v=dict(case=j,name=f'{mode}_{a}_{b}_normal',version=version,n=len(y),work=d[:,1].sum(),alive=(y[:,-1,0]>0.).mean(),
            edge=np.sum(y[:,-1,12])/np.sum(y[:,-1,13]),active=int((y[:,2,0]>0.).sum()),density=y[:,2,0].mean()/(a*c.scale))
        for field in ['x','h','z','gx','gh','gz']:
            q=y[:,2,MOMENTS.index(field)]
            v[field]=np.nanmean(q) if np.isfinite(q).any() else np.nan
        for t,col in enumerate(['pre','sw','20','60','160','end'],1):v['n_'+col]=y[:,t,0].mean()
        rows.append(v)
    df=pd.DataFrame(rows)
    df.to_csv(R/'forecasts.csv',index=False)
    put(R/'forecasts.sha.json',dict(sha=sha(R/'forecasts.csv'),saved=utc()))
    print(df.query("case==0 and version=='variance'")[['name','n_sw','x','gx','alive']].round(5).to_string(index=False))
def assess():
    p=pd.read_csv(AREA/'summary.csv')
    f=pd.read_csv(R/'forecasts.csv')
    assert sha(R/'forecasts.csv')==get(R/'forecasts.sha.json')['sha']
    d=f.merge(p,on=['case','name'],validate='many_to_one')
    assert len(f)==len(d)
    x=d[d['case']>=4].copy();s=[]
    x['ample']=x.switch_alive>=24
    x['ex']=abs(x.x-x.mean_log)
    x['es']=abs(x.alive-x.survival)
    x['ev']=abs(x.gx-x.var_x)
    x['brier']=x.alive**2*(1-x.survival)+(1.-x.alive)**2*x.survival
    x['rmse']=(x.alive-x.survival)**2
    x.to_csv(R/'agreement.csv',index=False)
    for version,g in x.groupby('version'):
        # Don't duplicate the same first history when only final scale is changed.
        b=g[g.ample&(g.early==g.late)]
        v=g.pivot(index='case',columns='name',values=['alive','survival'])
        def means(key):
            r=v[key]
            return r.chosen_1_2_normal-r.chosen_1_1_normal,r.chosen_1_2_normal-r.chosen_2_2_normal
        u=means('alive');w=means('survival')
        rec=dict(version=version,cells=len(g),common=len(b),forecast_x=int(b.x.notna().sum()),mae_x=b.ex.mean(),mae_gx=b.ev.mean(),mae=g.es.mean(),
            brier=g.brier.mean(),rmse=np.sqrt(g.rmse.mean()),largest=g.es.max(),avg_pred=g.alive.mean(),avg_actual=g.survival.mean(),
            rank=g.alive.corr(g.survival,method='spearman'),mae_se_blocks=g.es.groupby((g['case']-4)//4).mean().sem())
        for i,name in enumerate(['late_gain','early_cost']):
            mask=abs(w[i])>=.10
            rec.update({name+'_pred':u[i].mean(),name+'_target':w[i].mean(),name+'_mae':abs(u[i]-w[i]).mean(),
                name+'_count':int(mask.sum()),name+'_sign':(np.sign(u[i][mask])==np.sign(w[i][mask])).mean()})
        s.append(rec)
    out=pd.DataFrame(s).set_index('version');out.to_csv(R/'accuracy.csv')
    a=out.loc['path'];b=out.loc['variance']
    decisions=dict(R1=bool(a.mae_x<.15 and a.mae_x<.75*out.loc['constant','mae_x']),
      R2=bool(b.mae<.15 and b.mae<out.loc['fixed','mae']-.03),
      R3=bool(abs(b.late_gain_pred-b.late_gain_target)<.05 and abs(b.early_cost_pred-b.early_cost_target)<.05 and
       min(b.late_gain_count,b.early_cost_count)>=6 and min(b.late_gain_sign,b.early_cost_sign)>=.70))
    put(R/'decisions.json',decisions)
    print(out[['mae_x','mae','brier','rank','late_gain_pred','early_cost_pred','late_gain_sign','early_cost_sign']].round(4).to_string());print(decisions)
if __name__=='__main__':
    if 'score' in sys.argv:assess()
    else:predict();condensed()
