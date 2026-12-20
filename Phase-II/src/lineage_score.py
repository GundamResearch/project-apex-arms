"""T. Transfer results and matched conditional differences. Presence uses every start."""
from lineages import *
D=TROOT/'transfer'
def pair(x,l,r):
    valid=np.isfinite(x[:,l])&np.isfinite(x[:,r])
    values=x[valid,r]-x[valid,l]
    return dict(both=int(valid.sum()),conditional_gap=values.mean() if valid.any() else np.nan,
        se=values.std(ddof=1)/np.sqrt(len(values)) if len(values)>1 else np.nan,
        positive=int((values>0).sum()),negative=int((values<0).sum()),opposite=int(((x[:,r]>0.)&(x[:,l]<0.)).sum()))
def evaluate(cases,j):
    label,c,choices,n,batch=cases[j]
    a,b,aux=read_case(D,cases,j)
    arms=[];gaps=[]
    keys=[tag(choices,t) for t in range(len(choices))]
    if label.startswith('b'):
        group,idx,panel=label.split('_')
        block=int(group[1:]);world=int(idx)
    else:panel=label;block=world=-1
    context=dict(case=j,label=label,panel=panel,block=block,world=world,spectrum=c.style,f=c.f,spread=c.spread,n=n)
    for i,t in enumerate(c.times()):
        q=a[:,:,i]
        by_arm={}
        for r,key in enumerate(keys):
            code=choices[r];z=q[:,r]
            alive=z[:,0]>0.
            s=dict(**context,steps=t,arm=key,constraints=code.kind,side=code.side,blend=code.blend,grid=code.grid,**aux[r],
                survivors=int(alive.sum()),presence=alive.mean(),mean_count=z[:,0].mean(),work=int(b[:,r,0].sum()) if t==c.steps else 0,
                updates=int(b[:,r,1].sum()) if t==c.steps else 0)
            for k in ('x','h','z','a_x','a_h','a_z','sa_x','edge','edge_x','sd','R','large_stock','relative_kg'):
                vv=z[alive,MEAS.index(k)]
                s[k]=vv.mean() if len(vv) else np.nan
            x=z[alive,1]
            for prob in (10,50,90):s['q'+str(prob)]=np.percentile(x,prob) if len(x) else np.nan
            s['se_x']=x.std(ddof=1)/np.sqrt(len(x)) if len(x)>1 else np.nan
            s['kg_mean']=M0*s['relative_kg'];s['kg_geo']=M0*np.exp(s['x'])
            s['larger']=int((x>0).sum());s['smaller']=int((x<0).sum())
            s['male_and_female']=int(((z[:,MEAS.index('female')]>0)&(z[:,MEAS.index('female')]<z[:,0])).sum())
            arms.append(s)
            by_arm[key]=s
        for l,k in enumerate(keys):
            if k=='base' and 'repeat' in keys:r=l+1;kind='null'
            elif k.endswith('_down'):r=l+1;kind=choices[l].kind
            else:continue
            u=by_arm[keys[r]];d=by_arm[k]
            gap=(q[:,r,0]>0.).astype(float)-(q[:,l,0]>0.).astype(float)
            opposing=(u['x']>0. and d['x']<0.)
            gaps.append(dict(**context,steps=t,contrast=kind,g_down=d['gradient'],g_up=u['gradient'],x_down=d['x'],x_up=u['x'],
                kg_down=d['kg_mean'],kg_up=u['kg_mean'],down_alive=d['survivors'],up_alive=u['survivors'],gap=u['x']-d['x'],
                different_signs=int(opposing),opposed_present=int(opposing and min(u['presence'],d['presence'])>=.8),
                local_both=int(u['gradient']>0. and d['gradient']<0.),delta_presence=gap.mean(),se_presence=gap.std(ddof=1)/np.sqrt(n),
                **pair(q[:,:,1],l,r)))
    return arms,gaps
def assess():
    cases=list(plan())
    arms=[];gaps=[]
    for j in range(len(cases)):
        r,s=evaluate(cases,j)
        arms.extend(r);gaps.extend(s)
    a=pd.DataFrame(arms);v=pd.DataFrame(gaps)
    a.to_csv(D/'metrics.csv',index=False);v.to_csv(D/'paired.csv',index=False)
    g=v[(v.panel=='anchor')&(v.steps==4480)]
    z=g.set_index(['spectrum','contrast'])
    A=z.loc[('ends','label')]
    B=z.loc[('log','local')]
    q=v[(v.block>=0)&(v.steps==4480)].copy()
    q.to_csv(D/'worlds.csv',index=False)
    t=q.groupby(['spectrum','panel']).agg(n=('block','size'),local=('local_both','sum'),opposed=('different_signs','sum'),
        qualified=('opposed_present','sum'),mean=('gap','mean'),median=('gap','median'),minimum=('gap','min'),
        live_down=('down_alive','sum'),live_up=('up_alive','sum'))
    t.to_csv(D/'by_context.csv')
    x=t.xs('targeted',level=1);y=t.xs('fixed',level=1)
    delta=x.opposed/x.n-y.opposed/y.n
    d=dict(T1=bool(A.x_up>.05 and A.x_down<-.05 and min(A.up_alive,A.down_alive)>=.90*A.n and abs(z.loc[('ends','null'),'gap'])<.03),
      T2=bool(B.x_up>0>B.x_down and B.gap>.06 and min(B.up_alive,B.down_alive)>=.90*B.n),
      T3=bool(((x.opposed>=16)&(x.qualified>=12)).all()),T4=bool(delta.mean()>=.10),
      gain={k:float(a) for k,a in delta.items()},effective_starts=sum(n for _,_,_,n,_ in cases),branches=sum(n*len(k) for _,_,k,n,_ in cases),
      residual=float(a.V_error.max()),work=int(a.work.sum()),updates=int(a.updates.sum()))
    put(D/'decisions.json',d)
    print(g[['spectrum','contrast','x_down','x_up','kg_down','kg_up','gap','se','down_alive','up_alive','opposite']].round(4).to_string(index=False))
    print(t.round(3).to_string());print(d)
if __name__=='__main__':assess()
