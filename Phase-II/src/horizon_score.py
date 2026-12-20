"""AH. Whole-bin statistics, terminal distributions, persistence and hidden walls.
Time points are observations of each patch, never independent histories.
"""
from horizon import *
from scipy.stats import t as student
from io_apex import dump
from collections import defaultdict
TIMES=[1,10,100,1000,4480]
BANDS=[(0,1,'first_bin'),(0,12,'first12'),(60,72,'middle12'),(120,132,'last12'),(0,132,'whole')]
SPOT=['4480','first_bin','first12','middle12','last12','whole','end']
def mean(x):return np.mean(x) if len(x) else np.nan
def se(x):return np.std(x,ddof=1)/np.sqrt(len(x)) if len(x)>1 else np.nan
def physical(x,h,z):
    return dict(leg=z+(1/3+BASELINE.distal)*x,head=h+x/3,prop=z+BASELINE.distal*x)
def first(T,b):
    j=T[:,TOTAL.index(b)]
    return int(j[j>0].min()) if j.max()>0 else -1
def get_data(i,r,partial=False):
    c=cases()[i]
    f,m=name(i,r)
    through,d=check(i,r,f,m)
    if not partial and through!=TILES:raise RuntimeError((i,r,through,'incomplete'))
    with np.load(f) as h:
        T=h['totals'].copy();A=h['history'].copy();b=h['block'].copy()
        heads=h['head'].copy()
        if through==TILES and len(h['bodies']):np.testing.assert_allclose(h['bodies'].mean(0),A[-1,-1,1:4],atol=2.e-14)
    assert int(T[:,1].sum())==int(T[:,13].sum())
    assert int(b[:,1].sum())==60+int(T[:,1].sum())-int(b[through-1,5])
    if through==TILES:
        assert int(b[:,0].sum())==int(T[:,0].sum())+int(b[-1,5]==0)
        np.testing.assert_array_equal(A[:,:,-1].shape,(TILES,8))
        assert np.all(np.diff((A[:,:,0]>0).ravel().astype(int))<=0)
        np.testing.assert_array_equal(A[:,-1,0],b[:,5])
        assert np.array_equal(A[:,:,0]>0,np.isfinite(A[:,:,1]))
    return T,A,b,heads,d
def index_info(i,c,r):
    return dict(case=i,stream=key(c),replicate=r,**c.label())
def aggregate(u):
    s=u.sum(0)
    if s[0]==0:
        return dict(active=0,N=np.nan,x=np.nan,h=np.nan,z=np.nan,kg=np.nan,edge=np.nan,
            late_positive=np.nan,leg_positive=np.nan,head_positive=np.nan,temporal_sd=np.nan)
    return dict(active=s[0],N=s[1]/s[0],x=s[2]/s[0],h=s[3]/s[0],z=s[4]/s[0],kg=M0*s[5]/s[0],
        edge=s[9]/s[0],late_positive=s[6]/s[0],leg_positive=s[7]/s[0],head_positive=s[8]/s[0],
        temporal_sd=np.sqrt(max(0.,s[10]/s[0]-(s[2]/s[0])**2)))
def snapshot(y):
    return dict(active=int(y[0]>0),N=y[0],x=y[1],h=y[2],z=y[3],kg=M0*y[5],edge=y[13],
        late_positive=np.nan,leg_positive=np.nan,head_positive=np.nan,temporal_sd=np.nan)
def one(i,r,c):
    T,A,b,heads,d=get_data(i,r)
    tag=index_info(i,c,r)
    status=[]
    late=A[-1,-1]
    spent=int(b[:,0].sum())
    loss=int(b[:,2].max()) if (b[:,2]>0).any() else -1
    sterile=int(b[:,3].max()) if (b[:,3]>0).any() else -1
    if loss>=0:assert loss==spent
    n=c.length()
    for t,y in zip(TIMES,heads):
        status.append((str(t),y[0]>0,snapshot(y)))
    for j,k,s in BANDS:status.append((s,b[k-1,5]>0,aggregate(T[j:k])))
    status.append(('end',late[0]>0,snapshot(late)))
    rows=[]
    for s,ok,v in status:
        if not ok:
            # Conditional observations of a period require occupancy at its end.
            for m in list(v):
                if m!='active':v[m]=np.nan
        rows.append(dict(**tag,when=s,present=int(ok),**v,**physical(v['x'],v['h'],v['z'])))
    born=int(T[:,13].sum())
    alive=T[:,0]>0
    z=dict(**tag,total=TILES*n,updates=spent,work=int(b[:,1].sum()),loss=loss,sterile=sterile,end_N=int(b[-1,-1]),
        min_N=int(b[b[:,0]>0,4].min()),births=born,projected=int(T[:,14:17].sum())*int(c.project),
        **{k:first(T,k) for k in TOTAL[20:]},**{k:int(T[:,j].sum()) for j,k in enumerate(TOTAL[14:20],14)},
        min_mean_x=float(T[alive,11].min()) if alive.any() else np.nan,max_mean_x=float(T[alive,12].max()) if alive.any() else np.nan,
        mean_edge=T[:,9].sum()/max(T[:,0].sum(),1.),rate_beyond=T[:,14:17].sum()/max(born,1.),
        rate_mirror=T[:,17:20].sum()/max(born,1.),wall_seconds=d['elapsed'])
    curves=[]
    for j in range(TILES):curves.append(dict(case=i,replicate=r,bin=j+1,present=int(b[j,5]>0),**aggregate(T[j:j+1]),
                end_N=b[j,5],end_x=A[j,-1,1],end_h=A[j,-1,2],end_z=A[j,-1,3]))
    return z,rows,curves,heads[0]
def case_stats(x,d):
    groups=[]
    for (i,t),block in x.groupby(['case','when'],sort=True):
        c=cases()[int(i)]
        u=block[block.present==1]
        data=dict(case=i,stream=key(c),**c.label(),when=t,survive=len(u),larger=int((u.x>0).sum()),
             avg_N=block.N.fillna(0).mean(),geo=M0*np.exp(u.x.mean()),se_x=se(u.x),se_kg=se(u.kg),
             late_edge_warning=int((u.edge>.05).sum()))
        for name0 in ['x','h','z','kg','leg','head','prop','edge','temporal_sd','late_positive','head_positive','leg_positive']:
            data[name0]=u[name0].mean()
        for m in ['x','kg']:
            for a in [5,25,50,75,95]:data[m+str(a)]=u[m].quantile(a/100.)
        groups.append(data)
    f=pd.DataFrame(groups)
    f.to_csv(DEST/'summary.csv',index=False)
    basis=d.groupby('case').agg(n=('replicate','size'),loss=('loss',lambda y:(y>0).sum()),mate_loss=('sterile',lambda y:(y>0).sum()),
         affected=('first_A',lambda y:(y>0).sum()),first_active=('first_A',lambda y:y[y>0].min()),mean_hidden=('rate_beyond','mean'),max_hidden=('rate_beyond','max'),
         mean_reflected=('rate_mirror','mean'),any_edge=('first_edge',lambda y:(y>0).sum()),mean_edge=('mean_edge','mean'),
         half=('first_small',lambda y:(y>0).sum()),double=('first_large',lambda y:(y>0).sum()),
         min_N=('min_N','min'),births=('births','sum'),epochs=('updates','sum'),work=('work','sum'))
    basis.to_csv(DEST/'boundaries.csv')
    return f,basis
def paired(x,y,c1,c2,t):
    k=['replicate','x','kg','present','edge']
    a=x[(x.case==c1)&(x.when==t)][k].set_index('replicate')
    b=x[(x.case==c2)&(x.when==t)][k].set_index('replicate')
    u=a.join(b,how='inner',lsuffix='_a',rsuffix='_b')
    dual=u[(u.present_a>0)&(u.present_b>0)]
    gap=dual.x_b-dual.x_a
    means=mean(gap);std=se(gap)
    hw=student.ppf(.975,len(gap)-1)*std if len(gap)>1 else np.nan
    ax=u.x_a.mean();bx=u.x_b.mean()
    return dict(when=t,a=c1,b=c2,n=len(u),survive_a=int(u.present_a.sum()),survive_b=int(u.present_b.sum()),joint=len(dual),
        x_a=ax,x_b=bx,kg_a=u.kg_a.mean(),kg_b=u.kg_b.mean(),edge_a=u.edge_a.mean(),edge_b=u.edge_b.mean(),
        gap=bx-ax,paired=means,se=std,lo=means-hw,hi=means+hw,positive=(gap>0.).sum(),negative=(gap<0.).sum(),
        paired_opposed=int(((dual.x_a<0.)&(dual.x_b>0.)).sum()),sign_changes=int((dual.x_a*dual.x_b<0.).sum()),
        large_change=int((abs(gap)>.03).sum()),opposed=int(ax<0.<bx),retained=int(min(u.present_a.mean(),u.present_b.mean())>=.9))
def pairs(x,d):
    plan=cases()
    groups=[]
    def add(label,a,b):
        c=plan[a]
        for t in SPOT:
            z=paired(x,d,a,b,t)
            test=(.03 if label=='stage' else .06)
            groups.append(dict(test=label,interval=c.interval,history=c.profile,target=plan[b].profile,law=c.name,f=c.f,
                      forecast=int(label in ('stage','local') and z['opposed'] and z['retained'] and z['gap']>test),**z))
    for i,c in enumerate(plan):
        if c.project:
            add('project',key(c),i)
            for r in range(c.n):
                m=d[(d.case==key(c))&(d.replicate==r)].iloc[0]
                q=d[(d.case==i)&(d.replicate==r)].iloc[0]
                assert q.first_A==m.first_A
                if m.first_A<0:
                    a=x[(x.case==key(c))&(x.replicate==r)]
                    b=x[(x.case==i)&(x.replicate==r)]
                    np.testing.assert_array_equal(a[['x','kg','h','z','N']].values,b[['x','kg','h','z','N']].values)
            continue
        if c.name in ['local_down','stage_down']:
            b=replace(c,name=c.name.replace('down','up'))
            if b in plan:add(c.name.split('_')[0],i,plan.index(b))
        if c.profile.endswith('_order'):
            for other in ['reverse','inside']:
                b=replace(c,profile=c.profile.replace('order',other))
                if b in plan:add(other,i,plan.index(b))
    t=pd.DataFrame(groups);t.to_csv(DEST/'contrasts.csv',index=False)
    return t
def curve_table(raw):
    raw.to_csv(DEST/'curves.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    rows=[]
    for i,c in enumerate(cases()):
        block=raw[raw.case==i]
        x=c.prep()/BASELINE.stock
        pos=x@np.linspace(0,1,11)
        for j,u in block.groupby('bin'):
            q=u[u.present>0]
            rows.append(dict(case=i,bin=j,position=pos[j-1],step=j*c.length(),alive=len(q),edge=q.edge.mean(),
                x=q.x.mean(),h=q.h.mean(),z=q.z.mean(),kg=q.kg.mean(),kg05=q.kg.quantile(.05),kg95=q.kg.quantile(.95),
                end_N=u.end_N.mean(),end_x=q.end_x.mean(),end_h=q.end_h.mean(),end_z=q.end_z.mean(),N=q.N.mean(),
                n_larger=(q.x>0.).sum(),larger_time=q.late_positive.mean(),sd_time=q.temporal_sd.mean()))
    pd.DataFrame(rows).to_csv(DEST/'time_series.csv',index=False)
def score():
    indexes=[];details=[];raw=[];starts={}
    for i,c in enumerate(cases()):
        for r in range(c.n):
            z,m,t,u=one(i,r,c)
            key0=(c.f,r,c.rate)
            if key0 not in starts:starts[key0]=u
            np.testing.assert_allclose(u[:14],starts[key0][:14],rtol=0.,atol=1.e-14)
            indexes.append(z);details.extend(m);raw.extend(t)
        print(i,len(indexes),flush=True)
    d=pd.DataFrame(indexes);x=pd.DataFrame(details)
    d.to_csv(DEST/'runs.csv',index=False);x.to_csv(DEST/'states.csv',index=False)
    f,y=case_stats(x,d)
    q=pairs(x,d)
    curve_table(pd.DataFrame(raw))
    test=q[q.when.eq('last12')&q.history.eq('fixed')&q.test.isin(['stage','local'])]
    control=q[q.when.eq('last12')&q.test.eq('project')]
    common=q[q.when.eq('end')&q.test.eq('inside')&q.law.eq('nominal')]
    result=dict(branches=len(d),starts=asplan()['founding_draws'],complete=int((d.end_N>0).sum()),
          active_replacements=int(d.updates.sum()),body_evaluations=int(d.work.sum()),born=int(d.births.sum()),
          projected_coordinates=int(d.projected.sum()),unprojected_crossings=int((d[d.project==0].first_A>0).sum()),
          local=int(test[test.test=='local'].forecast.sum()),hidden=int(test[test.test=='stage'].forecast.sum()),
          interior_end_gt_10=int((abs(common.gap)>np.log(1.1)).sum()),control_count=len(control),control_shift_gt03=int((abs(control.gap)>.03).sum()),
          control_flip=int((control.x_a*control.x_b<0.).sum()))
    put(DEST/'decisions.json',result)
    print(test[['test','interval','x_a','x_b','kg_a','kg_b','gap','se','opposed','forecast']].round(5).to_string(index=False))
    print(result)
if __name__=='__main__':score()
