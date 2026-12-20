"""Summaries and audits for the patch-area test Q."""
from area import *
GROUP={'base':'chosen_1_1_normal','two':'chosen_1_2_normal','four':'chosen_1_4_normal','eight':'chosen_1_8_normal',
    'early':'chosen_2_2_normal','early_four':'chosen_4_4_normal','two_four':'chosen_2_4_normal',
    'matched':'matched_2_2_normal','matched_four':'matched_4_4_normal',
    'u':'random_1_1_normal','ul':'random_1_2_normal','ue':'random_2_2_normal',
    'pooled':'chosen_1_1_pooled','rounded':'chosen_1_1_round','both':'chosen_1_1_both'}
CONTRAST={'late_gain':('two','base'),'early_cost':('two','early'),'net':('early','base'),
 'late_four':('four','base'),'early_cost_four':('four','early_four'),'net_four':('early_four','base'),
 'late_eight':('eight','base'),'late_again':('two_four','early'),
 'pool_gain':('pooled','base'),'round_gain':('rounded','base'),'both_gain':('both','base'),
 'matched_gain':('matched','early'),'matched_cost':('two','matched'),
 'four_matched_gain':('matched_four','early_four'),'uniform_early_cost':('ul','ue'),'uniform_late':('ul','u')}
def process(x,y,z,c,params):
    rows=[];tr=[]
    for name,s in x.groupby('name',sort=False):
        ix=s.index.to_numpy()
        m=s.iloc[0]
        r=dict(**params,name=name,early=int(m.early),late=int(m.late),n=len(s),pre=int((s.N_pre>0).sum()),switch_alive=int((s.at_switch>0).sum()),
               N=s.at_switch.mean(),density=s.at_switch.mean()/(m.early*c.scale),mean_log=s.x.mean(),mean_kg=M0*np.nanmean(y[ix,0,MARKS.index('relative_kg')]) if s.at_switch.sum()>0 else np.nan,
               var_x=(s.sg_x**2).mean(),sd=s.sd_x.mean(),edge=s.edge.mean(),Z=s.Z.mean(),
               low_Z=int((s.Z<1).sum()),survived=int(s.survived.sum()),viable=int(s.viable.sum()),survival=s.survived.mean(),
               lost_at_start=int((s.loss==0).sum()),lost_60=int(((s.loss>0)&(s.loss<=60)).sum()),
               lost_160=int(((s.loss>0)&(s.loss<=160)).sum()),lost_late=int((s.loss>160).sum()),
               n_lost_via_sexes=int(((s.loss>0)&(s.stop<s.loss)).sum()),n_lost_no_birth=int(((s.loss>0)&(s.stop==s.loss)).sum()),
               exposure=c.duration,work=int(s.work.sum()),updates=int(s.updates.sum()))
        assert r['lost_at_start']+r['lost_160']+r['lost_late']+r['survived']==r['n']
        rows.append(r)
        for t,when in enumerate(times(c.duration,c.h)):
            w=y[ix,t]
            good=w[:,0]>0
            k=dict(**params,name=name,time=when,n=len(s),occupied=int(good.sum()),count=w[:,0].mean(),density=w[:,0].mean()/(m.late*c.scale))
            for item in ('x','relative_kg','edge','sa_x','a_x','h','z','R','large_stock'):
                k[item]=w[good,MARKS.index(item)].mean() if good.any() else np.nan
            tr.append(k)
    # Check the exact first-step equivalence whenever the area is increased after reversal.
    denom=x.pivot(index='rep',columns='name',values='births_first')
    for a,b,r in [('two','base',2),('four','base',4),('eight','base',8),('two_four','early',2),('ul','u',2),('rounded','base',1),('pooled','base',1)]:
        if GROUP[a] in denom:
            np.testing.assert_allclose(denom[GROUP[a]],denom[GROUP[b]]*r,rtol=2.e-12,atol=1.e-12)
    records=[]
    for field in ('survived','viable'):
        flag=x.pivot(index='rep',columns='name',values=field)
        for key,(a,b) in CONTRAST.items():
            if GROUP[a] not in flag or GROUP[b] not in flag:continue
            gap=flag[GROUP[a]]-flag[GROUP[b]]
            records.append(dict(**params,endpoint=field,contrast=key,**paired(gap)))
    return rows,tr,records
def summarize():
    plan=list(atlas())
    a=[];b=[];g=[]
    for j,(tag,c,n,batch,size) in enumerate(plan):
        params=dict(case=j,label=tag,spectrum=c.style)
        x,y,z=read_case(R,plan,j)
        t,d,u=process(x,y,z,c,params)
        a.extend(t);b.extend(d);g.extend(u)
    s=pd.DataFrame(a);t=pd.DataFrame(b);r=pd.DataFrame(g)
    s.to_csv(R/'summary.csv',index=False);t.to_csv(R/'time.csv',index=False);r.to_csv(R/'contrasts.csv',index=False)
    z=r.query('endpoint=="survived"').pivot(index='label',columns='contrast',values='mean')
    w=z[z.index.str.startswith('b')].dropna(axis=1)
    w.to_csv(R/'worlds.csv')
    v=z.loc['anchor']
    p=s.query('label=="anchor"').set_index('name')
    pair=(w.late_gain>.05)&(w.early_cost>.05)
    d=dict(Q1=bool(v.late_gain>.10 and v.early_cost>.15),
        Q2=bool(v.early_cost_four>.20 and p.loc[GROUP['early_four'],'density']>p.loc[GROUP['four'],'density'] and p.loc[GROUP['early_four'],'mean_log']<p.loc[GROUP['four'],'mean_log']),
        Q3=bool(v.round_gain>=.15 and v.round_gain>v.pool_gain),
        Q4=bool(w.late_gain.mean()>.025 and w.early_cost.mean()>.025 and pair.sum()>=6),joint=int(pair.sum()))
    blocks=w.index.str.slice(0,2)
    for k,a in w.items():
        d[k]=dict(mean=a.mean(),median=a.median(),p10=a.quantile(.10),p90=a.quantile(.90),positive=int((a>0).sum()),ties=int((a==0).sum()),negative=int((a<0).sum()),se_block=a.groupby(blocks).mean().sem())
    put(R/'decisions.json',d)
    print(p[['n','N','density','mean_kg','sd','Z','survived','survival','lost_60','n_lost_via_sexes']].round(3).to_string())
    print(z.loc[['anchor','half','smooth','partial']].round(4).to_string())
    print(d)
if __name__=='__main__':summarize()
