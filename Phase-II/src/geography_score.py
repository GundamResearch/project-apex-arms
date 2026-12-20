from gateways import *
from world_score import pack,emit,writegzip,rowdiff
def hit_mask(r):
    q=pathway(r['rule'],r['force'])
    possible=prepare(initialize(r,0),64,1,KEYS)[3][:,0].astype(bool)
    states=[possible.copy()]
    for u in q:
        possible=(possible.astype(int)@(u>0))>0
        states.append(possible)
    m=np.array(states)
    t=m[:,6:].any(1)
    return m,int(np.argmax(t)) if t.any() else -1
def summarize():
    x,w=pack(BM,True,('range',))
    n=x['terminal'][:,:,6:,0].sum(2)
    pre=w['world_arrival_step_preterminal']
    t=np.where(pre>=0,pre,np.where(n>0,264,-1))
    assert np.array_equal(t>=0,w['F_east']>0)
    assert np.array_equal(n>0,w['F_east_last']>0)
    assert np.array_equal(w['world_opportunities_occupied']/264,w['F_east_steps'])
    assert np.array_equal((264-w['world_zero_steps'])/264,w['F_alive_steps'])
    w['settled_then_lost']=((t>=0)&(n==0)).astype(float)
    w['nowhere_east']=(t<0).astype(float)
    w['east_final_count']=n.astype(float)
    w['east_arrival']=np.where(t<0,np.nan,t)
    w['east_duration']=np.where(t<0,np.nan,w['world_opportunities_occupied'])
    w['east_survived']=np.where(t<0,np.nan,(n>0).astype(float))
    w['east_longest20']=(w['world_longest_east']>=20).astype(float)
    checks=[];track=[];lookup={}
    for i,r in enumerate(x['info'].to_dict('records')):
        m,k=hit_mask(r);first=t[i];last=x['terminal'][i,:,:,0]
        assert np.all((first<0)|((first>=k)&(k>=0))) and np.all((last==0)|m[-1])
        assert k!=0 or r['rule']=='wide_founder'
        y=x['range'][i]
        assert np.all((y[:,:,:,0]==0)|m[x['plan']['ticks']])
        checks.append(dict(first_possible=k,windows_open=int(any_cross(pathway(r['rule'],r['force'])).sum()),initial_asia=int(k==0),
          unseen=int((first<0).sum()),arrivals=int((first>=0).sum()),last_east=int((n[i]>0).sum()),final_only=int((first==264).sum()),
          surviving_west=int((last[:,:6].sum(1)>0).sum()),surviving_east_only=int(((last[:,:6].sum(1)==0)&(n[i]>0)).sum())))
        for j,label in enumerate(KEYS):
            active=np.sum(y[:,:,j,0]>0,axis=0)
            for l,step in enumerate(x['plan']['ticks']):
                v=y[:,l,j,0];u=v>0
                mass=np.mean(y[u,l,j,1]/v[u]) if u.any() else np.nan
                track.append(dict(cell=i,region=label,exposure=step,n=int(active[l]),mass=mass,migrants=y[:,l,j,2].sum(),
                     mean=v.mean(),rival=y[:,l,j,3].mean(),grazer=y[:,l,j,4].mean(),browser=y[:,l,j,5].mean()))
        lookup[(r['block'],r['force'],r['rule'])]=i
    d=pd.concat([emit(BM,x,w),pd.DataFrame(checks)],axis=1)
    d.to_csv(BM/'cells.csv',index=False)
    writegzip(pd.DataFrame(track),BM/'local.csv.gz')
    comparisons=[]
    for i,r in d.iterrows():
        for a,b,c in [('reference','historic','native'),('forcing','historic',r.rule),('routes',r.force,'native')]:
            if (r.block,b,c) not in lookup or i==lookup[(r.block,b,c)]:continue
            j=lookup[(r.block,b,c)]
            for k in ['F_persist','F_alive_steps','F_end','F_occupied','F_east','F_east_last','settled_then_lost','east_longest20',
                      'F_mass','F_head','F_kg_body','F_coverage','F_hot','F_cold','F_arm','F_flex','F_L','F_A','F_held','F_learn','F_retain','E_arm','E_mind',
                      'R_persist','S_persist','B_persist','R_kg_body','S_kg_body','B_kg_body','assortment','F_scavenging','F_approach']:
                comparisons.append(dict(contrast=a,cell=i,against=j,measure=k,**rowdiff(w[k][i],w[k][j],w['F_end'][i],w['F_end'][j])))
    writegzip(pd.DataFrame(comparisons),BM/'contrasts.csv.gz')
    print(x['metrics'])
    print(d[d.force=='historic'].groupby(['rule'])[['F_persist','F_east','F_east_last','F_kg_body','F_coverage','F_L','F_learn','F_retain']].mean().round(3).to_string())
if __name__=='__main__':summarize()
