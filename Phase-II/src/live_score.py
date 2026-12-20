"""CM2. Distinguish the policy contrast, food actually settled, and lineage survival."""
from live_repeat import *
from scipy.stats import t,binomtest,beta
from itertools import product
def est_cm(c,k,band=24,exact=False):
    z=np.asarray(c,dtype='d')
    assert z.ndim==1 and z.size>1 and np.isfinite(z).all()
    n=len(z);avg=z.mean();se=z.std(ddof=1)/np.sqrt(n)
    limit=t.isf(.025/band,n-1)*se
    d=int((z<0).sum());u=int((z>0).sum())
    test=upper=''
    if exact:
        assert np.isin(z,[-1.,0.,1.]).all()
        test=1. if not d+u else binomtest(u,u+d).pvalue
        upper=1. if d+u==n else float(beta.ppf(1.-.05/band,d+u+1,n-d-u))
    return dict(metric=k,mean=avg,se=se,lower=avg-limit,upper=avg+limit,positive=u,negative=d,tied=n-u-d,
        n=n,family=band,exact=test,discordance_upper=upper)
def ratios(energy):
    g=dict(zip(SUMMARY_CM,energy))
    d=lambda a,b:g[a]/g[b] if g[b] else None
    return dict(**g,pursue_given_seen=d('pursued','seen'),contact_given_pursue=d('contact','pursued'),
       kill_given_contact=d('kill','contact'),lateral_rate=d('lateral','seen'),side_matches=d('sided','lateral'),
       credited_per_hunter=d('fresh','hunters'),work_per_attack=d('terminal_work','pursued'),
       kinetic_share=d('terminal_work','work'),return_per_pursuit=d('fresh','pursued'),neural_per_life=d('neuro','hunters'))
def world_metrics(z):
    ends=z['terminal'].sum(1)
    active=ends>0
    f=z['energy'][:,3,0];h=z['energy'][:,3,1]
    hsafe=np.maximum(1.,f[:,0])
    prop=dict(persistence=active[:,0],rival_persistence=active[:,1],both=active[:,0]&active[:,1],
       grazer_alive=active[:,2],browser_alive=active[:,3],focal_count=ends[:,0],rival_count=ends[:,1],
       total_hunters=f[:,0],competitors=h[:,0],actual_chases=f[:,2],contacts=f[:,3],kills=f[:,4],fresh=f[:,17],need=f[:,18],
       competition_damage=z['claims'][:,0,13],protected=z['claims'][:,0,9],injury=f[:,16],
       kinetic=f[:,7],trials=z['claims'][:,0,1],capable=z['claims'][:,0,6],rival_chases=h[:,2],
       ratio=f[:,3]/np.maximum(1.,f[:,2]),offaxis=f[:,8]/np.maximum(1.,f[:,1]),
       contacts_life=f[:,3]/hsafe,price_life=f[:,19]/hsafe,intake_life=f[:,17]/hsafe,
       total_focal_arm=z['end'][:,3],total_learning=z['end'][:,19],total_preference=z['end'][:,21])
    for j,name in enumerate(GENE_NAMES):
        prop['selected_'+name]=z['contributions'][:,j,1]
    for j,g in enumerate(['grazer','browser']):
        for l,label in enumerate(['X','W','V','D','Dz','z']):
            prop[g+'_'+label]=z['evo'][:,2,j,l]
    return {k:np.asarray(v,dtype='d') for k,v in prop.items()}
def levels(y):
    f,s,u=y
    a,p,z=0,1,2
    return [('use_forward',f[a]-f[p],True),('costed_forward',f[a]-f[z],True),
      ('use_sides',s[a]-s[p],True),('costed_sides',s[a]-s[z],True),
      ('use_flexible',u[a]-u[p],True),('costed_flexible',u[a]-u[z],True),
      ('use_flex_vs_side',u[a]-u[p]-(s[a]-s[p]),False),('costed_flex_vs_side',u[a]-u[z]-(s[a]-s[z]),False),
      ('use_flex_vs_forward',u[a]-u[p]-(f[a]-f[p]),False),('costed_flex_vs_forward',u[a]-u[z]-(f[a]-f[z]),False),
      ('flex_vs_forward',u[a]-f[a],True),('forward_vs_side',f[a]-s[a],True)]
def collect(plan,n,folder,sig,cell):
    p=plan['cells'][cell]
    raw=[];notes=[]
    for off in range(0,n,plan['width']):
        z,m=record(plan,cell,off,sig)
        raw.append(z);notes.append(m)
    unique={'series_ch','history'}
    table={k:np.concatenate([x[k] for x in raw]) for k in z if k not in unique}
    table.update(series_ch=np.mean([x['series_ch'] for x in raw],axis=0),
                 history=np.sum([x['history'] for x in raw],axis=0))
    assert table['energy'].shape==(n,4,2,len(SUMMARY_CM))
    np.testing.assert_allclose(table['history'][:,:40].sum(0),table['energy'][:,3].sum(0).ravel(),rtol=1.e-11,atol=1.e-6)
    return table,notes
def score_cm(plan=None,n=None,write=True):
    if plan is None:plan=design_cm()
    if n is None:n=plan['n']
    if write:assert plan['n']==n
    folder,sig=prepare(plan)
    tags=[];summ=[];channels=[];cycles=[];series=[];initial=None;data=[];allnotes=[];border=[];gene=[]
    for i,slot in enumerate(plan['cells']):
        h=slot['h'];phys=h['physical']
        z,m=collect(plan,n,folder,sig,i)
        allnotes.extend(m)
        if initial is None:initial=z['opening']
        else:np.testing.assert_array_equal(initial,z['opening'])
        tag=dict(cell=i,name=h['name'],lag=phys['action'],library=phys['mouth'],policy=slot['policy'],link=slot['link'])
        tags.append(tag);q=world_metrics(z);data.append(q)
        live=q['persistence']>0
        summ.append({**tag,'n':n,**{k:x.mean() for k,x in q.items()}})
        for j,label in enumerate(GENE_NAMES):
            def expr(t):
                return t.mean() if len(t)>0 else None
            gene.append(dict(**tag,feature=label,n=n,alive=int(live.sum()),initial=z['start'][:,j].mean(),
                born=expr(z['start'][live,j]),present=expr(z['end'][live,j]),
                **{k:z['contributions'][:,j,t].mean() for t,k in enumerate(TXNAMES)}))
        for k,l in np.argwhere(z['energy'][:,3,:,14]>0):
            border.append(dict(cell=i,key=int(k),guild=int(l),calls=int(z['energy'][k,3,l,14])))
        for j,g in enumerate(['focal','rival']):
            for w,label in enumerate(SLICES.keys()):
                channels.append(dict(**tag,guild=g,period=label,n=n,**ratios(z['energy'][:,w,j].sum(0))))
            for l,row in enumerate(z['history']):
                cycles.append(dict(**tag,guild=g,t=l,**dict(zip(SUMMARY_CM,row[20*j:20*(j+1)]/n))))
        for j,g in enumerate(['grazer','browser']):
            for l,row in enumerate(z['series_ch']):
                series.append(dict(**tag,guild=g,t=l,**dict(zip(ACCOUNT,row[j]))))
        if write:print('validated',plan['group'],i,n,live.sum(),flush=True)
    allc=[]
    if plan['group']=='thin':
        for delay,ix in [(.5,0),(.75,9)]:
            for k in data[0]:
                vals=np.stack([q[k] for q in data[ix:ix+9]]).reshape(3,3,n)
                for test,z,e in levels(vals):
                    v=est_cm(z,k,24 if k=='persistence' else 24*(len(data[0])-1),e and k=='persistence')
                    allc.append(dict(lag=delay,test=test,**v))
    vet=dict(design=sig,worlds=len(tags)*n,realizations=n,opportunities=int(sum(sum(a['breeders'][:2])*24 for a in allnotes)),
       paths=sum(a['paths'] for a in allnotes),unknown=sum(a['uncertain'] for a in allnotes),contacts=sum(a['contacts'] for a in allnotes),
       by_guild_world=len(border),max_transfer=max(a['market_error'] for a in allnotes),max_delivered=max(a['harvest_error'] for a in allnotes),
       max_residual=max(max(a['max_err']) for a in allnotes),max_price=max(max(a['checks'].values()) for a in allnotes),
       implementations=sorted(set(a['implementation'] for a in allnotes)))
    assert sum(q['calls'] for q in border)==vet['unknown']
    if write:
        for name,d in [('summary',summ),('genes',gene),('biology',channels),('series',cycles),('prey',series),
                        ('contrasts',allc),('primary',[v for v in allc if v['metric']=='persistence']),('uncertain',border)]:
            if d:dump(folder/(name+'.csv'),d)
        put(folder/'audit.json',vet)
    print(vet,flush=True)
    comp=pd.DataFrame(allc)
    if len(comp):print(comp[comp.metric=='persistence'][['lag','test','mean','lower','upper','positive','negative']].round(5).to_string(index=False))
    return pd.DataFrame(summ),comp,pd.DataFrame(channels),data
if __name__=='__main__':score_cm()