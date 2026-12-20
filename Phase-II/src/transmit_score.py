"""BN outputs. Use all simulated populations as units, including lost ones.
Conditioned outcomes are always named and reported separately.
"""
from transmit_panel import *
from world_score import *
from scipy.stats import binomtest
BINS=['founder','expansion','middle','late','all']
GENES=AG+['absolute_log_length','absolute_log_area']
def components(x):
    a=x['transmission'];age=x['duration'].astype(float)
    net=a.sum(2)
    err=max(np.max(abs(a[...,:5].sum(-1)-a[...,5])),np.max(abs(x['endpoint']-x['initial']-net[...,5])))
    assert err<1.e-10
    assert np.all(np.isfinite(a))
    a=np.concatenate([a,net[:,:,None]],axis=2)
    age=np.concatenate([age,age.sum(2,keepdims=True)],axis=2)
    a=np.concatenate([a,a[:,:,:,3:4]+a[:,:,:,0:1]/3.,a[:,:,:,4:5]+2.*a[:,:,:,0:1]/3.],axis=3)
    return a,age,err
def overview(x,y,a,age):
    m,n,b,g,t=a.shape
    fr=[]
    ids=np.indices((m,b,g,t))
    info=dict(cell=ids[0].ravel(),bin0=np.array(BINS)[ids[1].ravel()],gene=np.array(GENES)[ids[2].ravel()],effect=np.array(TXNAMES)[ids[3].ravel()])
    for grp,q in [('last',np.ones((m,n),bool)),('survivor',y['F_persist']>0.)]:
        for scale,v in [('cumulative',a),('per_recruitment',safe(a,age[...,None,None]))]:
            apply=q[:,:,None,None,None]&np.isfinite(v)
            num=apply.sum(1)
            mu=safe(np.where(apply,v,0.).sum(1),num)
            se=np.sqrt(safe(np.where(apply,(v-mu[:,None])**2,0.).sum(1),num*(num-1)))
            fr.append(pd.DataFrame(info|dict(group=grp,scale=scale,n=num.ravel(),mean=mu.ravel(),mcse=se.ravel())))
    return pd.concat(fr,ignore_index=True)
def pairs():
    index={(s['block'],s['herb'],s['market'],s['policy']):i for i,s in enumerate(layout())}
    for j,(f,r) in enumerate(product(FOOD,INFO)):
        base=dict(block=j,food=f,regime=r)
        for active in (True,False):
            def k(h,m=active,policy='correct'):return index[(j,h,m,policy)]
            row=base|dict(market=active)
            z,s,o,t=map(k,['fixed','size','other','full'])
            for tag,indices,weights in [('total_prey',[t,z],[1,-1]),('size_ordered',[s,z,t,o],[.5,-.5,.5,-.5]),
                  ('remaining_ordered',[o,z,t,s],[.5,-.5,.5,-.5]),('prey_interaction',[t,z,s,o],[1,1,-1,-1]),
                  ('size_alone',[s,z],[1,-1]),('remaining_alone',[o,z],[1,-1])]:
                yield row|dict(herb='contrast',label=tag),indices,weights
            if active:
                for h in ['fixed','size','other','full']:
                    yield row|dict(herb=h,label='access'),[k(h),k(h,False)],[1,-1]
                for h in ['fixed','full']:
                    for test in sorted(rules().keys()-{'correct'}):
                        if (j,h,True,test) not in index:continue
                        yield row|dict(herb=h,label='correct_minus_'+test),[k(h),k(h,True,test)],[1,-1]
        yield base|dict(herb='contrast',market='both',label='market_prey'),[k('full',True),k('fixed',True),k('full',False),k('fixed',False)],[1,-1,-1,1]
def summarise(q):
    n=np.isfinite(q).sum(0)
    mu=safe(np.nansum(q,0),n)
    se=np.sqrt(safe(np.nansum((q-mu)**2,0),n*(n-1)))
    return n,mu,se
def contrasts(x,y,a,age):
    wanted='F_persist R_persist S_persist B_persist E_all_guilds E_arm E_mind E_held F_alive_steps F_occupied F_end F_late_rate F_early_rate gain_acc F_matching F_kill F_abandon F_per24 F_use F_scavenging F_large_route F_surplus F_success F_kg_body joint_absolute_arm joint_absolute_area F_L F_A F_matching F_area F_neural F_kg_body F_carrion R_kg_body S_kg_body B_kg_body assortment F_arm F_flex F_arc F_grip F_learn F_retain F_social F_detour F_head F_hind F_neck F_crown F_girth F_prefer F_persist_policy'.split()
    wanted=list(dict.fromkeys(wanted))
    sig=np.stack([y[k] for k in wanted],axis=2)
    f0=[];f1=[];f2=[]
    grid=np.indices(a.shape[2:])
    flat=dict(bin0=np.array(BINS)[grid[0].ravel()],gene=np.array(GENES)[grid[1].ravel()],effect=np.array(TXNAMES)[grid[2].ravel()])
    for row,index,wt in pairs():
        wt=np.array(wt)
        assert sum(wt)==0
        mask=y['F_persist'][index].all(0)
        row.update(indices=' '.join(map(str,index)),weights=' '.join(map(str,wt)))
        u=sig[index]
        # Use only joint finite responses when computing matched differences.
        delta=(u*wt[:,None,None]).sum(0)
        count,mu,se=summarise(delta)
        nn,mm,ss=summarise(delta[mask])
        marg=(safe(np.nansum(u,axis=1),np.isfinite(u).sum(1))*wt[:,None]).sum(0)
        f0.append(pd.DataFrame(row|dict(variable=wanted,n=count,delta=mu,mcse=se,unmatched=marg,alive=nn,among_alive=mm,se_alive=ss)))
        if len(index)==2:
            d=delta[:,0];win=int(np.sum(d>0));lost=int(np.sum(d<0))
            f2.append(row|dict(win=win,lost=lost,both=int(mask.sum()),neither=int((~mask&(d==0)).sum()),exact=binomtest(win,win+lost).pvalue if win+lost>0 else 1.))
        cumulative=(a[index]*wt[:,None,None,None,None]).sum(0)
        count,mu,se=summarise(cumulative)
        nn,mm,ss=summarise(cumulative[mask])
        f1.append(pd.DataFrame(flat|row|dict(n=count.ravel(),delta=mu.ravel(),mcse=se.ravel(),alive=nn.ravel(),among_alive=mm.ravel(),se_alive=ss.ravel())))
    return pd.concat(f0,ignore_index=True),pd.concat(f1,ignore_index=True),pd.DataFrame(f2)
def report():
    x,y=pack(BN,True,('duration','transmission','initial','endpoint'))
    d=emit(BN,x,y)
    a,age,err=components(x)
    control=d.index[d.policy=='drift']
    check=abs(a[control,:,:,:,TXNAMES.index('selection')]).max()
    # The neutral draw uses a 32 bit discrete uniform and can differ by up to one word per slot.
    assert check<2.e-5
    q=overview(x,y,a,age)
    writegzip(q,BN/'effects.csv.gz')
    z,tx,p=contrasts(x,y,a,age)
    z.to_csv(BN/'differences.csv',index=False)
    p.to_csv(BN/'paired_survival.csv',index=False)
    writegzip(tx,BN/'effects_paired.csv.gz')
    errpath=[get(f)['path_check'] for f in BN.glob('p*.json') if f.stem[1:].isdigit()]
    checks=dict(steps=int(age[:,:,-1].sum()),residue=err,drift_error=check,path_max=pd.DataFrame(errpath).max().to_dict())
    put(BN/'checks.json',checks)
    print(x['metrics'],checks)
    print(d.query("food=='thin' & regime=='stable' & market==True")[['herb','policy','F_persist','F_learn','F_retain','E_arm','F_L','F_scavenging']].round(4).to_string(index=False))
    print(tx.query("food=='thin' & regime=='stable' & market==True & bin0=='all' & gene=='learn' & effect=='selection'")[['herb','label','delta','mcse','alive','among_alive']].round(4).to_string(index=False))
if __name__=='__main__':report()
