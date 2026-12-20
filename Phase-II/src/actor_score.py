"""BQ2. Process each matched block once. Outcomes are conditional one-step comparisons."""
from actor_panel import *
from world_score import writegzip
from scipy.stats import t
import itertools
HEAD=[('fit24','fit06'),('fit24','innate'),('fit24','fit24_off'),('high','low')]
EXTRA=[('resident','innate'),('resident','wrong'),('resident','learn_off'),('resident','silent'),
    ('silenthigh','silentlow'),('fit24','fit24_wrong'),('fit24','fit00'),('fit24_off','fit00'),
    ('fit24','fit12'),('fit48','fit24'),('fit75','fit24'),('fit06','innate'),('fit00','innate'),
    ('fit24','fit24_short'),('fit24','fit24_long'),('fit24','fit24_distant'),('fit24','fit24_social'),
    ('fit24','pick_small'),('fit24','pick_large')]+[('fit24_'+x,'fit06_'+x) for x in ['reference','free','alone','half']]+[('fit24_reference','base_off')]
CORE=HEAD[:3]+[HEAD[3],('fit24_reference','fit06_reference'),('fit24_reference','base_off')]
CHOSEN='copies gain memory fitness parent born_from_source fresh shared need kill matched earlybest latebest seen indirect pursue injury dental kg_body work neural partner_rate partner_kill partner_kg F_rate R_rate S_rate B_rate'.split()
SCALAR=[COL[k] for k in CHOSEN]
MARKERS='copies fitness fresh shared kill matched partner_kg F_rate'.split()
NTEST=22
def label(v):return v[0]+'__'+v[1]
def meanse(y):
    if y.shape[0]<2:raise ValueError('small cell')
    return y.mean(0),y.std(0,ddof=1)/np.sqrt(len(y))
def keypack(keys):
    return {(k,x):i for i,(k,x,a) in enumerate(keys)}
def evaluate(y,op,valid,description):
    row={}
    i,n=valid.sum(),len(valid)
    a,b=meanse(y[valid])
    noex=np.zeros(n)
    noex[valid]=y[valid,0]
    overall,se=meanse(noex)
    q=description|dict(contrast=op,n=int(i),denom=n,all_copies=overall,se_all_copies=se,
              positive=int((noex>0.).sum()),negative=int((noex<0.).sum()),mcse=b[0])
    for j,k in enumerate(CHOSEN):
        q[k]=a[j];q['se_'+k]=b[j]
    return q
def individual(y,keys,present,desc):
    rows=[]
    for j,(mask,who,definition) in enumerate(keys):
        a=y[:,j]
        mu,se=meanse(a[present])
        q=desc|dict(mask=mask,controller=who,n=int(present.sum()),denom=len(present))
        for k in LABELS:
            q[k]=mu[COL[k]];q['se_'+k]=se[COL[k]]
        rows.append(q)
    return rows
def all_tests(y,keys,present,desc):
    # raw and between-arm matched contrasts, including the mixed mass effect
    loc=keypack(keys)
    x=np.ascontiguousarray(y[:,:,SCALAR])
    vals=[]
    for u,v in HEAD+EXTRA:
        context={}
        op=label((u,v))
        for mask in range(4):
            if (mask,u) not in loc or (mask,v) not in loc:continue
            diff=x[:,loc[mask,u]]-x[:,loc[mask,v]]
            context[mask]=diff
            vals.append(evaluate(diff,op,present,desc|dict(setting=str(mask))))
        if len(context)==4:
            a,b,c,d=context.values()
            for key,eff in [
               ('mass',(a-b+c-d)*.5),('other',(a-c+b-d)*.5),('interaction',a-b-c+d),('all',a-d)]:
                vals.append(evaluate(eff,op,present,desc|dict(setting=key)))
            np.testing.assert_allclose(.5*(a-b+c-d)+.5*(a-c+b-d),a-d,atol=1.e-9,rtol=1.e-11)
    return vals
def shortlist(contrasts):
    y=contrasts
    chosen=(y['panel']=='primary')&(y.step==263)&(y.regime=='stable')
    terms=((y.setting=='0')&y.contrast.isin(list(map(label,HEAD))))|((y.setting=='mass')&y.prey&y.contrast.isin(list(map(label,HEAD[:3]))))
    d=y[chosen&terms].copy()
    assert len(d)==NTEST and np.all(d.n>1)
    crit=t.isf(.025/NTEST,d.n.to_numpy()-1)
    d['critical']=crit
    d['low']=d.copies-d.mcse*crit;d['high']=d.copies+d.mcse*crit
    return d[['cell','law','prey','setting','contrast','denom','n','copies','mcse','critical','low','high','all_copies','se_all_copies','positive','negative']]
def match_profiles(r,rows):
    comparisons=[]
    for j,h in enumerate(rows):
        a=(h['panel'],h['regime'],h['prey'],h['law'])
        comp=[('standard',('primary',h['regime'],h['prey'],h['law'])),
              ('law',(h['panel'],h['regime'],h['prey'],0)),
              ('prey',(h['panel'],h['regime'],False,h['law']))]
        for label0,compare in comp:
            if compare==a or compare not in r:continue
            i,y=r[a];k,z=r[compare]
            assert rows[i]['seed']==rows[k]['seed']
            nn=min(len(y),len(z))
            for q,step in enumerate(TIMES):
                f=y[:nn,q];b=z[:nn,q]
                mask=(f[:,0]>0)&(b[:,0]>0)
                for w,ab in enumerate(CORE):
                    v=f[:,1+w]-b[:,1+w]
                    s1,e=meanse(v[mask]);s2,h1=meanse(v)
                    comparisons.append(dict(cell=i,ref=k,step=step,operation=label0,contrast=label(ab),
                       denom=nn,here=f[:,0].sum(),there=b[:,0].sum(),both=mask.sum(),
                       mean=s1,mcse=e,unconditional=s2,se_all=h1))
    return comparisons
def scan():
    expected=plan();file=ACT/'plan.json'
    assert get(file)==json.loads(json.dumps(expected))
    ref=sha(file)
    diag=[]
    for j,group in itertools.groupby(traverse(),key=lambda item:item[0]):
        chunks=list(group)
        h=chunks[0][1]
        n=h['rep'];keys=conditions(h['panel']=='primary')
        arr=np.empty((n,len(TIMES),len(keys),len(LABELS)))
        end=np.empty((n,4),'i4');active=np.zeros(n,bool)
        for i,row,start,m,f in chunks:
            meta=get(f.with_suffix('.json'))
            assert meta['design']==ref and meta['sha']==sha(f) and meta['offset']==start and meta['cell']==j and meta['first']==h['seed']+start
            diag.append(meta)
            t0=slice(start,start+m)
            assert not active[t0].any()
            active[t0]=True
            with np.load(f) as z:
                arr[t0]=z['values']
                end[t0]=z['terminal'].sum(1)
        assert active.all() and np.isfinite(arr).all()
        assert np.all(arr[:,:,0:1,0]==arr[:,:,:,0])
        assert np.all(np.diff(np.c_[arr[:,:,0,0],(end[:,0]>0).astype(float)],axis=1)<=0.)
        yield j,h,arr,end,keys
    put(ACT/'size.json',dict(count=sum(d['n'] for d in diag),seconds=sum(d['gpu_s'] for d in diag),
        probes=sum(d['seat_events'] for d in diag),resident_steps=sum(d['n']*d['steps'] for d in diag),
        replays=sum(d['n']*d['settings']*len(TIMES) for d in diag),
        files=sum(d['file_bytes'] for d in diag),breeders=np.sum([d['breeders'] for d in diag],0).tolist(),
        probe_breeders=np.sum([d['probe_breeders'] for d in diag],0).tolist(),err=np.max([d['max_err'] for d in diag],0).tolist(),
        probe_err=np.max([d['probe_error'] for d in diag],0).tolist()))
def run():
    fits=[];records=[];paired={};census=[]
    for i,h,y,end,keys in scan():
        loc=keypack(keys)
        sample=[y[:,:,0,0]]
        for a,b in CORE:
            sample.append(y[:,:,loc[0,a],1]-y[:,:,loc[0,b],1])
        pk=(h['panel'],h['regime'],h['prey'],h['law'])
        paired[pk]=(i,np.stack(sample,axis=-1))
        for k,step in enumerate(TIMES):
            desc={j:h[j] for j in ('panel','law','regime','prey')}|dict(cell=i,step=step)
            u=y[:,k]
            present=u[:,0,0]>0.
            census.append(desc|dict(n=len(u),tested=int(present.sum()),persisted=int((end[:,0]>0).sum())))
            records.extend(all_tests(u,keys,present,desc))
            fits.extend(individual(u,keys,present,desc))
        if i%4==0:print(i,h['panel'],len(y),flush=True)
    p=pd.DataFrame(records)
    key=shortlist(p)
    key.to_csv(ACT/'primary.csv',index=False)
    pd.DataFrame(census).to_csv(ACT/'census.csv',index=False)
    pd.DataFrame(match_profiles(paired,regimes())).to_csv(ACT/'between.csv',index=False)
    writegzip(pd.DataFrame(fits),ACT/'controllers.csv.gz')
    writegzip(p,ACT/'contrasts.csv.gz')
    print(get(ACT/'size.json'))
    print(key.iloc[:,:12].round(6).to_string(index=False))
if __name__=='__main__':run()
