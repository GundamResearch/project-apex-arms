"""BO1. Estimate contrasts on the screen. Preserve selected ordering for BO2."""
from hand_test import *
from scipy.stats import t
from collections import defaultdict
from functools import reduce
def read_collection(d,anatomy=None):
    f=d/'design.json'
    info=get(f);num=len(info['configurations']);digest=sha(f)
    codes=[r['id'] for r in info['configurations']]
    if anatomy is None:anatomy=info['anatomy']
    status={};values={};rec=[]
    for name in anatomy:
        c=[]
        for fn in sorted(d.glob(name+'_*.npz')):
            q=get(fn.with_suffix('.json'))
            assert sha(fn)==q['sha'] and q['design']==digest and q['case']==name
            c.extend(q['cells']);rec.append(q)
            with np.load(fn) as z:values.setdefault(name,[]).append(z['values'])
        assert codes==c
        values[name]=np.concatenate(values[name])
        assert values[name].shape==(num,info['batches'],2,20,len(STATS))
    return info,values,dict(conditions=num,cases=len(anatomy),n=sum(x['n'] for x in rec),
             decisions=sum(x['decisions'] for x in rec),run_s=sum(x['elapsed'] for x in rec))
def rankings(v):
    # v[case,batch,active,gene,tally]
    a=v[:,:,1,:,STATS.index('fitness')].mean(1)
    y=a[:,PATH]
    small=np.diff(y,axis=-1).min(2)
    step=small.argmax(1)
    drawdown=(np.maximum.accumulate(y,axis=2)-y).max(2)
    track=drawdown.argmin(1)
    return dict(path=step,monotone=(small>0).sum(1),maximin=small.max(1),lowest_drawdown=drawdown.min(1),valley_path=track)
def effects(v,choose):
    groups={}
    def k(name):return v[...,STATS.index(name)]
    f=k('fitness')
    a=f[:,:,1];b=f[:,:,0]
    on=a[:,:,15]-a[:,:,0]
    off=b[:,:,15]-b[:,:,0]
    groups.update(reference=a[:,:,0],reduced=a[:,:,16]-a[:,:,0],net=on,cost_net=off,access_net=on-off,small=a[:,:,17]-a[:,:,0],
                  investment=a[:,:,15],base_use=a[:,:,0]-b[:,:,0],target_use=a[:,:,15]-b[:,:,15])
    i=np.arange(len(choose))[:,None]
    path=PATH[choose]
    seq=a.transpose(0,2,1)[i,path];sq0=b.transpose(0,2,1)[i,path]
    for step in range(4):
        groups['step'+str(step+1)]=seq[:,step+1]-seq[:,step]
        groups['nouse'+str(step+1)]=sq0[:,step+1]-sq0[:,step]
    for j,(u,w) in enumerate(zip([0,17,18,19],[17,18,19,15])):groups['diag'+str(j+1)]=a[:,:,w]-a[:,:,u]
    for j,term in enumerate(KEYSARM):
        bit=1<<j
        groups[term+'_first']=a[:,:,bit]-a[:,:,0]
        groups[term+'_last']=a[:,:,15]-a[:,:,15-bit]
        # Normalized sum over all orders. Each term is an average of differences at 8 edges.
        p0=np.where(np.diff(PATH,axis=1)==bit)[1]
        indices=PATH[np.arange(24),p0]
        groups['share_'+term]=(a[:,:,indices+bit]-a[:,:,indices]).mean(2)
        groups['access_'+term]=groups['share_'+term]-(b[:,:,indices+bit]-b[:,:,indices]).mean(2)
    np.testing.assert_allclose(sum(groups['share_'+n] for n in KEYSARM),on,atol=1.e-13)
    np.testing.assert_allclose(sum(groups['access_'+n] for n in KEYSARM),on-off,atol=1.e-13)
    for name in ['kill','kg','daily','arm_N','jaw_N','held','intercept','seen','large','indirect','injury','work','eligible','dental','out','persist']:
        x=k(name)[:,:,1]
        groups[name+'_ref']=x[:,:,0]
        groups[name+'_target']=x[:,:,15]
        groups[name+'_change']=x[:,:,15]-x[:,:,0]
    return groups
def record(v,events,choose,ntests=0):
    h=effects(v,choose)
    b=v.shape[1]
    out={'order':choose}
    for name,x in h.items():
        out[name]=x.mean(1);out['se_'+name]=x.std(1,ddof=1)/np.sqrt(b)
    if ntests:
        crit=t.isf(.025/ntests,b-1)
        out['crit']=crit
        keys=['step1','step2','step3','step4','net']
        for name in keys:
            out[name+'_low']=out[name]-crit*out['se_'+name]
            out[name+'_high']=out[name]+crit*out['se_'+name]
        out['all_steps']=np.column_stack([out[k+'_low']>0 for k in keys[:4]]).all(1).astype(int)
    return pd.concat([events,pd.DataFrame(out)],axis=1)
def enrichment(d):
    order=d.query("case=='trunk'").set_index('id').path.to_dict()
    joint=d.groupby('id').net.min().to_dict()
    use=defaultdict(list);use[0].append('reference')
    for family in FAMILY:
        a=d.query("case=='trunk' & family==@family").copy()
        a['margin']=a.net.abs()
        a['joint']=a.id.map(joint)
        for method,k,rev in [('best','net',True),('loss','net',False),('close','margin',False),('weak_step','maximin',True),('portable','joint',True),('sobol','id',False)]:
            v=a.sort_values([k,'id'] if k!='id' else [k],ascending=[not rev,True] if k!='id' else [True]).iloc[:8]
            for j in v.id:use[j].append(method)
    return pd.DataFrame([dict(id=j,order=int(order[j]),chosen='+'.join(use[j])) for j in sorted(use)])
def report():
    info,values,metrics=read_collection(OB/'grid')
    res=[]
    for name,arr in values.items():
        rank=rankings(arr)
        z=record(arr,pd.DataFrame(info['configurations']),rank['path'])
        for key,num in rank.items():z[key]=num
        z['case']=name
        res.append(z)
    y=pd.concat(res,ignore_index=True)
    y.to_csv(OB/'screen.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    cross=enrichment(y)
    cross.to_csv(OB/'follow.csv',index=False)
    put(OB/'grid'/'size.json',metrics)
    print(metrics,'selected',len(cross))
    print(y.groupby(['case','family']).agg(c=('id','size'),gain=('net',lambda q:(q>0).sum()),largest=('net','max'),
         mean=('net','mean'),monotone=('monotone',lambda q:(q>0).sum()),best_step=('maximin','max'),
         access=('access_net','mean'),ref=('held_ref','mean'),last=('held_target','mean')).round(5).to_string())
if __name__=='__main__':report()
