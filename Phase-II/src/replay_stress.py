"""Structural envelope and higher-moment interventions. Summary output only.
P1–P3 are scored under their locked design. This file provides sensitivity checks.
"""
from alternatives import *
from prospective import worlds
import os,sys,time,hashlib
import pandas as pd
R=OUT/'structure'
SAMPLING=(0,40,80,160,320,600)
def replay(ms,tables,founders,pre=100,L=70,constant=1600,wide=True,h=SAMPLING,chunk=20,hook=None):
    from gpu import Batch
    groups=len(ms)
    n=tables.shape[2]
    g=np.repeat(np.arange(groups,dtype=np.int32),n)
    batch=Batch(ms,wide)
    a=tables.transpose(1,0,2,3).reshape(3,len(g),-1)
    def segment(begin,items,count,points,keep=-1):
        z=np.repeat(a[items].transpose(1,0,2),count,axis=1)
        batch.init(begin,z,g)
        prev=0;base=None;result=[]
        for t in sorted(set(points)|({keep} if keep>=0 else set())):
            batch.execute(chunk,prev,t)
            prev=t
            v=batch.output()
            if hook:hook(items,t,v)
            if t==keep:base=v
            if t in points:result.append(np.stack([pack_summary(m,q) for m,q in zip(ms,np.split(v,groups))]))
        return np.stack(result,axis=1),base
    fixed,start=segment(founders,[0],[max(constant,pre)],[3*constant//4,constant],pre)
    early,_=segment(start,[2,1,0],[L,L,max(h)],[2*L+t for t in h])
    late,_=segment(start,[1,2,0],[L,L,max(h)],[2*L+t for t in h])
    return fixed,late,early
def extracted(fixed,late,early,box,saveprob=False):
    n0=fixed[:,-1]
    fields=['x','sd','h','z','P','kg','bite_N','turn','bend','move','small']
    ix=[KEYS.index(k) for k in fields]
    x=box.mesh()[0]
    p=n0[...,len(KEYS):]
    split=np.array([valley(x,r) for r in p.reshape(-1,len(x))]).reshape(*p.shape[:2],5)
    full=np.concatenate((fixed,late,early),axis=1)
    ans=dict(stationary=n0[...,ix],delta=late[...,ix]-early[...,ix],fields=np.array(fields),
        depth=split[...,3],split=split[...,4].astype(np.uint8),
        drift=abs(n0[...,1]-fixed[:,0,:,1]),edge=full[...,10:13].max(axis=1),minimum=full[...,0].min(1),
        tv=np.abs(late[...,len(KEYS):]-early[...,len(KEYS):]).sum(-1)/2)
    if saveprob:ans['static_mass_histogram']=p
    return ans
def batch(W,style,box=COARSE,world=None,armour='split',bins=11,amp=1.,channel=None,start='base',f=FGRID,**kw):
    food=Food(armour=armour) if style=='ends' else Food(bins,1.,'linear' if style=='arithmetic' else 'log',armour)
    ms=[Population(mapped(w,world),box,food) for w in W]
    tables=np.stack([table(m,f,amp,style,channel) for m in ms])
    founders=np.concatenate([base_pop(m,z,start,world,style) for m,z in zip(ms,tables)])
    fixed,late,early=replay(ms,tables,founders,**kw)
    return extracted(fixed,late,early,box)
def scored(z,f=FGRID,h=SAMPLING):
    ix=h.index(160)
    x=z['stationary'][...,0]
    derivative=abs(np.gradient(x,logit(f),axis=1))
    signed=z['delta'][:,ix,:,0];a=abs(signed)
    b=abs(z['delta'][:,0,:,0])
    u=derivative.argmax(1);k=a.argmax(1);r=np.arange(len(a))
    peak=a.max(1)
    extra={}
    for i,t in enumerate(h):
        d=abs(z['delta'][:,i,:,0])
        extra['peak_'+str(t)]=d.max(1);extra['mean_'+str(t)]=d.mean(1)
    return pd.DataFrame(dict(peak=peak,peak_sign=signed[r,k],peak_position=f[k],avg=a.mean(1),median=np.median(a,axis=1),
        width=(a>=.5*peak[:,None]).sum(1),retention=peak/np.maximum(b.max(1),1.e-12),coverage=(a>=.03).sum(1),
        yield_gradient=a[r,u]/np.maximum(peak,1.e-12),yield_0=a[r,b.argmax(1)]/np.maximum(peak,1.e-12),
        peak_tv=z['tv'][:,ix].max(1),min_pop=z['minimum'].min(1),max_drift=z['drift'].max(1),
        depth=z['depth'].max(1),split=z['split'].max(1),edge_best=z['edge'][r,k].max(1),edge_pred=z['edge'][r,u].max(1),
        frac_lower=np.mean(x<0,axis=1),**extra))
def blockrun(name,cfg,style,j,design,tag='',batchsize=8):
    out=R/(tag+name)
    out.mkdir(exist_ok=True,parents=True)
    stem=out/f'{style}_{j:02d}.npz'
    meta=stem.with_suffix('.json')
    if stem.exists() and meta.exists() and get(meta)['sha256']==sha(stem):return
    t=time.perf_counter();z=[]
    for i in range(0,len(design),batchsize):z.append(batch(design[i:i+batchsize],style,**cfg))
    ans={k:(np.concatenate([a[k] for a in z],axis=0) if k!='fields' else z[0][k]) for k in z[0]}
    if name=='reference' and style in ('ends','log','arithmetic'):
        from prospective import signed_effect
        sample=divide(read_batch(OUT/'landscape'/f'block_{j:02d}',style))
        np.testing.assert_allclose(ans['delta'][:,3,:,0],signed_effect(sample,160),atol=2e-10)
    np.savez_compressed(stem,**ans)
    plan={k:(asdict(x) if isinstance(x,Box) else x) for k,x in cfg.items()}
    per=max(cfg.get('pre',100),cfg.get('constant',1600))+2*(2*cfg.get('L',70)+max(SAMPLING))
    n=len(design)*len(FGRID)
    info=dict(name=name,block=j,style=style,choice=plan,elapsed=time.perf_counter()-t,completed=utc(),
        settings=n,cycles=per*n,grid=asdict(cfg.get('box',COARSE)),bins=(2 if style=='ends' else cfg.get('bins',11)),sha256=sha(stem))
    put(meta,info)
    print(name,style,j,round(info['elapsed'],2),flush=True)
def loadcase(name,style,j):
    stem=R/name/f'{style}_{j:02d}.npz'
    assert sha(stem)==get(stem.with_suffix('.json'))['sha256']
    with np.load(stem) as a:return dict(a)
def protocol():
    plans=scenarios()
    names={}
    for name,cfg in plans.items():
        active=('ends','log')
        if name=='reference':active=QSTYLES
        if name in ['small_prey_5','many_sizes_21','equal_reference_energy','equal_head_count']:active=('log',)
        names[name]=active
    return plans,names
def simulate(nblock=2):
    plans,names=protocol()
    R.mkdir(exist_ok=True,parents=True)
    put(R/'plan.json',dict(f=FGRID.tolist(),lags=SAMPLING,blocks=nblock,tests=names,parameter_source='Test A, first blocks, by world in order'))
    dump(R/'moments.csv',all_moments())
    for name,cfg in plans.items():
        for j in range(nblock):
            for style in names[name]:
                blockrun(name,cfg,style,j,worlds(j))
def summarize(nblock=2):
    plans,names=protocol()
    summary=[];details=[];pairs=[]
    for name,cfg in plans.items():
        for j in range(nblock):
            for style in names[name]:
                data=loadcase(name,style,j)
                u=scored(data)
                u.insert(0,'case',name);u.insert(1,'spectrum',style);u.insert(2,'block',j);u.insert(3,'world',range(len(u)))
                details.append(u)
                if style=='ends':continue
                base=loadcase(name if 'ends' in names[name] else 'reference','ends',j)
                v=scored(base)
                a,b=abs(base['delta'][:,3,:,0]),abs(data['delta'][:,3,:,0])
                p=pd.DataFrame(dict(case=name,spectrum=style,block=j,world=range(len(u)),lower_peak=v.peak>u.peak,
                    lower_retention=v.retention>u.retention,lower_mean=v.avg>u.avg,lower_median=v['median']>u['median'],
                    peak_ratio=v.peak/u.peak,larger_share=(b>a).mean(1),max_end=v.peak,max_repl=u.peak,
                    clean=(v.edge_best<=.15)&(u.edge_best<=.15),split_end=v.split,split_repl=u.split,
                    pred_end=v.yield_gradient,immediate_end=v.yield_0,peak_f=v.peak_position,repl_f=u.peak_position,
                    min_population=np.minimum(v.min_pop,u.min_pop),drift=np.maximum(v.max_drift,u.max_drift)))
                pairs.append(p)
    v=pd.concat(details,ignore_index=True);p=pd.concat(pairs,ignore_index=True)
    v.to_csv(R/'scores.csv',index=False);p.to_csv(R/'pairs.csv',index=False)
    for (name,style),d in p.groupby(['case','spectrum'],sort=False):
        summary.append(dict(case=name,spectrum=style,n=len(d),clean=int(d.clean.sum()),clean_wins=int((d.clean & d.lower_peak).sum()),
           win=d.lower_peak.mean(),retention=d.lower_retention.mean(),peak_ratio=d.peak_ratio.median(),ratio_low=d.peak_ratio.min(),ratio_high=d.peak_ratio.max(),
           ends=d.max_end.median(),replacement=d.max_repl.median(),mean_win=d.lower_mean.mean(),median_win=d.lower_median.mean(),larger_share=d.larger_share.mean(),
           split_end=d.split_end.mean(),split_repl=d.split_repl.mean(),gradient=d.pred_end.mean(),immediate=d.immediate_end.mean(),min_density=d.min_population.min(),max_drift=d.drift.max()))
    summary=pd.DataFrame(summary)
    summary.to_csv(R/'summary.csv',index=False)
    print(summary[['case','spectrum','win','peak_ratio','ends','replacement','larger_share','gradient']].round(3).to_string(index=False))
if __name__=='__main__':
    if 'analyse' not in sys.argv:simulate()
    summarize()
