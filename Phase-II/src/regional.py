"""BI2 and subsequent panels. Store one compact, aligned, checked record per world.
Only the final offspring summary is computed after the last recorded exposure.
Records are summed over space before averaging over independent worlds.
"""
from community import *
from itertools import product
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
from time import time
FATES=['alive_steps','peak_range','settled_here','died_here','ever_east','east_steps','last_east','breeders','focal_occupancy']
def panels(w,variant,cap,clock,sim):
    """Apply named genetic limits before any cohort appears; rules are immutable thereafter."""
    if variant=='default':return
    code=sim.host(sim.recipe)
    for j,k in enumerate(variant):
        for change in k.split('+'):
            if change=='default':continue
            a=code[j]
            if change=='noscan':a[:2,25,[0,3]]=0.
            elif change=='wallup':a[:2,0,2]=np.log(21000./an.M0)
            elif change=='narrow':a[:2,0,2]=np.log(9900./an.M0)
            elif change=='floor':a[:2,0,1]=np.log(2600./an.M0)
            elif change=='pwall':a[2:,0,2]=np.log(7.)
            elif change=='pfloor':a[2:,0,1]=np.log(.68)
            elif change=='pup':a[2:,0,2]=np.log(21.)
            elif change=='masslock':a[:2,0,3]=0.
            elif change=='preylock':a[2:,0,3]=0.
            elif change=='f_lock':a[0,0,3]=0.
            elif change=='innate':a[0,[19,20,24],0]=0.;a[0,[19,20,24],3]=0.
            elif change=='noupdate':a[0,19,0]=0.;a[0,19,3]=0.
            elif change=='nosocial':a[0,24,[0,3]]=0.
            elif change=='nochoice':a[0,21:24,3]=0.
            elif change=='lowmut_arm':a[0,3:7,3]*=.4
            elif change=='slow_body':a[0,:3,3]*=.4
            elif change=='slow_prey':a[2:,:,3]*=.4
            elif change=='slow_rival':a[1,:,3]*=.4
            elif change=='fast_prey':a[2:,:,3]*=1.7
            elif change=='constrained':
                a[0,3,2]=np.log(1.35);a[0,4,2]=np.log(1.6)
                a[0,5,2]=np.log(1.25);a[0,6,2]=np.log(1.25)
            elif change=='symmetric':
                a[0,3:7,2]=-a[0,3:7,1];a[0,5,2]=.64;a[0,5,1]=-.64
            else:raise KeyError(change)
    assert np.all(code[...,0]>=code[...,1]) and np.all(code[...,0]<=code[...,2])
    sim.recipe=sim.xp.asarray(code)
    sim.call('start_life',sim.z*6*cap,sim.recipe,sim.pop,sim.seeds,sim.params,sim.pool)
def configured(sim,worlds,clock=1):
    sim.allocate(worlds,clock)
    if any(k.variant!='default' for k in worlds):
        panels(worlds,[k.variant for k in worlds],sim.cap,clock,sim)
    return sim
def within_walls(sim,final,ng):
    recipe=sim.host(sim.recipe)
    M=sim.cap;out=[]
    for k,(a,c,num,exo) in enumerate([(0,M,NG,GEN),(M,M,NG,GEN),(2*M,2*M,HQ,HGEN),(4*M,2*M,HQ,HGEN)]):
        isvalid=(np.arange(c)<final[:,:,k,None])
        norm=np.maximum(1.,isvalid.sum((1,2)))
        relevant=ng[:,:,a:a+c,:num]
        for j in ([0,1,2,3,4,5,6,19,20,25] if k==0 else [0]):
            lb=recipe[:,k,j,1,None,None]
            ub=recipe[:,k,j,2,None,None]
            xx=relevant[:,:,:,j]
            if np.any(((xx<lb-1.e-12)|(xx>ub+1.e-12))&isvalid):raise ValueError('wall error')
            step=exo[j].sd
            out.extend([((xx<lb+step)&isvalid).sum((1,2))/norm,
                        ((xx>ub-step)&isvalid).sum((1,2))/norm])
    return np.stack(out,axis=1)
EDGES=[name+'_'+key+'_'+side for name in GUILDS for key in
       ([AG[j] for j in [0,1,2,3,4,5,6,19,20,25]] if name=='focal' else ['mass']) for side in ['lo','hi']]
def trim(sim,d,retain=(),regional=()):
    # All quality and persistence outputs use all updates, not just the saved trajectory points.
    last=d['terminal']
    q=d['qc']
    ages=d['time'].astype('u2')
    series=d['snapshot']
    combined=np.concatenate([q[...,:4],last[None,...]])
    lives=combined>0
    nch=lives.sum(2)
    alive=(nch[:-1]>0).sum(0)
    east=(lives[:,:,6:,:].sum(2)>0)
    info=np.stack([alive,nch.max(0),(lives[1:]&~lives[:-1]).sum((0,2)),(~lives[1:]&lives[:-1]).sum((0,2)),
         east.max(0),east[:-1].sum(0),east[-1],q[...,:4].sum((0,2)),nch[:-1].sum(0)],axis=-1)
    flow=q[...,4:7].sum((0,2))
    edges=within_walls(sim,last,d['genes'])
    y=series.sum(2)
    rows=dict(fate=info.astype('u4'),terminal=last.astype('u2'),effort=flow,bounds=edges.astype('f4'),adult=y[-1])
    if len(retain):
        rows['trend']=y[:,:,retain].transpose(1,0,2).astype('f4')
    if len(regional):
        rows['range']=series[:,:,:,regional].transpose(1,0,2,3).astype('f4')
    return rows
def checkpointer(f,meta,arrays):
    t=perf_counter()
    with f.with_suffix('.tmp').open('wb') as h:
        np.savez_compressed(h,**arrays)
    f.with_suffix('.tmp').replace(f)
    meta.update(sha=sha(f),write_s=perf_counter()-t,file_bytes=f.stat().st_size)
    put(f.with_suffix('.json'),meta)
    return meta
def run_panel(folder,design,make,rep=128,ticks=(0,31,95,191,263),retain=(),regional=(),width=384,observer=None,setup=None):
    folder.mkdir(exist_ok=True,parents=True)
    order=defaultdict(list)
    stable=[]
    for i,r in enumerate(design):
        key=(r.get('turns',24),r.get('cap',64),r.get('case','trunk'),r.get('clock',1))
        order[key].append(i)
        a=make(r,0)
        stable.append(dict(cell=i,label=r,first=asdict(a),last_seed=make(r,rep-1).seed))
    recipe=dict(cells=stable,rep=rep,ticks=list(ticks),history=list(retain),regional=list(regional),columns=ALL,
        bounds=EDGES,fate=FATES,width=width,regions=KEYS)
    if observer is not None:recipe['derived']=list(observer.names)
    form=folder/'plan.json'
    if form.exists():assert get(form)==json.loads(json.dumps(recipe))
    else:put(form,recipe)
    h0=sha(form)
    c1=[FIELDS[k] for k in retain];c2=[FIELDS[k] for k in regional]
    total=len(design)*rep;done=0;ix=0
    ts=perf_counter()
    with Meter(.75) as log,ThreadPoolExecutor(1) as pool:
        job=None
        for (tr,cap,case,clock),group in order.items():
            sim=None
            block=max(1,int(width*64/cap/rep))
            for i in range(0,len(group),block):
                part=group[i:i+block];n=len(part)*rep
                f=folder/f'p{ix:04d}.npz';ix+=1;m=f.with_suffix('.json')
                done+=n
                if m.exists() and f.exists():
                    hdr=get(m);assert sha(f)==hdr['sha'] and h0==hdr['design'] and hdr['cells']==part
                    continue
                log.active=f.stem
                start=perf_counter()
                if sim is None:sim=Simulator(tr,cap,case)
                worlds=[make(design[k],j) for k in part for j in range(rep)]
                configured(sim,worlds,clock)
                if setup is not None:setup(sim,[design[k] for k in part],rep)
                times=[(v+1)*clock-1 if v else 0 for v in ticks]
                recorder=None if observer is None else observer(sim)
                res=sim.run(times=times,keep=True,visit=recorder)
                runtime=perf_counter()-start
                log.active='account'
                q=res['qc'];small=trim(sim,res,c1,c2)
                if recorder is not None:small['derived']=recorder.out
                ext=(res['terminal'].sum(1)==0).sum(0).tolist()
                header=dict(cells=part,n=n,turns=tr,capacity=cap,rep=rep,steps=sim.steps,clock=clock,case=case,
                   max_err=q[...,7:12].max(axis=(0,1,2)).tolist(),breeders=q[...,:4].sum((0,1,2)).tolist(),lost=ext,
                   ticks=times,design=h0,gpu_s=runtime,all_s=perf_counter()-start,start=log.stamp)
                del res,q,worlds
                if job:job.result()
                job=pool.submit(checkpointer,f,header,small)
                if ix%4==1 or done==total:
                    print(done,total,tr,cap,case,clock,round(runtime,2),ext,'elapsed',round(perf_counter()-ts,2),flush=True)
                    if log.records:dump(folder/('gpu_'+log.stamp.replace(':','-')+'.csv'),log.records)
            if sim is not None:del sim
        if job:job.result()
        if log.records:dump(folder/('gpu_'+log.stamp.replace(':','-')+'.csv'),log.records)
    put(folder/('run_'+log.stamp.replace(':','-')+'.json'),dict(model=model(),stats=log.stats(),end=utc(),count=ix))
def open_panel(folder,columns=('adult','terminal','fate','bounds','effort')):
    form=folder/'plan.json';plan=get(form);rep=plan['rep'];m=len(plan['cells'])
    z0=sha(form);done=np.zeros(m,bool);metadata=[];out={}
    for f in sorted(folder.glob('p*.npz')):
        h=get(f.with_suffix('.json'));assert h['sha']==sha(f) and h['design']==z0
        idx=h['cells'];metadata.append(h)
        assert not done[idx].any()
        done[idx]=True
        with np.load(f) as z:
            for k in columns:
                a=z[k]
                if k not in out:out[k]=np.empty((m,rep)+a.shape[1:],dtype=a.dtype)
                out[k][idx]=a.reshape((len(idx),rep)+a.shape[1:])
    if not done.all():raise ValueError(('incomplete',done.sum(),m))
    totals=np.sum([e['breeders'] for e in metadata],0)
    out.update(info=pd.DataFrame([a['label'] for a in plan['cells']]),plan=plan,
         metrics=dict(count=m*rep,breeders=totals.tolist(),keys=rep,
         states=sum(e['steps']*e['n'] for e in metadata),trials=sum(int(e['turns']*sum(e['breeders'][:2])) for e in metadata),
         seconds=sum(e['gpu_s'] for e in metadata),peak_error=np.max([e['max_err'] for e in metadata],0).tolist()))
    return out
