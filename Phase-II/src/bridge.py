"""BC. Time-structure sensitivity using the pre-existing three-coordinate solver."""
from io_apex import *
from population import Population,BASELINE,COARSE,Food,expit
from design import envelope,record
from device_log import model,Meter,cp,sync
import numpy as np,pandas as pd
from scipy.special import logit
from native import Native,has_simd
from gpu import Batch,pack
from functools import lru_cache
from palaeo import E,KEYS
from time import perf_counter
import sys,itertools
DEST=OUT/'bridge'
DRIVER='environment'
def select(driver):
    global DRIVER,DEST
    DRIVER=driver
    DEST=OUT/('bridge' if driver=='environment' else 'bridge_'+driver)
    scalars.cache_clear()
    per_food.cache_clear()
SEED=2803411
CENTERS=np.array([.30,.70,.85])
WORLDS=[BASELINE]+envelope(7,SEED)[:95]
FOODS={'ends':Food(),'full':Food(11,1.)}
META=list(itertools.product(KEYS,[-1.,1.],CENTERS,['forward','prefix','reverse','mean']))
COLS=['P','x','kg','h','z','y_edge','x_edge','z_edge','P_small','R','d','log_R','depleted']
SITES=[232,240,248,264,328,776]
def instants(clock):return [t*clock if t<=264 else 264*clock+t-264 for t in SITES]
def center(u):return u-u.mean(1,keepdims=True)
@lru_cache
def scalars():
    data=pd.read_csv(E/(DRIVER+'.csv'))
    def mat(name):
        x=data[(data.age>0)&(data.age<66)]
        return np.stack([x[x.region==k].sort_values('age',ascending=False)[name].values for k in KEYS])
    d=center(np.log(mat('npp_gdm')))
    e=center(mat('climate_exposed'))
    t=center(mat('mat_C'))
    l=center(np.log(mat('land_response')))
    u=np.clip(1.1*d+1.5*e+.025*t,-1.30,1.30)
    z=np.exp(np.clip(.20*d+.5*l,-.18,.18))
    f=expit(logit(CENTERS)[None,None,:,None]+u[:,None,None,:]*np.array([-1.,1.])[None,:,None,None])
    return f,z
@lru_cache(maxsize=2)
def per_food(name):
    f,z=scalars()
    food=FOODS[name];g=food.bins
    if g==2:b=np.stack([1-f,f],axis=-1)
    else:
        x=np.linspace(0.,1.,g)
        lo=np.full(f.shape,-512.);hi=-lo
        for i in range(52):
            med=(lo+hi)*.5
            q=med[...,None]*x
            q=np.exp(q-np.max(q,axis=-1,keepdims=True))
            b=q/q.sum(-1,keepdims=True)
            sel=(b@x)<f
            lo[sel]=med[sel];hi[~sel]=med[~sel]
    assert np.max(abs((b@np.linspace(0.,1.,g))-f))<1e-11
    u=b*z[:,None,None,:,None]
    v=np.concatenate((u[...,:232,:][...,::-1,:],u[...,232:,:]),-2)
    q=np.stack([u,v,u[...,::-1,:],np.broadcast_to(u.mean(-2,keepdims=True),u.shape)],-3)
    assert np.max(abs(q.sum(-2)-q.sum(-2)[...,:1,:]))<1e-10
    assert np.all(q[...,0,232:,:]==q[...,1,232:,:])
    return q.reshape(-1,264,g)
def schedule(name,clock):
    u=per_food(name)
    vals=np.concatenate((np.repeat(u,clock,axis=1),np.repeat(u.mean(1,keepdims=True),512,axis=1)),axis=1)
    return np.ascontiguousarray(vals)
def decode(m,U):
    P=U[:,:m.N];R=U[:,m.N:].reshape(-1,m.G,m.n)
    p=P.sum(1);w=P/np.maximum(p[:,None],1e-300)
    r=R.sum((1,2))
    mass=m.v['kg']
    Q=w.reshape(-1,*m.box.shape())
    def edge(k):return np.take(Q,[0,-1],axis=k).sum((1,2,3))
    y=np.column_stack([p,w@m.x,w@mass,w@m.h,w@m.z,edge(2),edge(1),edge(3),
        w@(m.x<np.log(.5)),r,(R.sum(1)@m.d)/r,(R.sum(2)@np.log(m.masses))/r,p<1e-8])
    y[p<1e-8,1:9]=np.nan
    assert np.isfinite(y[:,[0,9,10,11]]).all()
    return y
def inputs(ms,U):
    k=len(U)
    owner=np.repeat(np.arange(len(ms),dtype=np.int32),k)
    init=pack([m.initial() for m in ms])[owner]
    schedule=np.stack([U*m.w.stock for m in ms]).reshape(-1,*U.shape[1:])
    return init,schedule,owner
def drive(g,ms,U,clock,keep=False):
    prep=perf_counter();args=inputs(ms,U)
    a=perf_counter();g.init(*args);sync();t=perf_counter()
    timings=[t-a];j=0;stats=[];snap=[];kern=0.
    for i in instants(clock):
        start=perf_counter()
        g.execute(10,j,i);sync();kern+=perf_counter()-start
        v=g.output()
        if keep:snap.append(v.copy())
        stats.append(np.stack([decode(m,w) for m,w in zip(ms,np.split(v,len(ms)))],0))
        j=i
    out=np.stack(stats,axis=2)
    return out,snap,dict(kernel=kern,input_s=timings[0],total_s=perf_counter()-prep,prep_s=a-prep)
def validation(name,clock,worlds=(0,13),indices=(3,24,79,80,125,173)):
    u=schedule(name,clock)[list(indices)]
    ms=[Population(WORLDS[w],COARSE,FOODS[name]) for w in worlds]
    g=Batch(ms,True)
    out,v,t=drive(g,ms,u,clock,True)
    a=np.stack(v)
    del g
    # CPU takes exactly the same supplied food tables and initial state.
    rows=[]
    for i,m in enumerate(ms):
        ref=Native(m,has_simd())
        for h,s in enumerate(u):
            k=i*len(u)+h
            before=perf_counter()
            final,tr=ref.trace(m.w.stock*s,times=instants(clock))
            elapsed=perf_counter()-before
            w=pack([tr[t] for t in instants(clock)])
            z=a[:,k,:]
            q=abs(z-w)
            count=w[:,:m.N].sum(-1);count2=z[:,:m.N].sum(-1)
            live=(count>=1e-8)&(count2>=1e-8)
            if live.sum():l1=np.max(abs(z[live,:m.N]/count2[live,None]-w[live,:m.N]/count[live,None]).sum(-1))
            else:l1=0.
            rows.append(dict(food=name,clock=clock,world=worlds[i],route=indices[h],max_abs=np.max(q),
               abs_sum=q.sum(-1).max(),pdf_l1=l1,live_disagree=np.sum((count>=1e-8)!=(count2>=1e-8)),
               cpu_s=elapsed,gpu_group_s=t['total_s']))
    return rows
def check():
    DEST.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name in FOODS:
        v=per_food(name)
        for i in (0,5,53,112,178):
            for j in (3,232):
                q=v[i,j];p=q@np.linspace(0.,1.,len(q))/q.sum()
                z=Population(BASELINE,COARSE,FOODS[name]).K(logit(p)-logit(BASELINE.heavy),q.sum())
                if name=='ends' or META[i][-1]!='mean':assert max(abs(z/BASELINE.stock-q))<5e-12
        rows+=validation(name,1)
        rows+=validation(name,8,worlds=(8,),indices=(0,130))
    d=pd.DataFrame(rows)
    d.to_csv(DEST/'validation.csv',index=False)
    print('check',d[['max_abs','pdf_l1','live_disagree']].max().to_dict(),flush=True)
    assert d.max_abs.max()<1e-8 and d.pdf_l1.max()<1e-7 and d.live_disagree.sum()==0
def one(name,start,clock,log):
    f=DEST/f'{name}_{start:02d}_{clock:02d}.npz'
    meta=f.with_suffix('.json')
    if f.exists() and meta.exists():
        assert get(meta)['sha256']==sha(f)
        return
    warm=perf_counter()
    log.active='prepare'
    ms=[Population(w,COARSE,FOODS[name]) for w in WORLDS[start:start+8]]
    u=schedule(name,clock)
    g=Batch(ms,True)
    sync()
    t0=perf_counter()
    log.active=f.stem
    results,_,s=drive(g,ms,u,clock)
    s['batch_s']=perf_counter()-warm
    log.active='write'
    s['capacity_steps']=len(ms)*len(u)*u.shape[1];s['world0']=start
    s['histories']=len(ms)*len(u);s['clock']=clock;s['food']=name
    s['pool_MiB']=cp.get_default_memory_pool().total_bytes()/2**20
    s['launch']=dict(shared_bytes=g.bytes,regs=g.fun.num_regs,wide=g.wide)
    s['monitor']=log.stats(f.stem)
    with f.with_suffix('.tmp').open('wb') as z:np.savez_compressed(z,obs=results)
    f.with_suffix('.tmp').replace(f)
    s.update(sha256=sha(f),finished=utc())
    put(meta,s)
    print(name,start,clock,round(s['batch_s'],2),s['capacity_steps'],int(results[:,:,-1,-1].sum()),round(s['pool_MiB']),flush=True)
def run():
    DEST.mkdir(parents=True,exist_ok=True)
    dump(DEST/'worlds.csv',record(WORLDS))
    pd.DataFrame(META,columns=['region','sign','center','route']).to_csv(DEST/'schedules.csv',index=False)
    check()
    with Meter(.75) as log:
        for first in range(0,len(WORLDS),8):
            for clk in [1,8,32]:
                for q in FOODS:
                    one(q,first,clk,log)
                    if log.records:dump(DEST/('device_'+log.stamp.replace(':','-')+'.csv'),log.records)
    put(DEST/'device.json',dict(device=model(),monitor=log.stats()))
if __name__=='__main__':run()