"""Post hoc diagnostic of the first window of Q. No new random streams.
The added sampler is read-only and verified against Q checkpoint states.
"""
from area import *
from native import WORK,build
from ctypes import c_void_p,c_uint64,c_int,CDLL
import numpy as np
import pandas as pd
DEST=OUT/'transmission'
NAMES=['n','m','start','stop','role','sorting','parent_sample','transmit',
       'G','Gnext','between','within','Vm','expected','neutral','potential']
def inject(code,key,repl):
    if code.count(key)!=1:raise ValueError(key)
    return code.replace(key,repl)
@lru_cache(maxsize=2)
def observer(vector):
    text='\n'.join((ROOT/'src'/f).read_text(encoding='utf8') for f in ['draws.h','individuals.c','components.h','quantitative.c'])
    text=inject(text,'double *diag,uint64_t seed){\n    Config c=parse_cfg(dims,pars);\n    int L=',
        'double *diag,uint64_t seed,double *extra){\n    Config c=parse_cfg(dims,pars);\n    int L=')
    text=inject(text,'n=born;\n        if(n==0){dead=i+1;if(reproductive<0)reproductive=dead;}',
        'if(born>0)components(now,next,G,G1,weight,spread,L,n,born,randomize,work,extra+(size_t)i*3*PARTS);\n        n=born;\n        if(n==0){dead=i+1;if(reproductive<0)reproductive=dead;}')
    p=WORK/('observe_'+hashlib.sha256(text.encode()).hexdigest()[:12]+'.c')
    WORK.mkdir(exist_ok=True,parents=True)
    if not p.exists():p.write_bytes(text.encode())
    sim=CDLL(str(build(vector,p)))
    sim.quantitative.argtypes=[c_void_p]*18+[c_uint64,c_void_p]
    sim.quantitative.restype=c_int
    return sim
class Meter:
    def __init__(self,T,vector):
        self.lib=observer(vector)
        self.data=np.full((T,3,len(NAMES)),np.nan)
    def quantitative(self,*args):
        self.data.fill(np.nan)
        return self.lib.quantitative(*args,self.data.ctypes.data)
def record(q,p,food,k,seed,rule):
    assert rule.mode=='separate'
    sim=Quantitative(q.m)
    sim.dll=Meter(len(food),q.m.vector)
    t=sim.travel(p,food,[len(food)],k,seed,rule)
    u=sim.dll.data
    if t.extinct>=0:u=u[:max(t.extinct-1,0)]
    if len(u):
        assert np.isfinite(u).all()
        np.testing.assert_allclose(u[1:,:,2],u[:-1,:,3],rtol=0.,atol=1.e-13)
        np.testing.assert_allclose(u[1:,:,8],u[:-1,:,9],rtol=0.,atol=1.e-13)
        np.testing.assert_allclose(u[-1,:,3]-u[0,:,2],u[:,:,4:8].sum((0,2)),rtol=0,atol=1.e-12)
        if rule.uniform:assert np.abs(u[:,:,5]).max()<1.e-12
    return t,u
def inspect():
    q,pre,low,*_=recipe(Trial(duration=16))
    r=Scheme()
    p=q.initial(100,3923,r)
    for alt in [r,replace(r,uniform=True)]:
        t,u=record(q,p,low[:1],100,752,alt)
        t2=q.travel(p,low[:1],[1],100,752,alt)
        for a,b in zip(t.end,t2.end):np.testing.assert_array_equal(a,b)
        A=p.additive.sum((2,3))
        fair=chosen=between=within=0.
        for s in (0,1):
            ok=p.sex==s
            w=t.weights[ok] if not alt.uniform else np.ones(ok.sum())
            w=w/w.sum()
            mu=w@A[ok]
            fair+=.5*A[ok].mean(0)
            chosen+=.5*mu
            between+=.25*(w@((A[ok]-mu)**2))
            within+=.25*(w@(np.diff(p.additive[ok],axis=3)**2).sum((2,3)))
        made=A[t.parents].mean((0,1))
        B=t.end.additive.sum((2,3))
        g=A.var(0);v=alt.scales()[2]**2
        y=np.stack([A.mean(0),B.mean(0),fair-A.mean(0),chosen-fair,made-chosen,B.mean(0)-made,g,
                    B.var(0),between,within,v,(1.-1./t.end.n)*(between+within+v),g*(1.-.5/p.n)+v,
                    np.average(A,axis=0,weights=t.weights)-A.mean(0)],axis=1)
        np.testing.assert_allclose(u[0,:,2:],y,rtol=0.,atol=1.e-13)
def jobs():
    # Same replicated starts as Q. Case 6 is the worst case from the R forecast.
    plan=list(atlas())
    for j,num,arms in [(0,256,range(7)),(6,48,(0,1)),(2,128,(0,1))]:
        for k in arms:
            for first in range(0,num,8):yield j,k,first,8
def reduce(p):
    # Summaries in 160-update windows retain every component. G, n and
    # all variance contributions are averaged. Changes are summed.
    y=p.reshape(-1,160,3,len(NAMES))
    block=y.mean(1)
    block[:,:,2]=y[:,0,:,2];block[:,:,3]=y[:,-1,:,3]
    block[:,:,4:8]=y[:,:,:,4:8].sum(1);block[:,:,15]=y[:,:,:,15].sum(1)
    return block
def path(j,k,first):
    return DEST/f'p{j:02d}_{k:02d}_{first:03d}.npz'
def task(item):
    j,k,first,num=item
    out=path(j,k,first)
    if out.exists():return
    plan=list(atlas())
    l,c,n,b,size=plan[j]
    act,a,_=design_q(size)[k]
    q,pre,low,*_=recipe(c)
    rule=replace(c.rule,uniform=act=='random',new_ratio=c.rule.new_ratio/(a if act=='matched' else 1))
    rows=[];snap=[];err=[];work=0
    for r in range(first,first+num):
        seed=lambda *u:make_seed(SEED_Q,j,r,*u)
        z=q.initial(c.scale,seed(0),c.rule)
        y=q.travel(z,pre,[c.pre],c.scale,seed(1),c.rule)
        t,p=record(q,multiply(y.end,a),low,a*c.scale,seed(11,k),rule)
        if len(p)!=c.duration:assert not t.end.n
        work+=t.work+y.work
        rows.append(reduce(p) if t.end.n else np.full((c.duration//160,3,len(NAMES)),np.nan))
        snap.append(t.obs[-1,KEEP])
        err.append(np.abs((p[-1,:,3]-p[0,:,2])-p[:,:,4:8].sum((0,2))).max() if len(p) else 0.)
    temp=out.with_suffix('.tmp')
    with temp.open('wb') as f:np.savez_compressed(f,y=rows,snap=snap,err=err,work=work)
    temp.replace(out)
def evaluate():
    plan=list(atlas());last=-1
    rows=[];ticks=[];work=0;top=0.;mx=0.
    for (j,k),g in itertools.groupby(jobs(),lambda t:t[:2]):
        l,c,n,b,size=plan[j]
        if j!=last:
            x,states,_=read_case(R,plan,j);last=j
        act,a,_=design_q(size)[k]
        sets=[np.load(path(j,k,t[2])) for t in g]
        work+=sum(int(v['work']) for v in sets)
        top=max(top,max(np.max(v['err']) for v in sets))
        y=np.concatenate([v['y'] for v in sets])
        snap=np.concatenate([v['snap'] for v in sets])
        expect=states[x.name==f'{act}_{a}_{a}_normal',0,:][:len(y)]
        np.testing.assert_array_equal(snap,expect)
        n_all=len(y)
        y=y[snap[:,0]>0]
        z=y.mean(1)
        z[:,:,2]=y[:,0,:,2];z[:,:,3]=y[:,-1,:,3]
        z[:,:,4:8]=y[:,:,:,4:8].sum(1);z[:,:,15]=y[:,:,:,15].sum(1)
        for i,t in enumerate('xhz'):
            keys=dict(case=l,arm=act,scale=a,variable=t,nr=len(y),total=n_all)
            arr=z[:,i,:]
            mean=arr.mean(0)
            se=arr.std(0,ddof=1)/np.sqrt(len(y))
            diff=arr[:,9]-arr[:,13]
            rows.append(dict(**keys,**dict(zip(NAMES,mean)),**dict(zip(['se_'+n for n in NAMES],se)),
                         v_error=diff.mean(),v_se=diff.std(ddof=1)/np.sqrt(len(y)),delta=mean[3]-mean[2]))
            for b,v in enumerate(y[:,:,i,:].mean(0)):ticks.append(dict(**keys,step=(b+1)*160,**dict(zip(NAMES,v))))
    dump(DEST/'summary.csv',rows);dump(DEST/'blocks.csv',ticks)
    put(DEST/'checks.json',dict(replayed=int(sum(r['total'] for r in rows if r['variable']=='x')),work=work,step_identity_error=float(top),snapshot_all_equal=True,names=NAMES,done=utc()))
def launch():
    DEST.mkdir(exist_ok=True)
    inspect()
    if 'test' in sys.argv:print('independent means, variances, trajectories pass');return
    start=time.perf_counter()
    items=list(jobs())
    if 'check' not in sys.argv:
        with ProcessPoolExecutor(int(os.getenv('APEX_JOBS',8))) as p:
            for n,_ in enumerate(p.map(task,items),1):
                if not n%8 or n==len(items):print(n,len(items),round(time.perf_counter()-start,2),flush=True)
    evaluate()
    if 'check' not in sys.argv:put(DEST/'time.json',dict(wall=time.perf_counter()-start,done=utc()))
if __name__=='__main__':launch()