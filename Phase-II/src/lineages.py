"""Test T. Two ordered feeding tasks, equal aggregate success at the point ancestor.
Profiles are structurally distinct before any genetic or demographic noise.
"""
from decompose_trial import *
from quantitative import REPORT,addon,lib,has_simd
from identified import GRID,group_grad,collect_shapes
from design import envelope
from concurrent.futures import ProcessPoolExecutor
import sys
from dataclasses import asdict,replace
TROOT=OUT/'lineages'
SEED_T=541638104
SEED_T_PILOT=85844012
SEEDS_T=[135746219+2309*i for i in range(8)]
TS=(1,70,280,560,1120,2240,4480,8960)
MEAS=['N','x','h','z','sd','relative_kg','a_x','a_h','a_z','sa_x','sa_h','sa_z','female','edge','edge_x','R','large_stock']
INDEX=[REPORT.index(k) for k in MEAS]
@dataclass(frozen=True)
class History:
    w:World=BASELINE
    style:str='ends'
    f:float=.735
    spread:bool=False
    scale:int=100
    steps:int=4480
    shape:tuple=(33,17,17)
    def times(self):return [k for k in TS if k<=self.steps]
def laws(kind,blend=.9,grid=0):
    return tuple(Choice(kind,side,blend,grid) for side in ('down','up'))
REF=Choice()
MAJOR=(REF,REF,*laws('label'),*laws('local'))
def tag(choices,i):
    e=choices[i]
    if e.side=='original':return 'base' if i==0 else 'repeat'
    return '_'.join([e.kind,e.side])
def context(w,style,kind,blend):
    a=Factorization(basis(w,designs()[style]))
    cap,stock,rare,n=collect_shapes(a.m)
    fn,W,ratio,_=group_grad(a,stock,n)
    assert np.min(W)>-1.e-12
    b=a.bounds(kind)
    lo=fn(a.t*(1.-blend)+b.upper*blend)
    hi=fn(a.t*(1.-blend)+b.lower*blend)
    merit=np.minimum(-lo,hi)
    j=np.argmax(merit)
    return float(GRID[j])
def plan():
    for style in ('ends','log'):
        c=History(style=style)
        yield 'anchor',replace(c,steps=8960),MAJOR,1024,16
        yield 'varied',replace(c,spread=True),MAJOR,256,16
        yield 'fine',replace(c,shape=(49,25,25)),(REF,*laws('label'),*laws('local')),128,16
        yield 'weak',c,(REF,*laws('label',.5),*laws('local',.5)),256,16
        yield 'ordered',c,(REF,*laws('ordered'),*laws('local',.9,11 if style=='ends' else 0)),256,16
    for b,s in enumerate(SEEDS_T):
        for i,w in enumerate(envelope(2,s)):
            for style,kind in [('ends','label'),('log','local')]:
                c=History(w=w,style=style)
                f=context(w,style,kind,.9)
                for key,a in [('fixed',.735),('targeted',f)]:
                    yield f'b{b}_{i}_{key}',replace(c,f=a),(REF,*laws(kind)),64,16
def pilot_plan():
    for style in ('ends','log'):
        c=History(style=style)
        yield 'test',c,MAJOR,16,8
@lru_cache(maxsize=1)
def suite(c,choices):
    allq=[]
    boxes=[]
    for opt in choices:
        q,s,t=build(c.w,c.style,opt,c.shape)
        allq.append(q)
        g=s.slope(*s.inputs(c.f))
        gradient=g.value(s.s,t)
        ordered=(t-s.s/2)*(s.t-s.s/2)
        boxes.append(dict(gradient=float(gradient),maximum_change=float(np.max(abs(t-s.t))),
             reversal_cells=int(np.sum(ordered< -1.e-10)),V_error=float(np.max(abs(np.exp(-t)*np.exp(t-s.s)-s.V)))))
    schedule=forcing(allq[0].m,c.f,c.steps)
    return allq,boxes,schedule
def branch(c,choices,j,r,root,save=False):
    qs,_,profile=suite(c,choices)
    key=lambda *k:make_seed(root,j,r,*k)
    rule=Scheme();q0=qs[0]
    p=q0.initial(c.scale,key(0),rule if c.spread else replace(rule,initial=0.,residual=0.))
    p=Patch(p.bodies,.78*profile[0,:,None]*q0.m.m.src,p.additive,p.sex)
    if c.spread:
        pre=None;state=p;offset=0
    else:
        assert np.max(abs(p.bodies))<1.e-15
        # First births and residual variation are sampled once in a shared step.
        pre=q0.travel(p,profile[:1],[1],c.scale,key(1),rule)
        state=pre.end;offset=1
    rows=[];curves=[];samples=[]
    for i,q in enumerate(qs):
        t=q.travel(state,profile[offset:],np.array(c.times())-offset,c.scale,key(2+i),rule)
        curve=t.obs[:,INDEX]
        curves.append(curve)
        samples.append(t.end.bodies if save else np.empty((0,3)))
        rows.append([t.work+(pre.work if pre and i==0 else 0),t.cycles+(offset if i==0 else 0),
                    t.extinct+offset if t.extinct>=0 else -1,t.reproductive_loss+offset if t.reproductive_loss>=0 else -1,t.minimum])
    return np.array(curves),np.array(rows),samples
def files(d,j,i):
    stem=d/f'run_{j:03d}_{i:04d}'
    return stem.with_suffix('.npz'),stem.with_suffix('.json')
def job(args):
    d,root,j,c,choices,first,n,save=args
    f,s=files(d,j,first)
    if s.exists() and f.exists() and get(s)['seed']==root and get(s)['sha']==sha(f):return
    t=perf_counter()
    u=[branch(c,choices,j,i,root,save) for i in range(first,first+n)]
    bodies=[p for v in u for p in v[2]]
    data=dict(curves=np.stack([v[0] for v in u]),diagnostics=np.stack([v[1] for v in u]),bodies=np.concatenate(bodies),offset=np.cumsum([0,*[len(p) for p in bodies]]))
    with f.with_suffix('.tmp').open('wb') as h:np.savez_compressed(h,**data)
    f.with_suffix('.tmp').replace(f)
    put(s,dict(seed=root,case=j,first=first,n=n,sha=sha(f),elapsed=perf_counter()-t,done=utc(),
         work=int(data['diagnostics'][...,0].sum()),ticks=int(data['diagnostics'][...,1].sum()),coeff=suite(c,choices)[1]))
def launch(d,cases,root):
    d.mkdir(exist_ok=True,parents=True)
    addon(has_simd());lib(has_simd())
    tasks=[(d,root,j,c,choices,i,batch,label=='anchor') for j,(label,c,choices,n,batch) in enumerate(cases) for i in range(0,n,batch)]
    put(d/'plan.json',dict(seed=root,fields=MEAS,diagnostics=['work','updates','loss','mate_loss','minimum'],
        scenarios=[dict(label=label,history=asdict(c),choices=[asdict(t) for t in choices],n=n,chunk=batch,times=c.times(),
          tags=[tag(choices,t) for t in range(len(choices))]) for label,c,choices,n,batch in cases]))
    start=perf_counter()
    with ProcessPoolExecutor(int(os.environ.get('APEX_JOBS',10))) as pool:
        for i,_ in enumerate(pool.map(job,tasks)):
            if not i%5 or i+1==len(tasks):print(i+1,len(tasks),round(perf_counter()-start,1),flush=True)
    put(d/'clock.json',dict(wall=perf_counter()-start,jobs=len(tasks),done=utc()))
def read_case(d,cases,j):
    label,c,choices,n,batch=cases[j];paths=[];diag=[];meta=[]
    for i in range(0,n,batch):
        f,s=files(d,j,i)
        v=get(s)
        assert v['sha']==sha(f)
        with np.load(f) as y:
            paths.append(y['curves']);diag.append(y['diagnostics']);meta.append(v['coeff'])
    assert all(m==meta[0] for m in meta)
    a=np.concatenate(paths);b=np.concatenate(diag)
    assert a.shape==(n,len(choices),len(c.times()),len(MEAS))
    np.testing.assert_array_equal(a[:,:,-1,0]>0,b[:,:,2]<0)
    if not c.spread:np.testing.assert_allclose(a[:,:,0],np.broadcast_to(a[:,0:1,0],a[:,:,0].shape),equal_nan=True)
    return a,b,meta[0]
def sample(d,cases,j,i,arm):
    label,c,choices,n,batch=cases[j]
    if label!='anchor':raise ValueError('terminal bodies kept for reference cases only')
    f,s=files(d,j,i//batch*batch)
    assert get(s)['sha']==sha(f)
    with np.load(f) as data:
        a=(i%batch)*len(choices)+arm;l,r=data['offset'][a:a+2]
        return data['bodies'][l:r]
def dev():
    d=TROOT/'pilot';cases=list(pilot_plan())
    launch(d,cases,SEED_T_PILOT)
    for j,_ in enumerate(cases):
        a,b,m=read_case(d,cases,j)
        print(j,np.round([v['gradient'] for v in m],4),np.nanmean(a[:,:,-1,1],axis=0).round(4),(a[:,:,-1,0]>0).sum(0))
if __name__=='__main__':
    if 'pilot' in sys.argv:dev()
    else:launch(TROOT/'transfer',list(plan()),SEED_T)
