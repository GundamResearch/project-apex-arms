"""CQ. Two histories for each independent tape. Donors always come from the other tape."""
from portable import *
from pathlib import Path
import sys,os
from fractions import Fraction
CQ=BH/'exchange'
CAMPAIGN=1358944021
DRAWCODE=3417685
MAIN={'climate':({'force':'dry'},{'force':'wet'}),
      'vegetation':({'force':'wooded'},{'force':'open'}),
      'order':({'force':'historic'},{'force':'reverse'}),
      'signal':({'signal':'stable'},{'signal':'wind'})}
STRESS=MAIN|dict(routes=({'mode':'isolated'},{'mode':'free'}),
       fixed=({'guild':'H0R0'},{'guild':'HR'}),thermal=({'ctrl':dict(thermo=0.)},{'ctrl':dict(thermo=1.)}),
       identity=({},{}))
PRE_T=[0,15,64,131]
POST_T=[0,1,7,15,31,63,95,131]
COLUMNS_CQ=['focal.'+k for k in ['n','kg_body','head','arm','flex','arc','grip','crown','girth','curve','neck','nflex','strong_arm','coverage',
   'learn','retain','prefer','detour','carrion','neural','fresh','shared','pursue','fitness','injury','ratio','dental','held','matched','arrival']]
COLUMNS_CQ+=['rival.'+k for k in ['n','kg_body','head','arm','learn','fresh','shared','fitness']]
COLUMNS_CQ+=[g+'.'+k for g in ('grazer','browser') for k in ('n','kg_body','armor','vigil','escape','diet','birth')]
COLUMNS_CQ+=['food.'+k for k in ('grass','woods','removed','lost','edible','fresh','scav','small','large','temperature','wood','npp')]
PICK=[FIELDS[k] for k in COLUMNS_CQ]
def cells():
    return [dict(D=d,R=r,F=f) for f,r,d in product([0,1],[0,1],[0,1,2])]
def plan(name,block=0,pairs=2048,count=6,width=512,ctrl=None):
    assert block<90 and 2*pairs<=7500 and width%2==0 and 2*pairs%width==0
    return dict(name=name,alternates=list(STRESS[name]),start=CAMPAIGN+100000*block,pre_add=20000,draw=DRAWCODE,positions=count,
        width=width,attempts=pairs,ctrl=ctrl or {},pre=PRE_T,post=POST_T,cells=cells(),report=COLUMNS_CQ,calendar=[132,264],
        genes=AG,budget=FOOD['thin'],source={k:sha(ROOT/'src'/k) for k in
        ('exchange.py','community.py','windows_apex.py','bounded.py','behaviour.h','arena.h','ledger.h','animal.h','lineage.py','habitat.py')})
def settings(plan,i,off,n,before=False):
    v=plan['alternates'][i]
    seed=plan['start']+(plan['pre_add'] if before else 0)+off
    ctrl=FOOD['thin']|INFO[v.get('signal','stable')]|dict(account=1.)|plan['ctrl']|v.get('ctrl',{})
    prey,rival=GUILD[v.get('guild','HR')]
    return [spec(seed=seed+k,start='plains',controls=ctrl,force=v.get('force','historic'),mode=v.get('mode','native'),
                prey=prey,competitor=rival) for k in range(n)]
def summary(s,start,before):
    ticks=np.asarray(PRE_T if before else POST_T)+start
    first=[]
    def visit(sim):
        if sim.index!=start:return
        q=sim.host(sim.fert.reshape(sim.w,sim.d,4)[:,:,0]).copy()
        if before:return
        assert not q[:,1:].any()
        m=sim.host(sim.road[start]).reshape(sim.w,sim.d,sim.d)[:,0]
        assert abs(m.sum(1)-1.).max()<1.e-13
        mass=q[:,0,None]*m
        p=1.-np.exp(-mass/(16384*s.cap))
        v=np.ceil((1<<23)*p-.5)/(1<<23)
        gap=abs((1<<23)*p-.5-np.rint((1<<23)*p-.5))
        assert gap.min()>0.
        first.append(dict(fert=q[:,0],path=m,expected=s.cap*v.sum(1),smooth=s.cap*p.sum(1),margin=gap.min(1)))
    z=s.run(ticks,finish=start+132,visit=visit)
    end=z['terminal'];h=z['qc'];x=z['snapshot']
    pop=np.concatenate([h[...,:4],end[None]],0).sum(2).transpose(1,0,2).astype('u2')
    result=dict(count=pop,last=end.astype('u2'),traits=x[:,:,:,PICK].sum(2).transpose(1,0,2),
                  geography=x[:,:,:,FIELDS['focal.n']].transpose(1,0,2).astype('u2'))
    if first:result.update(first[0])
    metrics=dict(total=h[...,:4].sum((0,1,2)).astype('i8').tolist(),
           maxerr=h[...,7:12].max((0,1,2)).tolist(),duration=132,worlds=s.w)
    assert np.array_equal(result['geography'].sum(2),pop[:,ticks-start,0])
    return result,metrics
def draw(plan,off,slot,n):
    g=np.random.Generator(np.random.Philox([plan['draw'],plan['start'],off]))
    selected=np.flatnonzero(np.arange(64)[None,:]<slot[:,None])
    if len(selected)<n:return None
    return g.permutation(selected)[:n]
def prior(s,p,off,n):
    starts=[];states=[];controls=[];occupied=[]
    before=[];c=s.cap;size=p['positions'];assert c==64
    for i in (0,1):
        t=perf_counter()
        configured(s,settings(p,i,off,n,True));s.span=(0,264)
        starts.append(digest(s.host(s.pool)))
        v,meta=summary(s,0,True)
        f=s.host(s.pool[:,:c]).reshape(n,-1,26)
        who=np.full((n,size),-1,'i4')
        g=np.zeros((n,size,26))
        for j in range(n):
            ix=draw(p,off+j,v['last'][j,:,0],size)
            if ix is not None:
                assert len(np.unique(ix))==size
                who[j]=ix;g[j]=f[j,ix]
        residents=(s.pop[:,:,1:].copy(),s.pool[:,c:].copy())
        states.append(residents)
        occupied.append(digest(s.host(residents[1])))
        v.update(ids=who,stock=g,complete=who[:,0]>=0)
        before.append(v)
        controls.append(meta|dict(wall=perf_counter()-t))
    assert starts[0]==starts[1] or p['alternates'][0].get('guild')!=p['alternates'][1].get('guild')
    valid=before[0]['complete']&before[1]['complete']
    valid&=valid[np.arange(n)^1]
    source={k:np.stack([z[k] for z in before]) for k in before[0]}
    source['valid']=valid;source['seed']=np.arange(n)+p['start']+off+p['pre_add']
    return states,source,dict(before=controls,starts=starts,residents=occupied,
               kept=int(valid.sum()//2),source_hash=digest(source['stock']))
def insert(s,p,off,n,v,cohort,states,strict=True):
    t=perf_counter()
    d,r,f=[v[k] for k in 'DRF'];live=cohort['valid']
    configured(s,settings(p,f,off,n,False));s.span=(0,264)
    count=p['positions'];c=s.cap
    s.pop[:,0,0]=count
    s.call('start_life',s.z*6*c,s.recipe,s.pop,s.seeds,s.params,s.pool)
    raw=s.host(s.pool[::s.d,:count]).copy()
    if strict:
        assert not s.xp.any(s.pool[::s.d,count:c]) and not s.xp.any(s.pop[:,1:,0])
    s.pool[:,c:]=states[r][1];s.pop[:,:,1:]=states[r][0]
    s.pop[:,0,0]=s.xp.asarray(live,'u4')*count
    genes=cohort['stock'][d,np.arange(n)^1].copy() if d<2 else raw.copy()
    genes[~live]=0.
    s.pool[::s.d,:count]=s.xp.asarray(genes)
    s.index=132
    out,metrics=summary(s,132,False)
    expected=cohort['last'][r,:,:,1:].sum(1)
    np.testing.assert_array_equal(out['count'][:,0,1:],expected)
    np.testing.assert_array_equal(out['count'][:,0,0],live*count)
    assert not out['count'][~live,:,0].any() and not out['expected'][~live].any()
    out['seed']=p['start']+off+np.arange(n)
    if d==2:out['naive']=raw
    return out,metrics|dict(wall=perf_counter()-t,first=off,stock=digest(genes),naive=digest(raw))
def savepath(folder,off,j):
    return folder/f'z{off:04d}_{j:02d}.npz'
def checks(a,b):
    assert a.keys()==b.keys()
    worst=0.
    for k,x in a.items():
        y=b[k]
        if x.dtype.kind!='f' or k in ('path','expected','stock','naive'):
            np.testing.assert_array_equal(x,y)
        else:
            w=float((abs(x-y)/np.maximum(1.,abs(y))).max())
            assert w<1.e-9,(k,w)
            worst=max(w,worst)
    return worst
def trial(device,p,indices,n=4):
    s=Expression(device=device)
    v,a,aa=prior(s,p,0,n);arr=[a]
    for j in indices:
        b,bb=insert(s,p,0,n,cells()[j],a,v)
        arr.append(b)
    if p['name']=='identity':
        for k in ('stock','last','traits','geography','count'):np.testing.assert_array_equal(a[k][0],a[k][1])
        same={}
        for i,r in enumerate(indices):
            x=cells()[r]
            for k,b in arr[i+1].items():
                np.testing.assert_array_equal(b,same.setdefault((x['D']==2,k),b))
    return arr
def test():
    t=perf_counter();CQ.mkdir(exist_ok=True,parents=True);reports=[]
    for code,name,idx,n in [(70,'identity',list(range(12)),4),(71,'signal',[0,1,2,5,6,8,10],4),
                    (72,'climate',[0,4,8],2),(73,'order',[1,5,8],2)]:
        p=plan(name,code)
        cpu=trial(False,p,idx,n)
        gpu=trial(True,p,idx,n)
        err=max(checks(a,b) for a,b in zip(cpu,gpu))
        info=dict(group=name,worlds=n*(2+len(idx)),used=int(cpu[0]['valid'].sum()),cells=idx,error=err,wall=perf_counter()-t)
        reports.append(info)
        print(info,flush=True)
    put(CQ/'test.json',dict(checks=reports,seconds=perf_counter()-t))
if __name__=='__main__':test()
