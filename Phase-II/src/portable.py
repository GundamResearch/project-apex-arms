"""BQ11. Reciprocal establishment with larger replication and nested trait substitutions."""
from home_panel import *
from functools import lru_cache
from moments import decimal
from itertools import product
import json
PORT=HOME/'portable'
PARTS={
 'mass':[0],
 'head_neck':[1,13,14],'legs_tail':[2,10,11,12],'forelimbs':[3,4,5,6],'dentition':[7,8,9],'insulation':[15,16],
 'senses':[17,18],'updating':[19],'memory':[20],'social':[24],
 'preference':[21],'pursuit':[22],'detour':[23],'scavenging':[25]}
GROUPS_H=[list(range(1)),list(range(1,6)),list(range(6,10)),list(range(10,14))]
FLAGS=[sum(1<<v for v in a) for a in GROUPS_H]
assert sorted(sum(PARTS.values(),[]))==list(range(26))
for pos,a in enumerate(GROUPS_H):
    assert sorted(sum([list(PARTS.values())[k] for k in a],[]))==sorted(list(BLOCKS.values())[pos])
FULL=sum(FLAGS)
N=512
SESSIONS=dict(precision=(81,8192,{}),replay=(81,1024,{}),controls=(82,1024,{}),
   zero=(82,1024,dict(spread=0.,mut=0.)),smoothed=(83,1024,dict(account=2.)),
   smaller=(83,1024,dict(mass=.58)),wind=(83,1024,dict(regime='wind')),
   nosocial=(83,1024,dict(social=0.)),nocost=(83,1024,{}),
   norival=(83,1024,dict(guild='H')),census=(83,1024,{}),
   nested=(84,1024,{}),soft=(85,512,dict(account=2.)))
PROBE=[0,31,131,263]
REPORT=['focal.'+a for a in ['n','kg_body','kill','fresh','shared','work','need','fitness','injury','dental','ratio','held','seen','matched']]
def subsets(values):
    return [sum(x for x,a in zip(values,flags) if a) for flags in product([0,1],repeat=len(values))]
def required():
    combinations=set()
    for j,block in enumerate(GROUPS_H):
        for a,b in product(subsets(FLAGS[:j]+FLAGS[j+1:]),subsets([1<<u for u in block])):
            combinations.add(a+b)
    assert len(combinations)==480
    return sorted(combinations,key=lambda q:(q not in (0,FULL),q))
def design0(label):
    block,n,q=SESSIONS[label]
    if label in ('nested','soft'):ids=required();arms=['whole']
    else:ids=[-1,FULL,0];arms=['whole','never'] if label=='precision' else ['whole']
    return dict(group=label,block=block,pairs=n,width=N,pre=132,post=264,tapes=[0,50000] if label=='replay' else [0],
          overrides=q,conditions=[dict(policy=p,mask=k) for p,k in product(arms,ids)],
          parts=PARTS,macro=GROUPS_H,genes=AG,columns=REPORT,ticks=PROBE,sampling=SAMPLE_KEY,
          multiplicity=42 if label in ('nested','soft') else (12 if label=='precision' else 1))
def params(label,policy):
    b,n,d=SESSIONS[label]
    return dict(label=label,arm=policy,block=b,sequence='cycle',ninit=6)|d
@lru_cache
def free_social():
    # The expression engine in policy 'whole' needs no controller rewrite.
    # Omit the two current social surcharges in both guilds. Retain neural mass.
    code=rewrite(program(('assay.h','arena.h','ledger.h','snapshot.h'),False,24,64,len(KEYS)))
    old='const R *p=pars+NP*w;';assert code.count(old)==1
    code=code.replace(old,'const R *p=pars+NP*(w+(k==0?patches/DEM:0));')
    for v in ['.032*sq(g[24])','.026*g[24]']:
        assert code.count(decimal(v))==1
        code=code.replace(decimal(v),'r(0.)')
    return gpu(code,['encounter'])[0]
def prepare_sample(s,label,offset,n):
    t=perf_counter();cfg=params(label,'whole')
    ks=[replace(q,start='plains') for q in worlds(cfg,offset,n,True)]
    configured(s,ks);s.span=(0,264)
    if label=='nosocial':s.params[s.w:,PARAM.index('social')]=0.
    before=s.run([0,131],finish=132)
    c=s.cap;q=before['qc'];cnt=before['terminal'][:,:,0]
    mask=np.arange(c)[None,None,:]<cnt[:,:,None]
    ok=mask.sum((1,2))>=6
    use=ok&ok[np.arange(n)^1]
    faces=s.host(s.pool[:,:c]).reshape(n,-1,26)
    ix=np.full((n,6),-1,'i4')
    stock=np.zeros((n,6,26))
    for i in np.flatnonzero(use):
        gen=np.random.Generator(np.random.Philox([SAMPLE_KEY,cfg['block'],offset+int(i)]))
        ix[i]=gen.permutation(np.flatnonzero(mask[i].ravel()))[:6]
        stock[i]=faces[i,ix[i]]
    counts=s.pop[:,:,1:].copy();res=s.pool[:,c:].copy()
    init(s,cfg,offset+(50000 if label=='replay' else 0),n)
    naive=s.host(s.pool[::s.d,:6]);naive[~use]=0.
    audit=dict(key=ks[0].seed,first=offset,subjects=n,seconds=perf_counter()-t,initial=digest(stock),naive=digest(naive),
               sites=digest(before['terminal']),breeders=q[...,:4].sum((0,1,2)).tolist(),max_err=q[...,7:12].max((0,1,2)).tolist())
    save=dict(census=before['terminal'].astype('u2'),used=use,seats=ix,stock=stock,naive=naive)
    return (counts,res),save,audit
def transplant(s,label,a,offset,n,field,store):
    t=perf_counter()
    seed=init(s,params(label,a['policy']),offset+(50000 if label=='replay' else 0),n)
    c=s.cap
    if label!='controls':
        s.pop[:,:,1:]=field[0]
        if label=='census':s.call('start_life',s.z*6*c,s.recipe,s.pop,s.seeds,s.params,s.pool)
        else:s.pool[:,c:]=field[1]
    live=store['used']
    s.pop[:,0,0]=s.xp.asarray(live,'u4')*6
    code=a['mask']
    if code==-1:g=store['stock']
    else:
        u=store['stock'][np.arange(n)^1];g=store['naive'].copy()
        for j,cols in enumerate(PARTS.values()):
            if (code>>j)&1:g[:,:,cols]=u[:,:,cols]
    s.pool[::s.d,:6]=s.xp.asarray(g)
    p0=[]
    def first(s):
        if s.index==0:p0.append(expected_first(s))
    z=s.run(PROBE,visit=first)
    q=z['qc'];p=p0[0];y=q[...,0].sum(2).T
    assert np.array_equal(y[:,0],live*6)
    if label!='controls':np.testing.assert_array_equal(q[0,:,:,1:4],store['census'][:,:,1:])
    assert not y[~live].any() and not p[~live,0].any()
    tr=z['snapshot'].sum(2)[:,:,[FIELDS[k] for k in REPORT]].transpose(1,0,2)
    terminal=z['terminal'].sum(1)
    out=dict(terminal=terminal.astype('u2'),initial=p[:,0],smooth=p[:,1],votes=p[:,2],
             exposure=y.sum(1).astype('u4'),early=y[:,32].astype('u2'),start=tr[:,0],last=tr[:,-1].astype('f4'))
    if label not in ('nested','soft'):out|=dict(population=y.astype('u2'),mid=tr[:,1:3].astype('f4'))
    meta=dict(key=seed,first=offset,subjects=n,seconds=perf_counter()-t,genotype=digest(g),gap=float(p[:,3].min()),
         breeders=q[...,:4].sum((0,1,2)).tolist(),max_err=q[...,7:12].max((0,1,2)).tolist())
    assert meta['gap']>0.
    return out,meta
def file(label,offset,cell=None):
    return PORT/label/('p%05d_%s.npz'%(offset,'pre' if cell is None else ('c%03d'%cell)))
def test():
    # New code on previously recorded BQ7 keys. Six placements per host.
    s=Expression()
    SESSIONS['check']=(61,1024,{})
    field,store,meta=prepare_sample(s,'check',0,N)
    card=HOME/'core'/'prior_shared_0000.npz'
    with np.load(card) as f:
        np.testing.assert_array_equal(store['stock'],f['stock'])
        np.testing.assert_array_equal(store['seats'],f['addresses'])
    for j,(p,k) in enumerate(product(['whole','never'],[-1,FULL,0])):
        o,m=transplant(s,'check',dict(policy=p,mask=k),0,N,field,store)
        with np.load(home_file(HOME/'core',j,0)) as x:
            np.testing.assert_array_equal(o['initial'],x['expected'][:,0])
            np.testing.assert_array_equal(o['population'],x['counts'][:,:-1,0])
            np.testing.assert_array_equal(o['terminal'],x['counts'][:,-1])
        print(j,p,k,'old=replay',flush=True)
    SESSIONS.pop('check')
    print('free',free_social().num_regs,flush=True)
if __name__=='__main__':test()
