"""BM. Move the same gateway windows. Assess terrestrial and habitat uncertainty."""
from branches import *
from habitat import SCENARIOS,TICKS,graphs
BM=BH/'geography'
BM2=BH/'shadow'
SEED_BM=636000142
FORCE_INFO=['ordinary','stable']
BASE=['native','diagonal','shelf','flood','free','isolated']
ALT=['shelf_map','flood_map','shelf_land','flood_land','front','back','spaced','cut','polar','ancient','more','less','west_founder','north_founder','wide_founder']
def designs():
    for block,(food,r) in enumerate(product(FOOD,FORCE_INFO)):
        for climate in SCENARIOS:
            for lane in BASE+(ALT if climate=='historic' else []):
                extreme=lane.split('_')[0]
                study='shore' if extreme in ['shelf','flood'] else 'timing' if lane in ['cut','front','back','spaced','ancient','polar'] else 'context'
                yield dict(block=block,food=food,regime=r,force=climate,rule=lane,study=study)
def movement(rule):
    return .02 if rule=='less' else .16 if rule=='more' else .04
def initialize(r,j):
    rule=r['rule']
    start=rule.split('_')[0] if rule.endswith('_founder') else 'plains'
    graph=rule if rule in BASE else rule.split('_')[0] if rule.endswith('_land') else 'native'
    return spec(seed=SEED_BM+int(r['block'])*100000+j,mode=graph,start=start,force=r['force'],
         controls=dict(account=1.,disp=movement(rule))|FOOD[r['food']]|INFO[r['regime']])
def rebalance(y):
    i=np.arange(8)
    y[:,i,i]=0.
    y[:,i,i]=1.-y.sum(2)
    assert y.min()>=0. and abs(y.sum(2)-1.).max()<1.e-14
    return y
def restore(route):
    result=route.copy()
    result[:,:6,6:]=result[:,6:,:6]=0.
    return rebalance(result)
def any_cross(q):
    return q[:,:6,6:].sum((1,2))>0.
@lru_cache(maxsize=128)
def pathway(rule,forcing='historic',clock=1):
    core=routes('native',movement(rule),clock,forcing,list(range(8)))
    if rule in BASE:return routes(rule,movement(rule),clock,forcing,list(range(8)))
    if rule.endswith('_map'):return routes(rule.split('_')[0],.04,clock,forcing,list(range(8)))
    if rule.endswith('_land') or rule.endswith('_founder') or rule in ('more','less'):return core
    q=restore(core)
    active=any_cross(core);w=active.sum()
    before=np.flatnonzero(active)
    if rule in ['front','back','spaced']:
        idx={'front':np.arange(w),'back':np.arange(264-w,264),'spaced':np.rint(np.linspace(0,263,w)).astype(int)}[rule]
        assert len(set(idx))==w
        q[idx,:6,6:]=core[before,:6,6:]
        q[idx,6:,:6]=core[before,6:,:6]
        q=rebalance(q)
        assert np.max(abs(q.sum(0)-core.sum(0)))<1.e-10
        assert np.array_equal(q[any_cross(q),:6,6:],core[active,:6,6:])
        assert np.array_equal(q[any_cross(q),6:,:6],core[active,6:,:6])
    elif rule in ('polar','ancient'):
        # Only a passage between two gateway demes. A transfer stress, not a real dispersal pulse.
        if rule=='ancient':
            active=(abs(TICKS-65.5)<=.5)|(abs(TICKS-58.)<=.5)
        q[active,5,6]=core[before,5,6].mean()
        q[active,6,5]=core[before,6,5].mean()
        q=rebalance(q)
    elif rule!='cut':raise ValueError(rule)
    return q
def switch(s,rows,rep):
    assert s.w==len(rows)*rep and s.d==8
    for j,r in enumerate(rows):
        rule=r['rule']
        if rule in BASE:continue
        m=pathway(rule,r['force'],s.clock)
        s.road[:,j*rep:(j+1)*rep]=s.xp.asarray(m[:,None],s.dt)
def routes_check():
    rows=[]
    for r in list(designs())[:(len(SCENARIOS)*len(BASE)+len(ALT))]:
        k=r['rule'];q=pathway(k,r['force'])
        if k in BASE:
            a=initialize(r,0)
            np.testing.assert_array_equal(q,prepare(a,64,1,KEYS)[-1])
        act=any_cross(q)
        lo,hi=(0.,0.) if not act.any() else (min(TICKS[act]),max(TICKS[act]))
        rows.append(dict(rule=k,force=r['force'],gates=int(act.sum()),youngest=lo,oldest=hi,
               exposure=q[:,:6,6:].sum(),reverse=q[:,6:,:6].sum(),row_error=abs(q.sum(2)-1).max(),
               seed=initialize(r,0).seed))
    return pd.DataFrame(rows)
class Geographic(Endpoints):
    names=Endpoints.names+tuple('world_'+v for v in ('arrival_step_preterminal','opportunities_occupied','longest_east','east_spells','asia_sum','first_alaska','max_east','regions_visited','zero_steps'))
    def __init__(self,s):
        super().__init__(s)
        self.tracks=s.xp.empty((s.steps,s.w,8),dtype='u2')
    def __call__(self,s):
        self.tracks[s.index]=s.pop[:,:,0]
        if s.index+1!=s.steps:return
        super().__call__(s)
        track=s.host(self.tracks).astype(int)
        east=track[:,:,6:].sum(axis=2)
        pos=east>0
        head=np.where(pos.any(0),np.argmax(pos,0),-1)
        alaska=track[:,:,5]>0
        head_a=np.where(alaska.any(0),np.argmax(alaska,0),-1)
        changes=np.diff(np.concatenate([np.zeros_like(pos[:1]),pos],0).astype('i1'),axis=0)
        starts=(changes==1).sum(0)
        t=np.arange(s.steps)[:,None]+1
        length=(t-np.maximum.accumulate(np.where(pos,0,t),axis=0)).max(0)
        self.out=np.column_stack([self.out,head,pos.sum(0),length,starts,east.sum(0),head_a,east.max(0),
               (track.max(0)>0).sum(1),(track.sum(2)==0).sum(0)])
def run():
    BM.mkdir(parents=True,exist_ok=True)
    rr=routes_check();rr.to_csv(BM/'gateways.csv',index=False)
    print(rr[rr.force=='historic'][['rule','gates','exposure','oldest','youngest']].round(4).to_string(index=False),flush=True)
    # Regional counts are kept at 11 positions. Clocks of first entry and uninterrupted stays use all 264 turns.
    vals=['focal.'+v for v in ['n','mass','head','arm','flex','arc','grip','learn','retain','carrion','held','fresh','shared','hot','cold','coverage','kg_body']]
    vals.extend(g+'.'+k for g in GUILDS[1:] for k in ['n','kg_body'])
    reg=['focal.n','focal.kg_body','focal.arrival','rival.n','grazer.n','browser.n']
    run_panel(BM,list(designs()),initialize,128,[0,9,39,79,93,113,133,159,199,239,263],vals,reg,384,Geographic,switch)
if __name__=='__main__':run()
