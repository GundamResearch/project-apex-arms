"""BJ2 independent accounting in NumPy/Python.

Reconstruct each settlement from recorded catch tickets. Independently draw the
near-wall mutant/immigrant offspring from first principles. We do not use the C
or GPU implementations of metabolism, harvesting, mutation or CDF selection to
compute these reference quantities. Attack mechanics are audited separately.
"""
import math
from validation import *
from scipy.special import expit
from regional import configured
M=2**32
def tape(seed,region,time,slot,word):
    x,y,z,w=[np.asarray(q,dtype=np.uint64) for q in [word,slot,time,region]]
    for nr in range(10):
        a=x*0xd2511f53
        b=z*0xcd9e8d57
        x,y,z,w=(b>>32)^y^((seed+nr*0x9e3779b9)%M),b%M,(a>>32)^w^((seed//M+nr*0xbb67ae85)%M),a%M
    return np.stack(np.broadcast_arrays(x,y,z,w),-1)
def prob(v):return ((v>>9).astype('d')+.5)/8388608
def fold(a,m):
    base,lo,hi,sigma=a.T
    live=sigma>0
    interval=(hi-lo)[live]
    # reflect by repeatedly mirroring an overshoot. Inputs here are bounded by two widths.
    u=m[...,live]
    u=np.maximum(u,2*lo[live]-u)
    u=np.minimum(u,2*hi[live]-u)
    assert np.all((u>=lo[live])&(u<=hi[live]))
    m[...,live]=u
    return m
def variants(r,seed,z,t,off,n,channel,parent=None,scale=1.):
    m=len(r)
    v=tape(seed,z,t,np.arange(off,off+n)[:,None],channel+np.arange(0,m,4))
    u=v.reshape(n,((m+3)//4)*4)[:,:m]
    g=np.broadcast_to(r[:,0],(n,m)) if parent is None else parent
    d=(u%65536).astype('d')-(u//65536).astype('d')
    return fold(r,g+d*.00003737624729588589*(r[:,3]*scale))
class Checks:
    def __init__(self):
        self.rows={}
    def __call__(self,label,observed,mirror,tol=1e-11):
        a,b=np.broadcast_arrays(np.asarray(observed,float),np.asarray(mirror,float))
        if not a.size:return
        err=abs(a-b)
        rel=float(np.max(err/(1+abs(b))))
        peak=float(err.max())
        if not np.isfinite(rel) or rel>tol:
            k=np.unravel_index(np.argmax(err/(1+abs(b))),err.shape)
            raise AssertionError((label,rel,peak,k,float(a[k]),float(b[k])))
        x=self.rows.setdefault(label,dict(test=label,comparisons=0,max_abs=0.,max_scaled=0.,tolerance=tol))
        x['comparisons']+=a.size;x['max_scaled']=max(x['max_scaled'],rel);x['max_abs']=max(x['max_abs'],peak)
def check_initial(q,sim,W):
    X=sim.host(sim.pool);N=sim.host(sim.pop)
    regs=sim.host(sim.recipe);cap=sim.cap
    for i,a in enumerate(W):
        for z in range(sim.d):
            tab=X[i*sim.d+z]
            for k,(j,c) in enumerate(zip([0,1,2,4],[1,1,2,2])):
                n=int(N[i,z,k]);g=tab[j*cap:(j+c)*cap]
                q('initial inactive',g[n:],0.,0.)
                if not n:continue
                spread=dict(a.controls).get('spread',1.)
                y=variants(regs[i,k],a.seed,z,2**32-1,j*cap,n,500,scale=spread)
                q('standing variation',g[:n],y)
def physiology(q,g,o,env,p):
    if len(g)==0:return
    a=an.tensor(g[:,:25])
    s=np.exp(g[:,0]/3)
    b,ar,hk,cl,th,tl,ty,nl,nm,fl,v,f=np.exp(g[:,[1,5,6,7,8,10,11,13,14,16,17,18]].T)
    x=armarea()
    w=a['w']
    mass=a['kg']
    af=x[0]*b**1.333333333+x[1]*nl*np.sqrt(b*(1+.588*(nm-1)))+(x[2]+x[5]+x[7])*w**.6666666667+x[3]*tl*ty+x[4]*np.exp(g[:,3]+.5*g[:,4])+x[6]*np.sqrt(w*np.exp(g[:,2]+an.DISTAL*g[:,0]))
    scale=p['surface']*s**2*af
    q('adult mass',o[:,34],mass)
    q('exposed area',o[:,25],scale)
    loft=.009*fl/.055
    cover=expit(g[:,15])*p['insulation']
    heat=[(1-cover)*u+cover/(1/u+loft) for u in [1.85,9.5]]
    fmr=a['fmr_lo']**(1.-p['fmr'])*a['fmr_hi']**p['fmr']
    W=.78*fmr*1e6/86400
    woods=np.clip((env[25]-.5)*p['foliage']+.5,0.,1.)
    delta=35-env[:12]-2.2*(1-woods)
    rain=env[12:24]*p['rain']
    C=np.maximum(0.,(scale*heat[0]/W)[:,None]*delta-1.).mean(-1)*p['thermo']
    H=np.maximum(0.,1.-scale[:,None]/W[:,None]*(np.where(delta>0.,heat[1][:,None],heat[0][:,None])*delta+(18+20*rain/(rain+55)))).mean(-1)*p['thermo']
    q('seasonal compensation',o[:,[26,27]],np.stack([H,C],1))
    v1,v2,social=g[:,[19,20,24]].T
    neural=(.017*v**2+.015*f**2+(.065*v1**2+.042*v2**2)*p['mindcost']+.032*social**2)*p['neuro']
    cost=(2.25*a['pc']/mass+.003*ar**2+.002*hk**2)*p['armcost']+.36*(a['muscle']/mass-.5)+.90*a['coat']/mass+.002*th**2*cl
    q('neural cost',o[:,33],neural)
    q('daily expense',o[:,24],fmr*(.86+neural+cost+.83*C+.16*H))
def settlement(q,sim,W):
    pop=sim.host(sim.pop).astype(int);pool=sim.host(sim.pool)
    U=sim.host(sim.weight)
    ev=sim.host(sim.env[sim.index//sim.clock])
    adult=sim.host(sim.report);eats=sim.host(sim.forage);tab=sim.host(sim.bill)
    V=sim.host(sim.victim);B=sim.host(sim.claim);stored=sim.host(sim.hits)
    t=sim.turns;c=sim.cap
    total=0;overlap=0;social=0
    for w,u in enumerate(W):
        cfg=DEFAULT|dict(u.controls)
        for z in range(sim.d):
            loc=w*sim.d+z
            n,r,a,b=pop[w,z]
            predator=np.r_[np.arange(n),np.arange(r)+c]
            cohort=np.r_[np.arange(a),np.arange(b)+2*c]
            herbi=cohort+2*c
            genes=pool[loc,herbi,:HQ];food=eats[loc,cohort];x=ev[w,z]
            m,shield,alert,move,browse=genes.T
            kg=1000*np.exp(m)
            need=np.exp(.75*m)*(1+.23*shield**2+.17*alert**2+.24*move**2)
            resource=np.exp(.75*m)*(1-.18*alert)*(1-.08*shield)
            votes=np.array([resource*(1-browse)**1.25,resource*browse**1.25*np.exp(.145*m)])
            woody=np.clip(.5+(x[25]-.5)*cfg['foliage'],0.,1.)
            prod=cfg['capacity']*x[27]*(x[24]*cfg['resource']/1000)**.64
            area=2*c*prod*np.array([.90*(1.55-1.1*woody),1.75*(.45+1.1*woody)])
            obtained=area[:,None]*votes/(.28*c+votes.sum(1,keepdims=True))
            q('available plants',tab[loc,:2],area)
            q('diets and mass',food[:,[0,4,5,6,7]],np.c_[kg,votes.T,need,obtained.sum(0)])
            q('plant flows',tab[loc,2:4],obtained.sum(1))
            target=V[loc][:,predator];budget=B[loc][:,predator];yes=target>=0
            q('legal victim',np.isin(target[yes],cohort),True,0.)
            ledger=np.bincount(target[yes],minlength=4*c)
            q('independent hit count',ledger,stored[loc],0.)
            k=ledger[cohort];total+=len(k);overlap+=sum(k>1)
            herd=cfg['herd']
            # Equivalent to the closed form, computed by geometric iteration per number of tickets.
            alive=.99*np.exp(k*np.log1p(-1/herd))
            natural=.01*herd*kg
            removed=(.99-alive)*kg*herd
            q('prey survival',food[:,1],alive)
            q('prey mortality',food[:,3],natural+removed)
            q('residual budget',tab[loc,4:6],(natural+removed).sum()*np.array([1.,.62]))
            received=obtained.sum(0)/need
            drag=.23*max(0.,(3-x[28])/22)**2*(kg/1800)**(-.18)+.12*max(0.,(x[28]-25)/12)**2*(kg/1800)**.18
            output=alive*(.04+4.35*received/(.92+received))*np.exp(-cfg['thermo']*drag)
            q('prey reproductive weight',food[:,8],output)
            grant=np.zeros(4*c);ceiling=np.zeros(4*c)
            grant[cohort]=removed/(np.maximum(k,1.)*kg)
            ceiling[cohort]=kg*.62
            q('ticket cap',np.maximum(0.,budget-ceiling[target]),0.,1.e-8)
            fresh=(budget*grant[target]).sum(0)
            rec=adult[loc,predator]
            q('successful attacks',rec[:,5],yes.sum(0),0.)
            q('paid intake',rec[:,36],fresh)
            q('initial guild intake',rec[:,23],(budget*grant[target]*(target<2*c)).sum(0))
            q('ticket demand',rec[:,6],budget.sum(0))
            q('reconstructed demand',rec[:,29],rec[:,24]*cfg['days']*t+rec[:,7])
            if len(rec):
                bid=cfg['scav']*rec[:,35]
                if cfg['account']<.5:bid*=rec[:,29]/an.MEAT
                else:bid*=cfg['bid']*t*cfg['days']*(rec[:,34]/an.M0)**cfg['bid_exp']
                room=.62*(natural+removed).sum()-fresh.sum()
                pool0=cfg['excess']*.52*room
                secondary=bid*min(1.,pool0/max(1.e-8,bid.sum()+2*c*22*t*cfg['sink']))
                q('carrion share',rec[:,37],secondary)
                q('ledger totals',tab[loc,6:10],[fresh.sum(),bid.sum(),secondary.sum(),room-secondary.sum()])
                assert np.all(secondary>=0.) and room+1e-7>=sum(secondary)
                adeq=(fresh+secondary)*an.MEAT/rec[:,29]
                charge=cfg['hazard']*(rec[:,8]+rec[:,9])*24/t+rec[:,32]+rec[:,28]+cfg['crowd']*.12*(n+r)/c
                fitness=cfg['fecund']*4.25*adeq/(.85+adeq)*np.exp(-charge)*(rec[:,34]/an.M0)**(-cfg['maturation'])
                q('predator resource adequacy',rec[:,30],adeq)
                q('predator reproductive weight',rec[:,31],fitness)
                physiology(q,pool[loc,predator],rec,x,cfg)
                if cfg['contact']==0:q('arms disabled',rec[:,[12,14,17]],0.,0.)
                if cfg['learning']==0:q('learner disabled',rec[:,16],0.,0.)
                q('posterior to perception',rec[:,19]+rec[:,21],rec[:,0],0.)
                q('route audit',rec[:,20]+rec[:,22],rec[:,15],0.)
            else:fitness=np.array([])
            proxy=np.zeros(c*6)
            proxy[predator]=fitness;proxy[herbi]=output
            q('integer parent weights',U[loc],np.floor(16384*np.clip(proxy,0.,128.)+.5),0.)
    assert overlap>0
    return int(total),int(overlap)
def birth(q,sim,W):
    """Replay count, migration, both parents, segregation and mutation in pure Python."""
    cap=sim.cap;cost=sim.host(sim.weight);N=sim.host(sim.pop).astype(int)
    cells=sim.d;R=sim.host(sim.recipe);g=sim.host(sim.pool)
    total=sim.host(sim.fert).reshape(len(W),cells,4);age=sim.index
    P=sim.host(sim.road[age//sim.clock])
    sim.evolve()
    fresh=sim.host(sim.pool);B=sim.host(sim.pop);cross=sim.host(sim.arrived)
    q('mass conserving route operator',P.sum(-1),1.)
    assert P.min()>=0
    for i,w in enumerate(W):
        p=DEFAULT|dict(w.controls)
        for z in range(cells):
            for k,(j,c) in enumerate(zip([0,1,2,4],[1,1,2,2])):
                A=cap*j;C=cap*c
                old=N[i,z,k]
                index=i*cells+z
                q('origin weight',total[i,z,k],cost[index,A:A+old].sum(),0.)
                pools=P[i,:,z]*total[i,:,k]
                cumulative=np.cumsum(pools)
                seed=w.seed
                prob0=-np.expm1(-cumulative[-1]/(16384*C))
                count=np.sum(prob(tape(seed,z,age,A+np.arange(C),7001)[:,0])<prob0)
                q('recruitment draw',B[i,z,k],count,0.)
                q('empty slots',fresh[index,A+count:A+C],0.,0.)
                if not count:
                    q('empty migration',cross[i,z,k],0.,0.);continue
                rr=tape(seed,z,age,A+np.arange(count),7002)
                alt=tape(seed,z,age,A+np.arange(count),7003)
                area=np.searchsorted(cumulative,prob(rr[:,0])*cumulative[-1],side='right')
                q('migrant count',cross[i,z,k],np.sum(area!=z),0.)
                assert np.all(pools[area]>0)
                loci=NG if k<2 else HQ
                first=((rr[:,3,None]>>np.arange(loci,dtype=np.uint64))&1).astype(bool)
                first[prob(alt[:,0])<p['linkage']]=False
                child=np.zeros((count,loci))
                for par in np.unique(area):
                    ii=area==par;nn=N[i,par,k];s=i*cells+par
                    u=rr[ii,1:3]
                    if p['neutral']>.5:mates=(u*int(nn))>>32
                    else:
                        roll=cost[s,A:A+nn].cumsum(dtype='u8')
                        mates=np.searchsorted(roll,(u*roll[-1])>>32,side='right')
                    assert (mates<nn).all()
                    pair=g[s,A+mates,:loci]
                    child[ii]=np.where(first[ii],pair[:,0],pair[:,1])
                y=variants(R[i,k,:loci],seed,z,age,A,count,7020,child,p['mut'])
                q('offspring inheritance',fresh[index,A:A+count,:loci],y)
                q('unencoded slots',fresh[index,A:A+count,loci:],0.,0.)
    return int(cross.sum())
def stress(device=False):
    q=Checks()
    W=[
     spec(seed=77385463542233,controls=dict(account=1.,excess=.25,contact=0.,mut=1.3,learning=0.,days=5.),mode='shelf',start='west'),
     spec(seed=829453132,controls=dict(account=0.,thermo=.58,linkage=1.,neutral=1.,disp=.4),mode='free',start='wide'),
     spec(seed=999871,prey=False,competitor='fixed',stage='base',controls=dict(account=2.,maturation=.25,mut=.4),mode='native'),
     spec(seed=3188552,competitor='absent',start='empty',controls=dict(account=1.),mode='isolated'),
     spec(seed=108055132,controls=dict(account=1.,scav=0.,excess=0.,flip=1.,contrast=2.,spread=1.7),variant='noscan',mode='isolated'),
     spec(seed=559034566,controls=dict(account=1.,excess=.01,bid_exp=.667,herd=5.,mut=2.,disp=.34,fecund=.6),variant='pfloor+floor',mode='free')]
    s=Simulator(device=device,cap=32)
    configured(s,W)
    q('published RNG vector',tape(0,0,0,0,0),[0x6627e8d5,0xe169c58d,0xbc57ac4c,0x9b00dbd8],0.)
    check_initial(q,s,W)
    labels=[];totals=[]
    for i in range(5):
        if i==2:
            s.pop[1,:,2]=0
            s.pop[4,:,2:]=0
            s.pop[1,5,:]=0
            # Dead gene values stay in memory. Attempt to catch leaks into sensing or recruitment.
        if i==3:
            # Simulate a local resource collapse and ensure no births through a zero network.
            s.pop[4,0,:]=0
        s.feed()
        totals.append(settlement(q,s,W))
        # feed twice at fixed counters to check reset and accumulation, including field learning.
        before=s.host(s.report)
        s.feed()
        q('experience reset',s.host(s.report),before,0.)
        labels.append(birth(q,s,W))
        if i>=2:q('whole prey loss',s.host(s.pop)[1,:,2],0.,0.)
        if i>=3:q('empty isolate',s.host(s.pop)[4,0,:],0.,0.)
    assert sum(labels)>0
    return list(q.rows.values()),dict(moves=labels,prey_and_repeated=totals)
def social_pair():
    # Same experience until the first previous action is observed. Compare to sham.
    sims=Simulator(device=False,cap=32)
    w=[]
    for learn,social in [(1.,1.),(1.,0.),(0.,1.),(0.,0.)]:
        p=G0.copy();p[[19,20,24]]=[.65,.9,.99]
        w.append(spec(seed=87654321,founder=tuple(p),controls=dict(learning=learn,social=social,contrast=2.,account=1.),start='wide'))
    sims.allocate(w);sims.pop[...,:2]=7;sims.feed()
    y=sims.report.reshape(4,8,2,32,-1)[:,:,:,:7,:]
    # Compare only the hunting phase. A change to group sharing can alter net adequacy.
    idx=[i for i in range(30) if i!=23]
    x=y[...,:6,:][...,idx];u=y[...,6,:][...,idx]
    assert np.array_equal(x[2],x[3]) and np.array_equal(u[0],u[1])
    changed=np.any(x[0]!=x[1],axis=-1)
    assert np.sum(changed)>0
    return dict(pairs=int(changed.size//2),actors_different=int(np.sum(changed)),unpaired_different=0,learning_off_different=0)
def check():
    rows=[];summaries={}
    for device in (False,True):
        r,v=stress(device)
        key='gpu' if device else 'cpu'
        rows.extend(dict(backend=key,**a) for a in r)
        summaries[key]=v
        print(key,len(r),sum(u['comparisons'] for u in r),max(u['max_scaled'] for u in r),flush=True)
    summaries['signal']=social_pair()
    print(summaries,flush=True)
    put(BJ/'independent.json',summaries)
    dump(BJ/'independent.csv',rows)
if __name__=='__main__':check()
