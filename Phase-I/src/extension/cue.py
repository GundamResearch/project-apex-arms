"""Search a timed command within the original ±0.15 activation budget.
Moves over a frozen prefix, re-integrating the entire trajectory for each proposal.
Stops after six rounds with no two-law improvement or reaching the declared horizon.
"""
from frontal import *
import frontal as driver
SEED=1614001
def set_engine():
    driver.BIN=ROOT/'build/cue'
def ancestor(branch):
    if branch==0:return dict(c=None,H=parent(626))
    stage,i=[('tuning',157),('pads',207)][branch-1]
    d=BASE/stage/f'{i:05}_Stan-H0_P_box_original'
    u=readj(d/'commands.json')
    return {k:np.array(u[k]) if u[k] is not None else None for k in ('c','H','pad')if k in u}
def make_options(branch,cue):
    config=ancestor(branch)
    config['H']=np.r_[config['H'],1.12,PERIOD/3.,cue.ravel()]
    return config
def trial(stage,i,conf,law):
    return item(stage,i,target=10.,law=law,**conf)
def verify(branch):
    # At zero cue the archived position, trunk logs and energies must match.
    stage='cue'+str(branch);rest=['tracking','tuning','pads'][branch]
    for law in ['box','disk']:
        def series(path):
            if (path/'sample.npz').is_file():
                with np.load(path/'sample.npz')as q:return q['trunk']
            with np.load(path/'trace.npz')as q:return q['states'][::4,list(q['bodies']).index('Trunk')]
        x=series(BASE/stage/f'00000_Stan-H0_P_{law}_original')
        y=series(BASE/rest/f'{[2,157,207][branch]:05}_Stan-H0_P_{law}_original')
        assert np.array_equal(x,y),(branch,law,x.shape,y.shape,np.max(abs(x-y)))
def run_branch(branch,threads,cycles=38):
    set_engine();stage='cue'+str(branch);se=SEED+branch
    (BASE/stage).mkdir(exist_ok=True)
    rng=np.random.default_rng(se)
    genes=[];rows=[];rank=[];tic=time.perf_counter();best=0.;last=0;chosen=None
    zero=np.zeros((40,2,3))
    for g in range(cycles):
        if g>0 and (g-last>6 or best>=10.):break
        work=[]
        start=len(genes)
        first=max(0,int((best-1.12-.92)*3./PERIOD))if g else 0
        last_slot=min(26,max(first+1,int((best-1.12-.14)*3./PERIOD)))if g else 4
        if g:
            leaders=sorted(rank,key=lambda q:(-q['score'],q['n']))[:10]
            leaders[0]=max(rank,key=lambda q:(q['minimum'],q['score']))
        pop=32 if not g else 16
        for u in range(pop):
            if g==0:
                h=zero.copy()
                slot=1+u%3
                if u:
                    r=rng.normal(0,rng.choice([.04,.12,.29]),size=(2,3));h[slot]=r
                    if u%3==0:h[slot,1]=r[0]
            else:
                donor=leaders[min(9,int(10*rng.random()**2.25))if u>=5 else 0]
                h=genes[donor['n']].copy()
                slot=int(rng.integers(first,last_slot+1))
                if u%3==1:slot=max(0,first-1)
                if u%7==0:slot=last_slot
                sigma=rng.choice([.012,.025,.055,.12,.26,.38])
                change=rng.standard_normal((2,3))*sigma
                if u%6==1:change[1]=change[0]
                if u%6==2:change[1]=-change[0]
                if u%6==3:change[rng.integers(2)]=0
                if u%6==4:change[:,:2]=0
                h[slot]+=change
                if u%4==0:h[slot+1]+=change*rng.normal()
            j=len(genes);genes.append(np.clip(h,-1,1))
            conf=make_options(branch,genes[-1])
            work.extend([trial(stage,j,conf,l)for l in ('box','disk')])
        with Meter(stage+'_%02d'%g,1.)as meter,ThreadPoolExecutor(threads)as pool:
            meter.stage='paired'
            for f in as_completed([pool.submit(solve,c)for c in work]):rows.append(f.result())
        if not g:
            verify(branch)
            print('Zero schedule matches archive',branch,flush=True)
        for i in range(start,len(genes)):
            pair=sorted([q for q in rows if q['number']==i],key=lambda q:q['law'])
            assert len(pair)==2
            a,b=pair
            use=[r['posture'] if not(r['nonconv']or r['route'])else 0. for r in pair]
            sc=[r['score'] for r in pair]
            val=.62*min(use)+.26*min(sc)+.06*sum(sc)-.011*np.linalg.norm(genes[i])
            rank.append(dict(n=i,gen=g,minimum=min(use),box=use[0],disk=use[1],score=val))
        table(BASE/(stage+'.csv'),sorted(rows,key=lambda z:z['id']))
        table(BASE/(stage+'_rank.csv'),rank)
        np.save(BASE/(stage+'_genes.npy'),np.stack(genes),allow_pickle=False)
        champion=max(rank,key=lambda q:(q['minimum'],q['score']))
        if champion['minimum']>best+.01:last=g
        best=champion['minimum']
        print(stage,g,len(rows),champion,round(time.perf_counter()-tic,2),flush=True)
        checkpoint('cue_generation',branch=branch,gen=g,n=len(rows),best=champion['n'],duration=best)
if __name__=='__main__':
    for i in sys.argv[2:]:run_branch(int(i),int(sys.argv[1]))