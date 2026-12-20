"""CS4. Histories and grain-by-rate effects. All outcomes include extinctions."""
from grain import *
from exchange_panel import restore
from scipy.stats import t as Student
def validate_manifest():
    q=get(MIX/'checks.json')
    assert q['nochange'] and len(q['worlds'])==36 and q['source']==hashlib.sha256(source_g().encode()).hexdigest()
def sample():
    validate_manifest()
    s=None;t0=perf_counter()
    with Meter(1.) as met:
        stamp=met.stamp.replace(':','-')
        for p in names_g():
            key=p['key'];name=MIX/key;name.mkdir(exist_ok=True,parents=True)
            path=name/'plan.json'
            if path.exists():assert get(path)==p
            else:put(path,p)
            pin=sha(path);start=len(met.records);ts=perf_counter()
            n=p['width'];fresh=0
            assert p['trials']%n==0
            tot=0
            for off in range(0,p['trials'],n):
                a=slot(name,off,-1)
                test=restore(a,pin,off,-1)
                if not test:
                    if s is None:s=Population()
                    met.active=key
                    d,u=one_tape(s,p,off,n)
                    checkpointer(a,u|dict(design=pin,first=off,cell=-1),d)
                    test=restore(a,pin,off,-1);fresh+=1
                    print('CS4',key,off,u['last'],round(u['wall'],2),round(perf_counter()-t0,1),flush=True)
                tot+=test['last']
            if fresh and met.records[start:]:dump(name/('trace_'+stamp+'.csv'),met.records[start:])
            print('checked',key,tot,fresh,round(perf_counter()-ts,2),flush=True)
    put(MIX/('device_'+stamp+'.json'),dict(seconds=perf_counter()-t0,device=model(),meter=met.stats()))
def natural(p):
    folder=MIX/p['key'];file=folder/'plan.json'
    assert get(file)==p
    sig=sha(file);full=[];work=[]
    for off in range(0,p['trials'],p['width']):
        f=slot(folder,off,-1);h=restore(f,sig,off,-1)
        assert h and h['worlds']==p['width']
        with np.load(f,allow_pickle=False) as a:d={k:a[k] for k in a}
        np.testing.assert_array_equal(d['seed'],p['seed']+p['pre_add'][0]+off+np.arange(h['worlds']))
        np.testing.assert_array_equal(d['donor_final'].sum(1),d['donor'][:,-1])
        np.testing.assert_array_equal(d['donor'][:,132,0]>=6,d['eligible'])
        np.testing.assert_array_equal(d['donor'][:,:264].sum((0,1)),h['total'])
        assert d['eligible'].sum()==h['eligible']
        assert np.sum(d['donor'][:,-1,0]>0)==h['last']
        assert max(h['maxerr'])<1.e-9
        work.append(h);full.append(d)
    d={k:np.concatenate([o[k] for o in full]) for k in full[0]}
    y=d['donor'];last=observe_last(d)
    z={}
    for j,g in enumerate(GUILDS):
        z[g+'.terminal']=(y[:,-1,j]>0)*1.
        z[g+'.census']=y[:,-1,j].astype(float)
        z[g+'.time']=(y[:,:264,j]>0).mean(1)
        z[g+'.abundance']=y[:,:264,j].mean(1)
    for j,e in enumerate(NATURAL):z['focal.'+e]=last[:,j]
    z['focal.eligible']=d['eligible']*1.
    total=np.sum([h['total'] for h in work],axis=0)
    meta=dict(panel=p['key'],worlds=len(y),opportunities=int(sum(total[:2]))*24,adults=total.tolist(),
              residual=float(max(max(h['maxerr']) for h in work)),wall=float(sum(h['wall'] for h in work)),
              design=sig,hashes={k:hasher(u) for k,u in d.items()})
    trajectory=np.concatenate(((y>0).sum(0),y.sum(0)),1)
    return z,meta,physical(p['key'],d),trajectory
def score():
    a={};work=[];stats0=[];samples=[];diff=[];growth=[];curves=[]
    for p in names_g():
        k,g=p['numerator'],p['grain']
        z,m,w,c=natural(p)
        if k in (0,8) and g!='event':assert m['hashes']==baseline
        elif g=='event':baseline=m['hashes']
        work.append(m);growth.append(w)
        for ix,r in enumerate(c):
            curves.append(dict(grain=g,numerator=k,index=ix,**{t+'.'+kind:int(r[i+4*j])
                for i,t in enumerate(GUILDS) for j,kind in enumerate(['present','abundance'])}))
        a[g,k]=z
        print('grain',g,k,len(z['focal.terminal']),w['last'],w['rival_final'],flush=True)
        for name,vec in z.items():
            rec=dict(grain=g,numerator=k,measure=name)
            stats0.append(rec|stats(vec,1))
            if g!='event' and k not in (0,8):
                x=a['event',k][name]
                cnt=21 if name=='focal.terminal' else 21*(len(z)-1)
                diff.append(rec|stats(vec-x,cnt))
    dump(MIX/'trajectories.csv',curves);dump(MIX/'grain.csv',stats0);dump(MIX/'compared.csv',diff)
    dump(MIX/'natural.csv',growth);put(MIX/'effort.json',work)
    y=[a['event',k]['focal.terminal'].mean() for k in range(9)]
    # If 50% is observed exactly, take the two nearest interior samples.
    cross=[j for j in range(1,7) if (y[j]-.5)*(y[j+1]-.5)<0.]
    select=[cross[0],cross[0]+1] if len(cross)==1 and .5 not in y[1:8] else sorted(sorted(range(1,8),key=lambda j:(abs(y[j]-.5),j))[:2])
    choose=dict(selected=select,source=sha(MIX/'grain.csv'),rates=list(map(float,y)))
    path=MIX/'selection.json'
    if path.exists():assert get(path)==choose
    else:put(path,choose)
    print(choose,flush=True)
if __name__=='__main__':
    sample();score()
