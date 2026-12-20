"""AA. Joint identification, correlated-trait sensitivity, exact level curves."""
from axes import *
from concurrent.futures import ProcessPoolExecutor
from mechanics import F0
import itertools
AOUT=OUT/'axes'
SEEDS_AA=[179205101+2393*i for i in range(8)]
def settings():
    yield -1,0,BASELINE
    for b,v in enumerate(SEEDS_AA):
        for j,w in enumerate(envelope(3,v)):yield b,j,w
def shapes(a,v,delta):
    """Numerical roots on a curve of equal performance logits.
    Hold h to its analytic restriction and search leg residual only.
    """
    x=np.log1p(np.array(delta));h=v[1]*x
    ok=abs(h)<=.48
    lo=x*0-.32;hi=x*0+.32
    def slope(z):return a.mv(np.column_stack([x,h,z]))[0]
    ok&=(slope(lo)>=0)&(slope(hi)<=0)
    for k in range(47):
        z=(lo+hi)*.5;f=slope(z)
        lo=np.where(f>0,z,lo);hi=np.where(f>0,hi,z)
    y=np.column_stack([x,h,.5*(lo+hi)])
    y[x==0.]=0.;y[~ok]=0.
    u,v,_=a.mv(y)
    if max(abs(u).max(),abs(v).max())>2.e-12:raise ArithmeticError
    y[~ok]=np.nan
    return y,ok
def ratio(a,y,stock,n):
    Q=a.n
    s=stock.reshape(len(n),-1)
    r=a.edible@s.T
    d=(1+a.w.interference*n+r/a.cap0)
    pay=s*safe_ratio((n/d)[:,None]*a.reference[:Q])
    def grow(pts,t):
        w=a.evaluate(pts,t)
        p=w[:,Q:2*Q];C=w[:,2*Q];h=w[:,2*Q+1]
        own=(1+a.w.interference*n[:,None]+(s@p.T)/h)
        return a.w.survival+(1.-a.w.survival)*((pay@p.T)/(C*own))**a.w.selection
    w0=grow(np.zeros((1,3)),a.t)
    b=a.bounds('free')
    vals=np.stack([grow(y,t)/w0 for t in [a.t,b.lower,b.upper]])
    return vals[0],float(np.ptp(vals,0).max())
def side_rules(a,stock,n,g,C,W,U,V):
    w=a.w
    b=a.bounds('local')
    low,high=g([b.upper,b.lower])[:,:,2]
    assert (high>=low-1.e-13).all()
    assert abs(V[2])<1.e-12 and U[2]<0
    # Direct change in log food cost per unit z vs search-area change.
    _,_,_,z=group_grad(a,stock,n)
    t=(1.-w.survival)*z**w.selection
    rate=w.selection*t/(w.survival+t)
    height=-(seg('Right','MTP')-seg('Right','Knee'))[2]/H0
    attention=W.sum(1)*.35*height
    walking=rate*w.travel*.77*height
    ell=rate*2.5
    return dict(leg_min=low,leg_max=high,leg_no_search=low-attention,leg_no_search_upper=high-attention,
        leg_no_height=low-walking,leg_no_height_upper=high-walking,leg_neither=low-attention-walking,
        leg_neither_upper=high-attention-walking,critical_cost_min=low/ell,critical_cost_max=high/ell)
def scene(item):
    block,j,w=item
    q=AOUT/f'b{block}_{j}'
    p=q.with_suffix('.npz');r=q.with_suffix('.json')
    if p.exists() and r.exists() and get(r)['sha']==sha(p):return
    a=Factorization(basis(w,designs()['log']))
    _,stock,_,n=collect_shapes(a.m)
    data={};audits=[];deltas=[-.10,-.06,-.04,-.02,-.01,.01,.02,.04,.06,.10]
    if block<0:deltas=np.linspace(-.16,.16,161).tolist()
    for style in ['log','ends']:
        a=Factorization(basis(w,designs()[style]));_,stock,_,n=collect_shapes(a.m)
        g,C,W,U,V=response_set(a,stock,n);v=iso(U,V)
        audit=audit_axis(a,stock,n)
        side=side_rules(a,stock,n,g,C,W,U,V)
        data[style+'_extra']=np.stack([C@v,*side.values()])
        data[style+'_gradient']=g([a.t])[0]
        for tag in ['free','ordered','label','local']:
            b=a.bounds(tag)
            names,R,L,H,OL,OH,k=bounds_3(a,b,stock,n)
            data[style+'_'+tag]=np.stack([L,H,OL,OH])
            data[style+'_flags']=k
        if style=='log':y,ok=shapes(a,v,deltas)
        data['body']=y
        data['delta']=deltas
        rat,err=ratio(a,y[ok],stock,n)
        full=np.full((len(n),len(y)),np.nan)
        full[:,ok]=rat
        data[style+'_ratio']=full
        audits.append(dict(style=style,**audit,cross_error=err,matched=int(ok.sum()),total=len(y)))
    tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as h:np.savez_compressed(h,**data)
    tmp.replace(p)
    put(r,dict(sha=sha(p),audit=audits,columns=['invariant',*side.keys()],names=names))
def assess():
    cases=list(settings())
    scores=[];sens=[];statistics=[];identity=[];shapesets=[];ivs=[];traces=[]
    for block,j,w in cases:
        q=AOUT/f'b{block}_{j}';p=q.with_suffix('.npz')
        data=np.load(p);u=get(q.with_suffix('.json'))
        assert u['sha']==sha(p)
        keys=np.array(u['names'])
        for si,style in enumerate(['log','ends']):
            arg=dict(block=block,world=j,spectrum=style)
            identity.append(dict(block=block,world=j,**u['audit'][si]))
            for tag in ['free','ordered','label','local']:
                L,H,OL,OH=data[style+'_'+tag];bad=data[style+'_flags']
                for n,(code,trait) in enumerate(keys):
                    if (n>=3) and tag not in ['local','label']:continue
                    b,int_k=code.split('_') if '_' in code else (code,-1)
                    pos=OL[n]>0;neg=OH[n]<0;amb=(L[n]<0)&(H[n]>0)
                    assert not ((pos&neg)|(pos&amb)|(neg&amb)).any()
                    scores.append(dict(**arg,restriction=tag,trait=trait,mapping=b,population=int(int_k),n=len(GRID),
                        nonmonotone=int(bad[n]),positive=pos.sum(),negative=neg.sum(),ambiguous=amb.sum(),uncertain=(~(pos|neg|amb)).sum(),
                        avg_width=(H[n]-L[n]).mean(),min_bound=OL[n].min(),max_bound=OH[n].max()))
                if tag=='local':
                    s=(L[0]<0)&(H[0]>0)
                    h=(L[1]<0)&(H[1]>0)
                    pz=OL[2]>0
                    for name in ['absolute','residual','rawcorr']:
                        pre=np.char.startswith(keys[:,0],name)
                        for task in ['mass','leg']:
                            k=pre&(keys[:,1]==task)
                            assert sum(k)==10
                            all_pos=OL[k].min(0)>0
                            any_amb=((L[k]<0)&(H[k]>0)).any(0)
                            all_amb=((L[k]<0)&(H[k]>0)).all(0)
                            statistics.append(dict(**arg,mapping=name,trait=task,n=len(GRID),sum_mass=s.sum(),head=h.sum(),
                                  stable_leg=pz.sum(),both=(pz&s).sum(),all_ten=all_pos.sum(),positive_with_mass_amb=(all_pos&s).sum(),
                                  any_amb=any_amb.sum(),all_amb=all_amb.sum()))
                if block<0:
                    for m,f in enumerate(GRID):
                        elements=range(len(keys)) if abs(f-.735)<1.e-8 and tag in ['label','local'] else range(3)
                        for n in elements:traces.append(dict(spectrum=style,f=f,restriction=tag,mapping=keys[n,0],trait=keys[n,1],
                            min=L[n,m],max=H[n,m],outer_min=OL[n,m],outer_max=OH[n,m],nonmonotone=int(bad[n])))
            extra=data[style+'_extra'];rat=data[style+'_ratio'];v=u['audit'][si]
            leg=dict(zip(u['columns'],extra))
            for i,f in enumerate(GRID):
                sens.append(dict(**arg,f=f,**{k:y[i] for k,y in leg.items()}))
            m=data['delta'];bodies=data['body']
            for k,delta in enumerate(m):
                ok=np.isfinite(rat[:,k])
                count=(rat[:,k]>1).sum()
                stat=dict(**arg,delta=delta,valid=int(ok.sum()),favorable=count,mean=rat[ok,k].mean() if any(ok) else np.nan)
                if block<0:
                    ind=np.where(GRID==.735)[0][0]
                    stat.update(ratio=rat[ind,k])
                else:stat.update(ratio=np.nan)
                stat.update(x=bodies[k,0],h=bodies[k,1],z=bodies[k,2])
                ivs.append(stat)
            if block<0:
                good=np.where(np.isfinite(bodies).all(1))[0]
                obs=metrics(*bodies[good].T)
                for i,k in enumerate(good):
                    for f in (.25,.50,.735,.85,.95):
                        ind=np.where(np.isclose(GRID,f))[0][0]
                        shapesets.append(dict(spectrum=style,f=f,delta=m[k],x=bodies[k,0],h=bodies[k,1],z=bodies[k,2],
                            relative=rat[ind,k],**{key:x[i] for key,x in obs.items()}))
    d=pd.DataFrame(scores);t=pd.DataFrame(sens);a=pd.DataFrame(statistics);v=pd.DataFrame(ivs);u=pd.DataFrame(identity)
    for f,z in [('scores',d),('cost',t),('covariation',a),('audit',u),('level_curves',v)]:
        z.to_csv(AOUT/(f+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    dump(AOUT/'reference.csv',traces);dump(AOUT/'forms.csv',shapesets)
    z=d[(d.block>=0)&(d.mapping=='diagonal')].groupby(['spectrum','restriction','trait'])[['positive','negative','ambiguous','uncertain','n']].sum()
    z.to_csv(AOUT/'summary.csv')
    y=a[a.block>=0].groupby(['spectrum','mapping','trait']).sum(numeric_only=True).drop(columns=['block','world'])
    y.to_csv(AOUT/'joint.csv')
    other=t[(t.block>=0)&(t.spectrum=='log')]
    count=v[(v.block>=0)&(v.spectrum=='log')&np.isclose(v.delta,-.02)]
    x=y.loc[('log','absolute','leg')]
    status=dict(AA1=bool(x.both>.80*x.sum_mass),AA2=bool(x.positive_with_mass_amb>.50*x.sum_mass),
        AA3=bool((other.invariant<0.).mean()>.75 and count.favorable.sum()>.65*count.valid.sum()),
        AA4=bool((other.leg_neither_upper<0).mean()>.50),max_null=float(u.null_error.max()),max_derivative=float(u.derivative_error.max()),
        max_invariant=float(u.cross_error.max()),unmatched=int((u.total-u.matched).sum()//2),negative_invariant=int((other.invariant<0).sum()),
        two_percent_present=int(count.valid.sum()),two_percent_gain=int(count.favorable.sum()),leg_neither=int((other.leg_neither_upper<0).sum()),
        median_critical=float(other.critical_cost_min.median()))
    put(AOUT/'decisions.json',status)
    print(y.round(3).to_string());print(status)
def main():
    AOUT.mkdir(exist_ok=True)
    t=perf_counter()
    if 'check' not in sys.argv:
        with ProcessPoolExecutor(int(os.getenv('APEX_JOBS',4))) as p:
            for k,_ in enumerate(p.map(scene,settings()),1):
                if k%10==0:print(k,perf_counter()-t,flush=True)
        put(AOUT/'clock.json',dict(wall=perf_counter()-t,done=utc(),seeds=SEEDS_AA,grid=GRID.tolist()))
    assess()
if __name__=='__main__':main()