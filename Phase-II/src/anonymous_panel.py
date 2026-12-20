"""CJ2. Paired recipients, held together by original CH history keys."""
from anonymous import *
from blind import error_bound
ROUTE=CJ/'exchange'
RECIPIENTS={'new':16,'native':4}
LEVELS=['active','paid_B']
Focal=[f'f_{k}' for k in PLAYER]+['f_occupied']
Other=[f'r_{k}' for k in PLAYER]+['r_occupied']
BODY=Focal+Other+['grazer_n','browser_n','favoured','opposite','total_direct','focal_direct','actual_unique','active_patches']
ACCOUNT_CJ=['unique','homogeneous','d_unique','food','homogeneous_food','d_food','focal','homogeneous_focal','d_focal',
   'error_unique','error_food','error_focal','chosen_greater','chosen_lower','chosen_near','strike_pair','X_eff','V_eff']
def arms(index):
    return BRANCH+(['zero','one'] if not index else [])
def recipe_cj():
    return dict(n=4096,width=128,donors=SOURCES,plan=sha(CH/'main'/'design.json'),
      base=SEED,block={'recipient':260,'tapes':261,'native':263,'markers':264},exposures=STAGES_CJ,
      codes={j:arms(j) for j in range(4)},each=RECIPIENTS,policies=LEVELS,regions=list(KEYS),
      energy=BODY,settlement=ACCOUNT_CJ,players=PLAYER,jobs=STRIKES,formulas=CREDITS,
      integral=dict(rule=8,max_segment=2.,bound=error_bound(2.,8)),
      scripts={n:sha(ROOT/'src'/n) for n in ('anonymous.py','anonymous.h','anonymous_panel.py','blind.py','evasion.py','evasion.h',
         'interference.py','interference.h','handling_trial.py','ledger.h','arena.h','behaviour.h','animal.h','motor_world.py')})
def summarise(a,b,c,pop,xp):
    # a=[...,kind,18]. The zero convention includes all empty recipient demes.
    def individual(x):
        n=x[...,:1]
        return xp.concatenate([n,x[...,1:]/xp.maximum(n,1.),(n>0).astype('d')],axis=-1)
    other=xp.stack([pop[...,2],pop[...,3],b[...,0].sum(-1),b[...,1].sum(-1),a[...,8].sum(-1),
                 a[...,0,8],b[...,6].sum(-1),(pop[...,2:]!=0).sum(-1)],axis=-1)
    base=xp.concatenate([individual(a[...,0,:]),individual(a[...,1,:]),other],-1)
    if c is None:return base,None
    values=c.sum(-2)
    x,y=values[...,0],values[...,1]
    q,v=values[...,8],values[...,9]
    r,m=values[...,10],values[...,11]
    delta=c[...,0]-c[...,1]
    pairs=(b[...,:2].sum(-1)>=2)
    result=xp.stack([x,y,x-y,q,v,q-v,r,m,r-m,other[...,6]-x,other[...,4]-q,other[...,5]-r,
        ((delta>1.e-10)&pairs).sum(-1),((delta< -1.e-10)&pairs).sum(-1),
        ((abs(delta)<=1.e-10)&pairs).sum(-1),pairs.sum(-1),(c[...,12]**2).sum(-1),c[...,13].sum(-1)],-1)
    return base,result
def single_many(s,n,off,time,g,j,name,exposure,reps,block):
    xp=s.xp
    play_prey(s,g,exposure)
    simple=xp.empty((2,reps,n,s.d,len(BODY)),dtype='d')
    extra=xp.empty((2,reps,n,s.d,len(ACCOUNT_CJ)),dtype='d') if exposure=='A' else None
    qc=xp.empty((2,reps,n,s.d,len(cm.QCOLS)),dtype='d')
    physical=[];money=[]
    for k in range(2):
        for u in range(reps):
            new_key(s,off,time,u,block)
            a,b,c=s.assay(paid=k==1,borrow=exposure=='B',settle=exposure=='A',log=qc[k,u])
            common,diagnostic=summarise(a,b,c,s.pop,xp)
            simple[k,u]=common
            if extra is not None:extra[k,u]=diagnostic
            if u==0:
                physical.append(xp.max(xp.abs(a[...,6].sum(-1)-b[...,:2].sum((-1,-2)))))
            if c is not None:
                for area in range(2):
                    approx=(c[...,2+area*2:4+area*2]*b[...,:2]).sum(-1)
                    money.append(xp.max(xp.abs(approx-c[...,area])/xp.maximum(1.,abs(c[...,area]))))
    frame=s.host(simple)
    rawq=s.host(qc[...,7:12])
    assert np.isfinite(frame).all() and (frame>=-1.e-10).all()
    assert rawq.max()<1.e-9
    err=float(xp.max(xp.stack(money))) if money else 0.
    assert err<1.e-10 and float(xp.max(xp.stack(physical)))==0.
    if extra is not None:
        u=s.host(extra)
        assert np.isfinite(u).all()
        np.testing.assert_array_equal(u[...,12:15].sum(-1),u[...,15])
        np.testing.assert_allclose(u[...,0]-u[...,1],u[...,2],atol=1.e-13,rtol=0.)
        np.testing.assert_allclose(u[...,3]-u[...,4],u[...,5],atol=1.e-13,rtol=0.)
    else:u=None
    return frame,u,float(rawq.max()),err
def test_many(s,n,off,time,g,j,name,exposure,reps,block):
    # Stage whole paired tapes before synchronising. All three read-only
    # ledgers occupy slices of a single allocation. No history written.
    xp=s.xp
    play_prey(s,g,exposure)
    size=(2,reps,n,s.d);more=exposure=='A'
    raw=xp.empty(size+(2,len(PLAYER)))
    st=xp.empty(size+(2,len(STRIKES)))
    co=xp.empty(size+(2,len(CREDITS))) if more else None
    qc=xp.empty(size+(len(cm.QCOLS),))
    save=(s.score,s.struck,s.coeff)
    for k in range(2):
        for u in range(reps):
            new_key(s,off,time,u,block)
            s.score=raw[k,u];s.struck=st[k,u]
            if more:s.coeff=co[k,u]
            s.assay(paid=k==1,borrow=exposure=='B',settle=more,log=qc[k,u])
    s.score,s.struck,s.coeff=save
    a=s.host(raw);b=s.host(st);c=s.host(co) if more else None
    rawq=s.host(qc[...,7:12]);counts=np.broadcast_to(s.host(s.pop),size+(4,))
    check_receipts(a,b,c,counts)
    frame,u=summarise(a,b,c,counts,np)
    assert np.isfinite(frame).all() and (frame>=-1.e-10).all() and rawq.max()<1.e-9
    err=0.
    if more:
        for area in range(2):
            approx=(c[...,2+area*2:4+area*2]*b[...,:2]).sum(-1)
            err=max(err,np.max(abs(approx-c[...,area])/np.maximum(1.,abs(c[...,area]))))
        assert err<1.e-10 and np.isfinite(u).all()
        np.testing.assert_array_equal(u[...,12:15].sum(-1),u[...,15])
    return frame,u,float(rawq.max()),float(err)
def assay_block(s,donors,n,off,series=STAGES_CJ,repeats=RECIPIENTS):
    set_founders(s,n,off)
    # Matched residents, prey histories, paid vs active policies.
    arrays={};checks=money=0.;slots=tasks=0;signs=np.zeros(2,dtype='d')
    for t in series:
        for j,(p,k) in enumerate(SOURCES):
            pop=donors[p,k][t];bank=make_panel(pop,off,t)
            for recep,reps in repeats.items():
                base=donors[SOURCES[0]][t] if recep=='native' else None
                load_predators(s,base)
                code=f'{recep}_{t}_{j}'
                common=[];place=[]
                for a in arms(j):
                    frame,u,e,b=test_many(s,n,off,t,bank,j,recep,a,reps,263 if recep=='native' else 261)
                    checks=max(checks,e);money=max(money,b)
                    slots+=int((frame[...,0]+frame[...,len(Focal)]).sum())*24
                    tasks+=2*reps*n
                    assert np.array_equal(frame[...,0],frame[0,0,None,None,...,0]+np.zeros_like(frame[...,0]))
                    signs+=frame[...,len(Focal)+len(Other)+2:len(Focal)+len(Other)+4].sum((0,1,2,3))
                    if a=='C':saved=frame[1].copy()
                    if a=='S':np.testing.assert_array_equal(saved,frame[1])
                    if u is not None:
                        arrays[code+'_account']=u.mean((1,3)).transpose(1,0,2)
                        arrays[code+'_local_account']=u.mean((1,2))
                        if j==0 and recep=='new':
                            arrays[code+'_independent']=u[:,:min(2,reps)].mean(3).transpose(2,0,1,3)
                    common.append(frame.mean((1,3)).transpose(1,0,2))
                    place.append(frame.mean((1,2)))
                arrays[code+'_body']=np.stack(common,1)
                arrays[code+'_local']=np.stack(place)
        # donor bodies not compressed into a common common-garden average.
    return arrays,dict(checks=checks,money=money,slots=slots,assays=tasks,sign_counts=signs.tolist())
def execute(local,s,n,off,dev=False):
    start=perf_counter();donors={};audit=[]
    steps=[3,12] if dev else STAGES_CJ
    for p,k in SOURCES:
        x,note=collect(local,n,off,p,k,steps,262 if dev else 250,not dev)
        donors[p,k]=x;audit.append(note)
    t=perf_counter()
    d,m=assay_block(s,donors,n,off,steps,{'new':2,'native':1} if dev else RECIPIENTS)
    m.update(collector=audit,capture_s=t-start,assay_s=perf_counter()-t,seconds=perf_counter()-start,n=n,off=off)
    return d,m
def file_cj(i):return ROUTE/f'g{i:04d}.npz'
def run_cj():
    ROUTE.mkdir(exist_ok=True,parents=True)
    conf=recipe_cj();f=ROUTE/'design.json'
    if f.exists():assert get(f)==json.loads(json.dumps(conf))
    else:put(f,conf)
    sig=sha(f);size=conf['width']
    fresh=0;series=0;lg=None;task=None;t=perf_counter()
    with Meter(.8) as meter,ThreadPoolExecutor(1) as service:
        for off in range(0,conf['n'],size):
            target=file_cj(off);side=target.with_suffix('.json')
            if target.exists() and side.exists():
                m=get(side)
                assert m['sha']==sha(target) and m['design']==sig and m['off']==off
                continue
            if lg is None:lg=Escape(True);s=Receivers(True)
            meter.active=target.stem
            d,m=execute(lg,s,size,off)
            if task:task.result()
            task=service.submit(checkpointer,target,m|dict(design=sig),d)
            fresh+=size;series+=m['slots']
            print('CJ',off+size,conf['n'],round(m['capture_s'],2),round(m['assay_s'],2),round(perf_counter()-t,2),m['assays'],m['slots'],flush=True)
            if meter.records:dump(ROUTE/('trace_'+meter.stamp.replace(':','-')+'.csv'),meter.records)
        if task:task.result()
    if fresh:put(ROUTE/('timing_'+meter.stamp.replace(':','-')+'.json'),dict(model=model(),fresh=fresh,slots=series,seconds=perf_counter()-t,stats=meter.stats()))
if __name__=='__main__':
    if '--instrument' in sys.argv:
        a,m=execute(Escape(),Receivers(),8,91174,True)
        print(m);print(len(a),sum(v.nbytes for v in a.values()),a['new_3_0_body'].shape,flush=True)
    else:run_cj()
