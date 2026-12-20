"""N -> O. Transpose the empirical vulnerability curve, or change its
dependence on body performance without changing the entire reference curve.
See protocol/20_capture.md. The standing mixture is f=.735 in all cells.
"""
from selection import *
from scipy.special import expit
from population import resources
from field import V
R=OUT/'capture'
ROOT_O=706134642
@dataclass(frozen=True)
class Lens:
    shift:float=0.
    match:str='raw'  # raw, all or each
    coupling:float=1.
    head:bool=True
    angle:bool=True
    ratio:bool=False
def table(m,x,h,z,v,lens):
    w,d,f=m.w,m.m.d,m.food
    # Recalculate effective mechanical inputs, moving the base mass window
    # and leaving processing effort unchanged. Zero-shape anchors are exact.
    q=np.linspace(0.,1.,f.bins)
    r=np.exp(x);leg=v['hip_m']/H0/r**(1/3)
    agile=.70*w.turn_gain*np.log(v['turn_rel'])+.30*np.log(v['acc_rel'])
    bite=w.inc*(np.log(v['bite_N']/F0)+(w.exp_bite-2/3)*x+2*h*(w.head_eff-1))+(1-w.inc)*x
    if lens.ratio:
        agile=-w.speed_scale*x
        bite=(2/3)*x
    agility=lens.coupling*agile if lens.angle else np.zeros_like(agile)
    force=lens.coupling*bite if lens.head else np.zeros_like(bite)
    strike=np.empty((len(x),len(q),len(d)))
    curve=w.defence*(d-.30)
    for j,(u,a) in enumerate(zip(q,m.m.masses)):
        aa=agility[:,None]+w.agile_offset+w.speed_scale*np.log(a/.105)-w.speed_scale*lens.shift-curve*(1.-u)
        bb=force[:,None]+w.jaw_offset-(2/3)*np.log(a/.96)+(2/3)*lens.shift-curve*u
        strike[:,j]=expit(w.turnslope*aa)*expit(w.biteslope*bb)
    return strike*(w.attack*r**w.search*leg**.35)[:,None,None]
def at_reference(m,lens):
    x=np.zeros(1);w=m.w
    v=metrics(x,x,x,distal=w.distal,balance=w.balance,tail=w.tail)
    a,u,_=resources(w,m.food,x,x,x,m.m.d,v)
    b=table(m,x,x,x,v,lens)[0]
    return a.reshape(b.shape),b,u[0]
def alter(m,lens,f):
    w=m.w;g=m.m;Q=g.G*g.n
    a,b,u=at_reference(m,lens)
    aa=a@g.src;bb=b@g.src
    k=g.K(np.log(f/(1.-f))-np.log(w.heavy/(1.-w.heavy)))
    potential=(aa*u)@k;raw=(bb*u)@k
    assert lens.match in ('raw','all','each')
    factor={'raw':np.ones(len(k)),'all':np.full(len(k),potential/raw),'each':aa/bb}[lens.match]
    adjusted=(factor*bb*u)@k
    if lens.match!='raw':np.testing.assert_allclose(adjusted,potential,rtol=2.e-12)
    if lens.match=='each':np.testing.assert_allclose(factor*bb,aa,rtol=2.e-12)
    if not lens.shift:np.testing.assert_allclose(a,b,rtol=2.e-12)
    if lens!=Lens():
        k0=(table(m,g.x,g.h,g.z,g.v,lens)*factor[None,:,None]).reshape(-1,Q)
        # A and A times recovered fraction must change together.
        m.table[:,:Q]=k0
        m.table[:,Q:2*Q]=k0*np.repeat(g.use,g.n,axis=1)
        assert m.table[:,:2*Q].min()>0 and (m.table[:,Q:2*Q]<=k0).all()
    else:np.testing.assert_allclose(table(m,g.x,g.h,g.z,g.v,lens).reshape(-1,Q),g.strike,rtol=2.e-12)
    return dict(available=potential,raw=raw,actual=adjusted,minimum=factor.min(),maximum=factor.max())
@lru_cache(maxsize=1)
def model(case,lens):
    m=Individuals(case.w,designs()[case.style],case.shape)
    meta=alter(m,lens,case.f)
    pre,_,course=schedule(m,case.f,case.duration,case.amp,pre=case.pre,h=case.h)
    hold=np.concatenate((course[:case.duration],course[2*case.duration:]))
    return Quantitative(m),meta,pre,course[:case.duration],course[case.duration:],hold
def panel():
    delta=get(OUT/'field'/'decisions.json')['pooled_log_shift']
    for style in ['ends','log']:
        c=Trial(duration=4480,style=style)
        yield 'repeat',c,Lens(),512
        for kind in ['raw','all','each']:
            yield 'pool',c,Lens(delta,kind),512
        for k in [-1.,-.5,.25,.50,.75,1.25,1.5]:
            yield 'trend',c,Lens(k*delta,'all'),192
        for label,lens in [('none',Lens(coupling=0.)),('half',Lens(coupling=.5)),('three_quarters',Lens(coupling=.75)),
                ('high',Lens(coupling=1.25)),('higher',Lens(coupling=1.5)),('no_bite',Lens(head=False)),
                ('no_turn',Lens(angle=False)),('ratio',Lens(ratio=True)),('ratio_shift',Lens(delta,'all',ratio=True))]:
            yield label,c,lens,192
    for block in range(8):
        for j,w in enumerate(envelope(2,227725133+3163*block)):
            c=Trial(w=w,duration=4480)
            for label,lens in [('reference',Lens()),('moved',Lens(delta,'all')),('anchored',Lens(delta,'each'))]:
                yield f'b{block}_{j}_{label}',c,lens,64
COLUMNS=['start','on_N','off_N','on_kg','off_kg','on_a_x','off_a_x','on_a_h','off_a_h','on_a_z','off_a_z',
         'on_edge','off_edge','on_back','off_back','on_stay','off_stay','on_loss','off_loss','updates','work']
def trip(c,lens,root,j,i):
    q,_,pre,low,hi,stay=model(c,lens);k=c.scale;rule=c.rule
    seed=lambda a:make_seed(root,j,i,a)
    y=q.travel(q.initial(k,seed(0),rule),pre,[len(pre)],k,seed(1),rule)
    updates=y.cycles;work=y.work
    a=[q.travel(y.end,low,[len(low)],k,seed(2+p),replace(rule,uniform=bool(p))) for p in range(2)]
    row=[y.end.n]
    for name in ('N','relative_kg','a_x','a_h','a_z','edge'):
        row.extend([v.obs[0,REPORT.index(name)]*(M0 if name=='relative_kg' else 1.) for v in a])
    loss=[]
    for v in a:updates+=v.cycles;work+=v.work
    for arm,path in (('return',hi),('stay',stay)):
        for p,s in enumerate(a):
            r=q.travel(s.end,path,[len(path)],k,seed(11+p*len(MANIP)+MANIP.index(arm)),rule)
            row.append(r.end.n);updates+=r.cycles;work+=r.work
            if arm=='return':loss.append(r.extinct)
    return [*row,*loss,updates,work]
def job(task):
    j,c,lens,begin,n=task;s=R/f'c{j:04d}_{begin:05d}'
    f=s.with_suffix('.npz');meta=s.with_suffix('.json')
    if f.exists() and meta.exists() and get(meta)['hash']==sha(f):return
    start=time.perf_counter()
    data=np.asarray([trip(c,lens,ROOT_O,j,i) for i in range(begin,begin+n)])
    assert data.shape==(n,len(COLUMNS))
    with s.with_suffix('.tmp').open('wb') as z:np.savez_compressed(z,data=data)
    s.with_suffix('.tmp').replace(f)
    put(meta,dict(done=utc(),elapsed=time.perf_counter()-start,n=n,case=j,first=begin,hash=sha(f),**model(c,lens)[1]))
def run_all(plan):
    R.mkdir(exist_ok=True,parents=True);addon(has_simd());lib(has_simd())
    tasks=[(j,c,lens,t,16) for j,(_,c,lens,n) in enumerate(plan) for t in range(0,n,16)]
    put(R/'plan.json',dict(fields=COLUMNS,seed=ROOT_O,entries=[dict(label=l,config=asdict(c),lens=asdict(u),n=n) for l,c,u,n in plan]))
    t=time.perf_counter()
    with ProcessPoolExecutor(int(os.environ.get('APEX_JOBS',12))) as pool:
        for j,_ in enumerate(pool.map(job,tasks)):
            if not j%10 or j+1==len(tasks):print(j+1,len(tasks),round(time.perf_counter()-t,2),flush=True)
    put(R/'clock.json',dict(wall=time.perf_counter()-t,done=utc(),jobs=len(tasks)))
def collect(plan):
    rows=[]
    for j,(label,c,lens,n) in enumerate(plan):
        data=[]
        for i in range(0,n,16):
            s=R/f'c{j:04d}_{i:05d}';meta=get(s.with_suffix('.json'));f=s.with_suffix('.npz')
            assert sha(f)==meta['hash']
            data.append(pd.DataFrame(np.load(f)['data'],columns=COLUMNS))
        a=pd.concat(data,ignore_index=True)
        assert len(a)==n
        u,v,p,q=[(a[x]>0).astype(float) for x in ('on_back','off_back','on_stay','off_stay')]
        assert np.array_equal(u.values,(a.on_loss<0).values)
        row=dict(case=j,label=label,style=c.style,n=n,**asdict(lens),**{k:meta[k] for k in ['available','raw','actual','minimum','maximum']})
        for x in COLUMNS[:13]:row[x]=a[x].mean()
        for x in ('on_back','off_back','on_stay','off_stay','on_N','off_N'):row[x+'_alive']=int((a[x]>0).sum())
        row.update(updates=int(a.updates.sum()),work=int(a.work.sum()))
        for k,t in [('cost',v-u),('change',v-u-q+p),('rise',a.on_N-a.off_N)]:
            row[k]=t.mean();row[k+'_se']=t.sem()
        rows.append(row)
    d=pd.DataFrame(rows);d.to_csv(R/'summary.csv',index=False)
    a=d[d['style']=='ends']
    e=a[a.label=='pool'].set_index('match');ctrl=a[a.label=='repeat'].iloc[0]
    b=d[d.label.str.startswith('b')].copy()
    b[['block','id','mode']]=b.label.str.split('_',expand=True)
    b=b.pivot(index=['block','id'],columns='mode',values=['cost','rise','change'])
    b.to_csv(R/'paired_worlds.csv')
    results=dict(O1=bool(e.loc['all','rise']>0 and e.loc['all','cost']>.20 and e.loc['all','change']>.20),
       O2=bool(e.loc['each','cost']>.20 and e.loc['each','change']>.20),
       O3=bool(b.cost.moved.mean()>.04 and (b.cost.moved>.05).sum()>=8),
       O4=bool(ctrl.cost>.20 and a[a.label.isin(['none','half','high','ratio','higher','no_bite','no_turn'])].cost.min()<.05))
    for k in ('cost','rise','change'):
        results[k]={}
        for j,u in b[k].items():results[k][j]=dict(mean=u.mean(),median=u.median(),se_block=u.groupby(level=0).mean().sem(),positive=int((u>0).sum()),negative=int((u<0).sum()))
    put(R/'decisions.json',results)
    print(d.iloc[:40][['label','style','shift','match','on_N','off_N','on_kg','off_kg','cost','change']].round(3).to_string(index=False));print(results)
if __name__=='__main__':
    plan=list(panel())
    if 'score' not in sys.argv:run_all(plan)
    collect(plan)
