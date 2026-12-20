"""Z. Selection envelopes and population trials with alternative probability links."""
from links import *
from lineage_score import pair
RZ=OUT/'links'
SEED_Z=516701902
Z_WORLD=[154875611+1223*b for b in range(8)]
def configs():
    for style,tag in [('log','local'),('ends','label')]:
        for uv in FAMILIES:yield style,tag,uv,192
def ensemble():
    yield -1,0,BASELINE
    for b,seed in enumerate(Z_WORLD):
        for j,w in enumerate(envelope(3,seed)):yield b,j,w
def extremes(item):
    b,j,w=item
    f=RZ/f'grad_{b}_{j}.npz'
    if f.exists():return
    out=[];errors=[]
    for style,tag in [('log','local'),('ends','label')]:
        a=Factorization(basis(w,designs()[style]))
        box=a.bounds(tag)
        block=[];checks=[]
        for uv,rows in evaluate(a,tag):
            block.append(rows)
            checks.append([changes(a,v,uv) for v in (box.upper,a.t,box.lower)])
        out.append(block);errors.append(checks)
    t=f.with_suffix('.tmp')
    with t.open('wb') as handle:np.savez_compressed(handle,gradient=out,errors=errors)
    t.replace(f)
@lru_cache(maxsize=1)
def models_z(style,tag,uv):
    a=Factorization(basis(BASELINE,designs()[style]))
    box=a.bounds(tag)
    variants=[.9*x+.1*a.t for x in [box.upper,box.lower]]
    qs=[custom(BASELINE,a.m.food,t,uv,(33,17,17)) for t in variants]
    q0=build(BASELINE,style,Choice())[0]
    forcing0=forcing(q0.m,.735,4480)
    return q0,qs,forcing0
def trajectory(style,tag,uv,r):
    q,arms,seq=models_z(style,tag,uv)
    # Identical starting cohort across all 16 link combinations in one spectrum.
    key=lambda *a:make_seed(SEED_Z,int(style=='log'),r,*a)
    rule=Scheme()
    z=q.initial(100,key(0),replace(rule,initial=0.,residual=0.))
    z=Patch(z.bodies,.78*seq[0,:,None]*q.m.m.src,z.additive,z.sex)
    p=q.travel(z,seq[:1],[1],100,key(1),rule)
    v=[];meta=[]
    for k,q1 in enumerate(arms):
        u=q1.travel(p.end,seq[1:],np.array(TS[:-1])-1,100,key(2,FAMILIES.index(uv),k),rule)
        v.append(u.obs[:,INDEX])
        meta.append([u.work+(p.work if k==0 else 0),u.cycles+int(k==0),u.extinct+1 if u.extinct>=0 else -1])
    return v,meta
def job_z(k):
    i,r=k
    style,tag,uv,n=list(configs())[i]
    f=RZ/f'path_{i}_{r}.npz'
    if f.exists():return
    y=[trajectory(style,tag,uv,q) for q in range(r,r+16)]
    t=f.with_suffix('.tmp')
    with t.open('wb') as h:np.savez_compressed(h,paths=[u[0] for u in y],info=[u[1] for u in y])
    t.replace(f)
def analysis():
    grad=[];err=[];ids=[]
    for b,j,w in ensemble():
        f=np.load(RZ/f'grad_{b}_{j}.npz')
        grad.append(f['gradient']);err.append(f['errors']);ids.append([b,j])
    grad=np.stack(grad)
    assert grad.shape==(65,2,16,5,len(GRID))
    e=np.array(err).reshape(-1,2).max(0)
    rows=[];other=[];first={}
    for i,(style,tag,uv,n) in enumerate(configs()):
        k0=int(style=='ends')
        d=grad[:,k0,i%16,:,:]
        test=d[1:]
        amb=(test[:,0]<0)&(test[:,4]>0)
        v0=(test[:,1]<0)&(test[:,3]>0)
        w0=d[0,:,np.where(GRID==.735)[0][0]]
        trials=[np.load(RZ/f'path_{i}_{s}.npz') for s in range(0,n,16)]
        a=np.concatenate([q['paths'] for q in trials])
        info=np.concatenate([q['info'] for q in trials])
        z=a[:,:,-1]
        np.testing.assert_array_equal(z[:,:,0]>0,info[:,:,2]<0)
        np.testing.assert_allclose(a[:,0,0],a[:,1,0],rtol=0.,atol=0.,equal_nan=True)
        if style not in first:first[style]=a[:,0,0]
        np.testing.assert_array_equal(first[style],a[:,0,0])
        x=z[:,:,1];kg=z[:,:,MEAS.index('relative_kg')]*M0
        mu=np.nanmean(x,axis=0);k=np.nanmean(kg,axis=0);gaps=pair(x,0,1)
        rows.append(dict(case=i,spectrum=style,mode=tag,reach=uv[0],control=uv[1],
            tests=amb.size,ambiguous=amb.sum(),frac=amb.mean(),paired_amb=v0.sum(),g_min=w0[0],g_down=w0[1],g_base=w0[2],g_up=w0[3],g_max=w0[4],
            n=n,down_n=np.isfinite(x[:,0]).sum(),up_n=np.isfinite(x[:,1]).sum(),x_down=mu[0],x_up=mu[1],kg_down=k[0],kg_up=k[1],
            opposed=int(mu[1]>0>mu[0]),initial=int(w0[3]>0>w0[1]),work=info[:,:,0].sum(),updates=info[:,:,1].sum(),**gaps))
        for b in range(8):
            piece=amb[8*b:8*b+8]
            other.append(dict(spectrum=style,reach=uv[0],control=uv[1],block=b,n=piece.size,ambiguous=piece.sum(),frac=piece.mean()))
    dump(RZ/'blocks.csv',other)
    df=pd.DataFrame(rows)
    df.to_csv(RZ/'comparison.csv',index=False)
    scores=[]
    for i,style in enumerate(['log','ends']):
        g=grad[1:,i]
        # Is the direction ambiguous for every fixed family? Do the same two splits cross zero for every family?
        z=(g[:,:,0]<0)&(g[:,:,4]>0)
        c=(g[:,:,1]<0)&(g[:,:,3]>0)
        union=(g[:,:,0].min(1)<0)&(g[:,:,4].max(1)>0)
        q=df[df.spectrum==style]
        scores.append(dict(spectrum=style,n=int(union.size),all_fixed=int(z.all(1).sum()),all_pairs=int(c.all(1).sum()),
            any_fixed=int(z.any(1).sum()),union_cross=int(union.sum()),unanimous_negative=int((g[:,:,4].max(1)<0).sum()),
            unanimous_positive=int((g[:,:,0].min(1)>0).sum()),sign_count=int(q.opposed.sum()),positive_contrasts=int((q.conditional_gap>0).sum()),
            above_03=int((q.conditional_gap>.03).sum()),min_gap=float(q.conditional_gap.min()),max_gap=float(q.conditional_gap.max())))
    dump(RZ/'joint.csv',scores)
    x,y=scores
    tests=dict(Z1=x['any_fixed']/x['n']>.10 and y['any_fixed']/y['n']>.20,Z2=x['all_fixed']/x['n']>.01,
        Z3=x['above_03']>=12 and y['above_03']>=12,Z4=x['sign_count']>=8 and y['sign_count']>=8,
        product=float(e[0]),derivative=float(e[1]),work=int(df.work.sum()),updates=int(df.updates.sum()),
        starts_per_spectrum=192,branches=int(df.n.sum()*2),repeated_first=int(df.n.sum()-384))
    put(RZ/'decisions.json',tests)
    print(df[['spectrum','reach','control','frac','g_down','g_up','kg_down','kg_up','conditional_gap','opposed']].round(4).to_string(index=False))
    print(scores);print(tests)
def main():
    RZ.mkdir(exist_ok=True)
    if 'check' not in sys.argv:
        check()
        start=perf_counter()
        put(RZ/'plan.json',dict(seed=SEED_Z,worlds=Z_WORLD,order=list(configs()),links=FAMILIES,f=GRID.tolist(),grad_fields=['min','down','base','up','max'],
              path_fields=MEAS,times=TS[:-1],diag=['work','updates','loss']))
        with ProcessPoolExecutor(int(os.getenv('APEX_JOBS',8))) as pool:
            list(pool.map(extremes,ensemble()))
            print('gradients',perf_counter()-start,flush=True)
            jobs=[(i,r) for i,(_,_,_,n) in enumerate(configs()) for r in range(0,n,16)]
            for i,_ in enumerate(pool.map(job_z,jobs),1):
                if i%4==0:print(i,len(jobs),round(perf_counter()-start,1),flush=True)
        put(RZ/'clock.json',dict(wall=perf_counter()-start,done=utc()))
    analysis()
if __name__=='__main__':main()