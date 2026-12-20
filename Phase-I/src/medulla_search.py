"""Comparison of a 3 mm and 5 mm training allowance with identical optimization budget."""
from medulla import *
from scipy.stats import qmc
SEEDS=[654391,654392]
GEN=40
POWER=14
def ledger(mm):
    d=sc.training()
    area=np.load(rb.RB/'NR30_grid.npz')['area']
    scores=[];idx=[]
    solve=[None]
    for k in (1,2):
        z=np.load(MD/f'shaft{k}.npz');u=z['delta'];v=z['cost']
        cond=(u[:,:,1]<=0.)&(u[:,:,2]<=.001*mm)&(v<1.e6)
        a=np.where(cond,v,np.inf)
        r=np.rint((area[:,k]-.76)*100).astype('i4')
        assert np.max(abs(area[:,k]-z['area'][r]))<1.e-10
        idx.append(np.argmin(a,1)[r])
        scores.append(a.min(1)[r])
    vals=np.column_stack(scores);cost=vals.max(1)
    order=np.lexsort((vals.sum(1),cost,-area[:,0]))
    use=order[np.isfinite(cost[order])&(cost[order]<=135.)]
    keep=use[cost[use]<np.r_[np.inf,np.minimum.accumulate(cost[use])[:-1]]-1e-10]
    d.update(area=area[keep],distal=cost[keep],idx=keep,ix=np.column_stack(idx)[keep],per=vals[keep])
    np.savez_compressed(MD/f'ledger{mm}.npz',**d)
    return d
def demerit(z,mm):
    cap=np.maximum(0.,.015-z[:,7])*1000+np.maximum(z[:,8:11]-sc.LIMITS,0.).sum(1)*1000
    perf=np.maximum(z[:,11],z[:,16])
    old=z[:,14]*1000-mm
    new=z[:,13]*1000
    terms=np.stack([np.maximum(new,old),np.maximum(new+.4,old+.4),np.maximum(new+1.,old),np.maximum(new,old+.8)],1)
    return perf,cap[:,None]+np.maximum(0.,terms)
def evolve(d,s,mm,strategy,seed,met):
    N=1<<POWER
    seq=qmc.Sobol(sc.DIMS,seed=seed,scramble=True);rng=np.random.default_rng(seed)
    tag=f'M{mm}_{strategy}_{seed}';met.stage=tag
    print('ledger',len(d['area']),d['area'][0],'phase',tag,flush=True)
    best=None;history=[];t0=time.perf_counter()
    root=MD/'samples'
    root.mkdir(exist_ok=True)
    for g in range(GEN):
        if strategy=='R' or g==0:
            x=seq.random(N);parents=np.full((N,3),-1,dtype='i4')
        else:x,parents=sc.evolve(rng,g,N,H,G,C,P)
        genes=np.rint(x*65535.).astype('u2');x=genes/65535.
        z=s.score(x);b,c=demerit(z,mm)
        if strategy=='E':
            if g==0:
                H=np.arange(N);G=x;C=b;P=c
            else:
                H=np.r_[H,np.arange(N)+g*N];G=np.vstack([G,x]);C=np.r_[C,b];P=np.vstack([P,c])
            keep=[]
            for j in range(4):
                keep.extend(np.lexsort((C,P[:,j]))[:N//6])
                keep.extend(np.argsort(C+P[:,j]*(1.2+.18*g))[:N//5])
            keep=np.unique(keep)
            H,G,C,P=H[keep],G[keep],C[keep],P[keep]
        # The second tolerance shares the random trial vectors. Reference exact genotypes instead of copying.
        if strategy=='R' and mm==5:
            assert np.array_equal(genes,np.load(root/f'M3_R_{seed}_{g:02d}.npz')['genes'])
            payload=dict(shared=f'M3_R_{seed}_{g:02d}.npz')
        else:payload=dict(genes=genes,parents=parents.astype('<i4'))
        np.savez_compressed(root/(tag+f'_{g:02d}.npz'),scores=z[:,[7,8,9,10,11,12,13,14,15,16]].astype('<f4'),**payload)
        i=int(np.lexsort((b,c[:,0]))[0])
        source=dict(tag=tag,seed=seed,generation=g,index=i,n=N,mm=mm,method=strategy,qualified=int((c[:,0]==0.).sum()),best=b[i],violation=c[i,0],
                    hip=z[i,11],distal=z[i,16],old_mm=z[i,14]*1e3,entry_mm=z[i,13]*1e3)
        history.append(source)
        if not c[i,0] and (best is None or b[i]<best[0]):best=(b[i],x[i],z[i],source)
        if g%10==9:
            print(tag,g+1,time.perf_counter()-t0,None if best is None else best[0],flush=True)
            table(MD/f'{tag}.csv',history)
    assert best is not None
    checkpoint('medulla_branch',**best[3],seconds=time.perf_counter()-t0)
    return best
def candidate(mm,d,m):
    high,x,z,meta=m;k=int(z[17]);tag=f'MD{mm}'
    a=d['area'][k]
    patterns={};genes=rb.X0.copy();genes[19:22]=a
    q,reference,dx,raw,e=sc.verify(d,x,z,True)
    patterns['Thigh']=dict(rows=rb.rows_mask(q),pixel_m=dx/np.sqrt(a[0]),mirror=True)
    info=[dict(shaft='Thigh',minwall=raw[7]*1.e3,stress=raw[11],max_err=e[11],rel_area=a[0],growth=[],aspect=1.,span=z[8:11]/sc.LIMITS*1.30)]
    assert z[14]*1000<=mm and z[13]<=0.
    for j in [1,2]:
        o=readj(MD/f'shaft{j}.json')[d['ix'][k,j-1]]
        u=generate(j,o['growth'])
        step=np.sqrt(rb.AREAS[j]/u.sum())
        r=o['aspect'];genes[27+j]=r
        key=rb.KEYS[j];patterns[key]=dict(rows=rb.rows_mask(u),pixel_m=step,mirror=True)
        L=np.load(rb.RB/'clouds.npz')[f'nominal{j}']
        y,w=np.where(u);pitch=step*np.sqrt(a[j])*np.array([np.sqrt(r),1/np.sqrt(r)])
        X=np.c_[w-w.mean(),y-y.mean()]*pitch
        G=np.c_[np.ones(len(X)),X[:,1],-X[:,0]]
        B=np.linalg.solve(G.T@G*np.prod(pitch),G.T)
        peak=max(abs(L[h:h+256]@B).max() for h in range(0,len(L),256))*1e-6
        err=d['per'][k,j-1]-peak
        assert -1.e-7<err<.05,err
        web=np.array(o['wall_mm'])*np.sqrt(a[j]);ref=np.array(o['orig_wall_mm'])*np.sqrt(a[j])
        assert (web>=np.minimum(15.,ref)-1.e-10).all()
        info.append(dict(shaft=key,minwall=web.min(),all_webs=web,reference=ref,stress=peak,max_err=err,rel_area=a[j],
                        growth=o['growth'],aspect=r,span=np.array(o['span'])*np.sqrt(a[j])))
    plan=rb.PAT/(tag+'.json')
    writej(plan,dict(name=tag,patterns=patterns))
    v=rb.evaluate(genes,detail=True)
    assert abs((a-1)@rb.BUD)<1e-7 and (a-1)@rb.PR<=1e-9 and np.max(abs(np.array(v['area'])-a))<1.e-10
    assert min(v['checks'][:5]+v['checks'][6:])>=1.-1.e-9
    return dict(name=tag,a=genes,tolerance=mm,source=meta,geometry=x,budget=a,ledger_index=d['idx'][k],sha=sha(plan),sections=info,
        unmodified_feasibility=v['feasible'],checks=v['checks'],prism_change=(a-1)@rb.PR/sum(rb.PR)*100,train=max(u['stress'] for u in info),
        weight_kg=v['shape']['mass'],ledger_kg=a@rb.BUD,train_xy_error=e[12:].max())
def run():
    t=time.perf_counter()
    cfg=dict(generations=GEN,n=2**POWER,seeds=SEEDS,allowances=[3,5],branches=['R','E'],paths=sha(ROOT/'docs/髓腔试验.md'))
    writej(MD/'protocol.json',cfg)
    checkpoint('medulla_start',**cfg)
    reports=[];solutions={}
    with Meter('medulla_opt',.2) as met:
        for mm in [3,5]:
            d=ledger(mm);s=sc.Scorer(d);top=[]
            for seed in SEEDS:
                for strategy in ['R','E']:
                    best=evolve(d,s,mm,strategy,seed,met)
                    top.append(best)
                    err=sc.verify(d,best[1],best[2])
                    reports.append(dict(**best[3],err_MPa=err[11],err_m=max(err[12:])))
                    table(MD/'arms.csv',reports)
            v=candidate(mm,d,min(top,key=lambda q:q[0]))
            print(v['name'],v['train'],v['budget'],v['unmodified_feasibility'],flush=True)
            solutions[v['name']]=v
            writej(MD/'plans.json',solutions)
    meta=dict(proposals=len(reports)*(1<<POWER)*GEN,arms=len(reports),charts=list(solutions),max_stress_diff_MPa=max(v['err_MPa'] for v in reports),
            max_clearance_diff_m=max(v['err_m'] for v in reports),seconds=time.perf_counter()-t)
    checkpoint('medulla_opt',**meta);writej(MD/'optimization.json',meta);print(meta)
if __name__=='__main__':run()
