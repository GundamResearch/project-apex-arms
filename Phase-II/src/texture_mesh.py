"""V. Check representative temporal-texture experiments at aligned meshes.
P settings are reused. This is a sensitivity audit, not independent validation.
"""
import texture as ref
from texture import design,profiles,FS,STEPS,SPECTRA,TILES,PRE,AFTER,METRICS
from population import *
from io_apex import *
from context_holdout import measure
import numpy as np,pandas as pd,time,sys
from dataclasses import asdict
R=OUT/'texture_mesh'
CASES=[(b,j) for b in range(8) for j in range(4)]
NAMES=['plus_order','minus_order','plus_reverse','plus_inside']
DURATIONS=(36,216)
# Maintain the physical cell widths while extending the domain by complete cells.
EXPAND=Box(28,14,14,8,COARSE.lo-2./6,COARSE.hi+2./6,.56,.32*14/12)
X=replace(COARSE,nx=36)
SHAPE=replace(COARSE,nh=15,nz=15)
DEFENCE=replace(COARSE,nd=14)
MESH={'expanded':EXPAND,'mass':X,'shape':SHAPE,'defence':DEFENCE}
def index(base,choice):
    return np.array([list(base).index(i) for i in choice])
def original(kind,cases=CASES):
    raw=[]
    ids=index(profiles(.5,kind),NAMES)
    ds=index(STEPS,DURATIONS)
    for j in sorted(set(b for b,i in cases)):
        v=ref.load(kind,j)
        raw.extend([v[i,ds][:,:,ids] for b,i in cases if b==j])
    return np.stack(raw)
def replay(kind,worlds,box,grid=FS,lengths=DURATIONS):
    from gpu import Batch,pack,cp
    ms=[Population(w,box,SPECTRA[kind]) for w in worlds]
    grid=np.asarray(grid)
    B,L,G=len(worlds),len(grid)*len(NAMES),ms[0].G;owner=np.repeat(np.arange(B),L)
    z=np.stack([[profiles(f,kind)[name] for name in NAMES] for f in grid])
    series=np.stack([m.w.stock*z for m in ms]).reshape(B*L,TILES,G)
    common=np.array([[m.w.stock*profiles(f,kind)['fixed'][0] for f in grid] for m in ms])
    common=common.reshape(-1,G).repeat(len(NAMES),axis=0)
    batch=Batch(ms,True)
    ic=pack([m.initial() for m in ms])[owner]
    prepared=batch.run(ic,np.repeat(common[:,None],PRE,axis=1),owner,chunk=24)
    data=[]
    for length in lengths:
        s=[measure(prepared,box)]
        batch.init(prepared,series,owner)
        layout=batch.sequence
        for i in range(TILES):
            batch.sequence=cp.repeat(layout[:,i:i+1,:],length,axis=1)
            batch.execute(24)
            s.append(measure(batch.output(),box))
        batch.sequence=cp.repeat(cp.asarray(common[:,None]),max(AFTER),axis=1)
        for l,r in zip(AFTER,AFTER[1:]):
            batch.execute(24,l,r)
            s.append(measure(batch.output(),box))
        data.append(np.stack(s,1).reshape(B,len(grid),len(NAMES),len(s),-1))
    return np.stack(data,1)
def run():
    R.mkdir(exist_ok=True,parents=True)
    put(R/'plan.json',dict(cases=CASES,names=NAMES,lengths=DURATIONS,contexts=FS,meshes={k:asdict(b) for k,b in MESH.items()},metrics=METRICS))
    start=time.perf_counter()
    cases=[design(b)[j] for b,j in CASES]
    for kind in SPECTRA:
        for name,b in MESH.items():
            f=R/f'{kind}_{name}.npz';s=f.with_suffix('.json')
            if s.exists() and f.exists() and get(s)['hash']==sha(f):continue
            clock=time.perf_counter()
            y=replay(kind,cases,b)
            assert np.isfinite(y).all()
            count=len(cases)*len(FS)*len(NAMES)*(PRE+sum(d*TILES+max(AFTER) for d in DURATIONS))
            with f.with_suffix('.tmp').open('wb') as h:np.savez_compressed(h,counts=y.astype(np.float32),join=y[...,TILES:,:])
            f.with_suffix('.tmp').replace(f)
            put(s,dict(hash=sha(f),shape=y.shape,steps=count,seconds=time.perf_counter()-clock,done=utc()))
            print(kind,name,y.shape,round(time.perf_counter()-clock,2),round(time.perf_counter()-start,2),flush=True)
    put(R/'clock.json',dict(wall=time.perf_counter()-start,done=utc()))
def check():
    rows=[];changes=[]
    for kind in SPECTRA:
        refblock=original(kind)
        for name,b in MESH.items():
            f=R/f'{kind}_{name}.npz'
            assert get(f.with_suffix('.json'))['hash']==sha(f)
            file=np.load(f);values=file['counts'];end=file['join']
            assert np.array_equal(values[...,TILES:,:],end.astype(np.float32))
            assert refblock.shape==values.shape
            for j,d in enumerate(DURATIONS):
                low=refblock[:,j,...,4].min(-1)<1.e-8
                edge=refblock[:,j,...,7].max(-1)>.05
                flagged=low|edge
                edge2=values[:,j,...,7].max(-1)>.05
                for lag,h in enumerate(AFTER):
                    x=refblock[:,j,...,TILES+lag,0]
                    y=end[:,j,...,lag,0]
                    for status,F in [('all',np.ones_like(edge)),('clean',~flagged),('flagged',flagged)]:
                        if not F.any():continue
                        gap=np.abs(y[F]-x[F])
                        strong=abs(x[F])>np.log(1.1)
                        row=dict(spectrum=kind,mesh=name,length=d,lag=h,subset=status,n=int(F.sum()),max_error=gap.max(),mean=gap.mean(),
                            q50=np.median(gap),q95=np.quantile(gap,.95),edge_original=int(edge[F].sum()),edge_new=int(edge2[F].sum()),
                            same_sign=(np.sign(y[F])==np.sign(x[F])).mean(),strong=int(strong.sum()),
                            same_strong=(np.sign(y[F][strong])==np.sign(x[F][strong])).mean() if strong.any() else None)
                        rows.append(row)
                    for k in range(1,len(NAMES)):
                        for status,F in [('all',np.ones_like(edge[...,0])),('clean',~(flagged[...,0]|flagged[...,k]))]:
                            dx=(x[...,0]-x[...,k])[F];dy=(y[...,0]-y[...,k])[F]
                            strong=np.abs(dx)>np.log(1.1)
                            changes.append(dict(spectrum=kind,mesh=name,length=d,lag=h,subset=status,match=NAMES[k],n=len(dx),
                                mean_old=np.mean(abs(dx)),mean_new=np.mean(abs(dy)),mae=np.mean(abs(dy-dx)),strong=int(strong.sum()),
                                agree=(np.sign(dx[strong])==np.sign(dy[strong])).mean() if strong.any() else None))
    dump(R/'errors.csv',rows);dump(R/'differences.csv',changes)
    x=pd.DataFrame(rows)
    print(x.query("lag==0 and subset=='all'")[['spectrum','mesh','length','n','mean','q95','edge_original','edge_new','same_sign','same_strong']].round(4).to_string(index=False))
def pilot():
    np.testing.assert_allclose(COARSE.widths(),EXPAND.widths(),rtol=2.e-13)
    for i,s in enumerate((2,1,1)):np.testing.assert_allclose(EXPAND.mesh()[i][s:-s],COARSE.mesh()[i],rtol=1.e-13,atol=1.e-14)
    from gpu import kernel
    for b in MESH.values():print(b.shape(),kernel(b.shape(),11,b.nd,True)[1])
    y=replay('log',[BASELINE],COARSE,[.735],(6,))
    v=ref.load('log',-1)[0,1,3,index(profiles(.735,'log'),NAMES)]
    np.testing.assert_allclose(y[0,0,0],v,rtol=1.e-10,atol=1.e-10)
    print('texture replay confirmed')
if __name__=='__main__':
    for a in sys.argv[1:]:{'pilot':pilot,'run':run,'check':check}[a]()
