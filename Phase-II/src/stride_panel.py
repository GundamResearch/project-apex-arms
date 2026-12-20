"""CK. Whole-animal holdouts, direction and speed calibration."""
from stride_fit import *
from concurrent.futures import ProcessPoolExecutor
def run_panel():
    grad_test()
    rows=[];bins0=[];prediction={}
    workers=min(12,int(os.environ.get('APEX_JOBS','8')))
    start=perf_counter();inputs=list(settings())
    with ProcessPoolExecutor(workers) as pool:
        work={cell:pool.submit(perform,cell) for cell in inputs}
        for i,(case,handle) in enumerate(work.items(),1):
            rr,bb,pred=handle.result()
            rows+=rr;bins0+=bb
            k,s,j,form=case
            if k==0 and j>0:prediction[f'{s}_{j}_{form}']=pred
            if i%30==0:print(i,len(inputs),round(perf_counter()-start,2),flush=True)
    dump(CK/'fits.csv',rows);dump(CK/'sectors.csv',bins0)
    np.savez_compressed(CK/'validation.npz',**prediction)
    put(CK/'timing.json',dict(workers=workers,seconds=perf_counter()-start,groups=len(inputs),fits=len(rows),
         steps=POWERS_LONG(),order='Within each held-out animal, original input row order',parameters=PARAMS))
def POWERS_LONG():return list(POWERS)
def scoring():
    data=pd.read_csv(CK/'fits.csv')
    ids=data[data.omit>0]
    assert not data.duplicated(['scenario','animal','omit','form','shape']).any()
    x=load_data()
    assert set(x)==set(ANIMALS)
    phases=['scenario','form','shape']
    scores=ids.groupby(phases+['animal'])[['loss','coverage','minimum','maximum']].mean().reset_index()
    scores.to_csv(CK/'loss.csv',index=False)
    areas=scores.groupby(phases)[['loss','coverage']].mean().reset_index()
    areas.to_csv(CK/'summary.csv',index=False)
    pair=ids.set_index(['scenario','form','animal','omit','shape']).loss.unstack('shape').reset_index()
    pair['gain']=1.-pair.ellipse/pair.box
    pair['reduction']=pair.box-pair.ellipse
    pair['win']=pair.gain>0.
    pair.to_csv(CK/'paired.csv',index=False)
    results=[]
    for (i,mode),r in pair.groupby(['scenario','form']):
        for who in ANIMALS+['average']:
            k=r[r.animal==who] if who!='average' else r
            loss=k.groupby('animal')[['ellipse','box']].mean()
            gain=1.-loss.ellipse/loss.box
            z=dict(scenario=i,form=mode,animal=who,n=len(k),wins=int(k.win.sum()),mean_animal=k.gain.mean(),
                   min_gain=k.gain.min(),maximum_gain=k.gain.max(),species_gain=gain.mean(),
                   loss_ellipse=loss.ellipse.mean(),loss_box=loss.box.mean(),
                   ratio_of_means=1.-loss.ellipse.mean()/loss.box.mean())
            results.append(z)
            if i==0 and mode=='speed':print(who,z['wins'],round(z['species_gain'],5),flush=True)
    dump(CK/'gains.csv',results)
    transfer=[]
    for (i,mode),k in scores.groupby(['scenario','form']):
        grouped=k.pivot(index='animal',columns='shape',values='loss')
        for who in ANIMALS:
            other=grouped.drop(index=who)
            # Training-averaged relative loss among other species, scale corrected by the box baseline.
            chosen=other.div(other.box,axis=0).mean().idxmin()
            v=grouped.loc[who]
            transfer.append(dict(scenario=i,form=mode,test=who,selected=chosen,loss=v[chosen],
               against_independent=1.-v[chosen]/v.box,against_ellipse=1.-v[chosen]/v.ellipse,
               lowest=v.idxmin(),regret=v[chosen]/v.min()-1.))
    dump(CK/'transfer.csv',transfer)
    largest=0.
    with np.load(CK/'validation.npz') as preds:
        for _,a in ids[ids.scenario==0].iterrows():
            x0=x[a.animal];rec=x0[x0[:,0]==a.omit]
            p=preds[f'{a.animal}_{a.omit}_{a.form}'][list(POWERS).index(a['shape'])]
            d=np.hypot(*rec[:,2:4].T)-p
            error=max(abs(np.mean(np.where(d>=0.,.98*d,-.02*d))-a.loss),abs(np.mean(d<=0.)-a.coverage))
            largest=max(largest,error)
    assert largest<1.e-12
    valid=dict(fits=len(data),loo=len(ids),subjects=int(ids.omit.groupby(ids.animal).nunique().sum()),
        warnings=int((data.converged==0).sum()),clipped=int((data.clamped>0).sum()),
        start_gap=data.restart.max(),gradient=data.projected.max(),audit=largest)
    put(CK/'check.json',valid)
    print(valid,flush=True)
if __name__=='__main__':
    if '--score' not in sys.argv:run_panel()
    scoring()
