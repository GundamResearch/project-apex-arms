"""BW2. Matched-load displacement studies. Archive all maxima and counts, plus witnesses."""
from matched import *
def cell_path(name,b,shape):return BW2/'panels'/(name+'_'+b.key+'_'+shape+'.npz')
def design():
    return dict(conditions=CONDITIONS,models=[b.key for b in shifts()],name=['basis','shift'],shape=['wide','round','compact','long'],
        mass=MASS_GRID,rom=HINGES.tolist(),coeff=BASEM,quality='full triangle adjacency',
        site=['row','sign','left','right','fraction','sine','x','z'],results=['score','compactID','sites','lifts','small_lifts'],
        counts=['excluded','minor_digit','false_edge','no_tangent_or_removed','vertex','edge'],
        check={x:sha(ROOT/'src'/x) for x in ['matched.h','matched.py','handsweep.py','handsweep.h','transfer_shape.py','shaft_geometry.py']})
def run():
    d=design();out=BW2/'panels';out.mkdir(exist_ok=True,parents=True)
    put(BW2/'design.json',d)
    sig=sha(BW2/'design.json')
    now=perf_counter();rows=[];fresh=0;first=[]
    with Meter(.5) as log:
        for name in d['name']:
            booked=False
            for k,b in enumerate(shifts()):
                a0=None
                for g in d['shape']:
                    path=cell_path(name,b,g);m=path.with_suffix('.json')
                    if path.exists() and m.exists():
                        row=get(m);assert sha(path)==row['sha'] and sig==row['design']
                    else:
                        log.active=path.stem;t=perf_counter()
                        if not booked:
                            book=surface_bank(geometry(name)[0],True);booked=True
                        if a0 is None:
                            a0=static_terms(name,b)
                        t1=perf_counter()
                        r,p,details=gather(name,b,g,book,a0)
                        t2=perf_counter()
                        n=int(sum(details))
                        assert n==2*len(MASS_GRID)*COUNT
                        v=int(details[-1]+details[-2])
                        np.savez_compressed(path,metric=r,maxima=p,histogram=details)
                        row=dict(name=name,build=b.key,shape=g,cases=n,static=int(a0[1].sum()),connected=int(a0[2].sum()),
                            admitted=v,efforts=v*len(CONDITIONS),prepare=t1-t,calculation=t2-t1,seconds=perf_counter()-t,
                            design=sig,sha=sha(path),**{s:int(x) for s,x in zip(d['counts'],details)})
                        put(m,row)
                        fresh+=1
                    rows.append(row)
                print(name,k+1,len(shifts()),b.key,'accepted',sum(x['admitted'] for x in rows[-4:]),round(perf_counter()-now,2),flush=True)
                if log.records:dump(BW2/('load_'+log.stamp.replace(':','-')+'.csv'),log.records)
    dump(BW2/'timing.csv',rows)
    total={k:sum(x[k] for x in rows) for k in ['cases','admitted','efforts','prepare','calculation','seconds',*d['counts']]}
    print(total,flush=True)
    put(BW2/('run_'+log.stamp.replace(':','-')+'.json'),dict(**total,model=model(),meter=log.stats(),fresh=fresh))
if __name__=='__main__':run()