from occlusion_panel import *
AP=bs.BP/'tolerance'
def choices():
    for n in [15,31,63]:
        for deg in (2.,1.,.50,.25,.125):
            yield ('sweep'+str(n)+'x'+str(deg).replace('.','_'),0.,0.,n,deg)
def run():
    d=AP;d.mkdir(exist_ok=True)
    book=dict(settings=list(choices()),ledger=sha(BGATE/'broad.npz'),levels=LEVELS,mode=3)
    f=d/'study.json'
    if f.is_file():assert get(f)==json.loads(json.dumps(book))
    else:put(f,book)
    t0=perf_counter()
    x=ledger('broad')['query']
    rows=[];prev=None
    with Meter(.45) as log:
        for op in choices():
            h=op[0];file=d/(h+'.npz')
            if file.exists() and file.with_suffix('.json').exists():
                a=get(file.with_suffix('.json'));assert a['sha']==sha(file) and a['design']==sha(f)
            else:
                log.active=h
                t=perf_counter()
                y=probe(x,3,0.,op)
                a=save(file,y,t,sha(f),'broad',h,1)
            with np.load(file) as content:grade=content['level']
            lost=int(np.sum((prev>=5)&(grade<5))) if prev is not None and op[-1]!=2 else 0
            row=dict(n=op[-2],step=op[-1],lost=lost,count=len(x),seconds=a['seconds'])
            for i,k in enumerate(LEVELS):row[k]=int(sum(a['counts'][i+1:]))
            print(h,round(perf_counter()-t0,2),row['lower'],row['sweep'],lost,flush=True)
            rows.append(row);prev=grade
    pd.DataFrame(rows).to_csv(d/'sensitivity.csv',index=False)
    put(d/('profile_'+log.stamp.replace(':','-')+'.json'),dict(model=model(),stats=log.stats()))
if __name__=='__main__':run()
