"""BP4 branch and contour sensitivity across all recorded body contacts."""
from occlusion import *
SPECS=[
  ('strict',1,0.,BASE),('central',2,0.,BASE),('liberal',3,0.,BASE),
  ('stricter_upper',2,.015,BASE),('skin',3,.015,BASE),
  ('fine',3,0.,('dense',0.,0.,63,.5)),('midfine',2,0.,('dense',0.,0.,63,.5)),
  ('hingeA',3,0.,('hingeA',.020,-.020,31,2)),('hingeB',3,0.,('hingeB',-.020,.020,31,2))]
LEVELS=['admit','upper','lower','contact','sweep']
def contact_plan():
    return dict(ledger=sha(BGATE/'design.json'),sites=SPECS,shape=CASES,levels=LEVELS,subset=bs.SETS[15].tolist())
def gather(path,specs=SPECS):
    h=sha(path/'design.json')
    rows=[];times=[]
    for name in CASES:
        a=ledger(name)
        z=a['labels'][:,0]
        for tag,*_ in specs:
            f=path/f'{name}__{tag}.npz'
            head=get(f.with_suffix('.json'))
            assert head['sha']==sha(f) and head['design']==h
            with np.load(f) as file:level=file['level']
            assert len(level)==len(z)
            times.append(head)
            tally=a['tally']
            for i,(number,arm) in enumerate(product(SETTINGS,['original','enlarged'])):
                mask=z==i
                line=dict(case=name,variant=tag,id=number,arm=arm,lives=LIVES,
                    intercept=int(tally[i,4]),unrestricted=int(mask.sum()))
                assert line['unrestricted']==int(tally[i,12])
                for j,key in enumerate(LEVELS):
                    part=(level>j)&mask
                    line[key]=int(part.sum())
                    line['utility_'+key]=a['context'][part,3].sum()
                rows.append(line)
    data=pd.DataFrame(rows)
    data.to_csv(path/'census.csv',index=False)
    n=sum(q['n'] for q in times)
    profile=dict(replayed=n,observations=n//len(specs),panel_lives=LIVES*len(CASES)*len(SETTINGS)*2,
        seconds=sum(q['seconds'] for q in times),skills=LEVELS)
    put(path/'size.json',profile)
    print(profile)
    print(data.groupby('variant')[['unrestricted']+LEVELS].sum().to_string())
    print(data.query("variant=='liberal'").groupby('case')[['unrestricted']+LEVELS].sum().to_string())
def save(f,y,t,design,name,tag,chunk=4096):
    level=y[:,0].astype('u1')
    sel=np.where(level>=3)[0]
    k=np.where((level>=1)&(level<3))[0]
    ids=np.union1d(sel,k[::max(1,len(k)//chunk)])
    out=dict(level=level,ids=ids.astype('i4'),guards=y[ids])
    header=dict(seconds=perf_counter()-t,design=design,n=len(y),case=name,setting=tag,counts=np.bincount(level,minlength=6).tolist())
    return checkpointer(f,header,out)
def run():
    OCC.mkdir(exist_ok=True,parents=True)
    file=OCC/'design.json'
    if file.is_file():assert json.loads(json.dumps(contact_plan()))==get(file)
    else:put(file,contact_plan())
    key=sha(file);t0=perf_counter()
    with Meter(.45) as log:
        for case in CASES:
            item=ledger(case)
            for tag,mode,pad,h in SPECS:
                f=OCC/f'{case}__{tag}.npz'
                if f.exists() and f.with_suffix('.json').is_file():
                    a=get(f.with_suffix('.json'))
                    assert a['sha']==sha(f) and a['design']==key
                    continue
                log.active=f.stem
                t=perf_counter()
                y=probe(item['query'],mode,pad,h)
                a=save(f,y,t,key,case,tag)
                print(case,tag,a['counts'],round(a['seconds'],2),round(perf_counter()-t0,2),flush=True)
        dump(OCC/('profile_'+log.stamp.replace(':','-')+'.csv'),log.records)
    put(OCC/('device_'+log.stamp.replace(':','-')+'.json'),dict(model=model(),stats=log.stats()))
    gather(OCC)
if __name__=='__main__':run()
