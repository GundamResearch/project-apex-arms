"""Independent BP6 histories. Split the gate of the rival and focal guild."""
from deployment import *
CHECK=BH/'repeat_gate'
VALID=CHECK/'primary'
OTHER=CHECK/'sensitivity'
def define_grid(primary):
    base=dict(block=211,id=1825,clock=1,transfer='selected',case='trunk',agency='obligate',cost=1.,
         market=True,social=True,neutral=False,relax=1.,shape='default',stage='all',guild='HR',control='original')
    if primary:return [base|dict(filter=j,rival=j,use=u,arm='main') for j,u in product(range(4),['on','off'])]
    rows=[]
    for i,k in enumerate([1825,0,272,440,1269,1040]):
        for j,u in product((0,2,3),['on','off']):
            cell=base|dict(block=221+i,id=k,filter=j,rival=j,use=u)
            q=dict(central={},fixed=dict(guild='H0R0'),isolated=dict(guild='H0'),facultative=dict(agency='conditional'),broad=dict(case='broad'))
            if k!=0:q['ordinary']=dict(transfer='founders')
            if k==1825:
                for name in ('gap','contact','armrisk','armcost','pressure'):
                    q[name]=dict(control=name)
                q['ancestral']=dict(transfer='physical')
                q['solitary']=dict(market=False,social=False)
                q['earlyarm']=dict(stage='arms_only')
            if k in [1825,1269,1040] and j!=0:
                q['focal_only']=dict(rival=0);q['rival_only']=dict(filter=0)
            for t,a in q.items():rows.append(cell|a|dict(arm=t))
    return rows
class Targeted(FreeUse):
    def __init__(self,case,h):
        super().__init__(case=case);self.h=h
    def run(self,*a,**kw):
        # g0 evolves, its controller is read from the second half of params.
        self.params[:self.w,PARAM.index('early')]=self.h['rival']
        if self.h['control']!='original':
            k=self.h['control']
            self.params[:,PARAM.index(k)]=DEFAULT[k]
            if k=='contact' and self.h['use']=='off':self.params[self.w:,PARAM.index(k)]=0.
        return super().run(*a,**kw)
def panels_run(path,primary):
    path.mkdir(exist_ok=True,parents=True)
    h=define_grid(primary)
    n=2048 if primary else 256
    book=dict(cells=[dict(cell=j,label=v) for j,v in enumerate(h)],rep=n,block=256,ticks=TICKS_BK,
        history=TRAJECTORY,columns=ALL,regions=KEYS,derived=Endpoints.names,cuts=CUTS.tolist(),effects=TXNAMES,
        fate=FATES,bounds=EDGES,coordinates=GEN2,source=sha(ht.OB/'grid/design.json'))
    form=path/'plan.json'
    if form.exists():assert get(form)==json.loads(json.dumps(book))
    else:put(form,book)
    sig=sha(form)
    order=sorted(range(len(h)),key=lambda i:h[i]['case'])
    t0=perf_counter()
    with Meter(.75) as log,ThreadPoolExecutor(1) as pool:
        work=None;s=None
        for count,k in enumerate(order):
            a=path/f'p{k:04d}.npz';b=a.with_suffix('.json')
            if a.exists() and b.exists():
                meta=get(b)
                assert meta['design']==sig and meta['sha']==sha(a)
                continue
            log.active=a.stem
            item=h[k];blocks=[];headers=[]
            if s is None or s.case!=item['case']:s=Targeted(item['case'],item)
            s.h=item
            # Offsetting the keys across batches is recorded in each header.
            for i in range(0,n,256):
                t=perf_counter()
                w=initialise(s,[item],256,step=i)
                result=s.run(TICKS_BK,keep=True,visit=(ep:=Endpoints(s)))
                cost=perf_counter()-t
                rec,err=account_all(s,result)
                out=trim(s,result,[FIELDS[c] for c in TRAJECTORY],())|rec|dict(derived=ep.out)
                blocks.append(out)
                y=result['qc']
                headers.append(dict(start=w[0].seed,end=w[-1].seed,max_err=y[...,7:12].max((0,1,2)).tolist(),
                    breeders=y[...,:4].sum((0,1,2)).tolist(),check=max(err.values()),cost=cost))
                del result,y
            vals={c:np.concatenate([q[c] for q in blocks]) for c in blocks[0]}
            meta=dict(design=sig,cells=[k],n=n,rep=n,turns=24,capacity=64,steps=s.steps,blocks=headers,
                max_err=np.max([q['max_err'] for q in headers],0).tolist(),
                breeders=np.sum([q['breeders'] for q in headers],0).tolist(),gpu_s=sum(q['cost'] for q in headers))
            if work:work.result()
            work=pool.submit(checkpointer,a,meta,vals)
            if primary or count%5==0 or count+1==len(h):
                print(path.name,count+1,len(h),item['case'],round(meta['gpu_s'],2),round(perf_counter()-t0,1),flush=True)
                if log.records:dump(path/('profile_'+log.stamp.replace(':','-')+'.csv'),log.records)
        if work:work.result()
    put(path/('device_'+log.stamp.replace(':','-')+'.json'),dict(model=model(),stats=log.stats()))
if __name__=='__main__':panels_run(VALID,True);panels_run(OTHER,False)
