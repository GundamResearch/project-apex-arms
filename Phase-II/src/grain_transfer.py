"""CS4. Transfer experiment. The field and estimator routines use the same design as in
skull_panel.run and skull_score.assemble, pinned locally to preserve earlier CS3 inputs."""
from grain_panel import *
from concurrent.futures import ThreadPoolExecutor
def plans(which):
    assert which=='mixture'
    s=get(MIX/'selection.json');assert s['source']==sha(MIX/'grain.csv')
    return [(p['key'],p) for k in s['selected'] for g in GRAIN for p in [proposal(g,k,61,2048)]]
def run(which):
    validate_manifest()
    folder=WIDE/which
    t=perf_counter();s=None;outputs=0
    with Meter(1.) as met, ThreadPoolExecutor(1) as pool:
        stamp=met.stamp.replace(':','-')
        for key,p in plans(which):
            p=p|dict(log_fields=ALL,derived=FINAL_FIELDS)
            name=folder/key;name.mkdir(exist_ok=True,parents=True)
            path=name/'plan.json'
            if path.exists():assert get(path)==p
            else:put(path,p)
            pin=sha(path);start=len(met.records);ts=perf_counter()
            n=p['width'];count=0;full=p['trials']//n*len(p['masks'])
            assert p['trials']%n==0
            kept=0;todo=None;begins=0;fresh=0
            for off in range(0,p['trials'],n):
                a=slot(name,off,-1)
                test=restore(a,pin,off,-1)
                if test:kept+=test['eligible']
                d=None
                for mask in p['masks']:
                    f=slot(name,off,mask)
                    count+=1
                    if restore(f,pin,off,mask):
                        assert test
                        continue
                    if s is None:s=Population()
                    if d is None:
                        begins+=1
                        met.active=key+'_origin'
                        d,u,v=history(s,p,off,n)
                        if test:
                            with np.load(a,allow_pickle=False) as z:
                                for k in d:np.testing.assert_array_equal(z[k],d[k])
                            for k in ['source','residents','naive','stock']:assert test[k]==u[k]
                        else:
                            checkpointer(a,u|dict(design=pin,first=off,cell=-1),d);kept+=u['eligible']
                        print('start',key,off,kept,round(u['wall'],2),round(perf_counter()-t,1),flush=True)
                    met.active=key+'_'+str(mask)
                    b,m=apply(s,p,off,n,d,v,mask)
                    if todo:todo.result()
                    todo=pool.submit(checkpointer,f,m|dict(design=pin,first=off,cell=mask),b)
                    outputs+=1;fresh+=1
                    if count%4==0 or count==1:
                        print('CS4',which,key,count,full,kept,round(m['wall'],2),round(perf_counter()-ts,1),round(perf_counter()-t,1),flush=True)
                if todo:todo.result();todo=None
                if d is not None:
                    del d,v
                    if met.records:dump(name/('trace_'+stamp+'.csv'),met.records[start:])
            if fresh:
                put(name/('device_'+stamp+'.json'),dict(device=model(),origin=begins,interventions=fresh,seconds=perf_counter()-ts))
            print('checked',key,kept,fresh,round(perf_counter()-t,2),flush=True)
    put(folder/('device_'+stamp+'.json'),dict(records=outputs,device=model(),meter=met.stats()))
def assemble(which,key,p,off_list=None,save=True):
    root=WIDE/which/key
    spec0=p|dict(log_fields=ALL,derived=FINAL_FIELDS)
    assert get(root/'plan.json')==spec0
    sig=sha(root/'plan.json');n=p['width']
    all_m=[];ar=[];orig=[];reg=[];recruit=[];md=[];moves=[];plan=len(plans(which));true=plan*21
    for off in (off_list if off_list is not None else range(0,p['trials'],n)):
        def read(mask):
            f=slot(root,off,mask);meta=restore(f,sig,off,mask);assert meta is not False
            with np.load(f,allow_pickle=False) as q:data={k:q[k] for k in q}
            assert meta['pulses']==(3 if mask<0 else 1)*n
            all_m.append(meta)
            return data,meta
        d,m=read(-1)
        for j,seed in enumerate(p['pre_add']):
            np.testing.assert_array_equal(d['seed'][j],np.arange(n)+off+p['seed']+seed)
        assert digest(d['naive'])==m['naive'] and digest(d['stock'])==m['stock']
        np.testing.assert_array_equal(d['donor'][:,132],d['donor_counts'].sum(1))
        np.testing.assert_array_equal(d['resident'][:,-1],d['resident_counts'].sum(1))
        np.testing.assert_array_equal(d['eligible'],d['donor'][:,132,0]>=6)
        np.testing.assert_array_equal(pick(p,off,d['donor_counts'][:,:,0]),d['slots'])
        np.testing.assert_array_equal(d['donor'][:,-1],d['donor_final'].sum(1))
        np.testing.assert_array_equal(d['natural'][:,:,FIELDS['focal.n']],d['donor'][:,PRE_T+[132+u for u in PRE_T],0])
        assert d['eligible'].sum()==m['eligible'] and not d['stock'][~d['eligible']].any()
        y=np.empty((n,32,3));extras=[]
        for mask in range(32):
            v,h=read(mask)
            assert h['stock']==digest(hybrid(d,mask))
            np.testing.assert_array_equal(v['seed'],d['seed'][2])
            z=v['count'];u=z[:,:,0]
            live=d['eligible'] if mask else np.ones(n,bool)
            np.testing.assert_array_equal(u[:,0],6*live)
            assert np.all(np.diff((z>0).astype('i1'),axis=1)<=0)
            np.testing.assert_array_equal(z[:,0,1:],d['resident_counts'][:,:,1:].sum(1))
            np.testing.assert_array_equal(z[:,-1],v['last'].sum(1))
            assert np.all(v['margin']>0.)
            r=-np.expm1(-v['fert'][:,None].astype(float)*v['path']/(16384.*64))
            predicted=64*np.ceil((1<<23)*r-.5).sum(1)/(1<<23)
            np.testing.assert_array_equal(predicted,v['expected'])
            # Zero-innovation equality for *all* four population histories.
            if key=='fixed':
                if mask==0:base=z
                np.testing.assert_array_equal(z[d['eligible']],base[d['eligible']])
            y[:,mask]=np.column_stack([predicted,u[:,-1]>0,u[:,:132].sum(1)/(132*512)])
            if not mask or mask==31:extras.append(u)
        assert not y[~d['eligible'],1:,:].any()
        assert not y[~d['eligible'],31,:].any()
        ar.append(y);orig.append(d);recruit.append(np.stack(extras,1))
    raw={k:np.concatenate([d[k] for d in orig],axis=0) for k in ('natural','donor','allocation','eligible','stock','naive','resident')}
    y=np.concatenate(ar)
    ok=raw['eligible'];m=len(y)
    # No component estimate is reported for failed histories.
    eff=weights_h()
    V=np.einsum('ic,ncp->nip',eff,y[ok])
    net=y[ok,31]-y[ok,0]
    policy=y[:,31]-y[:,0]
    assert np.max(abs(V.sum(axis=1)-net),initial=0.)<1.e-11
    rows=[];direct=[]
    for i,k in enumerate(TESTS):
        mat=net if i==5 else (policy if i==6 else V[:,i])
        for j,g in enumerate(MEASURE):
            rows.append(dict(panel=key,test=k,measure=g,**stats(mat[:,j],true)))
            if i<5:
                def mean(mask):
                    return y[ok,mask,j].mean() if ok.any() else np.nan
                direct.append(dict(panel=key,measure=g,test=k,naive=mean(0),alone=mean(1<<i),
                   removed=mean(31^(1<<i)),complete=mean(31),eligible=int(ok.sum()),attempts=m))
    diag=physical(key,raw)
    last=observe_last(raw)
    book=dict(panel=key,attempts=m,eligible=int(ok.sum()),natural=m,host=m,transfers=32*m,
              eligible_transfers=32*int(ok.sum()),baseline_other=int(m-ok.sum()),pulses=sum(a['pulses'] for a in all_m),
              adults=np.sum([h['total'] for h in all_m],0,dtype='i8').tolist(),residual=float(max(max(a['maxerr']) for a in all_m)),
              wall=sum(a['wall'] for a in all_m),design=sig)
    book['opportunities']=sum(book['adults'][:2])*24
    assert book['pulses']==m*35 and book['residual']<1e-9
    if save:
        assert m==p['trials']
        dump(root/'shapley.csv',rows);dump(root/'direct.csv',direct)
        dump(root/'natural.csv',[diag]);put(root/'effort.json',book)
        np.savez_compressed(root/'outcomes.npz',responses=y,eligible=ok,last=last,components=V,transplants=np.concatenate(recruit))
    return rows,direct,book,diag,last

def score_all():
    r=WIDE/'mixture';both=[];one=[];eff=[];focal=[];contrast=[];joints=[];keep={}
    for key,p in plans('mixture'):
        rows,a,b,d,_=assemble('mixture',key,p)
        both+=rows;one+=a;eff.append(b);focal.append(d)
        with np.load(r/key/'outcomes.npz',allow_pickle=False) as z:
            y=z['responses'];ok=z['eligible'];comp=z['components']
        v=np.zeros((len(y),7,3));v[:,5]=y[:,31]-y[:,0];v[:,6]=v[:,5];v[ok,:5]=comp;v[~ok,5]=0.
        if p['grain']=='event':base=y;u=v;available=ok;control=key
        else:
            pair=ok&available
            joints.append(dict(base=control,other=key,shared=int(sum(pair)),base_alone=int(sum(available&~ok)),
                   other_alone=int(sum(ok&~available)),neither=int(sum(~ok&~available))))
            for i,n in enumerate(TESTS):
                h=v-u if n=='policy' else (v-u)[pair]
                for j,g in enumerate(MEASURE):
                    contrast.append(dict(base=control,other=key,test=n,measure=g,**stats(h[:,i,j],126)))
        print(key,b['eligible'],d['last'],[round(t['estimate'],4) if t['estimate']!='' else '-' for t in rows if t['measure']=='present'],flush=True)
    for name,z in [('shapley',both),('direct',one),('natural',focal),('contrasts',contrast),('joints',joints)]:dump(r/(name+'.csv'),z)
    put(r/'effort.json',eff)
if __name__=='__main__':
    run('mixture');score_all()
