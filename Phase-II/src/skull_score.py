"""CS3. Five-group founder attribution and preservation of unfiltered natural histories."""
from skull_panel import *
from math import comb,factorial
from scipy.stats import t as student
from collections import Counter
TESTS=list(HEAD_GROUP)+['complete','policy']
MEASURE=['expected','present','abundance']
NATURAL=['present','head','arm','learn','mass']
def weights_h():
    # Shapley weights, then deterministic verification by 120 explicit orders.
    p=np.zeros((5,32));q=np.zeros_like(p,dtype=int)
    for i in range(5):
        bit=1<<i
        for k in range(32):
            if k&bit:continue
            f=1/(5*comb(4,k.bit_count()))
            p[i,k]-=f;p[i,k+bit]+=f
    for order in permutations(range(5)):
        k=0
        for i in order:
            q[i,k]-=1;k+=1<<i;q[i,k]+=1
        assert k==31
    assert np.array_equal(p,q/120.)
    return p
def stats(v,norm):
    v=np.asarray(v);m=len(v)
    if m<2:return dict(n=m,estimate=float(v[0]) if m else '',mcse='',low='',high='',higher='',lower='',tied='',family=norm)
    e=v.std(ddof=1)/np.sqrt(m)
    t=student.isf(.025/norm,m-1)*e
    return dict(n=m,estimate=v.mean(),mcse=e,low=v.mean()-t,high=v.mean()+t,
        higher=int(sum(v>1.e-12)),lower=int(sum(v< -1.e-12)),tied=int(sum(abs(v)<=1.e-12)),family=norm)
def masked(v,zero):
    return np.divide(v,zero,out=np.zeros_like(v,dtype=float),where=zero>0)
def observe_last(q):
    n=q['natural'][:,-1,FIELDS['focal.n']];keep=n>0
    values={'present':keep*1.}
    for s in NATURAL[1:]:
        values[s]=masked(q['natural'][:,-1,FIELDS['focal.'+s]],n)-keep*G0[AG.index(s)]
    return np.column_stack([values[k] for k in NATURAL])
def physical(name,d):
    a=d['natural']
    e=a[:,-1,FIELDS['focal.n']];r=d['donor'][:,-1,0]
    ok=e>0
    out=dict(panel=name,worlds=len(e),at132=d['eligible'].sum(),exposed=ok.sum(),last=(r>0).sum(),
       loss_last=int((ok&(r==0)).sum()),first_index_0=int((d['donor'][:,0,0]==0).sum()),
       census_last=r.mean(),mean_exposed_census=e.mean())
    for field in ['rival','grazer','browser']:
        count=d['donor'][:,-1,GUILDS.index(field)]
        out[field+'_final']=(count>0).sum()
        out[field+'_mean']=count.mean()
    for k,v in enumerate(FINAL_FIELDS):
        if ok.any():
            z=d['allocation'][ok,k]/e[ok]
            out[v]=np.mean(z);out[v+'_pooled']=np.sum(d['allocation'][:,k])/e.sum()
        else:out[v]=out[v+'_pooled']=''
    for k in AG+['held','intercept','dental','jaw_N','arm_N','kill','coverage','strong_arm','clipped','L','A','J','G','ratio','neural']:
        z=a[:,-1,FIELDS['focal.'+k]]
        out[k]=np.mean(z[ok]/e[ok]) if ok.any() else ''
    return out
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
def within(nat):
    base=nat['square_median']
    contrasts=[]
    for name,y in nat.items():
        if name=='square_median':continue
        for j,m in enumerate(NATURAL):
            contrasts.append(dict(panel=name,measure=m,**stats(y[:,j]-base[:,j],85)))
    return contrasts
def run(which):
    root=WIDE/which
    rows=[];direct=[];eff=[];metrics=[];natural={}
    for key,p in plans(which):
        u,v,b,d,l=assemble(which,key,p)
        rows+=u;direct+=v;eff.append(b);metrics.append(d);natural[key]=l
        print(which,key,b['eligible'],b['attempts'],d['last'],[round(q['estimate'],4) if q['estimate']!='' else '-' for q in u if q['measure']=='present'],flush=True)
    if which=='core':dump(root/'paired.csv',within(natural))
    dump(root/'shapley.csv',rows);dump(root/'direct.csv',direct)
    put(root/'effort.json',eff);dump(root/'natural.csv',metrics)
    print(which,'total',sum(q['pulses'] for q in eff),sum(q['opportunities'] for q in eff),flush=True)
if __name__=='__main__':
    for group in sys.argv[1:] or ['core','pressure']:run(group)