"""CB4. Independent unit = the reciprocal introduction pair with one history per side."""
from delay_long import *
from resident_score import linear
from scipy.stats import t
from value_map import GENE_BITS,make
FIELDS_LONG=['persist','expected','early','abundance','final']
REPS=8192
BOOT_KEY=781066012
def check_all(n0=None,write=True):
    cfg=design_long();plan=LONG/'design.json';assert get(plan)==cfg
    sig=sha(plan);pre=[];post=[];valid=[];numbers=[];err=0.;gap=1.;traces=[]
    if n0 is not None:assert not write and n0%N==0
    for off in range(0,n0 or 2*cfg['pairs'],N):
        m,v=readfile(path_long(off),sig)
        base=VAULT+cfg['block']*1000000+off
        assert m['key']==base+100000 and m['first']==off
        assert digest(v['stock'])==m['initial'] and digest(v['naive'])==m['naive']
        assert digest(v['census'].astype('u4'))==m['sites']
        est=v['census'][:,:,0].sum(1)>=6
        keep=est&est[np.arange(len(est))^1]
        np.testing.assert_array_equal(keep,v['used'])
        valid.append(keep);pre.append(m)
        outs={};tmp=[];path=[]
        for j,a in enumerate(cfg['cells']):
            u,x=readfile(path_long(off,j),sig)
            assert u['b']==a['price'] and u['cell']==j and u['key']==base and u['first']==off
            g=make(v|dict(external=v['stock'][np.arange(N)^1]),a['mask'])
            assert digest(np.ascontiguousarray(g))==u['genotype']
            assert np.all(v['reference']==u['reference']) and u['reference']>0.
            assert np.isfinite(x['rates']).all()
            np.testing.assert_array_equal(x['population'].sum(1),x['exposure'])
            np.testing.assert_array_equal(x['population'][:,32],x['early'])
            np.testing.assert_array_equal(x['population'][:,0],keep*6)
            alive=x['terminal'][:,0]
            total=np.column_stack([x['population'],alive])
            assert not ((total[:,1:]>0)&(total[:,:-1]==0)).any()
            assert not alive[~keep].any()
            tmp.append(np.column_stack([alive>0,x['initial'],x['early']>0,x['exposure'],alive]))
            path.append(total)
            post.append(u);gap=min(gap,u['gap'])
            outs[a['origin'],a['policy'],a['price']]=x
        err=max(err,validate_group(outs))
        numbers.append(np.stack(tmp,0));traces.append(np.stack(path,0))
    x=np.concatenate(numbers,1);tails=np.concatenate(traces,1);live=np.concatenate(valid)
    ok=live[::2];assert np.array_equal(ok,live[1::2])
    status=[];tests=[];extra=[];timeline=[];vals={}
    for j,a in enumerate(cfg['cells']):
        vals[a['origin'],a['policy'],a['price']]=x[j]
        status.append(a|dict(eligible=int(ok.sum()),n=len(ok),survived=int(x[j,:,0].sum()))|
                dict(zip(FIELDS_LONG,x[j,live].mean(0))))
        m=tails[j,live]
        timeline.extend(a|dict(step=k,persist=alive,abundance=y) for k,(alive,y) in enumerate(zip((m>0).mean(0),m.mean(0))))
    main=[]
    for name in MORPH:
        for policy,b in [('whole',b) for b in SCALE]+[('paid',1.),('use',1.)]:
            on=vals[name,'off' if policy=='paid' else 'whole',b]
            off=vals[name,'off' if policy=='use' else 'never',1.]
            y=(on-off).reshape(-1,2,len(FIELDS_LONG)).mean(1)
            assert not y[~ok].any()
            for k,outcome in enumerate(FIELDS_LONG):
                primary=(k==0 and policy=='whole')
                m=18 if primary else len(FIELDS_LONG)*len(MORPH)*(2+len(SCALE))-18
                z=y[ok,k]
                base=dict(origin=name,channel=policy,price=b,outcome=outcome,all_attempts=y[:,k].mean(),
                    all_se=y[:,k].std(ddof=1)/np.sqrt(len(y)),gain=int((z>0.).sum()),loss=int((z<0.).sum()),
                    no_change=int((z==0.).sum()),omission_shift=abs(z-z.mean()).max()/(len(z)-1),
                    improved_hosts=int((on[:,k]>off[:,k]).sum()),lost_hosts=int((on[:,k]<off[:,k]).sum()))
                record=base|linear(z,m)
                if primary:tests.append(record);main.append(z)
                else:extra.append(record)
    Z=np.stack(main,1);assert Z.shape==(ok.sum(),18)
    data=Z-Z.mean(0);gen=np.random.Generator(np.random.Philox(BOOT_KEY));samples=[]
    n=len(data);pr=np.full(n,1./n)
    for i in range(0,REPS,256):
        W=gen.multinomial(n,pr,size=256)
        samples.append(np.abs(W.astype('d')@data/n))
    mx=np.concatenate(samples)
    boot=float(np.quantile(mx.max(1),.95,method='higher'))
    for r in tests:r.update(simboot_lo=r['estimate']-boot,simboot_hi=r['estimate']+boot)
    def cost(lines,steps):
        n=sum(m['subjects'] for m in lines)
        a=np.sum([m['breeders'] for m in lines],0).astype('i8')
        return dict(worlds=n,steps=n*steps,consumers=a.tolist(),opportunities=24*int(sum(a[:2])),
            worst=np.max([m['max_err'] for m in lines],0).tolist(),seconds=sum(m['seconds'] for m in lines))
    audit=dict(prior=cost(pre,132),post=cost(post,264),n=int(len(ok)),eligible=int(ok.sum()),rate_error=err,minimum_gap=gap,
                repeats=REPS,seed=BOOT_KEY,bootstrap_95=boot)
    y=pd.DataFrame(tests)
    if write:
        for name,rows in [('persistence',tests),('means',status),('other',extra),('series',timeline)]:
            pd.DataFrame(rows).to_csv(LONG/(name+'.csv'),index=False)
        put(LONG/'audit.json',audit)
    print(audit,flush=True)
    print(y[['origin','price','estimate','low','high','simboot_lo','simboot_hi']].round(6).to_string(index=False),flush=True)
    return y
if __name__=='__main__':check_all()
