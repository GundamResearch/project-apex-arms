"""CC2. Pooled stratified policy comparisons, ecological controls, cost, and endpoints."""
from interference_panel import *
from motor_score import profile
from handling_score import div,safeavg
from resident_score import linear
from scipy.stats import t,binomtest
def read_cc(group,b,j,r,a,n,sig):
    h=b['cells'][j]
    pieces=[];notes=[]
    for off in range(0,n,b['width']):
        f=file_cc(group,j,a,r,off);m=get(f.with_suffix('.json'))
        assert m['design']==sig and m['sha']==sha(f) and m['cell']==j and m['policy']==a and m['mind']==r
        with np.load(f) as x:z={k:x[k] for k in x}
        validate_cc(h,z,m,off,b['width'])
        assert np.isfinite(z['market']).all()
        notes.append(m);pieces.append(z)
    return {k:np.concatenate([x[k] for x in pieces]) for k in pieces[0]},notes
def extra(x):
    vals,p=profile(x)
    v=x['market'];b=x['terminal'].sum(1)
    h=x['claims'][:,0]
    np.testing.assert_array_equal(v[:,0,3],v[:,1,4])
    np.testing.assert_array_equal(v[:,1,3],v[:,0,4])
    np.testing.assert_array_equal(v[:,0,6],h[:,17])
    assert (v[:,0,2]<=h[:,9]+1.e-5).all() and (v[:,0,0]<=h[:,13]+1.e-5).all()
    assert (v[:,0,1]<=v[:,0,0]+1.e-5).all()
    vals.update(given=div(v[:,0,3],v[:,0,6]),received=div(v[:,0,4],v[:,0,6]),
        protected_actual=div(v[:,0,2],v[:,0,6]),rival_persistence=(b[:,1]>0)*1.,
        prey_small=(b[:,2]>0)*1.,prey_large=(b[:,3]>0)*1.,
        rival_area=v[:,1,6],both_survive=((b[:,0]>0)&(b[:,1]>0))*1.,
        selected_gain=x['contributions'][:,19,1],selected_retention=x['contributions'][:,20,1],
        selected_reception=x['contributions'][:,24,1],selected_carrion=x['contributions'][:,25,1],
        gain=x['end'][:,19],retention=x['end'][:,20],reception=x['end'][:,24],
        carrion=x['end'][:,25])
    p.update({k:w.mean() for k,w in vals.items()})
    for j,g in enumerate(['focal','rival']):
        p.update({g+'_'+key:np.sum(v[:,j,i])/max(1.,v[:,j,6].sum()) for i,key in enumerate(MARKET[:-1])})
    return vals,p
def contrasts(d):
    on=d['whole','enabled'];off=d['whole','blocked']
    up=d['disabled','enabled'];over=d['silent','enabled']
    base=d['disabled','blocked'];none=d['silent','blocked']
    return dict(access=on-off,total=on-over,information=on-up,access_by_total=(on-over)-(off-none),
        access_by_information=(on-up)-(off-base))
def pooled(v,m):
    k=np.asarray(v,dtype='f8')
    assert k.ndim==2 and k.shape[1]>1
    mu=float(k.mean());var=k.var(axis=1,ddof=1)/k.shape[1]/len(k)**2
    se=float(np.sqrt(var.sum()))
    df=float(var.sum()**2/(var@var)*(k.shape[1]-1)) if se else 1.e9
    r=float(t.isf(.025/m,df))*se
    return dict(estimate=mu,mcse=se,df=df,low=mu-r,high=mu+r,family=m,keys=k.size,positive=int((k>0).sum()),
        negative=int((k<0).sum()),same=int((k==0).sum()))
def analyze(group,n=None,jmax=None,write=True):
    folder=CC/group;f=folder/'design.json';sig=sha(f);b=get(f)
    assert b==json.loads(json.dumps(design_cc(group)))
    if n is not None or jmax is not None:assert not write
    if n is None:n=b['n']
    cells=b['cells'][:jmax]
    raw=[];tests=[];records=[];summary=[];series=[];flux=[];lookup=[];zero=0;forced=0;err=0.
    for j,h in enumerate(cells):
        label=dict(cell=j,name=h['name'],rom=h['rom'],block=h['block'],guild=h['guild'],forcing=h['force'],route=h['mode'])
        values={};opening=None
        for outcome in POL:
            zero_pair={}
            for a in ACCESS:
                z,log=read_cc(group,b,j,outcome,a,n,sig);records+=log
                data,p=extra(z);values[outcome,a]=data;zero_pair[a]=z
                err=max(err,p['closure'])
                if opening is None:opening=z['opening'].copy()
                else:np.testing.assert_array_equal(opening,z['opening'])
                tag=label|dict(access=a,controller=outcome)
                raw.append(tag|p)
                for it,step in enumerate(HISTORY):
                    Y=z['history'][:,it,0].astype('d');M=z['marketpath'][:,it,0].astype('d')
                    total=Y[:,-1].sum()
                    item=tag|dict(step=step,live=int((Y[:,-1]>0).sum()),retained=int((Y[:,8]>0).sum()),density=total/n)
                    np.testing.assert_array_equal(Y[:,-1],M[:,-1])
                    item.update({key:Y[:,u].sum()/total if total>0 else np.nan for u,key in enumerate(LOG_FIELDS[:-1])})
                    item.update({key:M[:,u].sum()/total if total>0 else np.nan for u,key in enumerate(MARKET[:-1])})
                    series.append(item)
                for i,k in enumerate(GENE_NAMES):
                    flux.append(tag|dict(gene=k)|dict(zip(TXNAMES,z['contributions'][:,i].mean(0))))
                forced+=int(z['claims'][:,0,8].sum())
            x,y=zero_pair['enabled'],zero_pair['blocked']
            inactive=x['first'][:,0]==264
            zero+=int(inactive.sum())
            for k in x:np.testing.assert_array_equal(x[k][inactive],y[k][inactive])
        result={}
        for key in data:
            d={k:v[key] for k,v in values.items()};r=contrasts(d)
            result[key]=r
            for effect,points in r.items():
                count=5*len(b['cells'])*(1 if key=='persistence' else len(data)-1)
                tests.append(label|dict(effect=effect,outcome=key,increases=(points>0).sum(),decreases=(points<0).sum())|linear(points,count))
                if key=='persistence' and effect in ['access','total','information']:assert abs(points).max()<=1.
        lookup.append((h,values,result))
    secondary=[];cohort=[]
    if group=='main':
        for main in ('expanded','low'):
            idx=[i for i,h in enumerate(cells) if (h['rom']>1.)==(main=='expanded')]
            if not idx:continue
            for key in data:
                channels=lookup[0][2][key]
                for e in channels:
                    s=pooled([lookup[i][2][key][e] for i in idx],5 if key=='persistence' else 5*(len(data)-1))
                    item=dict(panel=main,outcome=key,effect=e,primary=key=='persistence' and main=='expanded')|s
                    summary.append(item)
            for p,a in product(POL,ACCESS):
                for key in data:
                    cohort.append(dict(panel=main,policy=p,access=a,outcome=key,
                         mean=np.mean([lookup[i][1][p,a][key] for i in idx])))
    else:
        g={h['name']:j for j,h in enumerate(cells)}
        # Same underlying world keys. Geographic, trophic and resource interventions change which histories survive.
        compare=[(v,'reference') for v in g if v!='reference']
        compare+=[(u,v) for u,v in [('H','H0'),('HR0','H'),('reference','HR0'),('reference','H'),('reference','H0R'),('H0R','H0R0')] if u in g and v in g]
        for first,last in compare:
            i=g[first];j=g[last]
            for key in data:
                for e in ['level']+list(lookup[0][2][key]):
                    def extract(idx):return lookup[idx][1]['whole','enabled'][key] if e=='level' else lookup[idx][2][key][e]
                    x=extract(i);y=extract(j)
                    num=len(compare)*6*(1 if key=='persistence' else len(data)-1)
                    secondary.append(dict(a=first,b=last,effect=e,outcome=key,av=x.mean(),bv=y.mean())|linear(x-y,num))
    p=pd.DataFrame(raw);u=pd.DataFrame(tests);y=pd.DataFrame(summary)
    a=np.sum([r['breeders'] for r in records],0).astype('i8')
    info=dict(worlds=int(p.n.sum()),settings=len(cells),keys_per_setting=n,steps=int(p.n.sum()*264),
        matched_units=int(n*(len(cells) if group=='main' else 1)),breeders=a.tolist(),opportunities=24*int(a[0]+a[1]),
        paired_no_access=zero,holds=forced,seconds=sum(r['seconds'] for r in records),
        budget=max(r['harvest_error'] for r in records),transfer=max(r['market_error'] for r in records),
        ledger=np.max([r['max_err'] for r in records],0).tolist(),transmission=err)
    if write:
        for name,items in [('means',raw),('contrasts',tests),('pooled',summary),('endpoints',cohort),('sensitivity',secondary),('flux',flux)]:
            if items:pd.DataFrame(items).to_csv(folder/(name+'.csv'),index=False)
        pd.DataFrame(series).to_csv(folder/'series.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
        put(folder/'audit.json',info)
    print(info,flush=True)
    if group=='main':print(y[y.outcome=='persistence'].round(6).to_string(index=False),flush=True)
    else:print(u[(u.outcome=='persistence')&(u.effect=='access')][['name','estimate','low','high']].round(6).to_string(index=False))
    return p,u,y
if __name__=='__main__':
    for g in sys.argv[1:] or ['main','stress']:analyze(g)
