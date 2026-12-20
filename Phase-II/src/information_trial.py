"""Transfer of the adaptive observation bound under varying parameters."""
from information import *
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import binom
RX=OUT/'information'
X_SEEDS=[125487253+3479*b for b in range(8)]
def stage(a,t1,t2,f=.735):
    s,_=a.inputs(f)
    n=a.m.n
    values={}
    for key,w in [('stock',s),('div_mass',s/np.repeat(a.masses,n)),('flat',np.ones_like(s))]:
        p=w/w.sum()
        d=p@np.exp(-t1);h=p@np.exp(-t2)
        assert 0<d<h<1
        values[key+'_down']=d;values[key+'_up']=h
        values[key+'_n']=enough(d,h)
        if key=='stock':
            for e in [.05,.10,.20]:
                values[f'error{int(100*e):02d}_n']=enough(e+(1.-2*e)*d,e+(1.-2*e)*h)
            m=p.argmax()
            values['common_cell']=int(m);values['common_n']=enough(np.exp(-t1[m]),np.exp(-t2[m]))
    return values
def sets():
    yield -1,0,BASELINE
    for i,s in enumerate(X_SEEDS):
        for j,w in enumerate(envelope(3,s)):yield i,j,w
def task(case):
    i,j,w=case
    p=RX/f'b{i}_{j}.csv';q=RX/f'r{i}_{j}.csv'
    if p.exists() and q.exists():return
    rows=[];radii=[]
    for style,kind in [('ends','label'),('log','local')]:
        a=Factorization(basis(w,designs()[style]))
        b=a.bounds(kind)
        t1=.1*a.t+.9*b.upper;t2=.1*a.t+.9*b.lower
        cap,s,rare,n=collect_shapes(a.m)
        F,*_=group_grad(a,s,n)
        vals=stage(a,t1,t2)
        g0=F(a.t);g1=F(t1);g2=F(t2)
        f0=np.where(GRID==.735)[0][0]
        for span in ([.025,.05,.1,.2,.4] if i<0 else [.05,.1,.2]):
            u,v,extra=body_band(a,span)
            keys=dict(block=i,world=j,spectrum=style,restriction=kind)
            r=distinguish(a,t1,t2,span,m=4096 if i<0 else 128)
            rows.append(dict(**keys,**r,**vals,g_base=g0[f0],g_down=g1[f0],g_up=g2[f0]))
            need=required_radius(a,b,u,v,s,n)
            for k,f in enumerate(GRID):
                radii.append(dict(**keys,span=span,f=f,lower=F(b.upper)[k],nominal=g0[k],upper=F(b.lower)[k],
                                 radius=need[k] if np.isfinite(need[k]) else ''))
    dump(p,rows);dump(q,radii)
def gather():
    d=pd.concat([pd.read_csv(RX/f'b{i}_{j}.csv') for i,j,w in sets()],ignore_index=True)
    y=pd.concat([pd.read_csv(RX/f'r{i}_{j}.csv') for i,j,w in sets()],ignore_index=True)
    d['ratio']=d.needed/d.stock_n;d['noisy_ratio']=d.needed/d.error10_n
    d['gap']=d.bound_angle/d.largest_angle-1
    d.to_csv(RX/'designs.csv',index=False)
    y.to_csv(RX/'radius.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    assert ((y.lower<0)&(y.upper>0)).equals(y.radius.notna())
    rows=[]
    for (style,span),x in d.loc[d.block>=0].groupby(['spectrum','span']):
        z=y[(y.block>=0)&(y.spectrum==style)&(y.span==span)]
        r=dict(spectrum=style,span=span,n=len(x),tested=len(z),base_ambiguous=z.radius.count(),
            worst_slack=x.gap.max(),min_info=x.ratio.min(),best_info=x.ratio.max(),
            median_info=x.ratio.median(),median_noisy=x.noisy_ratio.median(),faster=(x.ratio>1.).sum(),
            faster_noisy=(x.noisy_ratio>1.).sum(),tenfold=(x.ratio>10.).sum(),reachable=(x.needed>512).sum(),
            median_bound=x.needed.median(),median_stock=x.stock_n.median(),median_shift=z.radius.median())
        for j in [1,5,10,20,50]:
            r['logtol_'+str(j)]=int((z.radius<=j*.001).sum())
        rows.append(r)
    f=pd.DataFrame(rows);f.to_csv(RX/'summary.csv',index=False)
    def at(style,span):return f[(f.spectrum==style)&(f.span==span)].iloc[0]
    scores={'X1':at('log',.05).median_info>10 and at('log',.05).faster>=56,
            'X2':at('log',.05).faster_noisy>=48,
            'X3':at('log',.2).median_info<.25*at('log',.05).median_info,
            'X4':at('log',.05).logtol_5>2*at('log',.20).logtol_5}
    put(RX/'decisions.json',{k:bool(v) for k,v in scores.items()})
    print(f.round(4).to_string(index=False));print(scores)
def main():
    RX.mkdir(exist_ok=True)
    t=perf_counter()
    if 'check' not in sys.argv:
        with ProcessPoolExecutor(int(os.getenv('APEX_JOBS',8))) as p:
            for k,v in enumerate(p.map(task,sets()),1):
                if k%10==0:print(k,round(perf_counter()-t,2),flush=True)
    gather()
    if 'check' not in sys.argv:put(RX/'clock.json',dict(seconds=perf_counter()-t,done=utc(),seeds=X_SEEDS))
if __name__=='__main__':main()