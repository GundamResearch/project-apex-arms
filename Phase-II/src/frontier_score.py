"""CP1g. Support function and exact minimax regret on an aggregate Pareto chain."""
from cue_frontier import *
import gzip
def regret(X,Y,denx,deny):
    x0,y0=X[-1],Y[0]
    # Decreasing regret in persistent calibration crosses increasing regret in fresh calibration.
    d=[(x0-x)*deny-(y0-y)*denx for x,y in zip(X,Y)]
    i=next(i for i,k in enumerate(d) if k<=0)
    f=F(0)
    if d[i]<0:
        i-=1
        assert d[i]>0 and d[i+1]<0
        f=F(d[i],d[i]-d[i+1])
    x=X[i]+f*(X[min(i+1,len(d)-1)]-X[i])
    y=Y[i]+f*(Y[min(i+1,len(d)-1)]-Y[i])
    r=F(x0-x,denx)
    assert F(y0-y,deny)==r
    det=min((max(F(x0-X[k],denx),F(y0-Y[k],deny)),k) for k in set([i,min(i+1,len(d)-1)]))
    return i,f,x,y,r,det
def analysis(z,h,g):
    denx=g*5*(6**h)*h;deny=g*(30**h)*h
    assert z==hull(z)
    X=[x for x,y in z];Y=[y for x,y in z]
    q=max(range(len(z)),key=lambda i:X[i]*deny+Y[i]*denx)
    a,b=z[q]
    i,f,x,y,r,det=regret(X,Y,denx,deny)
    assert X[-1]>=a>=X[0] and Y[0]>=b>=Y[-1]
    return dict(trials=h,builds=g,vertices=len(z),den_stable=denx,den_fresh=deny,best_stable=X[-1]/denx,best_fresh=Y[0]/deny,
       keep_stable=Y[-1]/deny,keep_fresh=X[0]/denx,half_index=q,half_stable=a/denx,half_fresh=b/deny,
       half_loss_stable=(X[-1]-a)/denx,half_loss_fresh=(Y[0]-b)/deny,
       minimax_index=i,mix_next=str(f),risk=float(r),risk_exact=str(r),risk_vertex=float(det[0]),near_index=det[1],
       minimax_stable=float(x/denx),minimax_fresh=float(y/deny),
       gap_fresh=(Y[0]-Y[-1])/deny,gap_stable=(X[-1]-X[0])/denx)
def main(H=24,write=True,partial=False):
    start=perf_counter()
    raw=pd.read_csv(BASE/'compatible.csv',dtype=str)
    old=raw[raw.scenario=='fresh'].copy().set_index('index')
    # Maintain blocks of approximately equal size. No truncation of slopes.
    goals=[n for n in HORIZON if n<H]+[H]
    source=sha(tag(0,H).parents[0].parents[0].parent/'availability.npz')
    from pathlib import Path
    code=sha(Path(__file__).parent/'cue_frontier.py')
    check=[];sets={h:[] for h in goals};n=0
    for j in range(165):
        if partial and not tag(j,H).exists():continue
        a=get(tag(j,H));n+=1
        assert a['source']==code and a['inputs']==source and a['index']==j
        assert a['options']==[list(u) for u in options(j)]
        for h in goals:
            p=tuple(tuple(k) for k in a['envelopes'][str(h)])
            if h==24:
                x=old.loc[str(j)]
                assert p[-1][1]==int(x.hi) and p[-1][0]==int(x.best)
                assert p[0][1]*30==int(x.num)*int(x.den)
                check.append(dict(build=j,**analysis(p,h,1)))
            sets[h].append(p)
    if not partial:assert n==165
    outputs=[]
    for h in goals:
        z=minkowski(sets[h]);del sets[h]
        r=analysis(z,h,n);outputs.append(r)
        if write and not partial:
            with gzip.GzipFile(str(BASE/f'profile_{h}.csv.gz'),'wb',compresslevel=6,mtime=0) as f:
                f.write(b'constant,iid\n')
                for x,y in z:f.write(f'{x},{y}\n'.encode('ascii'))
        print(h,len(z),*[f'{r[k]:.9f}' for k in ['best_stable','best_fresh','keep_stable','keep_fresh','risk','half_loss_stable','half_loss_fresh']],flush=True)
    if write and not partial:
        dump(BASE/f'tradeoffs_{H}.csv',outputs);dump(BASE/'by_build.csv',check)
        put(BASE/f'score_{H}.json',dict(seconds=perf_counter()-start,panels=len(outputs)))
    return outputs
if __name__=='__main__':main()
