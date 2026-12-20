"""CT. Paired residence, future and simple donor contrasts."""
from route_cross import *
from exchange_score import whole,inference,SUP,MEAS,contrast,independent
import pandas as pd
NA=216
TESTS_CT=['r0f0','r0f1','r1f0','r1f1','global','match_future','match_community','interaction']
def measure(G,X,ok,na=NA):
    # response D, R, F, pair, tape, endpoint
    v=X[1]-X[0]
    def expand(v):
        a,b,c,d=v[0,0],v[0,1],v[1,0],v[1,1]
        return np.array([a,b,c,d,(a+b+c+d)/4,((b-a)+(d-c))/4,((c-a)+(d-b))/4,((d-c)-(b-a))/2])
    V=expand(v)
    assert np.max(abs(contrast(X)[0]-V[5]))<1.e-10
    assert np.max(abs(contrast(X)[1]-V[6]))<1.e-10
    assert np.max(abs(contrast(X)[2]-V[7]))<1.e-10
    if G.startswith('residents'):assert np.array_equal(v[:,0,:,:,0],v[:,1,:,:,0])
    rows=[]
    for j,c in enumerate(TESTS_CT):
        for k,y in enumerate(MEAS):
            for label,keep in [('eligible',ok),('attempts',np.ones(len(ok),bool))]:
                rows.append(dict(panel=G,measure=y,test=c,denominator=label,**inference(V[j,:,:,k],keep,na)))
    return rows
def report(path,name):
    with np.load(path/'blocks.npz',allow_pickle=False) as q:
        X=q['response'];valid=q['eligible'];assert list(q['columns'])==list(SUP)
        rows=measure(name,X,valid)
    sub=pd.DataFrame(rows)
    ret=sub[(sub.denominator=='eligible')&(sub.measure=='present')]
    print(name,ret.n.iat[0],np.round(ret.estimate.values,5),np.round(ret.low.values,5),np.round(ret.high.values,5),flush=True)
    return rows
def run():
    stats=[];out=[];choices=[]
    for name,p in getplans():
        f=CQ/CT/name
        a,b,h=whole(f,p,range(0,2*p['attempts'],p['width']),True,NA)
        stats.append(h);choices.append(b)
        out.extend(report(f,name))
    dump(CQ/CT/'deltas.csv',out)
    pd.concat(choices,ignore_index=True).to_csv(CQ/CT/'choices.csv',index=False)
    put(CQ/CT/'effort.json',stats)
    print('total',sum(g['worlds'] for g in stats),sum(g['opportunities'] for g in stats),flush=True)
if __name__=='__main__':run()