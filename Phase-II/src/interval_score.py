"""CM3. Comparisons on common demographic keys."""
from interval_panel import *
from live_score import *
def trajectory(v):
    return {a:(b,c) for a,b,c in levels(v)}
def primary(series,unknown):
    data=[]
    for outcome,scale in [('persistence',1.),('focal_count',512.)]:
        z=np.array([v[outcome]/scale for v in series]).reshape(4,3,3,-1)
        assert z.max()<=1 and z.min()>=0.
        for i in range(5):
            setting=LEVELS_T[i] if i<4 else '2.4-4.8'
            w=[0.]*4
            if i<4:w[i]=1.
            else:w[0]=-1.;w[2]=1.
            x=np.einsum('i,ijkn->jkn',w,z)
            coefs=trajectory(np.eye(9).reshape(3,3,9))
            for k,y,p in levels(x):
                a=est_cm(y,outcome,120,p and outcome=='persistence' and i<4)
                c=np.kron(w,coefs[k][0])[:,None]
                np.testing.assert_allclose(y,(c*z.reshape(36,-1)).sum(0),atol=1.e-13)
                d=unknown*c
                delta=(d*z.reshape(36,-1)).sum(0)
                lo=y-delta+d.clip(max=0).sum(0);hi=y-delta+d.clip(min=0).sum(0)
                assert np.all(lo<=y) and np.all(hi>=y)
                data.append(dict(exposure=setting,test=k,**a,minimum=lo.mean(),maximum=hi.mean()))
    assert len(data)==120
    return data
def score():
    plan=resource_plan()
    summ,_,energy,series=score_cm(plan)
    folder=CM/plan['group']
    uncertain=folder/'uncertain.csv'
    unknown=np.zeros((len(plan['cells']),plan['n']),bool)
    if uncertain.exists():
        for row in readcsv(uncertain):unknown[int(row['cell']),int(row['key'])]=True
    rows=primary(series,unknown)
    dump(folder/'primary.csv',rows)
    report=summ[['cell','name','policy','persistence','both','focal_count','rival_count']].copy()
    report.insert(1,'regime',np.repeat(LEVELS_T,9))
    print(report.round(5).to_string(index=False))
    report.to_csv(folder/'overview.csv',index=False)
if __name__=='__main__':score()