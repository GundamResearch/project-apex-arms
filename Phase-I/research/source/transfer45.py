"""Examine controls and pick a shape from the training blocks only."""
from time29 import *
from statistics import median
bodies=('S15','X31','F27','C','T25','R25','D27','E27','W27','H30','G31','Z31')
def get(arm):
    f=OUT/'live40'
    v=[jread(f/'runs'/r['trial']/'meta.json')for r in jread(f/'lock.json')['jobs']if r['arm']==arm and r['body']=='S15']
    assert len(v)==64 and all(q['converged'] and not q['route']and q['two_seconds']for q in v)
    return f,v
def run(test=False):
    t=time.perf_counter()
    label='45_hold' if test else '45_train'
    chosen=jread('45_choice.json')['winner']if test else None
    selection=bodies[:3]+(chosen,) if test else bodies
    rows=[];cost=[]
    with Meter(label,.75)as meter:
        for arm in 'KV':
            f,v=get(arm)
            v,w=batch26(f,[r for r in v if (int(r['block'])>=5)==test], 'S15',arm)
            for j in (5,3):
                ids,W=load29(v,w,j)
                assert len(W)==64
                for b in selection:
                    meter.stage=arm+'_'+str(j)+'_'+b
                    z,F=fmt29(b,j,'d')
                    for a in ([1,0]if b in bodies[:3]else [1]):
                        X=W.copy()
                        if not a:X[:,:,4:]=0.
                        out,m=temporal(X,F,200,True)
                        info=dict(arm=arm,body=b,source='S15',alpha=a,region=REGIONS[j])
                        cost.append(dict(**info,**m))
                        for i,(r,k) in enumerate(ids):
                            row={f:y[i]for f,y in out.items()}
                            q=z[row['site']]
                            rows.append(dict(**info,case=r['case'],block=r['block'],law=r['law'],shaft=k,**row,
                                    x=q.real,y=q.imag,load_sha=r['load_sha']))
                csvout(label+'_peaks.csv',rows);csvout(label+'_cost.csv',cost)
                print(label,arm,j,len(rows),round(time.perf_counter()-t,2),flush=True)
    if not test:
        tab=defaultdict(list)
        for r in rows:
            if r['alpha']:tab[r['body'],r['arm'],r['case'],r['law'],r['region']].append(r['peak'])
        assert all(len(y)==2 for y in tab.values())
        outcomes=[]
        for b in bodies:
            g={a:[max(val)/max(tab[('S15',)+k[1:]])for k,val in tab.items() if k[0]==b and k[1]==a]for a in 'KV'}
            assert len(g['K'])==len(g['V'])==64
            outcomes.append(dict(body=b,worst=max(max(g['K']),max(g['V'])),K=max(g['K']),V=max(g['V']),eligible=int(b in bodies[3:])))
        winner=min((r['worst'],r['body'])for r in outcomes if r['eligible'])[1]
        csvout('45_train.csv',outcomes)
        record=dict(winner=winner,selection=sha(OUT/'45_train.csv'),result=sha(OUT/'45_train_peaks.csv'),policy=sha(OUT.parent/'protocols/45_transfer.md'))
        if (OUT/'45_choice.json').exists():assert record==jread('45_choice.json')
        else:djson('45_choice.json',record)
        print(record)
if __name__=='__main__':run('--hold'in sys.argv)
