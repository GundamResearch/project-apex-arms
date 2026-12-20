"""Independent linear programs built directly from the original workbook via cranial_audit.extract.
Does not call the rational solver. Compare optimal pressures, verify every feasible allocation,
and classify which cells are stable under simultaneous input perturbations.
"""
from cranial_audit import *
from scipy.optimize import linprog
from time import perf_counter
from itertools import product
P=PATH/'book'
def lp(arms,area,moment):
    k=len(arms)
    # Variables are forces in N and the minimum pressure in MPa.
    # Direct SI budget. Convert lever cm to m, areas mm² to m² and MPa to Pa.
    A=np.zeros((k+1,k+1))
    A[-1,:k]=arms/100
    A[:k,:k]=-np.eye(k)
    A[:k,k]=(area*1.e-6)*1.e6
    b=np.r_[np.zeros(k),moment/100]
    out=linprog(-np.eye(k+1)[-1],A_ub=A,b_ub=b,bounds=(0.,None),method='highs-ds')
    assert out.success
    scaled=(A@out.x-b)/(moment/100)
    F=out.x[:k];Z=F/area
    assert np.min(F)>0 and np.max(abs(scaled))<1.e-9
    assert np.max(abs(Z/out.x[-1]-1))<2.e-10
    # Independent dual check in force variables. The dual vector uses SciPy's signs.
    y=out.ineqlin.marginals
    assert np.max(y)<=1.e-11 and np.max(abs(y@A+np.eye(k+1)[-1]))<1.e-9
    assert abs(b@y/out.fun-1)<2.e-10
    return min(Z)
def run():
    start=perf_counter()
    _,_,p,_,_=extract()
    read={k['code']:k for k in p}
    results=[];stats=[]
    # Solve every unique combination. The two labeling modes coincide away from opposite-side entries.
    cache={}
    for tag in ('limits','unequal'):
        records=readcsv(P/(tag+'.csv'))
        deltas=[]
        for v in records:
            group=[read[x] for x in v['key'].split('+')]
            mode=v['mode']
            depths=[v['mm']]*len(group) if tag=='limits' else [v['mm_first'],v['mm_second']]
            area=np.array([t['a'+d] for t,d in zip(group,depths)])
            arms=np.array([t['label_arm' if 'label' in mode else 'active_arm'] for t in group])
            m=np.array([t['direct_M' if mode.startswith('scaled') else 'stored_M'] for t in group])
            assert (m==m[0]).all()
            key=(tuple(arms),tuple(area),m[0])
            if key not in cache:cache[key]=lp(arms,area,m[0])
            result=cache[key]
            for t in [65,71]:
                assert int(v['at'+str(t)])==int(result>=t)
            err=abs(result/float(v['limit_MPa'])-1)
            deltas.append(err)
            assert err<1.e-10
        q=dict(table=tag,n=len(deltas),max_error=max(deltas),solved=len(cache),seconds=perf_counter()-start)
        print(q,flush=True);stats.append(q)
    f=pd.read_csv(P/'limits.csv')
    for group,s in f[f['size'].isin([1,2])].groupby(['mode','size','mm']):
        mode,k,d=group
        for t in (65,71):
            for shape,df in [('all',s),('no_Q_AB',s[s.unambiguous>0]),('Stan',s[s.specimen=='BHI 3033'])]:
                for scale,arm,foot in ((1,0,0),(1,.01,.01),(1,.05,.05),(1.05,.05,.05),(1.10,.05,.05),
                   (1.10,.1,.1),(1.25,0,0),(1.5,0,0),(1.65,0,0),(1.8,0,0),(2.,0,0)):
                    U=df.limit_MPa.to_numpy()*scale/(1-arm)/(1-foot)
                    L=df.limit_MPa.to_numpy()*scale/(1+arm)/(1+foot)
                    results.append(dict(mode=mode,teeth=int(k),mm=int(d),target=t,subset=shape,
                        moment_multiplier=scale,lever_uncertainty=arm,footprint_uncertainty=foot,
                        always=int(np.count_nonzero(L>=t)),possible=int(np.count_nonzero(U>=t)),
                        excluded=int(np.count_nonzero(U<t)),sites=len(U),best_upper=max(U),best_lower=max(L)))
    dump(PATH/'robust.csv',results)
    put(PATH/'optimiser.json',dict(seconds=perf_counter()-start,direct=stats,distinct=len(cache),rows=len(results)))
if __name__=='__main__':run()