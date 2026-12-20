"""CP1c. How many opportunities need the missing measurement?"""
from experience import *
import itertools
def count(v):
    l,a,k,w=v.shape
    useful=v.any(3)
    known_length=v.sum(1).max(2)
    known_allocation=v.sum(0).max(2)
    all_known=int(useful.sum())
    return dict(combinations=l*a*k,available=all_known,same_tilt=int(v.sum((0,1,2)).max()),
       fixed_build=int(v.sum(2).max(2).sum()),only_mass=int(v.sum((0,1)).max(1).sum()),
       known_length=int(known_length.sum()),known_allocation=int(known_allocation.sum()),
       need_length=all_known-int(known_allocation.sum()),need_allocation=all_known-int(known_length.sum()),
       allocation_tasks=int((useful.sum(1)>known_length).sum()),length_tasks=int((useful.sum(0)>known_allocation).sum()))
def primary(u,witness):
    p,_=tables()
    rules=[]
    for j,a in enumerate(u.transpose(1,2,0,3)):
        for i,m in enumerate(p['offered']):
            q=a[i];good=q.any(1)
            hit=q.sum(0)
            valid=np.where(hit==sum(good))[0] if good.any() else []
            if good.any():
                assert len(valid)>0
                chosen=min(valid,key=lambda j:(abs(p['tilt'][j]),p['tilt'][j]))
                np.testing.assert_array_equal(q[:,chosen],good)
            else:chosen=None
            rules.append(dict(delta=p['mm'][j],mass=m,available=int(sum(good)),
              eligible=' '.join(str(p['percent'][k]) for k in np.flatnonzero(good)),
              choices=' '.join(str(p['tilt'][k]) for k in valid),
              one=p['tilt'][chosen] if chosen is not None else ''))
    assert len(rules)==90 and sum(r['available'] for r in rules)==witness['available']
    dump(CP/'rule.csv',rules)
def run():
    p,x=tables()
    z=x[...,2:8].reshape(5,2,3,5,11,15,11,3,6).transpose(0,1,2,3,7,4,5,8,6)
    t=perf_counter()
    rows=[]
    for i,j,k,l,a in product(*(range(n) for n in z.shape[:5])):
        v=z[i,j,k,l,a]
        r=count(v)
        rows.append(dict(rom=p['rom'][i],norm=j,mu=p['friction'][k],power=p['power'][l],shape=p['aspect'][a],**r))
    base=z[2,0,1,2,1]
    np.testing.assert_array_equal(base,library().reshape(11,15,6,11))
    pp=count(base)
    assert pp['available']==588 and pp['known_allocation']==588 and pp['known_length']==499
    primary(base,pp)
    dump(CP/'visibility.csv',rows)
    thinning=[]
    for subset in itertools.combinations(range(15),11):
        u=base[:,subset]
        thinning.append(dict(columns=' '.join(str(p['mm'][k]) for k in subset),**count(u)))
    dump(CP/'thinning.csv',thinning)
    robust=[]
    for key,panel in [('length',0),('allocation',1),('load',2),('angle',3)]:
        for n in [1,2,3,4]:
            for first in range(n):
                sub=base.take(np.arange(first,base.shape[panel],n),axis=panel)
                robust.append(dict(label=key,start=first,step=n,**count(sub)))
    dump(CP/'stride.csv',robust)
    print(pp)
    for label,panel in [('grid',rows),('cardinality',thinning),('coarse',robust)]:
        a=np.array([i['need_allocation'] for i in panel])
        l=np.array([i['need_length'] for i in panel])
        d=Counter(np.sign(a-l))
        print(label,len(panel),d,'allocation needed',sum(a>0),a.min(),a.max(),'length needed',sum(l>0),l.min(),l.max())
    print('seconds',perf_counter()-t)
if __name__=='__main__':run()
