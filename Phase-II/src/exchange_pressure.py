from exchange_score import *
import sys
GROUP='pressure'
def attempts():
    i=10
    for variation,count,ctrl in [('pair',2,{}),('twelve',12,{}),('soft',6,dict(account=2.)),('zero',6,dict(spread=0.,mut=0.))]:
        for name in MAIN:
            key=variation+'_'+name
            yield key,plan(name,i,pairs=1024,count=count,ctrl=ctrl)|dict(name=key,stress=variation)
            i+=1
    for name in ['routes','fixed','thermal']:
        yield name,plan(name,i)|dict(stress=name)
        i+=1
def verify():
    from pathlib import Path
    items=list(attempts())
    assert len(items)==19
    for key,p in items:
        if p['stress']!='zero':continue
        path=CQ/GROUP/key
        info=get(path/'effort.json')
        with np.load(path/'blocks.npz',allow_pickle=False) as d:
            if info['eligible']:
                v=d['response'][:,:,:,d['eligible']]
                for i in [1,2]:np.testing.assert_array_equal(v[0],v[i])
                m=d['samples']
                if m.ndim==3:np.testing.assert_array_equal(m[0,d['eligible'].repeat(2)],m[1,d['eligible'].repeat(2)])
            print('zero variation',key,info['eligible'],flush=True)
if __name__=='__main__':
    entries=list(attempts())
    execute(entries,GROUP)
    assess(entries,GROUP,228)
    verify()
