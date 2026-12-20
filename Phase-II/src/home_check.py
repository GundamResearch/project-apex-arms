"""BQ7 paired transplants. Identity and independent expected-recruit checks."""
from home_panel import *
from moments import source,cpu,ptr,ct
def check_expected(s):
    h=(ROOT/'src/plasticity.h').read_text()
    h=h[h.index('ENTRY void projected_birth'):]
    c=source(('randomeco.h',),False,'#define DEM 8\n#define CAP 64\n#define SCALE_Q 16384')
    f=cpu(c+'\n'+h).projected_birth;f.restype=None
    a=s.host(s.fert);b=s.host(s.road[0]);out=np.zeros((s.w,s.d,2))
    f(ptr(a),ptr(b),ptr(out),ct.c_int(s.z))
    sums=out.sum(1)
    e=expected_first(s)
    np.testing.assert_array_equal(sums[:,0],e[:,0])
    np.testing.assert_allclose(sums[:,1],e[:,1],atol=1.e-13,rtol=1.e-13)
    return float(abs(sums-e[:,:2]).max())
def check():
    reports=[];observed=[]
    for dev in (False,True):
        s=Expression(device=dev)
        for i,(g,name) in enumerate([('core','paired'),('additional','identical'),('swaps','paired')]):
            book=plan(g)
            off=27100;n=4
            d,z,h=donor(s,g,name,off,n)
            pair=np.arange(n)^1
            ok=z['eligible']
            assert (ok==ok[pair]).all() and ok.any()
            seen={};maximum=0.
            for j,t0 in enumerate(book['cells']):
                if t0['assay']!=name or t0['policy']!='whole':continue
                if g=='swaps' and t0['mask'] not in [0,1,2,4,8,14,15]:continue
                key,take=insert(s,g,t0,d,off,n)
                if j==0:
                    s.feed();maximum=check_expected(s)
                seen[t0['mask']]=take
                if name=='identical':
                    if -1 in seen:np.testing.assert_array_equal(seen[-1],take)
            for k,genes0 in seen.items():
                if k==-1:np.testing.assert_array_equal(genes0,z['stock'])
                else:
                    for step,idx in enumerate(BLOCKS.values()):
                        reference=z['stock'][pair] if k&(1<<step) else seen[0]
                        np.testing.assert_array_equal(genes0[:,:,idx],reference[:,:,idx])
            if g=='core':
                for k,row in enumerate(book['cells'][:3]):
                    y,meta=simulate(s,g,row,d,off,n)
                    if not dev:observed.append(y)
                    else:
                        a=observed[k]
                        np.testing.assert_array_equal(a['counts'],y['counts'])
                        np.testing.assert_array_equal(a['expected'][:,0],y['expected'][:,0])
                        np.testing.assert_allclose(a['opening'],y['opening'],rtol=1.e-11,atol=1.e-9)
            out=dict(group=g,setting=name,device=dev,eligible=int(ok.sum()),n=n,error=maximum,checked=len(seen))
            reports.append(out)
            print(out,flush=True)
    put(HOME/'verified.json',reports)
if __name__=='__main__':check()
