"""Check "census only" and "all genomes" against BQ3 independently."""
from resident import *
from windows_apex import initialize as original
def verify():
    s=Expression()
    n=6;off=47100
    audit={}
    for name in ('initial','smaller','unchanged','smooth','short','long','frozen'):
        data,z,r=prior(s,name,off,n)
        assert len(z['profile'])==3
        res=[]
        for k in range(16):
            insert(s,name,k,'whole',data,off,n)
            res.append(s.host(s.pool))
        b=s.cap
        for k in range(16):
            for bit,a,g in [(0,slice(2*b,None),slice(1)),(1,slice(2*b,None),slice(1,5)),
                           (2,slice(b,2*b),slice(1)),(3,slice(b,2*b),slice(1,None))]:
                np.testing.assert_array_equal(res[k][:,a,g],res[15 if k&(1<<bit) else 0][:,a,g])
            np.testing.assert_array_equal(res[k][:,:b],res[0][:,:b])
        np.testing.assert_array_equal(res[15][:,b:],s.host(data[1]))
        if name=='unchanged':np.testing.assert_array_equal(res[0],res[15])
        print(name,'all substitutions matched',flush=True)
        if name!='initial':continue
        for i,k in enumerate([0,15]):
            a,_=calculate(s,name,k,'whole',data,off,n)
            original(s,setting(name)|dict(warm=['census','keep'][i]),off,n)
            u=s.run(OBSERVE)
            np.testing.assert_array_equal(a['count'],count_all(u))
            np.testing.assert_array_equal(a['adult'],u['snapshot'][-1].sum(1))
            audit[str(k)]=digest(a['adult'])
    SITE.mkdir(exist_ok=True,parents=True)
    put(SITE/'verification.json',audit)
if __name__=='__main__':verify()
