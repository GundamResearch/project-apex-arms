"""BQ3 equivalence checks. No population used for the outcome tests is touched."""
from windows_apex import *
def compare(a,b,ignore=False):
    for k in ('qc','terminal','snapshot','genes'):
        x=a[k];y=b[k]
        if ignore and k in ['genes','snapshot']:
            mask=np.ones(x.shape[-1],bool)
            if k=='genes':mask[AXIS]=False
            else:
                for a0 in (3,3+NG):mask[np.array(AXIS)+a0]=False
            x=x[...,mask];y=y[...,mask]
        # Compare all active and inactive genotypes as stored.
        out[k]=max(out.get(k,0.),float(np.max(np.abs(x-y))))
        np.testing.assert_allclose(x,y,rtol=1e-11,atol=1.e-8)
        if k=='qc':np.testing.assert_array_equal(x[...,:4],y[...,:4])
out={}
def check():
    folder=WINDOWS;folder.mkdir(parents=True,exist_ok=True)
    s=Expression();c=Expression(device=False)
    ref=Simulator()
    for pol in ('whole','never','first32','off','shuffle'):
        x=dict(label='check',block=43,arm=pol)
        r=[]
        for z in (s,c):
            init(z,x,0,3)
            y=z.run([0,31,32,33,39],40,keep=True)
            assert (z.host(z.carrier)==0).all()
            r.append(y)
        compare(*r)
        if pol in ('whole','never'):
            alt=worlds(x|dict(arm='whole' if pol=='whole' else 'innate'),0,3)
            configured(ref,alt)
            u=ref.run([0,31,32,33,39],40,keep=True)
            compare(u,r[0],pol=='never')
            if pol=='never':
                np.testing.assert_array_equal(u['genes'][:,:,64:],r[0]['genes'][:,:,64:])
                assert np.max(r[0]['genes'][:,:,:64,19])>.24
    print(out,flush=True)
    for a in ('resident','resident_reset','resident_numbers','resident_reseed','resident_early','few','packed','kill','interception','no_bias','backward'):
        x=dict(block=41,arm='first32')|EXPERIMENTS[a]
        _,pre,_=initialize(s,x,0,4)
        st=s.host(s.pop)
        if 'warm' in x and x['warm'] in ('keep','census'):
            np.testing.assert_array_equal(pre['pre_census'][:,-1,1:],st[:,:,1:].sum(1))
        assert (st[:,0,0]==x.get('ninit',40)).all()
        z=s.run([0,31,32],33,keep=True)
        if a=='resident_reset':
            init(s,dict(block=41,arm='first32')|EXPERIMENTS['cycle'],0,4)
            compare(z,s.run([0,31,32],33,keep=True))
    put(folder/'crosscheck.json',out|dict(device=model()))
    print('ok',out)
if __name__=='__main__':check()
