"""BW1 diagnostics. Independent rotation-vector and adversarial direction checks."""
from allocation import *
def audit():
    meta=get(BW/'proof.json');tree=BW/'decisions.dat'
    assert sha(tree)==meta['sha']
    blob=zlib.decompress(tree.read_bytes())
    by={}
    for a in meta['records']:
        verify(a,blob[a['start']:a['start']+a['size']])
        key=(a['name'],a['r'],a['metric'],a['mode'])
        assert key not in by
        by[key]=float(a['target'])
    assert len(by)==208 and sum(a['size'] for a in meta['records'])==len(blob)
    seed=np.random.default_rng(61308456)
    O,p,q,d,a,b,w,_=geom()
    P=np.linalg.norm(q)/(np.linalg.norm(p)+np.linalg.norm(q))
    counts=0;err=0.;flips=[]
    offsets=np.c_[(seed.normal(size=(17,3))*.19)]
    for name,r in product(['basis','shift'],RANGES):
        n=65536
        lo,hi=np.deg2rad(np.array(bounds(name,r),'d')).T
        ang=seed.uniform(lo,hi,(n,3))
        ang[:8]=np.array(list(product(*zip(lo,hi))))
        A1,A2,A3=[Rotation.from_rotvec(z[:,None]*k) for z,k in zip(ang.T,[a,b,w])]
        H=A1.apply(p/np.linalg.norm(p));F=A1.apply(A2.apply(q/np.linalg.norm(q)))
        D=F-H
        Z=A1.apply(A2.apply(A3.apply(offsets[seed.integers(0,len(offsets),n)])))
        shift=seed.uniform(.001,.1,size=(n,1))
        before=O+A1.apply(p+A2.apply(q))+Z
        after=O+A1.apply(p*(1.-shift/np.linalg.norm(p))+A2.apply(q*(1.+shift/np.linalg.norm(q))))+Z
        err=max(err,float(abs(after-before-shift*D).max()))
        Y=(1-P)*H+P*F
        for k,m in zip(AXES,[H[:,1],F[:,1],D[:,0],D[:,1],D[:,2],Y[:,1],-H[:,1]/D[:,1]]):
            assert m.min()>=by[name,r,k,'min']
            counts+=len(m)
            if k=='alpha':
                assert by[name,r,'D_y','min']>0.
                assert by[name,r,'H_y','max']<0.
                continue
            assert m.max()<=by[name,r,k,'max'];counts+=len(m)
        for j in (0,1):
            lower=by[name,r,'D_'+'xy'[j],'min']
            proof_angle=360./np.pi*np.arcsin(np.clip(lower/4.,0.,1.))
            found=np.rad2deg((np.arcsin(F[:,j])-np.arcsin(H[:,j])).min()*.5)
            flips.append(dict(name=name,r=r,axis='xy'[j],guarantee_degree=proof_angle,random_upper_approx=found,
                 value_at_10=lower-4*np.sin(np.deg2rad(5.))))
    assert err<1.e-12
    assert val(by['basis','1','D_y','min'])>4*rad(5).sin()
    assert val(by['basis','1','D_x','min'])>4*rad(5).sin()
    dump(BW/'noise.csv',flips)
    row=lambda name,r,m,d='min':by[name,r,m,d]
    result=dict(seed=61308456,replayed=len(by),tests=counts,coordinates=65536*16,identity_error=err,
        p_share=P,unit_min_y=row('basis','1','D_y'),unit_min_x=row('basis','1','D_x'),
        unit_threshold=row('basis','1','alpha'),p_y=row('basis','1','P_y','max'),
        opposite_sign=row('shift','2','P_y','max'))
    put(BW/'audit.json',result);print(result)
if __name__=='__main__':audit()