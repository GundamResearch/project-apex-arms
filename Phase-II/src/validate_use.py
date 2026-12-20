"""Ensure unchanged models are embedded exactly and challenged worlds agree."""
from deployment import *
def tests():
    rows=[]
    for agency in (0,1):
        f=[]
        for device in (False,True):
            cases=[spec(seed=93250+i,controls=dict(account=1.,action=1.-agency,assort=agency,
                    early=(i%4 if agency else 0.)),competitor='evolving' if i%2 else 'absent') for i in range(6)]
            s=FreeUse(cap=32,device=device)
            s.allocate(cases)
            if agency:
                s.recipe[:,:2,26:]=s.xp.asarray([[0,-4.,4.,.16],[0,-3.,3.,.14]])
                s.start()
            y=s.run([0,6,15],16,keep=True)
            if not agency:
                old=Tracer(cap=32,device=device)
                x=old.allocate(cases).run([0,6,15],16,keep=True)
                for k in x:np.testing.assert_array_equal(x[k],y[k][...,:26] if k=='genes' else y[k])
                np.testing.assert_array_equal(old.host(old.history[:16]),s.host(s.history[:16,:,:26]))
            y['identity']=s.host(s.history[:16])
            f.append(y)
        for k in f[0]:
            a,b=f[0][k],f[1][k]
            residue=np.max(abs(a.astype('d')-b)/np.maximum(abs(a),1.))
            np.testing.assert_allclose(a,b,rtol=2.e-10,atol=2.e-10)
            rows.append(dict(agency=agency,field=k,scalars=a.size,scaled=residue))
    BPLUS.mkdir(parents=True,exist_ok=True)
    dump(BPLUS/'operator.csv',rows)
    print(rows)
if __name__=='__main__':tests()
