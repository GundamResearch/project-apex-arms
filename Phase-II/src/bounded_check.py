"""Prelaunch invariants in BQ1. Includes founding and offspring perturbations."""
from bounded import *
def test():
    rows=[]
    for law in ('fold','mind','every'):
        r=next(q for q in grid() if q['law']==law and q['policy']=='correct')
        rows.append(r|dict(gain=.005))
    out=[]
    for device in [False,True]:
        s=Mutation(cap=32,device=device)
        ref=Tracer(cap=32,device=device)
        n=3
        configure(s,rows,n,9000)
        configure(ref,rows[:1],n,9000)
        values=s.run([0,7,19],finish=20,keep=True)
        a,checks=summarize(s,values,np.array([0,8,20]))
        b=ref.run([0,7,19],finish=20,keep=True)
        for key,x in b.items():
            q=values[key]
            if key=='time':continue
            if key in ('snapshot','qc'):q=q[:,:n]
            else:q=q[:n]
            np.testing.assert_array_equal(x,q)
        weights=walls(s,values)
        out.append(values)
        print('identity',device,checks,weights.shape,flush=True)
    for k,x in out[0].items():np.testing.assert_allclose(x,out[1][k],rtol=1.e-11,atol=1.e-10)
    g=list(grid())
    print('planned',len(g),len(g)*NKEY,'steps',sum(x['clock']*264*NKEY for x in g))
    for loc in [0.,1.e-8,.001,.2,.57,.999,.9999999,1.]:
        scale=.034
        d=min(loc,1.-loc)
        v=np.arange(-65535,65536)*.00003737624729588589
        a=loc+v*scale*min(1.,d/(2.5*scale))
        assert a.min()>=0. and a.max()<=1. and np.max(np.abs(a+a[::-1]-2*loc))<1.e-15
    print('all checks passed')
if __name__=='__main__':test()
