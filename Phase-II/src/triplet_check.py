"""AV. Sampling, adversarial partitions, assumption checks, and an independent direct calculation."""
from triplets import *
from ordered import recover
from probes import circle_mixture
from hidden import split_mean
from scipy.stats import binom
SEED=73611057
def distribution(x,key,o):
    if key=='AN':
        low,hi,w=split_mean(np.array([x,x]),.25,'low' if o<0 else 'high')
        return np.array([low[0],hi[0]]),np.array([1.-w[0],w[0]])
    return circle_mixture(x,np.zeros(1),o*.90,32768)
def coupled(P,Q,key,o,eta=0.):
    # Independent when eta=0. With eta nonzero an explicit bounded perturbation
    # of the product density, 1+eta(p-P)(q-Q)/(max(P,1-P) max(Q,1-Q)).
    x,w=distribution(P,key,o);y,h=distribution(Q,key,o)
    r=[]
    for a,b in [(x,w),(y,h)]:
        r.append(np.array([np.sum(b*a**k) for k in range(5)]))
    for a,p in zip(r,[P,Q]):np.testing.assert_allclose(a[:4],params(p,key,o),atol=3.e-11,rtol=0.)
    def probs(n):
        v=[]
        for rec in product(range(3),repeat=n):
            i,j,k=[rec.count(a) for a in range(3)]
            r0,r1=direct(r[0],j+k,i),direct(r[0],1+j+k,i)
            s0,s1=direct(r[1],k,j),direct(r[1],1+k,j)
            v.append(r0*s0+eta*(r1-P*r0)*(s1-Q*s0)/(max(P,1-P)*max(Q,1-Q)))
        return np.array(v).reshape((3,)*n)
    h,g,f=map(probs,(1,2,3));K=np.einsum('ij,k->ijk',g,h)
    J=np.einsum('i,j,k->ijk',h,h,h)
    return np.stack([J,K,K.transpose(0,2,1),K.transpose(2,0,1),f]).reshape(5,-1)
def fitted(q):
    # Vectorized unconstrained plug-in. Pool identical-position expectations.
    A=(OUTCOMES>=1).astype(float);B=(OUTCOMES==2).astype(float)
    P=(q@A).mean(1);Q=(q@B).mean(1)/P
    a=A[None,:,:]-P[:,None,None];b=B[None,:,:]-A[None,:,:]*Q[:,None,None]
    def avg(v):return (q*v).sum(1)
    U=avg(np.prod(a,axis=-1))
    X=avg(a[:,:,0]*a[:,:,2]);Y=avg(b[:,:,0]*b[:,:,2])
    V=avg((a[:,:,0]*b[:,:,1]*b[:,:,2]+b[:,:,0]*a[:,:,1]*b[:,:,2]+b[:,:,0]*b[:,:,1]*a[:,:,2])/3.)
    t=V/(U+2.*P*X);s=P**2*t*X/(Y-t*X)
    lam=X/s;reach=np.column_stack([P,P*P+s,U/lam+3*P*s+P**3])
    q3=avg(np.prod(b,axis=-1))/(lam*reach[:,2])+3*Q*t+Q**3
    hold=np.column_stack([Q,Q*Q+t,q3])
    l=avg(a[:,:,0]*a[:,:,1])/s
    r=avg(a[:,:,1]*a[:,:,2])/s
    w=np.column_stack([1.-l-r+lam,l-lam,r-lam,lam])
    return reach,hold,w
def acceptable(p,tol=1.e-10):
    v,d,t=p.T
    return (v>=0)&(v<=1)&(d+tol>=v*v)&(d<=v+tol)&(t*v+tol>=d*d)&((d-t)*(1.-v)+tol>=(v-d)**2)
def sampling(raw,P,Q,key,o,s,N,reps,rng):
    y=rng.multinomial(N,raw,size=reps)/float(N)
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        a,b,w=fitted(y)
        valid=acceptable(a)&acceptable(b)&np.isfinite(w).all(1)&(w>=-1.e-10).all(1)&(w<=1.+1.e-10).all(1)
        p=params(P,key,o);q=params(Q,key,o)
        z=np.abs(np.column_stack([a,b])-np.r_[p[1:],q[1:]])
        curvature=lambda a:a[:,0]-3*a[:,1]+2*a[:,2]
        true=p[1]-3*p[2]+2*p[3]
        tru2=q[1]-3*q[2]+2*q[3]
        c=np.maximum(abs(curvature(a)-true),abs(curvature(b)-tru2))
        e=np.max(z,axis=1)
    return dict(same=s*s,records=N,replicates=reps,valid=int(valid.sum()),valid_fraction=valid.mean(),
       moment_mae_median=float(np.nanmedian(e[valid])) if valid.any() else np.nan,
       curve_mae_median=float(np.nanmedian(c[valid])) if valid.any() else np.nan,
       curve_02_valid=int((valid&(c<=.02)).sum()),curve_02_all=int((c<=.02).sum()),finite=int(np.isfinite(c).sum()))
def check():
    rng=np.random.default_rng(SEED);best=pd.read_csv(AV/'best.csv');best=best[best.outcome=='stage']
    runs=[];samples=[];sensitivity=[]
    for key in ('AN','AO'):
        i=int(best[best.study==key].iloc[0].vote_cell)
        row=list(coordinates(key))[i];P,Q=row['P'],row['Q']
        A=panels(P,Q,key);B,V,classes,Z=project(A,'stage');x,diag=solve(V);score=Z@x
        labels=['independent','12','13','23','shared']
        assert np.max(abs(A[:4]@score))<1.e-12
        for o in [-1,1]:
            h=4+int(o==1)
            truth=A[[0,1,2,3,h]]
            chk=coupled(P,Q,key,o)
            eps=np.max(abs(chk-truth))
            assert eps<1.e-10
            for s in [1.,.75,.50,.25,.10]:
                t=best[(best.study==key)&(best.s==s)].iloc[0];N=int(t.votes)
                for j in [0,1,2,3,4]:
                    raw=mixture(A,s)[h-4] if j==4 else s*s*A[h]+(1.-s*s)*A[j]
                    q=raw@(.5*(1.+o*score))
                    actual=binom.cdf((N-1)//2,N,q)
                    assert actual<=.0500001
                    reps=60000
                    # Simulate aggregate votes by binomial sampling. At small N, also draw
                    # individual triplets directly and then toss the requested voting coin.
                    sim=(rng.binomial(N,q,reps)<=N//2).mean()
                    direct_rate=np.nan
                    if s>=.75 and j==4:
                        wrong=0
                        for b in range(8):
                            items=rng.choice(27,(512,N),p=raw)
                            votes=rng.random(items.shape)<.5*(1.+o*score[items])
                            wrong+=np.sum(votes.sum(1)<=N//2)
                        direct_rate=wrong/4096.
                    runs.append(dict(study=key,cell=i,side=o,s=s,mix=labels[j] if j<4 else 'geometric',n=N,correct=q,
                          exact=actual,sim=sim,replicates=reps,triplet_sim=direct_rate,direct_n=4096 if np.isfinite(direct_rate) else 0,
                          quadrature=eps))
                if s in [.75,.50]:
                    raw=mixture(A,s)[h-4]
                    a,b,w,_=recover(raw.reshape(3,3,3))
                    np.testing.assert_allclose([a,b],[params(P,key,o),params(Q,key,o)],atol=2.e-10,rtol=0.)
                    p,z,weights=fitted(raw[None,:])
                    np.testing.assert_allclose(np.r_[p[0],z[0],weights[0]],np.r_[a[1:],b[1:],w],atol=2.e-10,rtol=0.)
                    for m in [100,1000,10000,100000,1000000,10000000]:
                        sample=sampling(raw,P,Q,key,o,s,m,4096,rng)
                        samples.append(dict(study=key,cell=i,side=o,s=s,**sample))
            s=.75
            for eta,swap in [(0.,0.),(0.,.05),(0.,.20),(-.90,0.),(-.50,0.),(.50,0.),(.90,0.)]:
                law=coupled(P,Q,key,o,eta)
                base=(1.-s)**2*law[0]+s*(1.-s)*(law[1]+law[3])+s*s*law[4]
                # A mixture containing an isolated repeated pair at positions 1 and 3.
                alt=(1.-swap)*base+swap*law[2]
                p,z,w=fitted(alt[None,:])
                ideal=np.r_[params(P,key,o)[1:],params(Q,key,o)[1:]]
                sensitivity.append(dict(study=key,side=o,s=s,eta=eta,return_mass=swap,
                      max_bias=max(abs(np.r_[p[0],z[0]]-ideal)),p_valid=int(acceptable(p)[0]),q_valid=int(acceptable(z)[0]),
                      share_est=w[0,3],share_true=(1.-swap)*s*s,correct=.5*(1.+o*alt@score)))
    for tag,v in [('simulation',runs),('recovery',samples),('stress',sensitivity)]:dump(AV/f'{tag}.csv',v)
    t=pd.DataFrame(runs);s=pd.DataFrame(samples)
    a=dict(seed=SEED,grouped_replicates=int(t.replicates.sum()),direct_replicates=int(t.direct_n.sum()),
           inversion_replicates=int(s.replicates.sum()),max_quadrature=float(t.quadrature.max()),
           max_vote_difference=float((t.sim-t.exact).abs().max()),max_direct_difference=float((t.triplet_sim-t.exact).abs().max()))
    put(AV/'checks.json',a)
    print(a)
    print(s[s.side==1].pivot(index=['study','s'],columns='records',values='valid_fraction').round(4).to_string())
if __name__=='__main__':check()
