"""CL5. A small saturating evidence counter. Train on CL2 only."""
from pursuit_cue import *
from pursuit_belief import split_counts,observation,T,B
from itertools import product
TASK=CL/'votes'
AX=np.array([0,2,1,4,3,5,7,6,9,8])
def space():
    # First candidate will never see enough contrast to learn.
    return np.array([(0.,2.,0.,0.)]+list(product([0.,.025,.05,.1,.15,.2,.3,.4,.5,.75,1.],
         [0.,.05,.15,.25,.4,.5,.65],[0.,.05,.20],[0.,1.])))
def states(k):return np.arange(-k,k+1,dtype='i4')
def controls(t,k,candidates):
    n,m,_=t.shape
    multiplier,threshold,dropout,freeze=np.asarray(candidates).T
    votes=states(k)
    q=observation(t)
    term=(t[...,0]-t[...,1])
    prior=t.mean(-1)
    targets=np.stack([q[0],prior,q[1]],0)[np.sign(votes)+1]
    bonus=multiplier[:,None,None,None]*(votes[None,:,None,None]==0)*abs(term)
    action=(targets+bonus).argmax(-1)
    sel=term[np.arange(n),action]
    advice=np.where((abs(sel)>0.)&(abs(sel)>=threshold[:,None,None]),np.sign(sel),0.).astype('i4')
    lock=(freeze[:,None,None]>0.)&(abs(votes[None,:,None])==k)
    move=advice*(~lock)
    y=np.clip(k+votes[None,:,None]+move,0,2*k)
    x=np.clip(k+votes[None,:,None]-move,0,2*k)
    assert (y==x).all() if np.all(threshold>1.) else True
    return action,x,y,dropout
def kernel(t,trained):
    # t: P training contexts x commands, conditional on a fixed hidden state.
    # Actual contact probability, then next-state distribution for each memory, at fixed encounters.
    act,x,y,forget=trained
    p=t[np.arange(t.shape[-2]),act]
    b=act.shape[1];base=np.arange(len(act)*b).reshape(-1,b,1)*b
    # One kernel for every policy. Aggregate over the cue distribution.
    weights=np.bincount((base+x).ravel(),weights=(1-p).ravel(),minlength=len(act)*b*b)
    weights+=np.bincount((base+y).ravel(),weights=p.ravel(),minlength=len(act)*b*b)
    trans=weights.reshape(len(act),b,b)/x.shape[-1]
    trans*=1-forget[:,None,None]
    trans[:,:,b//2]+=forget[:,None]
    assert np.allclose(trans.sum(-1),1.,rtol=0,atol=2.e-14)
    return p.mean(-1),trans
def path(maps,which):
    p,trans=maps[0]
    z=np.zeros_like(p);z[:,z.shape[1]//2]=1.
    values=[]
    for i in which:
        p,trans=maps[i]
        values.append((p*z).sum(1))
        z=np.einsum('pi,pij->pj',z,trans)
    return np.stack(values,-1)
def expected(data,trained,b=B,flip=T):
    p=observation(data,b)
    maps=[kernel(u,trained) for u in p]
    scores=[path(maps,[j]*flip+[1-j]*(T-flip)) for j in [0,1]]
    return .5*(scores[0]+scores[1])
def fit(data,k):
    allc=space();ctrl=controls(data,k,allc)
    score=expected(data,ctrl).mean(1)
    # Require nonzero improvement over first candidate within numerical resolution.
    i=np.flatnonzero(score>=score.max()-1.e-13)[0]
    return dict(k=k,index=int(i),coef=allc[i,0],threshold=allc[i,1],dropout=allc[i,2],freeze=int(allc[i,3]),
        train=score[i],no_memory=score[0],n=len(score))
def mirror_test(t):return t[np.arange(len(t))^((32+16)//(64//len(t)))][:,AX,::-1]
def train():
    results=[]
    for key in JOBS:
        c,n,g=train4(key);data=c*(64/n)
        for level in LEVEL:
            t=split_counts(data,level)
            assert np.array_equal(t,mirror_test(t))
            for k in range(1,4):
                z=fit(t,k)
                results.append(dict(key=key,bits=level,**z))
    dump(TASK/'training.csv',results)
    print('trained',len(results),len(space()),[q for q in results if q['key']=='delay3' and q['bits']==4])
if __name__=='__main__':train()