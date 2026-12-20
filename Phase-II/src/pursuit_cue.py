"""CL4. New out-of-sample starts and matrix counts."""
from pursuit_panel import *
HOLD=CL/'sights'
JOBS=['base','delay3','delay4']
LEVEL=(0,1,2,4,6)
def seed4(r):return 49910256+83*r
def cues(u):
    a=u[:,[4,8,6,3,5,0]]>=.5
    return a.astype('i4')@(1<<np.arange(5,-1,-1))
def counts(u,z,augment=False):
    # Shape cues by initial command by escape direction.
    n=len(z)
    i=cues(u)
    assert n%64==0 and np.all(np.bincount(i)==n//64)
    out=np.array([np.bincount(i,weights=col,minlength=64) for col in z.reshape(n,-1).T]).T.astype('i8').reshape(64,10,2)
    if augment:
        invert=np.arange(64)^48
        o=np.array([0,2,1,4,3,5,7,6,9,8])
        out=out+out[invert][:,o,::-1]
    return out
def train4(key):
    C=[];guards=0
    for r in range(REPS):
        z,info=open_sample(key,r)
        u=fresh(r,False)
        a=subset(z[:len(u)]) if key=='base' else z
        C.append(counts(u,a,True))
        guards+=len(set(q['row'] for q in info['witnesses'] if q['row']<len(u)))
    return np.sum(C,axis=0),2*len(u)*REPS,guards
def bundle(key,r):return HOLD/key/(str(r).zfill(2)+'.npz')
def assay(key,r,save=True):
    seed=seed4(r);u=raw_points(15,seed);t=perf_counter()
    x,horizon=setup(u,scenarios()[key])
    m=menu(False);bound=quadrature_bound(x,horizon);assert bound<1.e-7
    y=pursuit(x,m,horizon)
    hit=y[...,0].astype('u1')
    issues=[]
    for i,j in zip(*np.where(y[...,12]>0)):
        a=refine(x[i],m[j],horizon)
        if a['answer']==1:hit[i,j]=1
        issues.append(dict(row=int(i),arm=int(j),**a))
    bits=packed(hit)
    c=counts(u,decode(bits,False))
    rec=dict(key=key,rep=r,seed=seed,rows=len(u),trials=len(u)*len(m),issues=issues,seconds=perf_counter()-t,
        largest=np.max(y[...,8:11],axis=(0,1)).tolist(),bound=bound)
    if save:
        f=bundle(key,r);f.parent.mkdir(exist_ok=True,parents=True)
        tmp=f.with_suffix('.part.npz')
        np.savez_compressed(tmp,bits=bits,c=c);tmp.replace(f)
        put(f.with_suffix('.json'),dict(**rec,sha=sha(f)))
    return rec
def load_test(key,r):
    f=bundle(key,r)
    a=get(f.with_suffix('.json'));assert sha(f)==a['sha'] and seed4(r)==a['seed']
    u=raw_points(15,a['seed'])
    with np.load(f) as z:hit=decode(z['bits'],False);c=z['c']
    assert np.array_equal(counts(u,hit),c)
    return hit,c,a
def main():
    info=model();stats=[]
    with Meter(.25) as met:
        for k in JOBS:
            met.active=k
            for i in range(REPS):
                rec=assay(k,i)
                if i%8==7:print(k,i+1,round(perf_counter()-met.t,2),flush=True)
                stats.append(rec)
    put(HOLD/'audit.json',dict(device=info,panels=len(stats),trials=sum(v['trials'] for v in stats),
         cases=sum(len(v['issues']) for v in stats),bound=max(v['bound'] for v in stats),expenditure=met.stats()))
    if met.records:dump(HOLD/'meter.csv',met.records)
if __name__=='__main__':main()