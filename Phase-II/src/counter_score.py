"""CL5. Score the smaller policies out of sample under stable and reversing biases."""
from counter_starts import *
from pursuit_belief import inspect,estimate,code4,gain
import pandas as pd
PARAMS=[('regular',B,T),('weak',.3,T),('none',0.,T),('strong',.9,T),('half',B,12),('soon',B,4)]
def probability_arrays(t,trained):
    # shape panels × contexts × commands × future side
    act,x,y,forget=trained
    assert len(act)==1
    x=x[0];y=y[0];act=act[0]
    p=t[:,np.arange(t.shape[1]),act,:]
    eye=np.eye(len(act))
    M=np.einsum('picks,icka->pisa',p[...,None,:],eye[y][:,:,None])
    M+=np.einsum('picks,icka->pisa',1.-p[...,None,:],eye[x][:,:,None])
    M=M*(1.-forget[0])/act.shape[1]
    M[:,:,:,len(act)//2]+=forget[0]
    assert abs(M.sum(-1)-1).max()<1.e-12
    return p.mean(2),M
def batch_eval(arr,b,flip):
    p,Q=arr
    W=np.array([[(1-b)/2.,(1+b)/2.],[(1+b)/2.,(1-b)/2.]])
    r=np.einsum('pis,es->pei',p,W)
    t=np.einsum('pisa,es->peia',Q,W)
    z=np.zeros_like(r);z[:,:,z.shape[2]//2]=1.
    vals=[]
    for j in range(T):
        if j==flip:z=z[:,::-1]
        vals.append(np.sum((r*z).mean(1),axis=1))
        z=np.einsum('pei,peia->pea',z,t)
    return np.stack(vals,-1)
def panel(k):
    train,n,bad=train4(k)
    t=train*(64/n)
    observed=[];guards=[];full=[]
    for j in range(REPS):
        a,c,m=read5(k,j)
        d=code4(a)
        p=gain((d==3).mean(),((d==3)|(d==1)).mean(),24,.6)
        full.append(dict(key=k,r=j,base=(np.minimum(d,2)*.5).mean()-p['preview'],**p))
        observed.append(c*64/m['rows'])
        guards.append(len(set(q['row'] for q in m['issues']))/m['rows'])
    test=np.stack([t,np.mean(observed,0),*observed])
    return test,np.mean(guards),full
def joint(study):
    k,tag=study
    if tag=='same':return k
    return JOBS[tag]
def run():
    fits=pd.read_csv(TASK/'training.csv')
    results=[];profiles=[];assess=[];cross=[];visits=[];memory=[];full_refs=[]
    tables={k:panel(k) for k in JOBS}
    err=0.
    for k,(obs,guard,full) in tables.items():
        full_refs.extend(full)
        for bits in LEVEL:
            x=split_counts(obs,bits)
            mx=np.stack([mirror_test(y) for y in x])
            assert np.array_equal(mx[0],x[0])
            u,info,act,myp=inspect(x[0],x)
            un,_,_,_=inspect(x[0],mx)
            basic={q:(u[q]+un[q])/2 for q in ('blind','active','myopic')}
            out=dict(key=k,bits=bits)
            n=np.arange(2**bits)
            def first(v):return (v[:,n,myp]-v[:,n,act]).mean((1,2))
            H=(first(x)+first(mx))*.5
            visits.append(dict(**out,initial=H[2:].mean(),fit=H[0],mcse=H[2:].std(ddof=1)/REPS**.5))
            for trained in JOBS:
                config=split_counts(tables[trained][0][0],bits)
                Z=np.concatenate([x,mx],axis=0)
                naive=controls(config,1,space()[[0]])
                basepay=batch_eval(probability_arrays(Z,naive),B,T)
                basepay=np.stack(np.split(basepay,2)).mean(0)
                if trained==k:assert abs(basepay.mean(1)-basic['blind']).max()<1.e-13
                for _,v in fits[(fits.key==trained)&(fits.bits==bits)].iterrows():
                    m=int(v.k)
                    name=['','three','five','seven'][m]
                    rule=controls(config,m,space()[[int(v['index'])]])
                    mat=probability_arrays(Z,rule)
                    for cond,b,flip in PARAMS if trained==k else [PARAMS[0]]:
                        score=batch_eval(mat,b,flip)
                        check=expected(Z[1],rule,b,flip)
                        err=max(err,float(abs(check[0]-score[1]).max()))
                        raw,reflect=np.split(score,2);z=.5*(raw+reflect)
                        if cond=='regular':
                            cross.append(dict(**out,trained=trained,rule=name,raw=z[2:].mean(),vs_trained_prior=(z-basepay)[2:].mean(),
                                vs_local_prior=z[2:].mean()-basic['blind'][2:].mean()))
                        if trained!=k:continue
                        if cond=='regular':
                            basic[name]=z.mean(1)
                            assert abs(v['train']-basic[name][0])<1.e-12
                        D=z-basepay
                        mu=D[2:].mean(0)
                        for i in range(T):
                            profiles.append(dict(**out,condition=cond,rule=name,t=i+1,b=b,flip=flip,effect=mu[i],sofar=mu[:i+1].mean(),
                                   gain_per_life=mu[:i+1].sum(),unchanged=raw[2:,i].mean(),mirrored=reflect[2:,i].mean()))
                        memory.append(dict(**out,condition=cond,rule=name,mean=mu.mean(),se=D[2:].mean(1).std(ddof=1)/REPS**.5,
                            first=mu[0],last=mu[-1],actual=z[2:].mean(),preference=(raw-reflect)[2:].mean()))
            for label in ('three','five','seven','myopic','active','excess'):
                i,j=('active','three') if label=='excess' else (label,'blind')
                z=basic[i]-basic[j]
                row=estimate(k,label,z[2:],90,guard*25)
                results.append(dict(**out,**row,fit=z[0],pooled=z[1]))
            for r in range(REPS):assess.append(dict(**out,r=r,**{a:b[r+2] for a,b in basic.items()}))
            print(k,bits,max(abs(z[1]-z[2:].mean()),0.),err,flush=True)
    assert err<1.e-12
    for name,dt in [('effects',results),('challenge',memory),('history',profiles),('transfer',cross),('traces',assess),('initial',visits),('full',full_refs)]:
        dump(TASK/(name+'.csv'),dt)
    put(TASK/'audit_2.json',dict(error=err,fits=len(fits),conditions=PARAMS,horizons=T))
    print('done',err)
if __name__=='__main__':run()