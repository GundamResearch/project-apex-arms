"""BV4B. Keep each useful extreme and its full equilibrium replay."""
from tangent import *
import os
def describe(name,L,shape,z,ids):
    base=dict(name=name,L=L,shape=shape)
    r0=excursion()
    picks=[];stats=[]
    cache={}
    for r in HINGES:
        choose=np.flatnonzero(r0<=r)
        v=z[choose]
        total=v[:,:9].sum(0)
        base0=base|dict(motion=r,positions=len(v),potential=len(v)*len(PHASE),
              passed=int(total[0]),placed=int(total[1]),no_collision=int(total[2]))
        for digit in range(3):
            lead=base0|dict(digit=digit,contacts=int(total[3+digit]),band_n=int(total[6+digit]))
            def witness(pos,out,j):
                row=int(choose[pos]);h=int(out[1]);vid=int(ids[row,h])
                key=(row,h,j)
                if key not in cache:
                    cache[key]=dict(pose=row)|site_audit(name,L,shape,row,j,out,vid,digit)
                return cache[key]
            for band in range(2):
                for j,mu in enumerate(CF):
                    k=9+(j+NC4*(band+2*digit))*4
                    state=lead|dict(mu=mu,band=band)
                    w=v[:,k]
                    stats.append(state|dict(positive=int((w>0).sum()),top=w.max(),lift=int((w>=1.).sum()),
                        lift335=int((w>=(335./MASS)**(1/3)).sum())))
                    ix=int(w.argmax())
                    if w[ix]>0.:
                        x=witness(ix,v[ix,k:k+4],j)
                        assert not band or 9<=x['kg_335']<=12
                        picks.append(state|dict(goal='share')|x)
                k=9+24*NC4+5*(digit*2+band)
                ix=int(v[:,k].argmax())
                if v[ix,k]>0.:
                    x=witness(ix,v[ix,k+1:k+5],1)
                    assert abs(v[ix,k]-G0*x['kg'])<1.e-9
                    assert x['share' if band==0 else 'share_335']>=1.
                    picks.append(lead|dict(goal='payload_'+['adult','juvenile'][band],band=-1)|x)
    return stats,picks,len(cache)
def run_all():
    path=TANGENT/'pool';path.mkdir(exist_ok=True,parents=True)
    data=dict(names=['basis','shift'],lengths=LARRAY,shapes=SIZES,angles=PHASE.tolist(),coeff=CF.tolist(),
        motion=HINGES.tolist(),sources={x:sha(ROOT/'src'/x) for x in ['tangent.h','tangent.py','pinch.h','types.h']})
    put(TANGENT/'design.json',data);sig=sha(TANGENT/'design.json')
    rows=[];scores=[];times=[];t=perf_counter()
    with Meter(.25) as measure:
        for i,(name,shape) in enumerate(product(data['names'],SIZES)):
            ids=None
            for j,L in enumerate(LARRAY):
                measure.active=f's{i}_{j}'
                dst=path/(measure.active+'.json')
                if dst.exists() and not os.environ.get('APEX_TANGENT_REPLAY'):
                    curr=get(dst);assert curr['sig']==sig
                else:
                    t0=perf_counter();a=fields(name,L,shape)
                    t1=perf_counter();points=0
                    if ids is None:
                        ids=support(a);points=int(ids.size*len(hand()[0]))
                    t2=perf_counter()
                    z=eval_tangent(a,ids)
                    t3=perf_counter()
                    s,b,n=describe(name,L,shape,z,ids);trials=len(z)*len(PHASE)
                    timing=dict(name=name,L=L,shape=shape,attempt=trials,posture=len(z),setup=t1-t0,
                        argmax=points,support=t2-t1,eval=t3-t2,total=perf_counter()-t0,socp=n,
                        placed=int(z[:,1].sum()),accepted=int(z[:,3:6].sum()),claw=int(z[:,4:6].sum()))
                    curr=dict(sig=sig,metrics=s,examples=b,timing=timing)
                    if dst.exists():
                        check=get(dst)
                        assert check['sig']==curr['sig'] and check['metrics']==s and check['examples']==b
                    else:put(dst,curr)
                    del z
                times.append(curr['timing']);rows+=curr['examples'];scores+=curr['metrics']
            print(i,name,shape,len(rows),sum(x['claw'] for x in times),round(perf_counter()-t,2),flush=True)
            if measure.records:dump(TANGENT/('device_'+measure.stamp.replace(':','-')+'.csv'),measure.records)
    ex=pd.DataFrame(rows);limits=pd.DataFrame(scores);timing=pd.DataFrame(times)
    timing.to_csv(TANGENT/'timing.csv',index=False);limits.to_csv(TANGENT/'limits.csv',index=False)
    dist,cm=mesh.record(ex)
    df=pd.concat([ex,dist],axis=1)
    df.to_csv(TANGENT/'best.csv',index=False)
    k=df.query("digit>0 and goal=='payload_adult'")
    if len(k):print(k.pivot_table(index=['name','L'],columns='motion',values='kg',aggfunc='max').round(2).to_string())
    print(limits.query("name=='basis' and digit>0 and band==0 and mu==1").pivot_table(index=['shape','L'],columns='motion',values='top',aggfunc='max').round(3).to_string())
    qa=dict(number=len(timing),cases=int(timing.attempt.sum()),point_tests=int(timing.argmax.sum()),
        placed=int(timing.placed.sum()),clear=int(timing.accepted.sum()),claws=int(timing.claw.sum()),
        socp=int(timing.socp.sum()),max_conic=df.cone_error.max(),balance=df.residual.max(),tangent=abs(df.tangency).max(),
        reinsertion=cm,mesh=abs(df.margin).max(),penetrations=int((df.margin< -1.e-8).sum()),
        runtime=timing.total.sum(),cuda_plus_input=(timing.support+timing['eval']).sum(),
        mode=('replay' if os.environ.get('APEX_TANGENT_REPLAY') else 'checkpoint_or_fresh'),stats=measure.stats() if measure.records else None,model=model())
    put(TANGENT/'qa.json',qa)
    print(qa)
if __name__=='__main__':run_all()