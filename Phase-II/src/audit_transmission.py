"""BN backwards audit, read individual slots, not any tracer summaries."""
from transmission import *
from audit_food import tape,prob
from scipy import special
def manual(s):
    previous=s.host(s.pool).copy().reshape(s.w,s.d,6*s.cap,NG)
    pop=s.host(s.pop)[:,:,0].astype(int)
    q=s.host(s.weight).copy().reshape(s.w,s.d,6*s.cap)
    routes=s.host(s.road[s.index//s.clock])
    params=s.host(s.params)
    recipe=s.host(s.recipe)
    keys=s.host(s.seeds)
    t=s.index;s.evolve()
    result=s.host(s.history[t])
    p=s.host(s.pool).reshape(previous.shape)
    n=s.host(s.pop)[:,:,0].astype(int)
    errors=[];reflected=0;children=0
    for w in range(s.w):
        k=int(keys[w,0])+int(keys[w,1])*(1<<32)
        neutral=params[w,PARAM.index('neutral')]>.5
        scale=params[w,PARAM.index('mut')]
        link=params[w,PARAM.index('linkage')]
        allp=[];source=[];exact=[];chosen=[];noise=[];target=[]
        fertil=np.array([sum(int(v) for v in q[w,i,:pop[w,i]]) for i in range(s.d)])
        W=[];avg=[];live=[]
        for i,h in enumerate(pop[w]):
            a=previous[w,i,:h];allp.extend(a)
            if not h:
                avg.append(None);W.append(None);live.append(None);continue
            v=np.ones(h,dtype=int) if neutral else q[w,i,:h].astype(int)
            avg.append(a.mean(0))
            if sum(v):
                cum=[0]
                for bj in v:cum.append(cum[-1]+int(bj))
                # Independently count all 32-bit parent variates with a given genotype choice.
                bound=np.array([((j<<32)+cum[-1]-1)//cum[-1] for j in cum])
                W.append(np.average(a,axis=0,weights=np.diff(bound)))
                live.append(cum)
            else:W.append(None);live.append(None)
        for i,h in enumerate(n[w]):
            if h==0:continue
            shares=routes[w,:,i]*fertil
            total=shares.sum()
            draw=tape(k,i,t,np.arange(h),7002)
            linked=prob(tape(k,i,t,np.arange(h),7003)[:,0])<link
            err=tape(k,i,t,np.arange(h)[:,None],np.arange(7020,7020+NG,4)).reshape(h,-1)[:,:NG]
            for j in range(h):
                x=draw[j]
                donor=np.flatnonzero(np.cumsum(shares)>float(prob(x[0]))*total)[0]
                cdf=live[donor]
                source.append(avg[donor]);exact.append(W[donor])
                r=[int(v)*cdf[-1]>>32 for v in x[1:3]]
                import bisect
                i0,i1=[bisect.bisect_right(cdf,j0)-1 for j0 in r]
                mask=int(x[3]) if not linked[j] else 0
                raw=np.array([previous[w,donor,i0 if (mask>>r)&1 else i1,r] for r in range(NG)])
                offset=np.array([(int(z)%65536-int(z)//65536) for z in err[j]],float)
                mutation=offset*.00003737624729588589*scale*recipe[w,0,:,3]
                y=p[w,i,j];reflected+=int(sum(abs(y-raw-mutation)>1.e-8))
                chosen.append(raw);noise.append(mutation);target.append(y)
        mu=lambda a:np.mean(a,axis=0) if len(a) else np.zeros(NG)
        expected=np.column_stack([mu(a) for a in [allp,source,exact,chosen,noise,target]])
        delta=np.max(abs(result[w]-expected),axis=0)
        assert delta.max()<1.e-11
        errors.append(delta);children+=len(chosen)
    return children,reflected,np.max(errors,axis=0)
def check():
    BN.mkdir(exist_ok=True,parents=True)
    rows=[]
    for accel in (False,True):
        s=Tracer(cap=32,device=accel)
        w=[]
        for i in range(6):
            a=G0.copy()
            if i%2==0:a[3:7]=[.825,1.41,.62,.705]
            w.append(spec(seed=75313317222+i,controls=dict(account=1.,neutral=float(i==3),linkage=float(i==4),mut=1.4,disp=.4),
                     start='empty' if i==5 else 'west',mode='free',stage='base' if i==1 else 'all',founder=tuple(a)))
        configured(s,w)
        for i in range(4):
            s.feed();n,r,e=manual(s)
            rows.append(dict(device=accel,step=i,children=n,reflected=r,**dict(zip(['previous','origin','selected','drawn','noise','next'],e))))
    meta=[]
    for gpu0 in [False,True]:
        # Changing the focal actions should leave the rival's raw observations alone on the identical initial substrate.
        s=Tracer(cap=32,device=gpu0)
        panel=[v for v in layout() if v['herb']=='full' and v['market'] and v['food']=='thin' and v['regime']=='stable']
        tests={}
        for i in panel:
            build(s,i,4,offset=1520);s.feed()
            obs=s.host(s.report).reshape(s.w,s.d,-1,len(OBS)).copy()
            raw=[j for j in range(30) if j!=23]
            tests[i['policy']]=obs[:,:, :,raw]
        for key,v in tests.items():
            if key in ('innate','drift'):continue
            a=tests['correct']
            # Changing the focal policy should not change rival pre-settlement statistics before feedback.
            far=int(np.sum(a[:,:,32:]!=v[:,:,32:]))
            near=int(np.sum(a[:,:,:32]!=v[:,:,:32]))
            if key!='correct':assert near>0 or key=='unused'
            assert far==0
            meta.append(dict(gpu=gpu0,key=key,differences=near,rival=far))
    dump(BN/'check_inheritance.csv',rows);dump(BN/'check_policy.csv',meta)
    print(pd.DataFrame(rows).groupby('device').agg({'children':'sum','reflected':'sum','selected':'max','drawn':'max'}))
    print(pd.DataFrame(meta).groupby('key')[['differences','rival']].sum())
if __name__=='__main__':check()
