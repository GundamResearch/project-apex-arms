"""CL2. Information value, class transitions and numerical controls."""
from pursuit_panel import *
import pandas as pd
from scipy.stats import t
STATUS=['neither','single','shared','split']
def code4(z):
    x=np.max(z,1)
    any_common=np.max(np.minimum(z[:,:,0],z[:,:,1]),1)
    u=x.sum(1,dtype=np.int16)
    return np.where(u<2,u,3-any_common).astype('i1')
def classify(z,check=False):
    c=code4(z)
    if check:
        assert np.array_equal(c,flags(z).argmax(1))
        for p in (.5,.3,.7,0.,1.):
            a=p*z[...,0]+(1.-p)*z[...,1]
            b=p*z[...,0].max(1)+(1.-p)*z[...,1].max(1)
            np.testing.assert_allclose(b-a.max(1),min(p,1.-p)*(c==3),atol=2.e-16)
    return c
def analyse(name,rep,cls,base,ambiguous,referr,dense=False,menu_obs=10):
    table=np.bincount(4*base+cls,minlength=16).reshape(4,4)
    n=len(cls);assert table.sum()==len(base)==n
    val=.5*(cls==3).mean()
    enters=table[:3,3].sum()
    exits=table[3,:3].sum()
    if dense:
        assert table[2,2]==(base==2).sum() and not table[1:,0].any() and not table[2:,1].any()
    optimistic=(np.minimum(cls,2)/2.).mean()
    return dict(scenario=name,rep=rep,n=n,arms=menu_obs,**dict(zip(STATUS,table.sum(0).tolist())),
        value=val,delta=.5*(enters-exits)/n,new=enters/n,lost=exits/n,clairvoyant=optimistic,
        uninformed=optimistic-val,switch=1-np.trace(table)/n,
        err=.5*ambiguous/n,referr=.5*referr/n),table
def estimate(name,metric,y,total,err):
    se=y.std(ddof=1)/(len(y)**.5)
    ci=t.isf(.025/total,len(y)-1)*se
    a=y.mean()
    return dict(scenario=name,metric=metric,mean=a,se=se,low=a-ci,high=a+ci,
        guard=err,lowest=y.min(),highest=y.max(),R=len(y),family=total)
def aggregated(rows,others=True):
    df=pd.DataFrame(rows)
    targets=['value','delta']
    order=[(k,'value') for k in df.scenario.unique()]
    order+=[(k,'delta') for k in df.scenario.unique() if k!='base']
    order+=[('dense',m) for m in ['new','lost']]
    out=[]
    for key,metric in order:
        sub=df[df.scenario==key]
        e=sub.err.mean()
        if metric!='value':e+=sub.referr.mean()
        if metric in ['new','lost']:e*=2.
        out.append(estimate(key,metric,sub[metric],len(order),e))
    return pd.DataFrame(out)
def score_cl(n=REPS,core=False,write=True):
    results=[];summaries=[];trans={};issues=[]
    for r in range(n):
        z,info=open_sample('base',r)
        summaries.append(info)
        issues.extend([dict(scenario='base',rep=r,**q) for q in info['witnesses']])
        ref=subset(z)
        original=classify(ref,not r)
        L=len(BEARINGS)
        choices=dict(base=ref,dense=z,straight=ref[:,:1],fastOnly=ref[:,:5],denseFast=z[:,:L],
            denseTwo=z[:,:L*2],brake=ref[:,[0,5]],moderate=ref[:,[0,1,2,5,6,7]])
        for name,v in choices.items():
            c=classify(v,not r)
            data,table=analyse(name,r,c,original,info['initial'],info['initial'],name in ['dense','denseTwo'],v.shape[1])
            results.append(data)
            trans[name]=trans.get(name,0)+table
        if core:continue
        for key in scenarios():
            if key=='base':continue
            t2,rec=open_sample(key,r);summaries.append(rec)
            assert rec['n']==len(original)//2 and rec['seed']==info['seed'] and rec['r']==r
            if r==0:np.testing.assert_array_equal(fresh(r,True)[:len(t2)],fresh(r,False))
            issues.extend([dict(scenario=key,rep=r,**q) for q in rec['witnesses']])
            c=classify(t2,not r)
            data,table=analyse(key,r,c,original[:len(t2)],rec['initial'],info['initial'])
            results.append(data)
            trans[key]=trans.get(key,0)+table
    means=aggregated(results)
    transitions=[]
    for key,d in trans.items():
        for (i,j),x in np.ndenumerate(d):
            transitions.append(dict(scenario=key,nominal=STATUS[i],changed=STATUS[j],n=x))
    stats=dict(scrambles=n,panels=len(summaries),starts=sum(q['n'] for q in summaries),
         paths=sum(q['counts'] for q in summaries),original=sum(q['initial'] for q in summaries),
         indeterminates=sum(q['unresolved'] for q in summaries),total_queries=len(issues),
         recovered=sum(q['answer']==1 for q in issues),bound=max(q['bound'] for q in summaries),
         maximum=np.max([q['maxima'] for q in summaries],axis=0).tolist(),
         dispatch=sum(q['device_io_s'] for q in summaries),abscissae=len(scenarios())*n)
    if write:
        assert not core and n==REPS
        assert means[(means.metric=='value')&(means.scenario=='delay0')]['mean'].iat[0]==0.
        dump(CL/'scrambles.csv',results);dump(CL/'classes.csv',transitions)
        means.to_csv(CL/'comparisons.csv',index=False)
        put(CL/'adjudication.json',issues)
        put(CL/'audit.json',stats)
    print(stats,flush=True)
    print(means[(means.metric=='value') | (means.scenario=='dense')].round(7).to_string(index=False))
    return means,pd.DataFrame(results),trans
if __name__=='__main__':score_cl()