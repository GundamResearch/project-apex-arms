"""CU. Within-tape pathway accounting, with separate local contact diagnostics."""
from response_panel import *
from itertools import permutations
from scipy.stats import binomtest
def natural(p):
    folder=CU/p['key'];file=folder/'plan.json'
    assert get(file)==p
    sig=sha(file);full=[];work=[]
    for off in range(0,p['trials'],p['width']):
        f=slot(folder,off,-1);h=restore(f,sig,off,-1)
        assert h and h['worlds']==p['width']
        with np.load(f,allow_pickle=False) as a:d={k:a[k] for k in a}
        np.testing.assert_array_equal(d['seed'],p['seed']+p['pre_add'][0]+off+np.arange(h['worlds']))
        np.testing.assert_array_equal(d['donor_final'].sum(1),d['donor'][:,-1])
        np.testing.assert_array_equal(d['donor'][:,132,0]>=6,d['eligible'])
        np.testing.assert_array_equal(d['donor'][:,:264].sum((0,1)),h['total'])
        assert d['eligible'].sum()==h['eligible']
        assert np.sum(d['donor'][:,-1,0]>0)==h['last']
        assert max(h['maxerr'])<1.e-9
        work.append(h);full.append(d)
    d={k:np.concatenate([o[k] for o in full]) for k in full[0]}
    y=d['donor'];last=observe_last(d)
    z={}
    for j,g in enumerate(GUILDS):
        z[g+'.terminal']=(y[:,-1,j]>0)*1.
        z[g+'.census']=y[:,-1,j].astype(float)
        z[g+'.time']=(y[:,:264,j]>0).mean(1)
        z[g+'.abundance']=y[:,:264,j].mean(1)
    for j,e in enumerate(NATURAL):z['focal.'+e]=last[:,j]
    z['focal.eligible']=d['eligible']*1.
    total=np.sum([h['total'] for h in work],axis=0)
    meta=dict(panel=p['key'],worlds=len(y),opportunities=int(sum(total[:2]))*24,adults=total.tolist(),
              residual=float(max(max(h['maxerr']) for h in work)),wall=float(sum(h['wall'] for h in work)),
              design=sig,hashes={k:hasher(u) for k,u in d.items()})
    trajectory=np.concatenate(((y>0).sum(0),y.sum(0)),1)
    diag=None
    if 'diagnostics' in d:
        diag=d['diagnostics'];meta['decomposition']=diagnostic(diag)
    return z,meta,physical(p['key'],d),trajectory,diag

def pathways(Y):
    # rows = complete histories. First axis of the dictionary Y is a three-bit intervention.
    c=np.zeros((3,)+Y[0].shape)
    for order in permutations(range(3)):
        m=0
        for i in order:
            h=m+(1<<i)
            c[i]+=Y[h]-Y[m];m=h
    c/=6.
    # Direct Owen/Shapley sum as an independent check.
    for j in range(3):
        b=1<<j
        p=sum((Y[t+b]-Y[t])*(1/6 if t.bit_count()==1 else 1/3) for t in range(8) if not (t&b))
        np.testing.assert_allclose(c[j],p,rtol=1.e-12,atol=1.e-12)
    np.testing.assert_allclose(c.sum(0),Y[7]-Y[0],rtol=1.e-12,atol=1.e-12)
    return dict(total=Y[7]-Y[0],capture=c[0],injury=c[1],meal=c[2],capture_alone=Y[1]-Y[0],
        capture_last=Y[7]-Y[6],averaging_order=Y[7]-Y[9],same_law=Y[8]-Y[0])
def binary_test(a):
    if np.isin(a,[-1.,0.,1.]).all():
        win=int(np.sum(a>0.));loss=int(np.sum(a<0.))
        return binomtest(win,win+loss).pvalue if win+loss else 1.
    return ''
def results(choose=None,save=True):
    outcomes={};intervention={};eff=[];tables=[];local=[];sample=[];bars=[];measures=[];trajectories=[]
    for p in design():
        if choose is not None and not choose(p):continue
        k=p['numerator'];key=p['key'];code=p['code'];block=p['block']
        z,m,q,T,d=natural(p)
        eff.append(m);tables.append(q)
        print(key,q['last'],q['rival_final'],m['opportunities'],flush=True)
        for g,s in z.items():sample.append(dict(panel=key,measure=g,**stats(s,1)))
        if d is not None:
            for h,label in enumerate(['focal','rival','both']):
                a=d[:,h] if h<2 else d.sum(1)
                total=a.sum(0)
                assert total[0]>0
                r=total/total[0]
                for i,j in enumerate(CU_NAMES):
                    # Every observation is a tape. Ratio-mean MCSE accounts for variation in contact counts.
                    noise=(a[:,i]-a[:,0]*r[i])/a[:,0].mean()
                    mcse=noise.std(ddof=1)/np.sqrt(len(a))
                    local.append(dict(panel=key,group=label,stat=j,contacts=int(total[0]),n=len(a),total=total[i],
                        per_contact=r[i],mcse=mcse,occupied=int(sum(a[:,0]>0))))
        for index,t in enumerate(T):
            trajectories.append(dict(panel=key,index=index,**{g+'_'+m:int(t[4*k+i]) for k,m in enumerate(['present','sum']) for i,g in enumerate(GUILDS)}))
        if block==62:outcomes.setdefault(k,{})[code]=z
        else:intervention.setdefault(key.rsplit('_',2)[0],{})[code]=z['focal.terminal']
    for k,v in outcomes.items():
        if len(v)<10:continue
        for g in v[0]:
            A=pathways({c:w[g] for c,w in v.items()})
            family=24 if g=='focal.terminal' else 24*(len(v[0])-1)
            for tag,a in A.items():
                bars.append(dict(eighths=k,variable=g,test=tag,**stats(a,family),p_exact=binary_test(a)))
    for tag,w in intervention.items():
        change=w[7]-w[0]
        measures.append(dict(panel=tag,test='mean_vs_event',**stats(change,13),p_exact=binary_test(change)))
        if tag!='unchanged':
            h=change-(intervention['unchanged'][7]-intervention['unchanged'][0])
            measures.append(dict(panel=tag,test='interaction',**stats(h,13),p_exact=binary_test(h)))
    if save:
        assert len(eff)==44 and sum(q['worlds'] for q in eff)==110592
        assert len(measures)==13
        for k,r in [('local',local),('outcomes',sample),('natural',tables),('curves',trajectories),('paths',bars),('switch',measures)]:dump(CU/(k+'.csv'),r)
        put(CU/'effort.json',eff)
        print('CU all',sum(q['worlds'] for q in eff),sum(q['opportunities'] for q in eff),flush=True)
    return local,bars,measures,tables
if __name__=='__main__':results()
