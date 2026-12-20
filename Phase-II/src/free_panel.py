"""Complete enumeration in the CP2k grid. Keep a feasible assignment at every condition."""
from free_bit import *
def panel_run():
    start=perf_counter()
    meta=get(FREE/'validate.json')
    for f,s in meta['source'].items():assert sha(ROOT/'src'/f)==s
    f,m=library(True)
    assert m['sha']==meta['vector']['sha']
    B,df,main=panel()
    trained=pd.read_csv(Z/'optima.csv')
    workers=int(os.getenv('APEX_JOBS','10'))
    g=[];elapsed=0.
    with ThreadPoolExecutor(workers) as pool:
        for k,z in [(1,'length'),(0,'allocation')]:
            alg=trained[(trained.b==2)&(trained.axis==z)].set_index('condition')
            for i,box in enumerate(B):
                x=box.sum(k)
                file=FREE/'jobs'/('%s%03d.json'%(z,i))
                if file.exists():
                    r=get(file);assert r['kernel']==m['sha'] and (r['condition'],r['axis'])==(i,z)
                else:
                    u=solve(x,f,pool,workers)
                    r=dict(condition=i,axis=z,kernel=m['sha'],workers=workers,**u)
                    put(file,r)
                assert r['trials']==1<<(len(x)-1) and alg.loc[i,'count']==r['contiguous']
                assert r['score']<=df.loc[i,'known_'+z]
                assert (r['cuts']<=1)==(r['score']==r['contiguous'])
                # Decode the two actions directly against the raw 609 x 6 binary tasks.
                code=np.array(list(map(int,r['code'])))
                a=np.array(list(map(int,r['choices'].split()))).reshape(2,6)+20
                which=code[:,None] if k else code[None,:]
                fn=np.take_along_axis(box,np.broadcast_to(a[which],(21,29,6))[...,None],axis=-1)
                assert int(fn.sum())==r['score']
                elapsed+=r['seconds']
                g.append(r)
                if i%40==0:print(z,i,r['score'],r['cuts'],round(elapsed,2),round(perf_counter()-start,2),flush=True)
    dump(FREE/'solutions.csv',g)
    terms={}
    W=pd.DataFrame(g)
    for axis in ('length','allocation'):
        v=W[W.axis==axis].set_index('condition')
        terms[axis]=dict(equal=int((v.cuts<=1).sum()),strict=int((v.cuts>1).sum()),unique=int((v.ties==1).sum()),
                         largest=int((v.score-v.contiguous).max()),max_changes=int(v.cuts.max()),max_ties=int(v.ties.max()),
                         elapsed=v.seconds.sum(),masks=int(v.trials.sum()))
    t=W.pivot(index='condition',columns='axis',values='score')
    for name,diff in [('matched',t.allocation-t.length),('against_complete_length',t.allocation-df.known_length),
                      ('against_complete_allocation',t.length-df.known_allocation)]:
        terms[name]=dict(win=int((diff>0).sum()),loss=int((diff<0).sum()),tie=int((diff==0).sum()),
                       delta=int(diff.sum()),low=int(diff.min()),high=int(diff.max()))
    print(terms,flush=True)
    put(FREE/'summary.json',dict(solve=terms,total_masks=int(W.trials.sum()),elapsed_kernel=float(elapsed),
        wall=perf_counter()-start,threads=workers,sha=sha(FREE/'solutions.csv')))
if __name__=='__main__':panel_run()
