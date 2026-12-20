"""Independent world-coordinate checks for BS3 survivors and numerical exceptions."""
from new_capacity import *
from polygon_check import polygon_program
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import linprog
from math import sin,cos,pi
def attempt(z,d,index,name,k):
    # Analytical unit directions written out here to avoid importing their mappings.
    first=name.split('_')[0]
    v=np.array(dict(axial=[20.,0.,-7.],reverse=[-20.,0.,7.],rise=[0.,0.,1.],dive=[0.,0.,-1.],side=[0.,1.,0.])[first])
    line=np.r_[v/np.linalg.norm(v),0.,0.,0.]
    w=z['caps'][index]
    jaw=name.endswith('_jaw')
    m=2 if jaw else 3
    q=np.repeat(z['coordinates'][index,:m],2,axis=0);q[1::2,1]*=-1.
    t=np.repeat(z['inward'][index,:m],2,axis=0);t[1::2,1]*=-1.
    cap=np.repeat(np.array([w[0],w[0],w[1]])[:m],2)/(2.*w[2])
    if name=='axial_jaw_x4':cap[:4]*=4.
    guard=None if jaw else (z['joint'][index],z['cap'][index])
    lo=hi=err=np.nan
    for size in [k,2*k]:
        try:
            (lo,hi),err=polygon_program(q,t,cap,1.,line,size,guard)
        except ArithmeticError:continue
        break
    if not np.isfinite([lo,hi,err]).all():raise ValueError((index,name,k))
    violation=max(0.,d[0]-hi,lo-d[1])
    return dict(index=index,task=name,edges=size,primal=d[0],dual=d[1],lower=lo,upper=hi,gap=hi-lo,
            residual=err,violation=violation,verified=int(lo>1.+1.e-8)-int(hi<1.-1.e-8))
def subpack(z,pack):
    return [attempt(z,d,i,name,k)|dict(index=j,tier=tier) for i,(j,d,name,k,tier) in enumerate(pack)]
def run():
    now=perf_counter()
    d,z=current()
    r=np.vstack([np.load(f)['capacity'] for a,f in paths_load(len(d))])
    assert len(r)==len(d)
    jobs=[]
    rng=np.random.Generator(np.random.Philox(134491508))
    def add(idx,task,k,tag):
        for j in idx:jobs.append((j,r[j,STUDY.index(task),:2],task,k,tag))
    for a in pd.read_csv(DIRECTORY/'revisit.csv').itertuples():
        add([a.index],a.task,128,'exception')
    risk=d.strict & (d.case=='broad') & (d.family=='near') & (d.tag=='liberal')
    win=r[:,STUDY.index('axial_full'),0]>1.
    a=np.where(risk&win)[0]
    for k in ('axial_full','axial_jaw'):add(a,k,32,'prespecified')
    for task in STUDY[:10]:
        order=np.argsort(abs(r[:,STUDY.index(task),0]-1.))[:60]
        add(order,task,64,'margin')
        add(rng.choice(len(d),128,replace=False),task,32,'random')
    nj=int(os.environ.get('APEX_JOBS',4))
    def work(pack):
        ids=[j[0] for j in pack]
        return {k:z[k][ids].copy() for k in ['coordinates','inward','cap','caps','joint']},pack
    out=[]
    with ProcessPoolExecutor(nj) as pool:
        fs=[pool.submit(subpack,*work(jobs[a:a+48])) for a in range(0,len(jobs),48)]
        for f in as_completed(fs):out.extend(f.result())
        for fan in (128,512,2048):
            refine=[]
            for b in out:
                if b['tier'] in ('prespecified','exception') and b['verified']==0 and b['edges']<fan:
                    j=b['index'];task=b['task']
                    refine.append((j,r[j,STUDY.index(task),:2],task,fan,b['tier']))
            if not refine:continue
            print(fan,len(refine),flush=True)
            keys={(v[0],v[2],v[4]) for v in refine}
            out=[b for b in out if (b['index'],b['task'],b['tier']) not in keys]
            for f in as_completed([pool.submit(subpack,*work(refine[j:j+4])) for j in range(0,len(refine),4)]):
                out.extend(f.result())
    table=pd.DataFrame(out).sort_values(['tier','index','task'])
    assert len(table)==len(jobs)
    table.to_csv(DIRECTORY/'polygons.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    unresolved=table[table.tier.isin(['prespecified','exception'])&(table.verified==0)]
    score=dict(n=len(table),passers=len(a),remaining=len(unresolved),violations=int(sum(table.violation>1.e-6)),worst=float(table.violation.max()),
       err=float(table.residual.max()),median_width=float(table.gap.median()),duration=perf_counter()-now,workers=nj)
    put(DIRECTORY/'polygon_summary.json',score);print(score)
    print(table.query("tier=='exception'").to_string(index=False))
    print(table.query("tier=='prespecified'").groupby(['task','verified']).size())
    assert score['worst']<1.e-6 and score['err']<1.e-6
if __name__=='__main__':run()
