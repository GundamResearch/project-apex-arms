"""BP7b | Replay actual evolved arm lengths, teeth and hinge budgets. No population feedback."""
from new_capacity import *
import contact_panel as panel
from sweep_panel import MAIN,DETAIL
from mouth_check import validate,FIELDS_BODY,physical as extra_guard
from mouth_panel import DENSE
from wrench_data import geometry
from witness_audit import independent
import chord
import error_cone
LIVE=MAIN/'contacts'
DIAGNOSTICS='teeth assisted wide_uncertainty slip no_torque rise reverse tooth_dominant reduced_fingers'.split()
def collect(j):
    f=MAIN/f'p{j:04d}.npz';b=get(f.with_suffix('.json'))
    book=MAIN/'plan.json'
    assert b['sha']==sha(f) and b['design']==sha(book)
    info=get(book)['cells'][j]['label']
    with np.load(f) as p:
        event=p['events'];score=p['stage_counts'].sum((1,2))[:,5]
        if len(event)==0:return [],[],[],b
    d=pd.DataFrame(event,columns=DETAIL)
    d['world']=(d.location//8).astype(int);d['region']=(d.location%8).astype(int)
    assert d.world.max()<len(score)
    d['id']=info['id'];d['cell']=j;d['case']=case=info['case'];d['setting']=info['test'];d['rule']=info['arm']
    k=(info['filter']-1)%3+1
    d['bend']=k
    d['effective']=info['filter']<=6
    d['worldkey']=d.world+b['start']
    for col in ['location','seat','generation','trial','prey','pose','mode']:d[col]=d[col].astype(int)
    assert np.all(np.bincount(d.world,minlength=len(score))<=score)
    assert not d.duplicated(subset=['location','seat','generation','trial']).any()
    bone=np.sqrt(d.length*d.muscle)*d.grip**.25
    muscle=np.minimum.reduce([d.muscle.to_numpy(),d.grip*np.sqrt(d.muscle),bone**1.5])
    pull=1300.*d.linear**2*d.score*muscle*d.gain
    np.testing.assert_allclose(d.hand,pull,atol=1.e-9,rtol=1.e-12)
    form=event[:,:10].copy()
    y=chord.trial(form,k,0.,DENSE)
    assert (y[:,0]==5.).all()
    e=np.column_stack([d.world,d.seat,d.trial,d.prey,d.pose]).astype('i4')
    s=d.length.to_numpy()
    errors=[];report=[]
    for x in range(0,len(y),256):
        z=slice(x,x+256)
        a,c,p,q=validate(form[z],y[z],k,0.,DENSE)
        errors.append([a,c])
        report.append(extra_guard(case,form[z],y[z],p,q,e[z],k,DENSE,lengths=s[z]))
    d[FIELDS_BODY]=np.vstack(report)
    coord,normal,claw,scale=geometry(case,form,y,e,lengths=s)
    lookup=np.stack([s,d.arc,d.H,d.radius,d.X],1)
    w=independent(case,lookup,e[:,4])
    score_error=np.max(np.abs(w-d.score.to_numpy()))
    assert score_error<1.e-5
    moment,limit=panel.arms(d,dict(posture=e,x=form,coords=coord),lengths=s,amplifier=d.gain.to_numpy())
    d['distance']=claw
    d['spacing']=(d.neck_gap>=.15)&(d.arm_neck>.15)&((d.arm_skull>0)|(d.arm_side>0))
    d['strict']=d.spacing&(d.upper_ray<=.037)&(d.lower_ray<=.037)&(d.open_ray<1.e-6)
    d['tight']=d.strict&(d.upper_ray<=.015)&(d.lower_ray<=.015)&(d.distance<=.035)
    d['scalar']=d.hand+d.jaw>=d.challenge
    vals=dict(guard=y,x=form,posture=e,coordinates=coord/d.radius.to_numpy()[:,None,None],
           inward=normal,caps=d[['jaw','hand','challenge']].to_numpy(),joint=moment,cap=limit)
    return d,vals,[score_error,*np.max(errors,axis=0)],b
def identical():
    d,x=current()
    test=d.query("case=='broad' and tag=='liberal' and family=='near'").iloc[::973]
    j=test.index.to_numpy()
    d=test.reset_index(drop=True).copy()
    L=np.where(d.arm.to_numpy()>0,1.35,1.)
    z={k:r[j].copy() for k,r in x.items()}
    y=z['guard'];form=z['x'];e=z['posture']
    a,c,p,q=validate(form,y,3,0.,DENSE)
    check=extra_guard('broad',form,y,p,q,e,3,DENSE,lengths=L)
    np.testing.assert_allclose(d[FIELDS_BODY],check,rtol=1.e-11,atol=1.e-10)
    c,n,t,u=geometry('broad',form,y,e,lengths=L)
    np.testing.assert_array_equal(n,z['inward'])
    h=get(HOLD/'protocol.json')['settings']
    values=np.array([h[i]['contact'] for i in d.cell])
    m,r=panel.arms(d,dict(posture=e,x=form,coords=c),lengths=L,amplifier=values)
    np.testing.assert_allclose(m,z['joint'],rtol=1.e-13,atol=1.e-13)
    np.testing.assert_allclose(r,z['cap'],rtol=1.e-13,atol=1.e-13)
    return len(d)
def assemble():
    LIVE.mkdir(exist_ok=True,parents=True)
    d=[];w=[];errs=[];events=[]
    a=identical()
    b=get(MAIN/'plan.json')
    for j,k in enumerate(b['cells']):
        if k['label']['filter']<=3:continue
        frame,z,e,meta=collect(j)
        events.append(dict(cell=j,total=meta['qualified'],sample=meta['recorded'],sha=meta['sha']))
        if not len(frame):continue
        d.append(frame);w.append(z);errs.append(e)
        print('contact',j,len(frame),e,flush=True)
    table=pd.concat(d,ignore_index=True)
    file=LIVE/'points.csv.gz';out={k:np.concatenate([s[k] for s in w]) for k in w[0]}
    table.to_csv(file,index=False,compression=dict(method='gzip',mtime=0))
    summary=dict(rows=len(table),fixed=a,peaks=np.max(errs,0).tolist(),events=events,points=sha(file),book=sha(MAIN/'plan.json'))
    checkpointer(LIVE/'tape.npz',summary,out);return table,out
def read():
    z=LIVE/'tape.npz';m=get(z.with_suffix('.json'))
    assert sha(z)==m['sha'] and m['points']==sha(LIVE/'points.csv.gz')
    with np.load(z) as data:
        return pd.read_csv(LIVE/'points.csv.gz'),{k:data[k] for k in data.files}
def test_inputs():
    print(identical())
    for j in [10,11,25,39]:
        b,v,e,meta=collect(j)
        print(j,len(b),b.strict.sum(),e,flush=True)
def solve_wrench(z,i):
    G,c=sc.load_case(z,i)
    L=limits(G,z['joint'][i],z['cap'][i])
    base=sc.DIRECTION['axial']
    grade=np.array([1.]*4+[.5]*2)
    return [sc.solve(G[:,:12],1.,c[:4],base),sc.solve(G,1.,c,base,limits=L),
       error_cone.solve(G,c,base,10.,L),sc.solve(G,.5,c,base,limits=L),sc.solve(G,1.,c,base),
       sc.solve(G,1.,c,sc.DIRECTION['rise'],limits=L),sc.solve(G,1.,c,sc.DIRECTION['reverse'],limits=L),
       sc.solve(G,np.r_[np.full(4,2.),np.ones(2)],c,base,limits=L),sc.solve(G,grade,c,base,limits=L)]
def batch(z,l):
    x=np.array([solve_wrench(z,i) for i in range(len(z['caps']))])
    assert np.isfinite(x).all()
    return l,x
def program_all():
    LIVE.mkdir(exist_ok=True,parents=True)
    start=perf_counter()
    if (LIVE/'tape.json').exists():d,z=read()
    else:d,z=assemble()
    wall=perf_counter()
    count=int(os.environ.get('APEX_JOBS',5))
    y=np.empty((len(d),len(DIAGNOSTICS),len(METRIC)))
    with ProcessPoolExecutor(count) as pool:
        jobs=[]
        for i in range(0,len(d),384):
            movies={k:z[k][i:i+384] for k in ['joint','cap','coordinates','inward','caps']}
            jobs.append(pool.submit(batch,movies,i))
        for f in as_completed(jobs):
            j,r=f.result();y[j:j+len(r)]=r
    err=y[...,2:5].max((0,1));flags=(y[...,2:5].max(2)>1.e-6)|(y[...,6:].sum(2)<1)
    ambiguous=flags|((y[...,0]<=1.000001)&(y[...,1]>=.999999))
    report=dict(n=len(d),tasks=len(d)*len(DIAGNOSTICS),preprocess=wall-start,solve=perf_counter()-wall,
        metrics=METRIC,names=DIAGNOSTICS,errors=err.tolist(),flags=int(flags.sum()),unknown=int(ambiguous.sum()),
        workers=count,tape=sha(LIVE/'tape.npz'))
    checkpointer(LIVE/'force.npz',report,dict(values=y))
    for j,k in enumerate(DIAGNOSTICS):d[k]=(y[:,j,0]>1.000001)&~ambiguous[:,j]
    assert not (d.teeth&~d.assisted&~ambiguous[:,1]).any()
    d['gain_assisted']=d.assisted&~d.teeth&~ambiguous[:,0]
    d['primary']=d.strict&d.assisted
    d['guarded']=d.strict&d.wide_uncertainty
    d['needs_both']=d.strict&d.gain_assisted
    d['stiff']=d.tight&d.gain_assisted
    d['lift']=d.strict&d.rise
    d['back']=d.strict&d.reverse
    d['check']=ambiguous.any(1)
    d.to_csv(LIVE/'status.csv.gz',index_label='event',compression=dict(method='gzip',mtime=0))
    labels=['strict','tight','scalar','gain_assisted','primary','guarded','needs_both','stiff','lift','back','check']+DIAGNOSTICS
    summary=[]
    for j,h in enumerate(get(MAIN/'plan.json')['cells']):
        a=h['label']
        if a['filter']<=3:continue
        rec=get(MAIN/f'p{j:04d}.json')
        z=d[d.cell==j]
        for k in labels:
            summary.append(dict(cell=j,test=a['test'],id=a['id'],case=a['case'],rule=a['arm'],key=k,total=rec['qualified'],
              saved=len(z),worlds=z.world.nunique(),passes=int(z[k].sum()),positive=z.loc[z[k],'world'].nunique(),
              rate=z[k].mean() if len(z) else np.nan,nominal_per_world=z[k].sum()*rec['interval']/rec['n']))
    pd.DataFrame(summary).to_csv(LIVE/'summary.csv',index=False)
    print(report)
    print(d.groupby('cell')[labels[:11]].sum().to_string())
if __name__=='__main__':program_all()
