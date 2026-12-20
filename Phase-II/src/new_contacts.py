"""BS3. Frozen counterfactual holds from nonassisted solitary episodes."""
from wrench_data import *
from scipy.stats import qmc
from moments import gpu,cp,ptr
from assay import prepare,object_args
from hand_test import physical as draw_configuration
from mouth_check import validate
from mouth_check import physical as extra_checks
from witness_audit import codepair
HOLD=WSET/'new'
SOBOL=78145303
KEY=91507688072
SETS=128;SAMPLE=2048;BATCH=12
NAMES=['trunk','compact','broad']
SCENARIOS=[('medium',2,0.),('liberal',3,0.),('padded',3,.015)]
def settings():
    rows=plan()['settings']
    base=[]
    for j,k in enumerate(['near','broad']):
        grid=qmc.Sobol(24,scramble=True,seed=SOBOL+j).random_base2(7)
        for u in grid:base.append(draw_configuration(k,10000+len(base),u))
    extra=[h|dict(family='control') for h in rows if h['id'] in [0,1825]]
    return base+extra
def initial():
    return dict(settings=settings(),keys=KEY,n=SAMPLE,shapes=NAMES,scenarios=SCENARIOS,batch=BATCH,phenotypes=TARGET.tolist(),
        policy='reference unassisted, actions are independent of the two arm probes',seed=SOBOL)
def input_case(h):
    g,a,b,e,p=make(h)
    p[PARAM.index('contact')]=0.
    return scenario(g,a,b,e,p,KEY+int(h['id']))
def factor(target):
    a,m,r,g=np.exp(target)
    bone=np.sqrt(a*m)*g**.25
    return min(m,g*np.sqrt(m),bone**1.5)
class Process:
    def __init__(self,name):
        self.case=name
        self.tab=list(map(cp.asarray,object_args(name,np.float64)))
        self.kernel=gpu(program_records(),['assay'])[0]
        self.grip=codepair(False)[1]
    def intercept(self,hs,start,n=SAMPLE,verify=False):
        rows=[input_case(h) for h in hs]
        g=prepare(rows,np.float64)
        size=n*len(rows)
        y=cp.empty((len(rows),n,32));z=cp.empty((len(rows),n,24,32))
        self.kernel(((size+127)//128,),(128,),(*map(cp.asarray,g),*self.tab,np.int32(n),np.int32(size),y,np.int32(1),z))
        assert cp.max(y[:,:,12])==0.
        if verify:
            a,b=Tested(self.case).trial(rows,n,True)
            np.testing.assert_allclose(a,y.get(),atol=1.e-10,rtol=1.e-12)
            np.testing.assert_array_equal(b[...,:22],z.get()[...,:22])
        meta=y.sum(1).get()
        raw=cp.nonzero((z[...,0]>=3)&(z[...,18]>0))
        group,life,tick=raw
        count=len(life)
        assert count==int(meta[:,10].sum())
        q=z[group,life,tick]
        v=cp.ascontiguousarray(q[:,22:])
        contacts=[];poses=[]
        for arm,(l,r) in enumerate([(1.,1.),(1.35,1.3)]):
            test=cp.ascontiguousarray(cp.stack((cp.full(count,l),cp.full(count,r),v[:,3],v[:,4],v[:,2]),1))
            out=cp.empty(count);ids=cp.empty(count,'i4')
            self.grip(((count+127)//128,),(128,),(test,out,ids,np.int32(count),*self.tab))
            contacts.append(out);poses.append(ids)
        allscore=cp.stack(contacts,1);allposes=cp.stack(poses,1)
        any_positive=cp.where(allscore.max(1)>0.)[0]
        a,b=cp.nonzero(allscore[any_positive]>0.)
        ix=any_positive[a]
        score=allscore[ix,b]
        pos=allposes[ix,b]
        assert (pos>=0).all()
        # Same shape, tolerance and body mass as at the time of attack. No decision changes.
        charge=cp.asarray([1300.*np.exp(h['mass']*2./3.)*h['contact'] for h in hs])
        total=charge[group[ix]]*score*cp.where(b>0,factor(TARGET),1.)
        ctx=cp.stack([q[ix,0],q[ix,9],q[ix,10],total,q[ix,12],q[ix,14],q[ix,15],score],axis=1)
        label=cp.stack([2*(start+group[ix])+b,life[ix],tick[ix],q[ix,1],pos],axis=1)
        # One geometry call, even when both arm configurations can assist.
        return dict(tally=meta,query=v[any_positive].get(),entry=a.get().astype('i4'),context=ctx.get(),labels=label.get().astype('i4'))
def annotate(data,name):
    x=data['query']
    checks=0
    for key,mode,pad in SCENARIOS:
        # The unpadded diagnostic is retained in all three shapes.
        if key=='padded' and name!='broad':continue
        y=trial(x,mode,pad,DENSE)
        data[key+'_levels']=y[:,0].astype('u1')
        keep=np.flatnonzero(y[:,0]==5)
        data[key+'_witness']=y[keep]
        checks+=len(y)
    return checks
def paths():
    cfg=settings()
    for j in NAMES:
        for a in range(0,len(cfg),BATCH):
            yield j,a,cfg[a:a+BATCH],HOLD/(j+'_%03d.npz'%a)
def execute():
    HOLD.mkdir(exist_ok=True,parents=True)
    form=HOLD/'protocol.json'
    if form.exists():assert get(form)==json.loads(json.dumps(initial()))
    else:put(form,initial())
    book=sha(form);agent=None
    start=perf_counter()
    with Meter(.7) as log:
        for case,a,part,f in paths():
            if f.exists() and f.with_suffix('.json').exists():
                h=get(f.with_suffix('.json'))
                assert h['book']==book and h['sha']==sha(f)
                continue
            log.active=f.stem
            t=perf_counter()
            if agent is None or agent.case!=case:
                del agent
                agent=Process(case)
            u=agent.intercept(part,a,verify=a==0)
            checks=annotate(u,case)
            hdr=dict(book=book,n=len(part)*SAMPLE,decisions=len(part)*SAMPLE*24,checks=checks,
                 holds=len(u['entry']),unique=len(u['query']),case=case,start=a,seconds=perf_counter()-t)
            checkpointer(f,hdr,u)
            if a%36==0 or len(part)<BATCH:
                print(case,a,len(u['entry']),len(u['liberal_witness']),round(hdr['seconds'],2),round(perf_counter()-start,1),flush=True)
        dump(HOLD/('storage_'+log.stamp.replace(':','-')+'.csv'),log.records)
    put(HOLD/('device_'+log.stamp.replace(':','-')+'.json'),dict(model=model(),stats=log.stats()))
if __name__=='__main__':execute()
