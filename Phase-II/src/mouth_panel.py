from chord import *
import occlusion_panel as oc
from anatomy import SPAN
DENSE=('exact',0.,0.,63,1.)
TIERS=['reach','skull','open','clear','sweep']
ANGLES=np.linspace(-87.,87.,33)
MARK=1093710
CASES0=['trunk','compact','broad']
LIMIT=768
def panels(case):
    common=[('central',2,0.,DENSE),('liberal',3,0.,DENSE)]
    if case in CASES0:
        common+=[('skin',3,.015,DENSE),('coarse',3,0.,('older',0.,0.,31,2.)),('refine',3,0.,('fine',0.,0.,63,.25))]
    if case=='broad':
        common+=[('wider',3,0.,('change',0.,0.,63,4)),('half',3,0.,('change',0.,0.,63,.5)),('marked',3,0.,('change',0.,0.,31,1)),
             ('base',3,0.,('change',0.,0.,63,2)),('pivot1',3,0.,('change',.02,-.02,63,1)),('pivot2',3,0.,('change',-.02,.02,63,1))]
    return common
def select(case,data):
    ids=[]
    for group in range(2*len(SETTINGS)):
        y=np.where(data['labels'][:,0]==group)[0]
        g=np.random.Generator(np.random.Philox([MARK,CASES.index(case),group]))
        ix=np.sort(g.choice(y,size=min(len(y),LIMIT),replace=False))
        ids.append(ix)
    return np.concatenate(ids)
def rearrange(q,angles=ANGLES):
    a=np.deg2rad(angles)
    n=len(a)+1
    x=np.repeat(q[:,None],n,axis=1)
    x[:,1:,0]=q[:,2,None]+np.sin(a)*(q[:,4]/q[:,7])[:,None]
    x[:,1:,1]=q[:,3,None]-np.cos(a)*(q[:,4]/q[:,8])[:,None]
    eligible=(x[:,:,0]>0)&(x[:,:,0]**2+x[:,:,1]**2<=(2.6+SPAN*(x[:,:,5]-1.))**2)
    assert eligible[:,0].all()
    return x,eligible
def reaim(data,case,mode):
    ids=select(case,data)
    q=data['query'][ids]
    xx,m=rearrange(q)
    y=np.zeros(xx.shape)
    z=xx[m]
    a=[]
    for i in range(0,len(z),65536):a.append(trial(z[i:i+65536],mode,0.,DENSE))
    y[m]=np.concatenate(a)
    n=len(ids)
    score=y[:,:,0].astype('u1')
    first=score.argmax(1)
    f=CS/(case+'__'+('liberal' if mode==3 else 'central')+'.npz')
    with np.load(f) as meta:np.testing.assert_array_equal(score[:,0],meta['level'][ids])
    best=y[np.arange(n),first]
    return dict(eligible=m,sites=score,original=ids.astype('i4'),first=first.astype('u1'),witness=best)
def book():
    return dict(ledger=sha(BGATE/'design.json'),trials={k:panels(k) for k in CASES},levels=TIERS,
                rotations=ANGLES.tolist(),active=CASES0,subset=LIMIT,seed=MARK)
def run():
    CS.mkdir(parents=True,exist_ok=True)
    p=CS/'design.json'
    if p.exists():assert get(p)==json.loads(json.dumps(book()))
    else:put(p,book())
    sig=sha(p)
    t0=perf_counter()
    with Meter(.8) as log:
        for case in CASES:
            data=ledger(case)
            for tag,mode,pad,h in panels(case):
                f=CS/f'{case}__{tag}.npz'
                if f.exists() and f.with_suffix('.json').exists():
                    a=get(f.with_suffix('.json'))
                    assert a['sha']==sha(f) and a['design']==sig
                    continue
                log.active=f.stem
                t=perf_counter()
                y=trial(data['query'],mode,pad,h)
                a=oc.save(f,y,t,sig,case,tag)
                print(case,tag,a['counts'],round(a['seconds'],2),round(perf_counter()-t0,2),flush=True)
        for case,mode in product(CASES0,[2,3]):
            f=CS/f'{case}_aim_{mode}.npz'
            if f.exists() and f.with_suffix('.json').exists():
                a=get(f.with_suffix('.json'))
                assert a['sha']==sha(f) and a['design']==sig
                continue
            data=ledger(case)
            log.active=f.stem
            t=perf_counter()
            z=reaim(data,case,mode)
            counts=np.bincount(z['sites'].max(1),minlength=6)
            a=dict(design=sig,seconds=perf_counter()-t,tag='aim',case=case,mode=mode,
                   n=len(z['sites']),examined=int(z['eligible'].sum()),counts=counts.tolist())
            checkpointer(f,a,z)
            print(case,'reaim',mode,a['n'],counts,round(a['seconds'],2),round(perf_counter()-t0,2),flush=True)
        if log.records:dump(CS/('profile_'+log.stamp.replace(':','-')+'.csv'),log.records)
    put(CS/('device_'+log.stamp.replace(':','-')+'.json'),dict(model=model(),stats=log.stats()))
if __name__=='__main__':run()
