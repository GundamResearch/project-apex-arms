"""Collect actual contact opportunities in independent BO-like lives."""
from hand_bite import *
BGATE=bs.BP/'ledger'
SETTINGS=[0,272,1825,1269,1040,1489,254,440,624]
LIVES=8192
JOBS=41054073
COLUMNS2=['gap','drop','X','H','radius','neck','head','ax','az','ground']
def program_records():
    txt=__import__('bite_law').build_code()
    def one(a,b):
        nonlocal txt
        if txt.count(a)!=1:raise KeyError(a)
        txt=txt.replace(a,b)
    one('int stage,prey,route','R query[10];int stage,prey,route')
    one('w.eligibility=(H+radius','''w.query[0]=gap;w.query[1]=drop;w.query[2]=X;w.query[3]=H;w.query[4]=radius;
 w.query[5]=b.nl;w.query[6]=b.rh;w.query[7]=geo.ax;w.query[8]=geo.az;w.query[9]=ground;
 w.eligibility=(H+radius''')
    one('z[31]=l.delay;','z[31]=l.delay;for(int k=0;k<10;++k)z[22+k]=w.query[k];')
    return txt
def records(case,configs,n=LIVES,offset=0):
    from moments import gpu,cp
    from assay import prepare,object_args
    k,=gpu(program_records(),['assay'])
    tab=list(map(cp.asarray,object_args(case,np.float64)))
    rows=[]
    for h in configs:
        g,a,b,e,p=make(h)
        for arm in (False,True):
            r=g.copy()
            if arm:r[3:7]=TARGET
            seed=JOBS*1000000+h['id']*10+offset
            rows.append(scenario(r,a,b,e,p,seed))
    args=prepare(rows,np.float64)
    g=list(map(cp.asarray,args));z=cp.empty((len(rows),n,24,32));y=cp.empty((len(rows),n,32))
    m=len(rows)*n
    k(((m+127)//128,),(128,),(*g,*tab,np.int32(n),np.int32(m),y,np.int32(1),z))
    k1,k2,k3=cp.nonzero(z[...,11]>0)
    e=z[k1,k2,k3]
    slot=cp.stack([k1,k2,k3,e[:,1].astype('i4'),e[:,21].astype('i4')],axis=-1)
    w=e[:,22:32].get()
    label=slot.get().astype('i4')
    context=e[:,[0,9,10,11,12,14,15,20]].get()
    tallies=y.sum(axis=1).get()
    assert tallies[:,12].sum()==len(e)
    assert (context[:,3]>0).all() and np.isfinite(context).all()
    assert np.all(w[:,3]+w[:,4]/w[:,8]<=w[:,9])
    np.testing.assert_allclose(((w[:,0]-w[:,2])*w[:,7])**2+((w[:,3]-w[:,1])*w[:,8])**2,w[:,4]**2,rtol=1.e-13,atol=1.e-13)
    return rows,dict(query=w,labels=label,context=context,tally=tallies)
def plan():
    book=get(OB/'grid/design.json')['configurations']
    return dict(settings=[book[i] for i in SETTINGS],cases=CASES,columns=COLUMNS2,seed=JOBS,
        context='stage p_hold jaw_N arm_N needed_N gross_kg harm score'.split(),
        labels='cell life tick guild pose'.split(),lives=LIVES,stats=STATS)
def check():
    group=plan()['settings'][:5]
    rows,v=records('trunk',group,128,8)
    y,z=Tested('trunk').trial(rows,128,True)
    a,b,c=np.nonzero(z[...,11]>0.)
    np.testing.assert_array_equal(v['labels'][:,:3],np.c_[a,b,c])
    np.testing.assert_array_equal(v['context'],z[a,b,c][:,[0,9,10,11,12,14,15,20]])
    assert np.allclose(v['tally'],y.sum(1),rtol=1.e-12)
    print('verified',len(a))
def run():
    check()
    BGATE.mkdir(exist_ok=True,parents=True)
    q=plan();fn=BGATE/'design.json'
    if fn.is_file():assert get(fn)==json.loads(json.dumps(q))
    else:put(fn,q)
    h=sha(fn)
    with Meter(.35) as log:
        for case in CASES:
            f=BGATE/(case+'.npz')
            summary=f.with_suffix('.json')
            if f.is_file() and summary.is_file():
                head=get(summary)
                assert head['sha']==sha(f) and head['book']==h
                continue
            log.active=case;t=perf_counter()
            rows,x=records(case,q['settings'])
            head=dict(case=case,n=len(rows)*LIVES,contacts=len(x['query']),seconds=perf_counter()-t,book=h)
            checkpointer(f,head,x)
            print(head,flush=True)
    put(BGATE/('device_'+log.stamp.replace(':','-')+'.json'),dict(model=model(),stats=log.stats()))
if __name__=='__main__':run()
