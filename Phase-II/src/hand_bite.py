"""BP2. Test 89 frozen trajectories against more restrictive postures."""
from hand_follow import *
from bite_law import Tested,bs
BP2=bs.BP/'follow'
RESTART=4011
def recon():
    v=pd.read_csv(OB/'follow.csv')
    book=get(OB/'retake/design.json')
    assert sha(OB/'follow.csv')==book['selected']
    assert list(v.id)==[q['id'] for q in book['configurations']]
    return v,book
def schedule(h,path,start=RESTART,n=BLOCKS):
    rows=trial_rows([h],n,start,EXT,PLAN[PATH[path]])
    order=[]
    for j in range(n):
        for mode in range(4):
            for g,w,e,p,seed in rows[10*j+5:10*j+10]:
                r=p.copy();r[PARAM.index('early')]=mode
                order.append((g,w,e,r,seed))
    return order
def trial_bite(u,h,path):
    rows=schedule(h,path)
    output=[]
    for i in range(0,len(rows),320):
        output.append(u.trial(rows[i:i+320],EXT,aggregate=True)[0])
    y=np.concatenate(output).reshape(BLOCKS,4,5,len(STATS))
    assert np.isfinite(y).all()
    # Only feedback can change later interception opportunities, not the daily bill.
    np.testing.assert_array_equal(y[...,24],np.broadcast_to(y[:,0:1,:,24],y[...,24].shape))
    return y
def run2():
    v,group=recon()
    BP2.mkdir(exist_ok=True,parents=True)
    f=BP2/'design.json'
    plan=dict(follow=sha(OB/'retake/design.json'),order=sha(OB/'follow.csv'),restart=RESTART,statistics=STATS,
            bands=['ordinary','strict','medium','liberal'],path=PATH.tolist(),cases=CASES,rep=BLOCKS,per=EXT)
    if f.exists():assert get(f)==json.loads(json.dumps(plan))
    else:put(f,plan)
    key=sha(f);t0=perf_counter()
    with Meter(.65) as log:
        for case in CASES:
            u=Tested(case)
            for i,h in enumerate(group['configurations']):
                a=BP2/f'{case}_{i:03d}.npz';b=a.with_suffix('.json')
                if a.exists() and b.exists():
                    hdr=get(b);assert hdr['sha']==sha(a) and hdr['book']==key and hdr['id']==h['id']
                    continue
                log.active=a.stem;start=perf_counter()
                y=trial_bite(u,h,int(v.order[i]))
                meta=dict(id=h['id'],book=key,case=case,runtime=perf_counter()-start,n=BLOCKS*EXT*20,
                    opportunities=BLOCKS*EXT*20*24)
                checkpointer(a,meta,dict(values=y))
                if i%12==0 or i+1==len(v):
                    print(case,i+1,len(v),round(meta['runtime'],2),round(perf_counter()-t0,2),flush=True)
                    if log.records:dump(BP2/('device_'+log.stamp.replace(':','-')+'.csv'),log.records)
            del u
    put(BP2/('run_'+log.stamp.replace(':','-')+'.json'),dict(model=model(),meter=log.stats()))
def summarise():
    v,book=recon()
    digest=sha(BP2/'design.json')
    form=get(BP2/'design.json')
    nstat=len(CASES)*4*len(v)*5
    critical=t.isf(.025/nstat,BLOCKS-1)
    records=[];meta=[]
    for case in CASES:
        for i,h in enumerate(book['configurations']):
            p=BP2/f'{case}_{i:03d}.npz'
            hdr=get(p.with_suffix('.json'))
            assert h['id']==hdr['id'] and digest==hdr['book'] and sha(p)==hdr['sha']
            with np.load(p) as z:ys=z['values']
            meta.append(hdr)
            for j,mode in enumerate(form['bands']):
                a=ys[:,j]
                key=int(v.order[i])
                f=a[:,:,STATS.index('fitness')]
                b=ys[:,0,:,STATS.index('fitness')]
                vals=dict(base=f[:,0],final=f[:,4],net=f[:,4]-f[:,0],change=f[:,4]-f[:,0]-b[:,4]+b[:,0],
                          g0=f[:,0]-b[:,0],g1=f[:,4]-b[:,4])
                for k,term in enumerate(np.diff(PATH[key])):
                    vals['move'+str(k+1)]=f[:,k+1]-f[:,k]
                for c in ['held','intercept','kg','kill','injury','work','arm_N','jaw_N','teeth' if 'teeth' in STATS else 'dental']:
                    vals[c+'_base']=a[:,0,STATS.index(c)]
                    vals[c+'_last']=a[:,4,STATS.index(c)]
                result=dict(id=h['id'],family=h['family'],case=case,order=key,mode=mode,selection=v.chosen[i])
                for q,amt in vals.items():
                    result[q]=amt.mean();result['se_'+q]=amt.std(ddof=1)/np.sqrt(len(amt))
                    if q=='net' or q.startswith('move'):
                        result[q+'_lower']=result[q]-critical*result['se_'+q]
                        result[q+'_upper']=result[q]+critical*result['se_'+q]
                result['minimum']=min(result['move'+str(w+1)+'_lower'] for w in range(4))
                records.append(result)
    metrics=dict(n=sum(w['n'] for w in meta),opportunities=sum(w['opportunities'] for w in meta),
         time=sum(w['runtime'] for w in meta),tests=nstat,critical=critical)
    put(BP2/'size.json',metrics)
    d=pd.DataFrame(records);d.to_csv(BP2/'selected.csv',index=False)
    y=d.groupby(['id','family','mode'],as_index=False).agg(moves=('minimum','min'),low=('net_lower','min'),
           largest=('net','max'),net=('net','mean'),upper=('net_upper','max'),held=('held_last','mean'))
    y.to_csv(BP2/'across.csv',index=False)
    print(metrics)
    print(y.groupby(['mode','family']).agg(count=('id','size'),gain=('low',lambda x:sum(x>0)),stepwise=('moves',lambda x:sum(x>0))).to_string())
    print(d.query("case=='trunk' & id in (0,272,1825)")[['id','mode','net','net_lower','net_upper','minimum','held_last']].round(5).to_string(index=False))
if __name__=='__main__':run2();summarise()
