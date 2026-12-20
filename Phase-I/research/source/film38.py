"""One recorded S15 load, exact peaks and a projected finite element film field."""
from model37 import *
WORK=Path(os.environ['APEX_CLIP'])
def prepare():
    WORK.mkdir(exist_ok=True,parents=True)
    record=json.loads((P/'source/evidence.json').read_text('utf8'))
    w=np.array(record['wrench'])
    traces={};max_delta=0
    for b in ('F27','X31'):
        a=fields(b,5,sub=4)[0]
        H=a[:,:,2:].reshape(-1,6,6)
        u=(H[:,:,:4]@w[:4])@Mises().T
        v=(H[:,:,4:]@w[4:])@Mises().T
        poly=np.column_stack([np.sum(u*u,1),2*np.sum(u*v,1),np.sum(v*v,1)])
        xy=a[:,:,:2].reshape(-1,2)
        packed=np.column_stack([xy,poly])
        (WORK/(b+'.bin')).write_bytes(packed.astype('<f4').tobytes())
        z,F=fmt29(b,5,'d')
        traces[b]=[]
        for i in range(121):
            # Deliberate sweep of an unmeasured multiplier. Hold all other actions fixed.
            scale=.5-.5*np.cos(np.pi*i/120)
            x=w.copy();x[4:]*=scale
            y=vm_from_stress(F@x);k=int(np.argmax(y))
            vis=np.sqrt(poly@np.array([1.,scale,scale**2]))
            direct=vm_from_stress(H@x)
            max_delta=max(max_delta,abs(vis-direct).max())
            traces[b].append(dict(scale=scale,peak=y[k],x=z.real[k],y=z.imag[k],display=vis.max()))
    assert max_delta<1.e-8
    data=csvin('35_cases.csv')
    series={b:sorted([dict(id=r['case'],change=float(r['change']))for r in data if r['study']=='33' and r['body']==r['source']==b],key=lambda q:q['id'])for b in ('X31','F27')}
    changes={b:float(np.median([r['change']for r in seq]))for b,seq in series.items()}
    detail=sorted([dict(id=q['case'],flag=q['transition'])for q in csvin('33_transition.csv')if q['body']=='X31'],key=lambda q:q['id'])
    assert len(detail)==64 and all(len(z)==64 for z in series.values())
    meta=dict(medians=changes,rows=series,trace=traces,detail=detail,max_delta=max_delta,load=record['time_s'],resolution=[21,512])
    (WORK/'motion.json').write_text(json.dumps(meta,separators=(',',':')),'utf8')
    csvout('38_frame.csv',[dict(body=b,index=i,**v)for b,tr in traces.items()for i,v in enumerate(tr)])
    print(changes,max_delta)
if __name__=='__main__':prepare()
