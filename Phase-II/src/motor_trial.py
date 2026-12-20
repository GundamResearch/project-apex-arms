"""CA3b. Backend agreement, zero-tilt replay and ledger controls before evolution."""
from motor_world import *
from time import perf_counter

def compare(x,y,identity=False):
    assert set(x)==set(y)
    worst=0.;terms=0
    for k in x:
        a,b=x[k],y[k]
        if k in ['history','claims','epochs'] and identity:
            # Reuse the old willingness field as a measure of signed axis tilt.
            # In the BX automatic treatment the sum of that field counts active units.
            a=a.copy();a[...,16]=0.
        if k in ['terminal','first'] or identity:np.testing.assert_array_equal(a,b)
        if np.issubdtype(a.dtype,np.floating):
            err=np.max(abs(a-b)/np.maximum(1.,abs(a)))
            worst=max(worst,err)
            assert np.allclose(a,b,atol=1.e-9,rtol=1.e-10),(k,err)
        else:np.testing.assert_array_equal(a,b)
        terms+=a.size
    return worst,terms
def main():
    t=perf_counter();r=[]
    gas=Motor(True);host=Motor(False);old=Handler(True)
    n=10;stop=14
    tests=[setting0(1.5,'full','identity',130,sd_axis=0.,load_code=-1),
           setting0(1.5,'full','both',131,rival_axis=1.,load_code=-1),
           setting0(1.5,'allocation','direction',132,sd=0.,norm=1.,steer=12.),
           setting0(1.75,'full','stress',133,sd=6.,sd_axis=2.,steer=-8.,norm=1.,load_code=-3,shape=-1,threat=-1.),
           setting0(1.,'arm','no_threat',134,threat=0.,steer=20.,norm=1.,shape=-1)]
    # Shorten the validation horizon only. Every reported study uses all 264 updates.
    def run(s,h,p,reference=False):
        if not reference:s.current=h
        setup(s,h,n,0,p)
        y=s.run([0,5,stop-1],finish=stop,keep=True)
        q=s.host(s.receipts[:stop]);w=reconcile(s,y,q)
        v=dict(terminal=y['terminal'],population=y['qc'][...,:4],genes=y['genes'],snapshot=y['snapshot'],history=q)
        # Genome storage beyond each census is inactive and must not be compared.
        for k,j in enumerate([0,64,128,256]):
            sl=slice(j,j+64*(1+(k>1)))
            v['genes'][:,:,sl][np.arange(sl.stop-j)>=v['terminal'][:,:,k,None]]=0.
        return v,w
    for h in tests:
        base=None
        for p in ['blocked','enabled']:
            target,w=run(gas,h,p);ref,w0=run(host,h,p)
            worst,terms=compare(ref,target)
            if p=='blocked':base=target
            if h['name']=='identity':
                v,q=run(old,h,p,True)
                compare(v,target,True)
            if h['threat']==0.:
                compare(base,target)
            print(h['name'],p,worst,terms,int(target['history'][:,:,0,8].sum()),flush=True)
            r.append(dict(recipe=h,policy=p,error=worst,terms=terms,used=int(target['history'][:,:,0,8].sum()),
                       closure=max(w,w0)))
    put(CA/'pilot.json',dict(rows=r,n=n,steps=stop,seconds=perf_counter()-t))
if __name__=='__main__':main()
