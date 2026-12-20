"""CB4. Post-introduction price perturbation, matched throughout all 264 updates."""
from portable import *
from value_map import to_recruits
from delay_curve import count
from portable_score import readfile
from concurrent.futures import ThreadPoolExecutor
import sys
LONG=HOME/'repriced'
LABEL='repriced'
PARAMETERS=(89,4096,{})
SESSIONS[LABEL]=PARAMETERS
SCALE=[0.,.25,.5,1.,1.75,2.]
MORPH={'home':-1,'naive':0,'foreign':FULL}
DELAY=PARAM.index('neuraldelay')
def treatments():
    for name,mask in MORPH.items():
        for policy,b in [('never',1.),('off',1.)]+[('whole',i) for i in SCALE]:
            yield dict(origin=name,mask=mask,policy=policy,price=b)
def design_long():
    block,n,v=PARAMETERS
    return dict(pairs=n,block=block,pre=132,post=264,width=N,cells=list(treatments()),seats=6,
        genes=AG,ticks=PROBE,report=REPORT,sample=SAMPLE_KEY,regions=list(KEYS),source={k:sha(ROOT/'src'/k)
             for k in ['delay_long.py','portable.py','windows_apex.py','animal.h','behaviour.h','arena.h','ledger.h','bounded.py']})
def path_long(off,j=None):
    return LONG/(f'w{off:05d}_'+('pre' if j is None else f'{j:02d}')+'.npz')
class Priced(Expression):
    price=None
    def feed(self,log=None):
        if self.index==0:
            price=self.host(self.params[:,DELAY]).copy()
            np.testing.assert_array_equal(price,np.full(2*self.w,price[0]))
            assert price[0]>0.
            self.reference=float(price[0])
            if self.price is not None:self.params[self.w:,DELAY]*=self.price
        super().feed(log)
        if self.index==0 and self.price is not None:
            self.audit=self.host(self.report[::self.d,:6]).copy()
            self.route=self.host(self.road[0].reshape(self.w,self.d,self.d)[:,0]).copy()
    def check(self):
        p=self.host(self.params[:,DELAY])
        np.testing.assert_array_equal(p[:self.w],np.full(self.w,self.reference))
        np.testing.assert_array_equal(p[self.w:],np.full(self.w,self.reference*(1. if self.price is None else self.price)))
def sample(s,off,n):
    s.price=None
    fld,src,meta=prepare_sample(s,LABEL,off,n)
    s.check()
    return fld,src|dict(reference=np.full(n,s.reference)),meta
def world(s,off,cell,fld,src):
    s.price=cell['price'];n=len(src['used'])
    res,meta=transplant(s,LABEL,cell,off,n,fld,src)
    s.check()
    assert np.all(s.reference==src['reference'])
    rows=s.audit
    rows[~src['used']]=0.
    a=rows[:,:,31];d=rows[:,:,32]
    raw=count(a,d,1.)
    np.testing.assert_array_equal(raw/16384.,res['votes'])
    q,g=to_recruits(raw,s.route)
    np.testing.assert_array_equal(q/131072.,res['initial'])
    # Need, risk, paid meat and shared meat are recorded per founder to test first-turn invariance.
    return res|dict(rates=a,logged=d,route=s.route,original=rows[:,:,[8,9,28,29,36,37]]),meta|dict(b=s.price,reference=s.reference)
def validate_group(results):
    worst=0.
    for name in MORPH:
        x=results[name,'whole',1.]
        ref=results[name,'never',1.]
        dev=x['logged']-ref['logged']
        assert dev.min()>=-1.e-14
        np.testing.assert_allclose(x['logged'],results[name,'off',1.]['logged'],atol=1.e-13,rtol=0.)
        for b in SCALE:
            y=results[name,'whole',b]
            np.testing.assert_array_equal(y['original'],x['original'])
            np.testing.assert_array_equal(y['route'],x['route'])
            a=x['rates']*np.exp((1.-b)*dev)
            delta=float(max(abs(y['rates']-a).max(),abs(y['logged']-ref['logged']-b*dev).max()))
            assert delta<1.e-12
            worst=max(worst,delta)
            u=count(x['rates'],dev,b)
            np.testing.assert_array_equal(u/16384.,y['votes'])
            v,_=to_recruits(u,x['route'])
            np.testing.assert_array_equal(v/131072.,y['initial'])
    return worst
def trial(device=False,n=4):
    s=Priced(device=device);f,v,m=sample(s,72000,n)
    observed={};sec=perf_counter()
    for cell in treatments():
        y,q=world(s,72000,cell,f,v)
        k=cell['origin'],cell['policy'],cell['price']
        observed[k]=y
        if cell['policy']=='never':
            y0,_=world(s,72000,cell|dict(price=0.),f,v)
            for name in y:np.testing.assert_array_equal(y[name],y0[name])
    err=validate_group(observed)
    print('check',device,n,v['used'].sum(),err,perf_counter()-sec,flush=True)
    return observed
def run():
    LONG.mkdir(exist_ok=True,parents=True)
    plan=design_long();p=LONG/'design.json'
    if p.exists():assert get(p)==plan
    else:put(p,plan)
    sig=sha(p);fresh=0;s=None;task=None;started=perf_counter();total=plan['pairs']*2*len(plan['cells']);done=0
    with Meter(1.) as log,ThreadPoolExecutor(1) as pool:
        for off in range(0,2*plan['pairs'],N):
            fld=None
            for j,cell in enumerate(plan['cells']):
                f=path_long(off,j);done+=N
                if f.exists() and f.with_suffix('.json').exists():
                    m=get(f.with_suffix('.json'))
                    assert m['sha']==sha(f) and m['design']==sig and m['cell']==j
                    continue
                if s is None:s=Priced()
                if fld is None:
                    log.active='prior'
                    fld,v,m=sample(s,off,N)
                    a=path_long(off)
                    if a.exists() and a.with_suffix('.json').exists():
                        prev=get(a.with_suffix('.json'))
                        assert prev['sha']==sha(a) and prev['design']==sig and all(prev[k]==m[k] for k in ('sites','initial','naive','key'))
                    else:checkpointer(a,m|dict(design=sig),v)
                log.active=f.stem
                y,u=world(s,off,cell,fld,v)
                if task:task.result()
                task=pool.submit(checkpointer,f,u|dict(design=sig,cell=j),y)
                fresh+=1
                if fresh==1 or done%(4*N)==0 or done==total:
                    if log.records:dump(LONG/('trace_'+log.stamp.replace(':','-')+'.csv'),log.records)
                    print(done,total,off,cell['origin'],cell['price'],round(u['seconds'],2),round(perf_counter()-started,2),flush=True)
            fld=None
        if task:task.result()
        if log.records:dump(LONG/('trace_'+log.stamp.replace(':','-')+'.csv'),log.records)
    if fresh:put(LONG/('device_'+log.stamp.replace(':','-')+'.json'),dict(fresh=fresh,seconds=perf_counter()-started,stats=log.stats(),model=model()))
if __name__=='__main__':
    if 'trial' in sys.argv:trial()
    else:run()
