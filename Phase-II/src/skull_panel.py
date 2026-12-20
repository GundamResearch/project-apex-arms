"""CS3. Persistent experiment driver with restart checks at the substitution level."""
from skull_trial import *
from concurrent.futures import ThreadPoolExecutor
from exchange_panel import restore
FINAL_FIELDS=['mass_kg','head_kg','neck_kg','arms_kg','pectorals_kg','muscle_kg','head_fraction','arm_fraction',
            'bone_kg','absolute_arm_factor','absolute_head_factor','bite_N','double_growth','tissue_close']
class Detail(Skull):
    def track(self,p):
        self.traced=[];self.last=None;self.mode=p
    def collect_final(self):
        a=self.host(self.pool[:,:self.cap])
        keep=np.arange(self.cap)<self.host(self.pop[:,:,0]).reshape(-1,1)
        k=np.nonzero(keep)[0]//self.d
        y=a[keep];r=an.allocate(y[:,:25])
        H,N,T,W,U,L1,L2,L3=(r['mult']*an.GM*r['r'][:,None]).T
        M=r['r']*an.M0
        pc=r['pc']*r['r']
        h=y[:,1];m=self.mode
        b=np.exp(h)
        if m['law']=='mixed':u=hs.affine(b,.5,*hs.ingredients())
        elif m['law']=='affine':u=hs.affine(b,0.,*hs.ingredients())
        else:u=b**{'blind':0,'square':2,'linear':1,'cube':3}[m['law']]
        cols=np.column_stack([M,H,N,U,pc,r['muscle'],H/M,U/M,r['mineral'],r['s']*np.exp(y[:,3]),r['s']*b,
              an.F0*r['s']**2*u*m['treatments']['niche'],(y[:,3]>.09531017980432493)&(y[:,4]>.09531017980432493),
              np.abs((H+N+T+W+U+L1+L2+L3)/M-1.)])
        assert cols.shape[1]==len(FINAL_FIELDS)
        if len(cols):assert cols[:,-1].max()<1.e-13
        self.last=np.column_stack([np.bincount(k,weights=v,minlength=self.w) for v in cols.T])
    def run(self,*a,**kw):
        if len(self.traced)==1:
            assert self.index==132 and self.last is None
            assert not kw.get('visit') is None
            prior=kw['visit']
            def observe(sim):
                prior(sim)
                if sim.index==263:sim.collect_final()
            kw['visit']=observe
        z=super().run(*a,**kw)
        if len(self.traced)<2:self.traced.append(z['snapshot'].sum(2).transpose(1,0,2))
        return z
def history(s,p,off,n):
    s.track(p)
    d,u,v=begin(s,p,off,n)
    d.update(natural=np.concatenate(s.traced,axis=1),allocation=s.last)
    assert s.last is not None
    np.testing.assert_allclose(d['natural'][:,:,PICK],d['traits'],atol=1.e-8,rtol=1.e-13)
    np.testing.assert_allclose(d['natural'][:,-1,FIELDS['focal.kg_body']],s.last[:,0],atol=1.e-7,rtol=1.e-13)
    return d,u,v

def main_design():
    for site in SITE:
        for law in LAW:
            yield law+'_'+site,arrange(law,site)
def stress_design():
    yield 'fixed',arrange('square','median',9,256,dict(mut=0.,spread=0.),width=256)
    yield 'load_original',arrange('square','median',10,1024)
    for law in ['linear','cube','blind']:
        for suffix,shift in [('both',dict(action=0.,gait=0.)),('work',dict(action=0.)),('risk',dict(gait=0.))]:
            yield 'load_'+law+'_'+suffix,arrange(law,'median',10,1024,shift)
    for law,site in [('mixed','paired'),('square','single')]:
        for key,g in [('base',1.),('min',33123/an.F0),('initial',44940/an.F0),('max',53735/an.F0)]:
            yield 'force_'+law+'_'+key,arrange(law,site,11,1024,dict(niche=float(g)))
    for key,ctrl in [('base',{}),('smooth',dict(account=2.)),('noarm',dict(contact=0.)),('nolearn',dict(learning=0.)),('free',dict(mindcost=0.))]:
        yield 'strategy_'+key,arrange('mixed','paired',12,1024,ctrl)
def plans(which):
    if which=='core':return list(main_design())
    if which=='pressure':return list(stress_design())
    raise ValueError(which)
def slot(path,offset,mask):
    return path/('k%04d_%02d.npz'%(offset,mask))
def run(which):
    assert get(WIDE/'force_check.json')['sha']==hashlib.sha256(source_h().encode()).hexdigest()
    assert len(get(WIDE/'replay.json')['checks'])==7
    folder=WIDE/which
    t=perf_counter();s=None;outputs=0
    with Meter(1.) as met, ThreadPoolExecutor(1) as pool:
        stamp=met.stamp.replace(':','-')
        for key,p in plans(which):
            p=p|dict(log_fields=ALL,derived=FINAL_FIELDS)
            name=folder/key;name.mkdir(exist_ok=True,parents=True)
            path=name/'plan.json'
            if path.exists():assert get(path)==p
            else:put(path,p)
            pin=sha(path);start=len(met.records);ts=perf_counter()
            n=p['width'];count=0;full=p['trials']//n*len(p['masks'])
            assert p['trials']%n==0
            kept=0;todo=None;begins=0;fresh=0
            for off in range(0,p['trials'],n):
                a=slot(name,off,-1)
                test=restore(a,pin,off,-1)
                if test:kept+=test['eligible']
                d=None
                for mask in p['masks']:
                    f=slot(name,off,mask)
                    count+=1
                    if restore(f,pin,off,mask):
                        assert test
                        continue
                    if s is None:s=Detail()
                    if d is None:
                        begins+=1
                        met.active=key+'_origin'
                        d,u,v=history(s,p,off,n)
                        if test:
                            with np.load(a,allow_pickle=False) as z:
                                for k in d:np.testing.assert_array_equal(z[k],d[k])
                            for k in ['source','residents','naive','stock']:assert test[k]==u[k]
                        else:
                            checkpointer(a,u|dict(design=pin,first=off,cell=-1),d);kept+=u['eligible']
                        print('start',key,off,kept,round(u['wall'],2),round(perf_counter()-t,1),flush=True)
                    met.active=key+'_'+str(mask)
                    b,m=apply(s,p,off,n,d,v,mask)
                    if todo:todo.result()
                    todo=pool.submit(checkpointer,f,m|dict(design=pin,first=off,cell=mask),b)
                    outputs+=1;fresh+=1
                    if count%4==0 or count==1:
                        print('CS3',which,key,count,full,kept,round(m['wall'],2),round(perf_counter()-ts,1),round(perf_counter()-t,1),flush=True)
                if todo:todo.result();todo=None
                if d is not None:
                    del d,v
                    if met.records:dump(name/('trace_'+stamp+'.csv'),met.records[start:])
            if fresh:
                put(name/('device_'+stamp+'.json'),dict(device=model(),origin=begins,interventions=fresh,seconds=perf_counter()-ts))
            print('checked',key,kept,fresh,round(perf_counter()-t,2),flush=True)
    put(folder/('device_'+stamp+'.json'),dict(records=outputs,device=model(),meter=met.stats()))
if __name__=='__main__':
    for k in sys.argv[1:] or ['core','pressure']:run(k)