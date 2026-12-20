"""CU. Substitution of pre-averaged penetration in three separate downstream channels."""
from grain_panel import *
CU=WIDE/'response'
CU_NAMES=['reached','paired','killed','held','single_p','paired_p','averaged_p','conditional_p',
'gap','abs_gap','concave','convex','concavity_error','convexity_error',
'harm_gap','arm_gap','yield_gap','offer_gap','offered',
'base_harm_error','yield_error','order_error','positive','negative',
'via_capture','via_cap','via_covariance','bracket_error','meal_1','meal_2','meal_avg','meal_mix']
assert len(CU_NAMES)==32
ERR=[12,13,19,20,21,27]
def source_u(trace):
    text=source_h()
    def swap(k,v):
        nonlocal text
        assert text.count(k)==1,(k,text.count(k))
        text=text.replace(k,v)
    assert all(text.count('C_'+v)==1 for v in ['MOUTH','SMOOTH'])
    def part(name):return (ROOT/'src'/name).read_text('utf-8')+'\n'
    decl='#define CU_DETAIL %d\n#define CU_COUNT %d\n'%(int(trace),len(CU_NAMES))
    swap('INLINE int true_site(',part('discrete_tasks.h')+part('response.h')+'INLINE int true_site(')
    swap('if(p[C_BRIDGE]==3.)u+=','if(word&1u)u+=')
    swap('U selector=(p[C_BRIDGE]==1.?0u:blocks(s,106+8*t).a);',
         'Words signal=blocks(s,106+8*t); U selector=signal.a&0xfffffffeu;')
    cut=text.index(' R exert=clip(load/high(',text.index(' Words fight=blocks('))
    stop=text.index(' return w;\n}',cut)
    text=text[:cut]+part('mixture_act.h')+text[stop:]
    if trace:
        swap('} Trial;',' R cu[CU_COUNT];\n} Trial;')
        swap('} Record;',' R cu[CU_COUNT];\n} Record;')
        swap('d->seen++;','if(z.stage>=3){for(int j=0;j<CU_COUNT;++j)d->cu[j]+=z.cu[j];}\n d->seen++;')
    swap('R *report,int gen,int patches){','R *report,int gen,R *diagnostics,int patches){')
    if trace:swap('y[35]=v[j].gene[25];','''y[35]=v[j].gene[25];
       R *slotReport=diagnostics+((long long)z*PRED+slot+j)*CU_COUNT;
       for(int k0=0;k0<CU_COUNT;++k0)slotReport[k0]+=v[j].acc.cu[k0];''')
    return decl+text
@lru_cache(maxsize=4)
def compiled_u(device,trace):
    txt=source_u(trace)
    names=KERNELS+['ranked_pairs','reaction_check']
    if device:return dict(zip(names,gpu(txt,names)))
    lib=cpu(txt,True)
    v={k:getattr(lib,k) for k in names}
    for f in v.values():f.restype=None
    return v
class Response(Population):
    def __init__(self,device=True,trace=True):
        self.trace=trace
        self.cells=tuple(KEYS);self.turns=24;self.cap=64;self.case='trunk';self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells)
        self.kernels=compiled_u(device,trace)
        self.geo=shape_files(self.case,device,False);self.sync()
    def allocate(self,worlds,clock=1):
        worlds=[replace(u,prey=self.mode['prey'],competitor=self.mode['competitor']) for u in worlds]
        super().allocate(worlds,clock)
        assert not (self.params[:,31]!=self.mode['code']).any()
        self.details=self.xp.zeros((self.w,self.d,2,self.cap,len(CU_NAMES)) if self.trace else (1,),np.float64)
        return self
    def call(self,key,size,*data,**kw):
        if key=='encounter':data=data+(self.details,)
        return super().call(key,size,*data,**kw)
def test_plan(k,code,block=62,n=4096,controls=None,guild='HR',prefix='core',trace=None,width=256):
    if trace is None:trace=(code in [0,7] and block==62)
    assert k in range(9) and code in range(11)
    key=prefix+('_%d_%02d'%(k,code))
    g=GUILD[guild]
    p=proposal('event',k,block,n,width,dict(mouth=float(code))|(controls or {}))
    return p|dict(key=key,grain='CU',code=code,prey=g[0],competitor=g[1],trace=trace,
           fields=CU_NAMES if trace else [],source=hashlib.sha256(source_u(trace).encode()).hexdigest())
def diagnostic(m):
    assert (m[:,:,ERR]==0.).all(),m[:,:,ERR].sum((0,1))
    assert m.shape[1:]==(2,len(CU_NAMES))
    count=m[:,:,0]
    assert np.all(m[:,:,1:4]<=count[:,:,None])
    net=m[:,:,24]+m[:,:,25]+m[:,:,26]
    delta=np.abs(net-m[:,:,17])/np.maximum(1.,m[:,:,18])
    assert delta.max()<1.e-10
    assert (m[:,:,25]>=-1.e-8).all() and (m[:,:,26]<=1.e-8).all()
    np.testing.assert_allclose(m[:,:,6]-m[:,:,7],m[:,:,8],rtol=5.e-12,atol=2.e-8)
    assert np.all(m[:,:,22]+m[:,:,23]<=count)
    return float(delta.max())
def trial(s,p,off,n):
    a,b=one_tape(s,p,off,n)
    if s.trace:
        y=s.host(s.details).sum((1,3))
        b['decomposition_error']=diagnostic(y)
        a['diagnostics']=y
    return a,b
def rank_check():
    # Complete small grid plus boundaries of the production grid.
    N=1<<23;proof=[]
    for W in (3,8,11):
        j,v=np.repeat(np.arange(8),W),np.tile(np.arange(W),8)
        for k,a,b in product(range(9),range(W+1),range(W+1)):
            dual=j<k;win=np.where(dual,v<b,v<a)
            high=np.where(dual,b,a)
            rank=np.where(win,0,k*b+(8-k)*a)+np.where(dual,0,k*np.where(win,b,W-b))+np.where(dual,j,j-k)*np.where(win,high,W-high)+np.where(win,v,v-high)
            assert np.array_equal(np.sort(rank),np.arange(W*8))
            cut=k*b+(8-k)*a
            assert np.array_equal(rank<cut,win)
            assert np.array_equal(np.where(win,rank<k*b,rank<cut+k*(W-b)),dual)
        proof.append(dict(W=W,ranks=8*W,sets=9*(W+1)**2))
    rng=np.random.Generator(np.random.Philox(1746434519))
    x=rng.integers(0,[9,N+1,N+1,8,N],size=(2**18,5))
    edges=[]
    for k,a,b,j in product(range(9),(0,1,N//2,N-1,N),(0,1,N//2,N-1,N),range(8)):
        for v in set([0,N-1,max(0,min(N-1,a-1)),min(a,N-1),max(0,min(N-1,b-1)),min(b,N-1)]):
            edges.append([k,a,b,j,v])
    x=np.vstack([x,sorted(edges)]).astype('u4')
    k,a,b,j,v=x.astype('i8').T
    dual=j<k;win=np.where(dual,v<b,v<a)
    native=2*win+dual
    cut=k*b+(8-k)*a
    mixed=8*v+j
    flags=2*(mixed<cut)+np.where(mixed<cut,mixed<k*b,mixed<cut+k*(N-b))
    xr=rng.random((2**17,16))
    xr[:,:7]=xr[:,:7]*[21000,1.35,1.65,1.47,2.45,16230,.99]+[260,.58,.55,.45,.24,33,.01]
    xr[:,7]=np.exp(xr[:,7]*9.7+1.5);xr[:,8]=.45+1.6*xr[:,8]
    xr[:,12]=np.exp(xr[:,12]*7.+3.)
    xr[:,13]=np.maximum(0,xr[:,13]-.5)*8000
    xr[:,14]*=2.;xr[:,15]=.035+.145*xr[:,15]
    q=analytic(xr)
    errors=[]
    for device in [False,True]:
        s=Response(device,True)
        result=s.xp.empty((len(x),4),'u4')
        s.call('ranked_pairs',len(x),s.xp.asarray(x),result)
        u=s.host(result).astype('i8')
        np.testing.assert_array_equal(u[:,1:],np.stack((native,flags,v),axis=1))
        # Reverse the permutation independently from the output block and the success type.
        z=u[:,0];first=np.where(win,0,cut)
        base=first+np.where(dual,0,np.where(win,k*b,k*(N-b)))
        stride=np.where(dual,np.where(win,b,N-b),np.where(win,a,N-a))
        assert np.all(stride>0)
        np.testing.assert_array_equal((z-base)//stride+np.where(dual,0,k),j)
        np.testing.assert_array_equal((z-base)%stride+np.where(win,0,np.where(dual,b,a)),v)
        r=s.xp.empty((len(xr),5))
        s.call('reaction_check',len(xr),s.xp.asarray(xr),r)
        dx=abs(s.host(r)-q)/np.maximum(1.,abs(q))
        assert dx.max()<1.e-11,dx.max(0)
        errors.append(dict(device=device,cells=len(x),reaction=len(xr),error=dx.max(0).tolist()))
        print('response',errors[-1],flush=True)
    return dict(small=proof,full=errors)
def analytic(x):
    m,L,arc,bone,neck,mass,defense,force,pull,pen,fracture,score,load,hand,risk,meal=x.T
    f=(force+hand)/load
    p=1./(1+np.exp(-.34+.76*np.maximum(0.,neck-1.)+.24*defense)*f**-1.85*pull**-.56)
    e=np.minimum(1.,load/np.maximum(10.,force))
    h=e**2*L**2*(1+defense)*(mass/m)/bone
    hand_cost=(hand>0.)*risk*(.004+.014*h+.006*arc**2)*(.4+.6*score)
    cost=hand_cost+.014*np.maximum(0.,.55-np.log(f))**2+.008*defense*(mass/m)**.5+.002*np.maximum(0,bone-1.)
    g=np.minimum(mass*np.minimum(.62,.30+.115*pen+.105*fracture+.065*np.minimum(1.4,pull)),meal*an.M0*(m/an.M0)**.75)
    return np.column_stack([p,cost,hand_cost,g,force])


def validate():
    q=rank_check()
    h=Population(True);one=Response(True);bare=Response(True,False);ref=Response(False)
    out=[];started=perf_counter()
    for k in [4,0,8,1,3,5,7,2,6]:
        source={}
        for grain in ['event','mean']:
            source[grain],_=one_tape(h,proposal(grain,k,64),0,5)
        for code in (range(11) if k in [4,0,8] else [0,7,8,9,10]):
            p=test_plan(k,code,64,5,trace=True)
            a,b=trial(one,p,0,5)
            e,f=trial(ref,p,0,5)
            assert b['total']==f['total']
            err=compare(a,e)
            de=a.pop('diagnostics')
            v,m=trial(bare,p,0,5)
            assert not compare(a,v)
            # Both implementations use a discrete pass criterion, including exact threshold ties.
            if k in [0,8] or code in [0,7,10]:
                origin=source['mean' if code==7 else 'event']
                assert not compare(a,origin)
            if code==0:record=de
            if code==10:np.testing.assert_array_equal(record,de)
            out.append(dict(k=k,code=code,worlds=5,error=err,contacts=int(de[:,:,0].sum()),adults=sum(b['total'])))
        print('CU',k,max(v['error'] for v in out),sum(v['contacts'] for v in out),round(perf_counter()-started,1),flush=True)
    q.update(checks=out,signatures=[hashlib.sha256(source_u(d).encode()).hexdigest() for d in [False,True]])
    CU.mkdir(exist_ok=True,parents=True)
    put(CU/'checks.json',q)
if __name__=='__main__':validate()
