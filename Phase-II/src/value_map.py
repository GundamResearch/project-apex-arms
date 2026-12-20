"""CB. All 14-block mixtures, one generation. Only original occupied patch contributes focal votes."""
from portable import *
from portable_score import readfile
from windows_apex import exprcode
import sys
CB=HOME/'combinations'
LAYERS=['whole','off','never']
CB_JOBS=dict(exchange=(86,1024,{}),gentle=(87,256,dict(account=2.)),erratic=(88,256,dict(regime='wind')))
GENE_BITS=np.array([next(1<<i for i,v in enumerate(PARTS.values()) if j in v) for j in range(26)],'i4')
def prepare_key(s,code,off,n=N):
    if code in CB_JOBS:SESSIONS[code]=CB_JOBS[code]
    if code=='audit':SESSIONS[code]=(81,256,{})
    field,z,m=prepare_sample(s,code,off,n)
    key=init(s,params(code,'whole'),off,n)
    s.pop[:,:,1:]=field[0];s.pool[:,s.cap:]=field[1]
    s.pop[:,0,0]=s.xp.asarray(z['used'],'u4')*6
    assert s.host(s.pop[:,1:,0]).sum()==0
    p=lambda x:np.ascontiguousarray(s.host(x))
    other=z['stock'][np.arange(n)^1]
    data=dict(seed=p(s.seeds),env=p(s.env[0].reshape(n,s.d,-1)[:,0]),params=p(s.params),
           resident=p(s.pool[::s.d,64:]),initial=p(s.pop[:,0]),route=p(s.road[0].reshape(n,s.d,s.d)[:,0]),
           stock=z['stock'],external=other,naive=z['naive'],valid=z['used'])
    return data,m|dict(seed=key),z
def make(data,mask):
    if mask<0:return data['stock']
    return np.where((GENE_BITS & mask)!=0,data['external'],data['naive'])
def ref_one(s,data,mask,mode):
    s.pool[::s.d,:6]=s.xp.asarray(make(data,mask))
    s.params[s.w:,PARAM.index('learning')]=float(mode!='off')
    s.span=period(mode)
    s.feed()
    votes=s.host(s.fert).reshape(s.w,s.d,4)[:,:,0]
    assert (votes[:,1:]==0).all()
    records=s.host(s.report[::s.d,:6]);records[~data['valid']]=0.
    return votes[:,0].copy(),records,expected_first(s)[:,0]
def to_recruits(votes,roads):
    # All focal mass comes from the first patch. All eight destinations remain active.
    m=votes[...,None].astype('f8')*roads
    p=1.-np.exp(-m/(64*16384.))
    r=np.ceil(p*8388608.-.5).astype('i8')
    gap=float(np.min(abs((p*8388608.-.5)-np.rint(p*8388608.-.5))))
    assert gap>0.
    v=r.sum(-1)
    assert v.max()<=2**26
    return v.astype('i4'),gap
class Stage(Simulator):
    def __init__(self,data,width=4,device=True):
        self.device=device;self.vector=True;self.dt=np.float64;self.cap=c=64;self.turns=24;self.d=1
        self.single=False;self.index=0;self.clock=1;self.cells=KEYS[:1]
        self.width=width;self.n=n=len(data['valid'])
        self.z=self.w=z=width*n
        self.kernels=exprcode(24,c,1,device,True)
        self.geo=shape_files('trunk',device,False)
        self.xp=xp=cp if device else np
        def rep(x):return xp.asarray(np.tile(x,(width,)+(1,)*(x.ndim-1)),order='C')
        self.env=rep(data['env'])[None]
        self.seeds=rep(data['seed']);self.pop=rep(data['initial'])
        p=data['params']
        self.params=xp.concatenate([rep(p[:n]),rep(p[n:])])
        self.pool=xp.zeros((z,c*6,26),'f8');self.pool[:,c:]=rep(data['resident'])
        self.slots=self.pool[:,:6].reshape(width,n,6,26)
        self.old=xp.asarray(data['naive']);self.foreign=xp.asarray(data['external'])
        self.home=xp.asarray(data['stock'])
        self.bits=xp.asarray(GENE_BITS);self.use=xp.asarray(data['valid'])
        self.hits=xp.zeros((z,4*c),'u4')
        self.victim=xp.empty((z,24,c*2),'i4')
        self.claim=xp.empty((z,24,c*2),'f8')
        self.report=xp.zeros((z,c*2,len(OBS)),'f8')
        self.forage=xp.zeros((z,c*4,len(FORAGE)),'f8')
        self.bill=xp.zeros((z,len(ENV)),'f8')
        self.weight=xp.zeros((z,6*c),'u4');self.cdf=xp.zeros_like(self.weight)
        self.fert=xp.zeros((z,4),'u4')
        self.sync()
    def score(self,ids,policy,records=False,qc=False):
        xp=self.xp
        assert len(ids)==self.width
        masks=xp.asarray(ids,dtype='i4')
        use=(masks[:,None]&self.bits[None,:])!=0
        self.slots[:]=xp.where(use[:,None,None,:],self.foreign,self.old)
        if ids[0]<0:
            assert all(k<0 for k in ids)
            self.slots[:]=self.home
        self.params[self.z:,PARAM.index('learning')]=float(policy!='off')
        if policy=='never':
            self.slots[:,:,:,19:21]=0.
            self.slots[:,:,:,24]=0.
        card=xp.empty((self.z,len(QCOLS)),dtype='f8') if qc else None
        self.feed(card)
        votes=self.fert[:,0].reshape(self.width,self.n)
        if not records:return votes
        x=self.report[:,:6].reshape(self.width,self.n,6,len(OBS))
        t=xp.where(self.use[None,:,None,None],x,0.)
        return self.host(votes),self.host(t),self.host(card) if qc else None
def compact_inputs(data):
    # Only occupied resident slots are meaningful. Zero all unused bytes before hashing/saving.
    arr=data['resident'].copy()
    at=0
    for k,x in enumerate((64,128,128)):
        q=arr[:,at:at+x];q[np.arange(x)>=data['initial'][:,k+1,None]]=0.
        at+=x
    assert np.isfinite(arr).all()
    assert np.isfinite(data['params']).all()
    return data|dict(resident=arr)
def smoke():
    CB.mkdir(parents=True,exist_ok=True)
    s=Expression();data,m,z=prepare_key(s,'audit',0,N)
    assert digest(data['stock'])==get(file('precision',0).with_suffix('.json'))['initial']
    data=compact_inputs(data)
    masks=[0,FULL,37,5017,8973,1,105,9166]
    a=Stage(data,len(masks));b=Stage(data,1,False)
    details=[]
    for policy in LAYERS:
        q,r,check=a.score(masks,policy,True,True)
        for i,mask in enumerate(masks):
            v,rec,expected=ref_one(s,data,mask,policy)
            assert np.array_equal(v,q[i])
            eq,gap=to_recruits(q[i],data['route'])
            np.testing.assert_array_equal(eq/131072.,expected)
            np.testing.assert_allclose(rec,r[i],atol=1.e-10,rtol=1.e-10)
            if policy!='off' and i<=1:
                j=1-i+1+(3 if policy=='never' else 0)
                with np.load(file('precision',0,j)) as z:
                    np.testing.assert_array_equal(v/16384.,z['votes'])
                    np.testing.assert_array_equal(expected,z['initial'])
            w,u,h=b.score([mask],policy,True,True)
            np.testing.assert_array_equal(w[0],v)
            np.testing.assert_allclose(rec,u[0],atol=1.e-9,rtol=1.e-10)
            err=float((abs(rec-u[0])/np.maximum(abs(rec),1.)).max())
            details.append(dict(policy=policy,mask=mask,check=float(abs(check[:,7:12]).max()),gap=gap,err=err))
            print(policy,mask,int(v.sum()),err,flush=True)
    s.sync()
    t=perf_counter()
    for j in range(64):
        w=a.score(np.arange(8)+8*j,'whole')
    s.sync()
    put(CB/'smoke.json',dict(n=N,arms=len(details),cells=N*len(details),details=details,
          timing=dict(examples=64*8*N,seconds=perf_counter()-t)))
if __name__=='__main__':smoke()
