"""BP7. Lossless sparse replay of certificate requests within a generation.

Until all addressed keys exist, discard outputs and replay the same hunters.
The key includes the predator, place, update, trial and actual prey guild. The
prey individual in that guild was sampled by an immutable seat-indexed stream.
"""
from sweep_gate import *
def expand(t=24,c=64,d=8):
    code=checked(t,c,d)
    def sub(a,b):
        nonlocal code
        if code.count(a)!=1:raise ValueError((a,code.count(a)))
        code=code.replace(a,b)
    sub('U step; } Archive;','U step; U *work; int *status; R *queue; int capacity; } Archive;')
    sub('int bound,int step,int gen,int patches){','int bound,int step,U *work,int *status,R *queue,int capacity,int gen,int patches){')
    sub('z,slot+j,gen,(U)step};','z,slot+j,gen,(U)step,work,status,queue,capacity};')
    sub('level=test_open(gap,drop,X,H,radius,b.nl,b.rh,geo.ax,geo.az,ground,full,5);','''int address=(((arc.loc*2*CAP+arc.seat)*TURNS+t)*2+j);
            level=arc.status[address];
            if(level<0){
                U ptr=INCREASE(arc.work);
                if(ptr<(U)arc.capacity){
                   R *q=arc.queue+ptr*12;
                   q[0]=gap;q[1]=drop;q[2]=X;q[3]=H;q[4]=radius;q[5]=b.nl;q[6]=b.rh;
                   q[7]=geo.ax;q[8]=geo.az;q[9]=ground;q[10]=full;q[11]=address;
                }
                level=0;
            }''')
    code+='''
ENTRY void gate_batch(int *status,const R *queue,int n){
 LOOP(n){
   const R *q=queue+i*12;
   Guard g=articulation(q,(int)q[10],0.,5);
   status[(int)q[11]]=g.level;
 }
}
'''
    return code
@lru_cache(maxsize=8)
def sparsekern(t,c,d,device,vector,warp=0):
    txt=expand(t,c,d);names=KERNELS+['allele_probability','transmission','gate_batch']
    if warp:
        assert device
        from parallel_mouth import changer
        txt=changer(txt,warp)
    if device:return dict(zip(names,gpu(txt,names)))
    lib=cpu(txt,vector);result={k:getattr(lib,k) for k in names}
    for f in result.values():f.restype=None
    return result
class Replay(Dynamic):
    def __init__(self,case='trunk',device=True,cells=KEYS,cap=64,turns=24,vector=True,warp=0):
        self.cells=tuple(cells);self.turns=turns;self.cap=cap;self.case=case;self.device=device;self.single=False
        self.xp=cp if device else np;self.dt=np.float64;self.d=len(self.cells)
        self.warp=warp
        self.kernels=sparsekern(turns,cap,self.d,device,vector,warp)
        self.geo=shape_files(case,device,False);self.sync()
    def store_events(self,limit=0,step=1):
        super().store_events(limit,step)
        xp=self.xp
        self.queue_max=max(8192,min(2**21,self.z*self.cap*4*self.turns))
        self.req=xp.empty((self.queue_max,getattr(self,"req_width",12)),'f8')
        self.state=xp.empty((self.z*self.cap*4*self.turns,),'i4')
        self.todo=xp.zeros(1,'u4')
        self.runtime=[]
        self.hard=bool(self.host(self.params[:,PARAM.index('early')]).max()>3)
        assert self.z*self.cap*4*self.turns<2**31
    def call(self,key,size,*a,**kw):
        if key!='encounter':return FreeUse.call(self,key,size,*a,**kw)
        xp=self.xp
        args=(*a[:-1],self.total[self.index],self.book,self.events,self.limit,self.sample,
              self.todo,self.state,self.req,self.queue_max,a[-1])
        if not self.hard:
            FreeUse.call(self,key,size,*args,**kw)
            self.runtime.append((0,1))
            return
        saved=self.book.copy()
        self.state.fill(-1)
        total=0
        # Once trial t is evaluated without a miss, later decisions cannot affect it.
        # Final pass reads every level it needs, so at most TURNS+1 passes are necessary.
        for repeat in range(self.turns+1):
            if repeat:
                self.book[:]=saved
                self.total[self.index].fill(0)
                self.hits.fill(0)
            self.todo.fill(0)
            FreeUse.call(self,key,size,*args,**kw)
            m=int(self.host(self.todo)[0])
            if m>self.queue_max:raise OverflowError((m,self.queue_max))
            total+=m
            if not m:break
            self.attend(m)
        else:raise ArithmeticError('noncausal event replay')
        self.runtime.append((total,repeat+1))
    def attend(self,m):
        n=m*(self.warp or 1)
        FreeUse.call(self,'gate_batch',n,self.state,self.req,logical=m)
def smoke():
    trials=[]
    for dev in (True,False):
        s=Replay('broad',dev)
        y=Dynamic('broad',dev)
        for idx,mode in [(1825,5),(1825,6),(1825,9),(1269,6),(0,5),(0,6)]:
            h=first_setting(idx,514+idx,mode);h['rival']='same' if idx!=0 else 'off'
            runs=[]
            for z in (s,y):
                initialize(z,h,2)
                z.store_events(12000)
                d=z.run([0,1,2,3,4,5,6],7,keep=True)
                v,e=z.export()
                runs.append((d,v,e))
            (d,v,e),(a,b,g)=runs
            for key in ('qc','terminal','genes','snapshot'):np.testing.assert_array_equal(d[key],a[key])
            np.testing.assert_array_equal(v,b);np.testing.assert_array_equal(e,g)
            q=np.array(s.runtime)
            trials.append(dict(device=dev,setting=idx,mode=mode,reruns=int(q[:,1].sum()-s.index),
                   max_runs=int(q[:,1].max()),requests=int(q[:,0].sum()),proposals=int(v[...,:6].sum()),passes=len(e)))
            print(trials[-1],flush=True)
    dump(BP7/'sparse.csv',trials)
if __name__=='__main__':smoke()
