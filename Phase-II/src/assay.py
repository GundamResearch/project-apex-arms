"""BG. Matched within-life opportunities and validation."""
from lineage import *
from scipy.stats import qmc
import os
BG=ECO/'choice'
STATS='seen large indirect persist intercept kill kg work injury dental eligible out held jaw_N arm_N matched estimate contact clipped late latebest early earlybest smallkg daily area hot cold risk need ratio fitness'.split()
EVENT='stage prey route micro seen_A seen_B estimate utility P_reach P_hold jaw_N arm_N demand_N work_MJ food_kg harm teeth MPa eligible outside score pose clipped feedback q0 q1 q2 q3 daily hot cold delay'.split()
def keys(seed):
    return np.asarray([int(seed)&4294967295,int(seed)>>32],dtype='u4')
def scenario(g=G0,a=H0,b=H1,e=None,p=None,seed=22380771):
    if e is None:e=scene()[0,0]
    if p is None:p=pars()
    return np.array(g),np.r_[a,b],np.asarray(e),np.asarray(p),keys(seed)
def prepare(rows,dt):
    return [np.ascontiguousarray(v,dtype=('u4' if i==4 else dt)) for i,v in enumerate(zip(*rows))]
class Assay:
    def __init__(self,case='trunk',turns=24,single=True,device=True,vector=True):
        self.dt=np.float32 if single else np.float64
        self.case=case;self.turns=turns;self.device=device;self.vector=vector
        q=program(('assay.h',),single,turns)
        self.code=q
        self.items=object_args(case,self.dt)
        if device:
            f,self.k=gpu(q,['philox_verify','assay']);v=cp.zeros(4,'u4');f((1,),(1,),(v,))
            v=v.get()
            self.table=list(map(cp.asarray,self.items));sync()
        else:
            self.lib=cpu(q,vector);v=np.zeros(4,'u4');f=self.lib.philox_verify;f.restype=None;f(ptr(v))
            self.k=self.lib.assay;self.k.restype=None
            self.table=[ptr(t) for t in self.items]
        if tuple(v)!=(0x6627e8d5,0xe169c58d,0xbc57ac4c,0x9b00dbd8):raise RuntimeError(v)
    def trial(self,rows,per,details=False,aggregate=False):
        n=len(rows)*per
        x=prepare(rows,self.dt)
        if self.device:
            g=list(map(cp.asarray,x));y=cp.empty((len(rows),per,32),self.dt)
            z=cp.empty((len(rows),per,self.turns,32) if details else 1,self.dt)
            self.k(((n+127)//128,),(128,),(*g,*self.table,np.int32(per),np.int32(n),y,np.int32(details),z))
            if aggregate:y=cp.mean(y,axis=1,dtype='f8')
            return y.get(),z.get()
        y=np.empty((len(rows),per,32),self.dt)
        z=np.empty((len(rows),per,self.turns,32) if details else 1,self.dt)
        self.k(*map(ptr,x),*self.table,ct.c_int(per),ct.c_int(n),ptr(y),ct.c_int(details),ptr(z))
        return y.mean(1,dtype='d') if aggregate else y,z
def smoke():
    BG.mkdir(exist_ok=True,parents=True)
    g=G0.copy();g[3]=np.log(1.5)
    r=[scenario(),scenario(g),scenario(g,e=scene()[100,3]),scenario(g,e=scene()[210,6],p=pars(learning=0.)),scenario(g,b=np.r_[np.log(7.),H1[1:]])]
    for s in (False,True):
        z=[]
        for device in (False,True):
            t=Assay(single=s,device=device)
            out,d=t.trial(r,512,True)
            print('test',s,device,np.mean(out,axis=1)[:,[0,1,3,4,5,6,12,29,30,31]].round(3),flush=True)
            z.append((out,d))
            if device:print('reg',t.k.num_regs)
        print('out max',np.max(abs(z[0][0]-z[1][0])),np.max(abs(z[0][1]-z[1][1]),axis=(0,1,2)))
if __name__=='__main__':smoke()