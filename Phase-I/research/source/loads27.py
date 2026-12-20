"""Exploratory mass-transfer and duty-specific design study.
Only archived S15 histories are used to generate trial load matrices.
"""
from sweep25 import *
from freeze25 import *
from dataclasses import dataclass
TR=OUT/'duty27'
KREF={5:154.,3:139.}
def amount(j,kg):return 1+(kg if j==5 else -kg)/KREF[j]
def custom(j,kind,kg,density=1):
    f=family(j,kind,density)
    a=amount(j,kg)
    f.A*=a;f.a=[v*a for v in f.a]
    # Small shank channel can get narrower or wider, keep it well resolved.
    if j==3:
        f.low[f.layout[1][0]]=7.
    return f
@lru_cache(None)
def drive27(j,train='early'):
    # Directional sample from selected observed critical instants.
    used=csvin('24_peaks.csv')
    records=[]
    for q in used:
        if q['loads']!='S15' or q['arm']!='N' or q['region']!=REGIONS[j]or q['case'][0]=='W':continue
        if train=='early'and int(q['case'][1:])>4:continue
        if train=='one'and int(q['case'][1:])>1:continue
        m=1. if int(q['shaft'])>2 else -1.
        vals=list(float(q[k])for k in ('F','Mx','My','T'))
        vals[1]*=m
        records.append(vals)
    x=np.unique(records,axis=0);x[:,1:]/=1000.
    return x
class Duty(Challenge):
    def __init__(self,F,loads,**opts):
        super().__init__(F,H=np.eye(3),**opts)
        self.W=reduced(F.j,opts['step'])
        self.loads=loads
    def duty(self,a):
        p=a['B']
        x=self.loads
        g=x[:,0]/self.F.A+p[:,:2]@x[:,1:3].T
        t=3*x[:,3]**2
        eq=g**2+p[:,2,None]*t
        i=eq.argmax(axis=1);r=np.arange(len(i));v=np.sqrt(eq[r,i])
        h=np.column_stack([g[r,i,None]*x[i,1:3],.5*t[i]])/v[:,None]
        grad=np.einsum('ni,nij->nj',h,a['DB'])
        return v,grad
    def start(self,x):
        v,_=self.duty(self.F.evaluate(x))
        return np.r_[x/self.F.norm,min(2.8,.01*v.max()+.03)]
    def constraints(self,y):
        F=self.F;self.calls+=1
        x=y[:-1]*F.norm
        a=F.evaluate(x)
        v,g=self.duty(a)
        phys=self.physical(a)
        val=np.r_[y[-1]-.01*v,[r[1]for r in phys]]
        J=np.zeros((len(val),len(y)))
        J[:len(v),:-1]=-.01*g*F.norm
        J[:len(v),-1]=1.
        J[len(v):,:-1]=np.stack([r[2]for r in phys])*F.norm
        self.at=y.copy();self.ans=val,J;self.last=phys;self.a=a
        return self.ans
def loadrun(j,kg,cap=1.2,kind=2,init='absolute',train='early',limit=200,step=1.6,guard=2.5):
    F=custom(j,kind,kg)
    if init=='absolute':
        r=best25(j,cap)
        f=family(j,int(r['kind']))
        x=transfer(f,F,np.array(jread(ABS/(r['id']+'.json'))['info']['x']))
    else:x=F.initial()
    if j==3:
        for i,_,_ in F.layout:x[i]+=kg*.23
    if j==5:x[0]=max(F.low[0],x[0]-kg*.21)
    x=np.minimum(F.high,np.maximum(F.low,x))
    v=drive27(j,train)
    P=Duty(F,v,step=step,guard=guard,extent=cap-.002,radius=13.,wall=15.7,sep=5.8)
    rec,hist=P.run(x,limit,4e-8)
    y=rec['x']
    # Challenge's final hull statistic is not used. Report stress directly.
    rec.pop('rho')
    ff=custom(j,kind,kg,2)
    q=ff.evaluate(y)
    crit=P.duty(q)[0].max()
    gap=clearance(j,F.curves(y))
    return rec,hist,crit,gap
if __name__=='__main__':
    for j,kg,cap in itertools.product(REGIONS,[0.,24.],[1.20,1.35]):
        rec,path,peak,gap=loadrun(j,kg,cap)
        print(j,kg,cap,'max %.3fMPa gap %.3f opt error %.3g'%(peak,gap,rec['margin']),flush=True)
