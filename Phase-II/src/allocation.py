"""BW1. Real-ball verification of shaft allocation across every angle and hand point."""
from arm_bound import *
from itertools import product
import zlib,pandas as pd
from scipy.spatial.transform import Rotation
from functools import lru_cache
from io_apex import *
BW=OUT/'object'/'allocation'
RANGES=['0.7','1','1.25','1.35','1.5','1.7','1.89','2']
AXES=['H_y','F_y','D_x','D_y','D_z','P_y','alpha']
@lru_cache()
def axes():
    B,U=anatomy('basis')
    lengths=[norm(k) for k in B[:2]]
    x,y=[mul(1/norm(k),k) for k in B[:2]]
    return x,y,U[0],U[1],lengths[1]/sum(lengths)
def param(metric,a=None):
    P=axes()[-1]
    return {'H':(1,0),'F':(0,1),'D':(-1,1),'P':(1-P,P),'alpha':(0,0) if a is None else (1-val(a),val(a))}[metric.split('_')[0]]
def state(s,e):
    h,g,u,v,p=axes();a=rot(u,s)
    q=rot(v,e)(g)
    H=a(h);F=a(q)
    return H,F,cross(u,H),cross(u,F),a(cross(v,q))
def truth(name,r,xy):
    box=bounds(name,r)[:2]
    assert all(0<=Fraction(z)<=1 for z in xy)
    return state(*[rad(a+(b-a)*Fraction(e)) for (a,b),e in zip(box,xy)])[:2]
def quantity(name,r,metric,xy):
    h,f=truth(name,r,xy)
    if metric=='alpha':
        assert (f[1]-h[1])>0
        return -h[1]/(f[1]-h[1])
    u,v=param(metric)
    j='xyz'.index(metric[-1])
    return u*h[j]+v*f[j]
@lru_cache(maxsize=1)
def bounds_bank(name,r):
    ang=bounds(name,r)[:2]
    lo=[rad(i) for i,j in ang];width=[rad(j-i) for i,j in ang]
    @lru_cache(maxsize=24000)
    def chart(box):
        k,l=box
        ws=width[0]/(1<<(k[0]+1));we=width[1]/(1<<(l[0]+1))
        a=lo[0]+(2*k[1]+1)*ws;b=lo[1]+(2*l[1]+1)*we
        return state(a,b),ws,we
    return chart
def certify(name,r,metric,mode,target,cuts=None):
    # For threshold a choose the sign of V_y(a), without dividing intervals.
    # A positive all-box lower bound for D_y is repeated elsewhere on the same range.
    j='xyz'.index(metric[-1]) if metric!='alpha' else 1
    p,q=param(metric,target)
    target=val(target)
    sign=1 if mode=='min' else -1
    if metric=='alpha':p,q=-p,-q;target=0
    p=p*sign;q=q*sign;target=target*sign
    subtree=bounds_bank(name,r)
    stack=[((0,0),(0,0))];trace=bytearray();leaves=0;volume=Fraction(0);depth=0
    while stack:
        box=stack.pop()
        (H,F,S,G,E),h,k=subtree(box)
        center=p*H[j]+q*F[j]
        ds=p*S[j]+q*G[j];de=q*E[j]
        a=abs(ds)*h+((abs(p)+abs(q))*h**2+abs(q)*h*k)/2
        b=abs(de)*k+(abs(q)*k*(h+k))/2
        ok=center-a-b>target
        if cuts is None:action=2 if ok else (0 if a>b else 1)
        else:action=cuts[len(trace)]
        if action==2:
            if not ok:raise AssertionError('Taylor bound did not certify')
            v=box[0][0]+box[1][0]
            volume+=Fraction(1,1<<v)
            depth=max(depth,v)
            leaves+=1
        else:
            n,t=box[action]
            if n>=52 or len(trace)>500000:raise ArithmeticError((name,r,metric,mode,str(target),box))
            for bit in [1,0]:stack.append(box[:action]+((n+1,2*t+bit),)+box[action+1:])
        trace.append(action)
    assert leaves*2-1==len(trace) and volume==1
    return bytes(trace),leaves,depth
def approximation(name,r,metric,mode):
    a=np.array(bounds(name,r)[:2],'d');a=np.deg2rad(a)
    p,q=param(metric);g=geom()
    p,q=float(p),float(q)
    H,F=[k/np.linalg.norm(k) for k in g[1:3]]
    j='xyz'.index(metric[-1]) if metric!='alpha' else 1
    def value(x):
        s,e=(a[:,0]+np.atleast_2d(x)*(a[:,1]-a[:,0])).T
        A0=Rotation.from_rotvec(s[:,None]*g[4]);B=Rotation.from_rotvec(e[:,None]*g[5])
        h=A0.apply(H);f=(A0*B).apply(F)
        t=p*h[:,j]+q*f[:,j] if metric!='alpha' else -h[:,1]/(f[:,1]-h[:,1])
        return t*(1 if mode=='min' else -1)
    grid=np.linspace(0,1,13)
    probes=np.stack(np.meshgrid(grid,grid),-1).reshape(-1,2)
    ix=np.argsort(value(probes))
    best=[]
    for i in [0,7,25]:
        x=minimize(lambda v:value(v)[0],probes[ix[i]],method='L-BFGS-B',bounds=[(0.,1.)]*2,tol=1.e-13)
        best.append((x.fun,x.x))
    x=min(best,key=lambda v:v[0])[1]
    witness=[f'{v:.15f}' for v in x]
    t=float(quantity(name,r,metric,witness).mid())
    # 2×10^-8 bracket inflated far beyond the numerical optimizer's resolution.
    return witness,f'{t+(1 if mode=="max" else -1)*2.e-8:.12f}',f'{t+(1 if mode=="min" else -1)*2.e-8:.12f}'
def verify(entry,partition):
    name,r,m,mode=[entry[k] for k in ('name','r','metric','mode')]
    v=quantity(name,r,m,entry['witness']);other=val(entry['value'])
    near=val(entry['target'])
    if mode=='min':assert v<other and v>near
    else:assert v>other and v<near
    assert abs(near-other)<val('.000000041')
    trace,n,d=certify(name,r,m,mode,entry['target'],partition)
    assert trace==partition and n==entry['leaves'] and d==entry['depth']
def main():
    BW.mkdir(parents=True,exist_ok=True)
    records=[];trees=bytearray();t=perf_counter()
    for name,r in product(['basis','shift'],RANGES):
        for metric in AXES:
            for mode in (['min'] if metric=='alpha' else ['min','max']):
                z,v,w=approximation(name,r,metric,mode)
                trace,n,d=certify(name,r,metric,mode,v)
                record=dict(name=name,r=r,metric=metric,mode=mode,target=v,value=w,witness=z,leaves=n,depth=d,
                    start=len(trees),size=len(trace))
                verify(record,trace)
                trees+=trace;records.append(record)
        print(name,r,len(trees),round(perf_counter()-t,2),flush=True)
    f=BW/'decisions.dat';f.write_bytes(zlib.compress(bytes(trees),9))
    meta=dict(tests=len(records),nodes=len(trees),bits=ctx.prec,sha=sha(f),records=records,
        alpha_ref=str(axes()[-1]),elapsed=perf_counter()-t)
    put(BW/'proof.json',meta)
    df=pd.DataFrame(records)
    df['target']=df.target.astype(float)
    q=df.pivot(index=['name','r'],columns=['metric','mode'],values='target')
    q.to_csv(BW/'intervals.csv')
    print(q.round(5).to_string())
if __name__=='__main__':main()