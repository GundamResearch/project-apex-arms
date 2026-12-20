"""BL10b. A single highly conditioned root. 80-digit definition vs CPU alternatives."""
from life_cpu import samples,solve_block,evaluate_cpu,L,put
import life_cpu
import numpy as np
import mpmath as mp
import sys

def trial(with_gpu=False):
    i=443675
    x=samples()[i:i+1]
    f=mp.mpf
    mp.mp.dps=80
    s=int(x[0,1])
    assert s==14 and x[0,5]==0 and x[0,6]==3
    u=f(x[0,7])
    h=f('.001')
    w=[f(j)/14*mp.exp(-(f(j)/14/f('.3'))**2) for j in range(15)]
    b=[q*u/max(w) for q in w]
    def error(lam):
        e=[1-(1-h)*mp.expm1(lam*(s+j)/28)/mp.expm1(lam) for j in range(15)]
        return mp.fdot(e,b)-1
    root=mp.findroot(error,(-39,-40))
    assert abs(error(root))<mp.mpf('1e-66')
    slope=mp.diff(error,root)
    info=dict(index=i,annual=x[0,7],limit_gap=float(1-h*sum(b)),slope=float(slope),lambda_mp=mp.nstr(root,69))
    def add(name,value):
        info[name]=dict(shape=value,scale_error=float(abs(f(value)/root-1)),residual=float(error(f(value))))
    def prone(a,t,fl):
        if np.all(a==0):return np.broadcast_to(1-(1-fl)*t,(len(a),len(t)))
        out=1.-np.expm1(a[:,None]*t)*((1.-fl)/np.expm1(a))[:,None]
        out[:,-1]=fl
        return out
    old=life_cpu.curve
    try:
        life_cpu.curve=prone
        add('subtraction',evaluate_cpu(x,28,0,3,'conditioned')[0,2])
    finally:life_cpu.curve=old
    add('stable',evaluate_cpu(x,28,0,3,'conditioned')[0,2])
    if with_gpu:
        from device_log import cp
        from life_sim import evaluate
        add('cuda',evaluate(cp.asarray(x),28,0,3,'conditioned')[0,2])
    print(info)
    put(L/'paired'/('near.json' if with_gpu else 'near_cpu.json'),info)
if __name__=='__main__':trial('--cuda' in sys.argv)
