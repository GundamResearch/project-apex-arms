"""BL6. A forced support violation, without an assumption about fitting.
An exact flow certificate applies to the numerical cut points, not to the
rounding error of the normal distribution or to the empirical assumptions.
"""
from mixture_transport import *
from exact_transport import integer_margins
from check_floor import proof
import mpmath as mp
D6=L/'forced'
class Envelope:
    def __init__(self,style='round',sd=1.,floor=.001):
        self.s,self.w=onset(style,sd)
        self.sd=sd*1985./norm.ppf(.975);self.mu=7090.
        self.drop=ndtr(-self.mu/self.sd)
        self.floor=floor
        self.linear=np.array([[np.dot(np.arange(29)*floor,schedule(28,s,1.,v)) for v in MODE[:4]] for s in self.s])
    def thresholds(self,x):
        c=x/self.linear
        t=np.arange(29)
        for j,s in enumerate(self.s):
            def err(a):return np.dot(t,schedule(28,s,a,MODE[1]))*self.floor-x
            c[j,1]=brentq(err,.001,1.e9,xtol=1.e-12)
        return c
    def minlaw(self,x,types=tuple((0,j) for j in range(4)),keep=False):
        down,up=bounds(self,self.thresholds(x),types)
        return joint(self.w,down,up,keep)
def exact_check(filename):
    with np.load(filename) as v:
        a,b,d=integer_margins(v['p'],v['cuts'])
        h,w=len(a),len(b)
        assert np.allclose(v['q'],np.diff(v['cuts']),atol=1.e-20)
        cost=v['c']
        left=v['cuts'][:-1];right=v['cuts'][1:]
        # Rebuild cost, then check the exact budget on every row, column and objective.
        np.testing.assert_array_equal(cost,((left[:,None]>=v['up'][:,None,:])|(right[:,None]<=v['down'][:,None,:])).mean(2))
        for name,sign in [('lo_',1),('hi_',-1)]:
            q=np.rint(sign*cost*8).astype(int)
            s=[int(round(8*x)) for x in v[name+'u']]
            t=[int(round(8*x)) for x in v[name+'v']]
            assert np.all(q-np.array(s)[:,None]-np.array(t)>=0)
            x=[0]*h;y=[0]*w;obj=0
            for i,j,r in zip(v[name+'row'],v[name+'col'],v[name+'ints']):
                f=int(r)
                assert f>0 and s[i]+t[j]==int(q[i,j])
                x[i]+=f;y[j]+=f;obj+=f*int(q[i,j])
            assert x==a and y==b
            assert obj==sum(p*u for p,u in zip(s,a))+sum(p*u for p,u in zip(t,b))==int(v[name+'total'])
            assert d==(1<<int(v[name+'bits']))
    return 2
def check_cutoff(m):
    err=[];data=[]
    with mp.workdps(70):
        for x in [28.,38.5]:
            level=m.thresholds(x)
            for i,s0 in enumerate(m.s):
                s=int(s0)
                h=28-s
                for j,form in enumerate(MODE[:4]):
                    def evaluate(a):
                        ratio=[mp.mpf(y)/h for y in range(h+1)]
                        if j==0:y=[1]*(h+1)
                        elif j==1:y=[1-mp.power(mp.mpf('.001')/a,d) for d in ratio]
                        elif j==2:y=[1-t for t in ratio]
                        else:
                            u=[t*10/3 for t in ratio]
                            y=[z*mp.exp(-z*z) for z in u]
                            y=[z/max(y) for z in y]
                        return a*mp.fsum((s+k)*t for k,t in enumerate(y))/1000-x
                    if j==1:
                        root=mp.findroot(evaluate,(mp.mpf(str(level[i,j]))*.9,mp.mpf(str(level[i,j]))*1.1))
                    else:root=x/(evaluate(1)+x)
                    assert abs(evaluate(root))<mp.mpf('1.e-55')
                    new=mp.power(root/mp.power(10,mp.mpf('.927')),1/mp.mpf('.362'))
                    old=(level[i,j]/10.**.927)**(1./.362)
                    err.append(abs(float(old/new)-1.))
                    data.append(dict(threshold=x,age=s,curve=form,mass_kg=mp.nstr(new,55),relative=err[-1]))
    assert max(err)<1.e-10
    pd.DataFrame(data).to_csv(D6/'mp.csv',index=False)
    return dict(n=len(err),max_error=max(err))
def medians(m):
    # lower endpoint for a lower median and upper endpoint for an upper median.
    rec={}
    for side in ['lo','hi','independent']:
        a,b=20.,52.
        for _ in range(23):
            x=.5*(a+b)
            est=m.minlaw(x)[0][side]
            if est>.5:a=x
            else:b=x
        rec[side+'_edge_lo']=a;rec[side+'_edge_hi']=b
        rec[side+'_delta_a']=m.minlaw(a)[0][side]-.5
        rec[side+'_delta_b']=m.minlaw(b)[0][side]-.5
    return rec
def run():
    t0=perf_counter()
    D6.mkdir(parents=True,exist_ok=True)
    d=check_cutoff(Envelope())
    rows=[];threshold=[];central=[]
    for style,sd,floor in [('round',1.,.001),('floor',1.,.001),('ceil',1.,.001),('round',.75,.001),('round',1.25,.001),
            ('round',norm.ppf(.975),.001),('round',1.,.0009),('round',1.,.0005),('round',1.,.0001)]:
        m=Envelope(style,sd,floor)
        spec=dict(style=style,sd_ratio=sd,floor=floor)
        if sd==1. and floor==.001:
            for j,s in enumerate(m.s):
                q=(m.thresholds(28.)[j]/10.**.927)**(1./.362)
                threshold.append(dict(style=style,weight=m.w[j],age=s,**dict(zip(MODE[:4],q))))
            z=medians(m)
            central.append(spec|z)
            print(style,z,flush=True)
        for a,k,types in cycles():
            keep=(sd==1. and k=='mix' and floor==.001)
            r,c=m.minlaw(28.,types,keep)
            rows.append(spec|dict(model=a,curve=k)|r)
            if keep:write_cert(D6/f'{style}_{a}.npz',c)
    pd.DataFrame(threshold).to_csv(D6/'mass_critical.csv',index=False)
    y=pd.DataFrame(rows)
    y.to_csv(D6/'risk.csv',index=False)
    pd.DataFrame(central).to_csv(D6/'medians.csv',index=False)
    q,p=proof()
    pd.DataFrame(q,columns=['curve','age','mass','minimum','p_age','p_mass_low','guaranteed']).to_csv(D6/'simple.csv',index=False)
    t=sum(exact_check(f) for d0 in [D5,D6] for f in sorted(d0.glob('*.npz')))
    print(y.query("model=='Reptile' and curve=='mix'")[['style','sd_ratio','floor','lo','independent','hi']].round(7).to_string(index=False))
    print('guarantee',p,t,d)
    put(D6/'checks.json',dict(guaranteed=p,exact_checks=t,threshold=d,elapsed=perf_counter()-t0))
if __name__=='__main__':run()
