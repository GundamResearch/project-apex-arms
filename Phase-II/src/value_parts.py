"""CB2. Order-invariant decomposition of the very first exposure, held residents and common tape."""
from value_panel import *
from moments import MEAT,M0
from resident_score import linear
from math import comb
from itertools import product
LEVELS=['home','naive','foreign']
PAIRS=[('net',0,2),('use',0,1),('payment',1,2)]
CHANGES=['credited_kg','need','harm','delay_repair','other']
def factorial_weights(n):
    z=np.zeros((n,1<<n),'d')
    for j in range(n):
        b=1<<j
        for k in range(1<<n):
            if k&b:continue
            h=1./(n*comb(n-1,k.bit_count()))
            z[j,k]=-h;z[j,k+b]=h
    return z
def lines(x):
    n=len(x['valid'])
    assert n%2==0
    q=x['control_reports'].reshape(3,3,n,6,len(OBS))
    a=x['params'][:n]
    pop=x['initial'];use=x['valid']
    live=use[::2]
    def read(j):return a[:,PARAM.index(j),None]
    # Paid-off and on share genes. Unexpressed uses the neutralized controller.
    assert np.array_equal(q[:,0,:,:,34],q[:,2,:,:,34])
    np.testing.assert_array_equal(q[:,0,:,:,32],q[:,1,:,:,32])
    p=x['params'][n:]
    u=np.stack([x['stock'],x['naive'],x['external']])
    delay=read('neuraldelay')*read('neuro')*(read('mindcost')*(.062*u[...,19]+.035*u[...,20])+.026*u[...,24])
    np.testing.assert_allclose((q[:,0,:,:,32]-q[:,2,:,:,32])[:,use],delay[:,use],atol=1.e-12,rtol=0)
    # Keep the nonlinear mapping exactly as applied in the population code.
    # For unoccupied places any positive denominator is inert.
    def fields(q):
        return [q[...,36]+q[...,37],np.where(use[:,None],q[...,29],1.),
            read('hazard')*(q[...,8]+q[...,9]),q[...,32],
            q[...,28]+read('maturation')*np.log(np.where(use[:,None],q[...,34],M0)/M0)]
    crowd=read('crowd')*.12*(pop[:,0]+pop[:,1])[:,None]/64.
    def count(v):
        food,need,damage,delay,thermal=v
        adequacy=food*MEAT/need
        rate=read('fecund')*4.25*adequacy/(.85+adequacy)*np.exp(-damage-delay-thermal-crowd)
        values=np.floor(np.clip(rate,0.,128.)*16384.+.5).sum(1).astype('u4')
        return to_recruits(values,x['route'])[0]/131072.,rate
    effect=np.zeros((3,3,len(live),5))
    controls=x['control_expected'].reshape(3,3,n)
    W=factorial_weights(5)
    for i in range(3):
        pieces=[fields(q[i,j]) for j in range(3)]
        for j in range(3):
            y,r=count(pieces[j])
            np.testing.assert_allclose(r,q[i,j,:,:,31],atol=1.e-10,rtol=1.e-11)
            np.testing.assert_array_equal(controls[i,j],y)
        for k,(_,a0,b0) in enumerate(PAIRS):
            vals=[]
            for mask in range(32):
                v=[pieces[a0 if mask&(1<<w) else b0][w] for w in range(5)]
                yy,_=count(v)
                vals.append(yy.reshape(-1,2).mean(1))
            delta=W@np.array(vals)
            np.testing.assert_allclose(delta.sum(0),vals[-1]-vals[0],atol=1.e-11,rtol=0.)
            effect[i,k]=delta.T
    return live,effect,controls.reshape(3,3,-1,2).mean(3),q.mean(3).reshape(3,3,-1,2,len(OBS)).mean(3)
def partial(code,stop=None,save=True):
    p=book(code);path=where(code,0).parent
    signature=sha(path/'design.json')
    rows=[]
    for off in range(0,stop or 2*p['n'],N):
        f=where(code,off);assert available(f,signature)
        with np.load(f) as v:rows.append(lines({k:v[k] for k in v}))
    live,effect,raw,val=[np.concatenate(b,axis=ax) for b,ax in zip(zip(*rows),[0,2,2,2])]
    out=[];tables=[];donors=[]
    for i,level in enumerate(LEVELS):
        for j,(name,a,b) in enumerate(PAIRS):
            h=dict(code=code,origin=level,contrast=name)
            y=raw[i,a]-raw[i,b]
            tables.append(h|dict(on=raw[i,a,live].mean(),control=raw[i,b,live].mean())|linear(y[live],9))
            for k,label in enumerate(CHANGES):
                out.append(h|dict(component=label)|linear(effect[i,j,live,k],45))
            for k,label in enumerate(OBS):
                x=val[i,a,live,k];z=val[i,b,live,k]
                donors.append(h|dict(measure=label,treated=x.mean(),control=z.mean())|linear(x-z,9*len(OBS)))
    if save:
        assert len(live)==p['n']
        for dest,z in [('means',tables),('parts',out),('costs',donors)]:
            pd.DataFrame(z).to_csv(path/(dest+'.csv'),index=False)
    print(pd.DataFrame(tables)[['origin','contrast','on','control','estimate','low','high']].round(5).to_string(index=False))
    print(pd.DataFrame(out).pivot(index=['origin','contrast'],columns='component',values='estimate').round(5).to_string())
if __name__=='__main__':
    for c in sys.argv[1:] or CB_JOBS:partial(c)
