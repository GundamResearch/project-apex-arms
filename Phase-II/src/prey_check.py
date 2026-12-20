"""BQ8/9. Validate conditional herbivore recruitment, occupation, invariance, masks."""
from prey_panel import *
def independent(s):
    s.feed()
    e=s.host(s.env[s.index]).reshape(s.z,-1)
    base=s.host(s.params)
    z=np.arange(s.z)//s.d
    i=np.arange(s.cap*4)
    def control(k):return base[z,PARAM.index(k),None]
    herb=s.host(s.pool[:,2*s.cap:,:5])
    census=s.host(s.pop).reshape(s.z,4)
    idx=(i>=2*s.cap).astype(int)
    live=(i%(2*s.cap))<census[:,2+idx]
    mass,armour,vigil,escape,diet=herb.transpose(2,0,1)
    d=control('locomote')
    w=control('thermal_size')*.145
    kg=1000*np.exp(mass)
    need=(kg/1000)**.75*(1.+d*(.17*vigil**2+.24*escape**2+.23*armour**2))
    access=(1.-.08*d*armour)*(1.-.18*d*vigil)*live
    open_bid=access*np.exp(.75*mass)*(1.-diet)**1.25
    wood_bid=access*np.exp((.75+w)*mass)*diet**1.25
    npp=e[:,24,None]*control('resource')
    supply=control('capacity')*e[:,27,None]*(npp/1000.)**.64*s.cap*2
    cover=np.clip((e[:,25,None]-.5)*control('foliage')+.5,0.,1.)
    a=.90*(1.55-1.10*cover)*supply
    b=1.75*(.45+1.10*cover)*supply
    used=a*open_bid/(.28*s.cap+open_bid.sum(1,keepdims=True))+b*wood_bid/(.28*s.cap+wood_bid.sum(1,keepdims=True))
    temp=e[:,28,None]
    survival=(1.-.010)*(1.-1./control('herd'))**s.host(s.hits)
    cold=np.maximum(0.,(3.-temp)/22.)
    heat=np.maximum(0.,(temp-25.)/12.)
    drag=.23*cold**2*(kg/1800)**(-.18)+.12*heat**2*(kg/1800)**.18
    rate=survival*(.04+4.35*used/(.92*need+used))*np.exp(-drag*control('thermo'))*(kg/np.where(idx,4500.,850.))**(-control('bridge'))
    expected=np.stack([kg,survival,s.host(s.hits),kg*control('herd')*(1.-survival),open_bid,wood_bid,need,used,rate],axis=2)*live[:,:,None]
    actual=s.host(s.forage)
    np.testing.assert_allclose(expected,actual,atol=1.e-9,rtol=1.e-12)
    y=np.rint(16384.*rate)*live
    np.testing.assert_array_equal(y,s.host(s.weight)[:,2*s.cap:])
    return dict(live=int(live.sum()),max=np.max(np.abs(expected-actual),axis=(0,1)).tolist(),cold=int((temp<3.).sum()),hot=int((temp>25.).sum()))
def verify():
    logs=[];anchor=[]
    for dev in (False,True):
        s=Browser(device=dev);k=0
        for g,name in [('split','reference'),('guild','reference'),('diet','double_cost'),('diet','b300_h0'),('diet','unbiased')]:
            n=3;i=36000
            pre,v,h=mature(s,g,name,i,n)
            error=[]
            if g=='split':
                b=Expression(device=dev)
                setup(b,g,name,i,n,True)
                j=b.run([0,31,63,99,131],finish=132)
                np.testing.assert_array_equal(s.host(s.pop),b.host(b.pop))
                np.testing.assert_array_equal(s.host(s.pool),b.host(b.pool))
            for mask in plan(g)['codes']:
                restore(s,g,name,mask,pre,i,n)
                v=s.host(s.pool[:,64:])
                if mask==0:first=v.copy()
                if g!='diet' or mask in (0,1,31,63):
                    for j,(a,b) in enumerate(substitution(64,g)):
                        np.testing.assert_array_equal(v[:,a,b],s.host(pre[1][:,a,b]) if mask&(1<<j) else first[:,a,b])
                if mask in (0,1,3,31,63):
                    s.index=min(mask*4,263)
                    error.append(independent(s))
            if g!='guild':
                j=plan(g)['codes'][-1]
                out,_=simulate(s,g,name,j,pre,i,n)
                if not dev:anchor.append(out)
                else:
                    y=anchor[k]
                    np.testing.assert_array_equal(y['census'],out['census'])
                    np.testing.assert_array_equal(y['offspring'][:,0],out['offspring'][:,0])
                    np.testing.assert_allclose(y['first'],out['first'],rtol=1.e-11,atol=1.e-9)
                k+=1
            d=dict(g=g,case=name,gpu=dev,comparisons=sum(r['live'] for r in error),
               max=np.max([q['max'] for q in error],axis=0).tolist(),heat=sum(q['hot'] for q in error),cold=sum(q['cold'] for q in error))
            print(d,flush=True);logs.append(d)
    put(HERE/'verified.json',logs)
if __name__=='__main__':verify()
