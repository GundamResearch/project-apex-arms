"""CH1. Independent counters, donor, founder, debit and first reproduction audit."""
from evasion import *
from axis_trial import compare
import math
def quad(seed,region,step,unit,op):
    # Plain Python big integers. Independent of the C/CUDA implementation.
    mask=(1<<32)-1
    a,b,c,d=op,unit,step&mask,region
    for round_num in range(10):
        y=c*0xcd9e8d57
        x=a*0xd2511f53
        k0=(seed+round_num*0x9e3779b9)&mask
        k1=((seed>>32)+round_num*0xbb67ae85)&mask
        a,b,c,d=(y>>32)^b^k0,y&mask,(x>>32)^d^k1,x&mask
    return a,b,c,d
def uniform(word):return ((word>>9)+.5)/8388608
def tri(word):return ((word%65536)-(word//65536))*.00003737624729588589
def reflect(v):return 1.-abs(((v+1.)%4.)-2.)
def test_tape(dev):
    s=Escape(device=dev,probe=True)
    cases=[]
    for h in [condition_ch(z=0.,sigma=.33),condition_ch(binary=True,z=.15,sigma=0.)]:
        for link in LINK:
            s.current=h
            s.select('active',link)
            seed=setup(s,h,12,70001,'enabled')
            s.call('encounter',s.z*2*s.cap,s.pool,s.pop,s.seeds,s.env[0],s.params,*s.geo,
                        s.hits,s.victim,s.claim,s.report,0,logical=s.z)
            nn=s.host(s.pop).reshape(-1,4)
            x=s.host(s.encounters)[:,:,0];pool=s.host(s.pool)
            count=mixed=out=0
            for i,k in enumerate(nn):
                w,d=divmod(i,s.d)
                for a in range(2*s.cap):
                    if a%s.cap>=k[a//s.cap]:continue
                    code=int(x[i,a])
                    if not code:continue
                    j=(code//2)%4-1;assert j in (0,1)
                    q=lambda op:quad(seed+w,d,0,a,op)
                    word=q(2000);n=int(k[2+j])
                    offer=(word[j]*n)>>32
                    donor=((word[2+j]*n)>>32) if link=='borrowed' else offer
                    assert offer==(code//8)%256 and donor==code//2048
                    z=float(pool[i,(1+j)*2*s.cap+donor,5])
                    bit=quad(seed+w,d,0,0xffffffc1+j,11)[0]>>31
                    micro=q(101)
                    target=bit^(z<0.) if uniform(micro[1])<abs(z) else micro[0]>>31
                    assert target==(code&1)
                    count+=1;mixed+=int(offer!=donor);out+=int(target!=bit)
            assert count>1500 and out>250 and ((mixed>0)==(link=='borrowed'))
            cases.append(dict(device=dev,binary=h['binary'],link=link,contacts=count,borrowed=mixed,opposite=out))
    return cases
def test_ledger(dev):
    s=Escape(device=dev)
    out=[]
    for h in [condition_ch(),condition_ch(binary=True,sigma=0.,reverse=.25)]:
        s.current=h
        s.select('silent_B','borrowed')
        seed=setup(s,h,3,73101,'enabled')
        nn=s.host(s.pop).copy()
        g=s.host(s.pool).copy()
        s.feed()
        assert np.array_equal(g,s.host(s.pool))
        ledger=s.host(s.evasion[0]).copy()
        f=s.host(s.forage)
        weights=s.host(s.weight)
        bill=s.host(s.bill)
        forest=s.host(s.env[0])
        p=s.host(s.params)[0]
        road=s.host(s.road[0])
        fertility=s.host(s.fert).reshape(s.w,s.d,4)
        assert np.array_equal(bill[:,15],forest.reshape(s.z,-1)[:,28])
        residual=err=0.;units=0
        for i,n in enumerate(nn.reshape(-1,4)):
            w,d=divmod(i,s.d)
            for j in (0,1):
                l=2*s.cap*(1+j);N=int(n[j+2]);y=g[i,l:l+N,5];u=f[i,l-2*s.cap:l+N-2*s.cap];mass=u[:,0]
                assert len(y)==N
                for r,x in enumerate(y):
                    draw=lambda b:quad(seed+w,d,-1,l+r,b)
                    if h['binary']:value=1. if uniform(draw(551)[0])<(1.+h['z'])/2 else -1.
                    else:value=reflect(h['z']+h['sigma']*p[PARAM.index('spread')]*tri(draw(504)[1]))
                    err=max(err,abs(value-x))
                units+=N
                area=bill[i,15]
                heat=max((area-25.)/12.,0.)
                cold=max((3.-area)/22.,0.)
                drag=.23*cold**2*(mass/1800.)**-.18+.12*heat**2*(mass/1800.)**.18
                # Independently obtain food from plant accounting.
                diet=bill[i,0]*u[:,4]/(.14*2*s.cap+f[i,:,4].sum())+bill[i,1]*u[:,5]/(.14*2*s.cap+f[i,:,5].sum())
                np.testing.assert_allclose(diet,u[:,7],rtol=2.e-14)
                support=(.04+4.35*diet/(.92*u[:,6]+diet))*np.exp(-drag*p[PARAM.index('thermo')])
                penalty=.99*(1.-1./p[PARAM.index('herd')])**u[:,2]
                np.testing.assert_allclose(penalty,u[:,1],rtol=2.e-14)
                np.testing.assert_allclose(penalty*support,u[:,8],rtol=2.e-14)
                votes=np.rint(support*penalty*16384.)
                no_hunt=np.rint(support*.99*16384.)
                np.testing.assert_array_equal(votes,weights[i,l:l+N])
                assert int(votes.sum())==fertility[w,d,j+2]
                margin=[math.copysign(math.ceil(abs(x)*2**23-.5),x)/2**23 for x in y]
                prob=np.diff([(r*2**32+N-1)//N for r in range(N+1)])/2**32
                check=[N,y.sum(),y@y,votes.sum(),votes@y,no_hunt.sum(),no_hunt@y,u[:,2].sum(),u[:,2]@y,prob@margin,0.,1.]
                np.testing.assert_allclose(ledger[w,d,j],check,atol=1.e-10,rtol=1.e-13)
                residual=max(residual,float(np.max(abs(ledger[w,d,j]-check)/np.maximum(1.,np.abs(check)))))
        s.evolve()
        child=s.host(s.pool)
        offspring=s.host(s.pop)
        young=flows=flips=0
        for w,d,k in product(range(s.w),range(s.d),(2,3)):
            sums=np.cumsum(fertility[w,:,k]*road[w,:,d])
            capacity=s.cap*2;l=capacity*(k-1)
            count=0
            for i in range(capacity):
                draw=lambda b:quad(seed+w,d,0,l+i,b)
                count+=int(uniform(draw(7001)[0])<1.-math.exp(-sums[-1]/16384/capacity))
            assert count==offspring[w,d,k]
            young+=count
            for i in range(count):
                a,b,c,coin=quad(seed+w,d,0,l+i,7002)
                src=int(np.searchsorted(sums,sums[-1]*uniform(a),side='right'))
                flows+=int(src!=d)
                if uniform(quad(seed+w,d,0,l+i,7003)[0])<p[PARAM.index('linkage')]:coin=0
                word=b if (coin>>5)&1 else c
                parent=word*int(fertility[w,src,k])>>32
                cdf=np.cumsum(weights[w*s.d+src,l:l+nn[w,src,k]])
                r=int(np.searchsorted(cdf,parent,side='right'))
                value=g[w*s.d+src,l+r,5]
                if h['binary']:
                    if uniform(quad(seed+w,d,0,l+i,7071)[0])<h['reverse']:value=-value;flips+=1
                else:
                    value=reflect(value+h['sigma']*p[PARAM.index('mut')]*tri(quad(seed+w,d,0,l+i,7024)[1]))
                err=max(err,abs(value-child[w*s.d+d,l+i,5]))
        assert err<2.e-15 and flows>0 and (not h['binary'] or flips>0)
        out.append(dict(device=dev,binary=h['binary'],units=units,gene=float(err),relative=residual,births=young,flows=flows,flips=flips))
    return out
def validate_ch():
    CH.mkdir(parents=True,exist_ok=True)
    tic=perf_counter()
    first=test_tape(False)+test_tape(True)
    print('tape',first,flush=True)
    ledger=test_ledger(False)+test_ledger(True)
    print('ledger',ledger,flush=True)
    records=[];back=[];jobs=0
    a=Escape(False);b=Escape(True);ref=Interference(False)
    n=3;off=72037
    for name,regime,z0,sd,mask in [('stable','stable',1.,0.,False),('variable','wind',0.,0.,False),
                                ('biased','stable',.8,0.,False),('hidden','wind',.55,.11,True)]:
        h=condition_ch(name,block=252,z=z0,sigma=sd,mask=mask,regime=regime)
        old=conditions_cc(1.5,name,252,regime=regime,extras=dict(predictable=0. if mask else z0))
        y,_=one_job(ref,old,n,off,'whole','enabled')
        x,_=invoke_ch(a,h,'active','attached',n,off)
        q,_=invoke_ch(a,h,'active','borrowed',n,off)
        jobs+=3*n
        matched=compare(y,x,True)[0]
        invariant=compare(x,q,True)[0]
        back.append(dict(name=name,terms=matched,control=invariant))
        print(name,matched,invariant,flush=True)
    for j,(policy,link) in enumerate(product(KINDS,LINK)):
        h=condition_ch(block=252,**([{},dict(binary=True,sigma=0.,reverse=.01),dict(regime='flip',fee=.25),dict(early=2.)][j%4]))
        x,m=invoke_ch(a,h,policy,link,n,off,True)
        y,r=invoke_ch(b,h,policy,link,n,off,True)
        jobs+=2*n
        count,worst=compare(x,y,False)
        assert m['ch']['units']==r['ch']['units'] and m['ch']['strikes']==r['ch']['strikes']
        accepted=dict(policy=policy,link=link,n=n,terms=count,maximum=worst,phenotypes=m['ch']['units'],strikes=m['ch']['strikes'])
        records.append(accepted)
        print(accepted,flush=True)
    put(CH/'check.json',dict(contacts=first,ledger=ledger,fp64=records,cc2=back,worlds=jobs,steps=264,seconds=perf_counter()-tic))
    print('CH validated',jobs,perf_counter()-tic,flush=True)
if __name__=='__main__':validate_ch()
