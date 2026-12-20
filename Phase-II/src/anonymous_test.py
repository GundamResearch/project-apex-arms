"""CJ1. Contrast original attacks, replay, high-word posterior, accounting and controls."""
from anonymous import *
from evasion_test import quad,uniform
from blind import B
def copyx(s,a):return {k:s.host(getattr(s,k)) for k in a}
def trial(s,stage,n,rep,off,d,bank,cohort,paid,label,peek=False):
    load_predators(s,cohort)
    play_prey(s,bank,label)
    new_key(s,off,stage,rep)
    log=s.xp.empty((s.w,s.d,len(cm.QCOLS)))
    a,b,c=s.assay(paid=paid,borrow=(label=='B'),settle=label=='A',log=log)
    x=copyx(s,['pop','score','struck','report','fert','weight','forage','bill','hits','encounters','victim','directions','claim','specimens'])
    if c is not None:x['coeff']=s.host(c)
    log=s.host(log)
    assert log[...,7:12].max()<1.e-10
    check_receipts(x['score'],x['struck'],x.get('coeff'),x['pop'])
    return x
def alive_only(x):
    n=x['pop'].reshape(-1,4)
    pred=np.arange(64)<n[:,:2,None]
    a=pred.reshape(-1,128)
    for k in ('report','encounters'):x[k][~a]=0.
    for k in ('victim','directions','claim','specimens'):
        x[k][np.broadcast_to(~a[:,None,:],x[k].shape)]=0
    return x
def independent(s,x,details):
    rr=x['report'];st=x['struck']
    n=x['pop'].reshape(-1,4)
    cond=x.get('coeff')
    v=x['victim']
    gross=x['claim'];lost=x['specimens']
    q=s.host(s.pool);p=s.host(s.params)
    K=s.host(s.seeds)
    credit=0.;rel=0.;bias_error=0.;checked=0;directions=0
    for i,nn in enumerate(n):
        w,d=divmod(i,s.d)
        hi=np.arange(128)
        mask=(hi%64)<nn[hi//64]
        selected=np.argwhere((v[i]>=0)&mask)
        if details:
            seed=int(K[w,0]);must=list()
            for t,a in selected[::9]:
                t,a=int(t),int(a)
                m=int(v[i,t,a]);j,j0=divmod(m,128)
                y=quad(seed,d,s.index,a,2000+t);sz=int(nn[2+j])
                assert y[j]*sz>>32==j0
                if p[w,PARAM.index('bridge')]>.5:j0=y[j+2]*sz>>32
                z=q[i,(1+j)*128+j0,5]
                alpha=quad(seed,d,s.index,0xffffffc1+j,11)[0]>>31
                raw=quad(seed,d,s.index,a,101+8*t)
                best=alpha^(z<0) if uniform(raw[1])<abs(z) else raw[0]>>31
                assert x['directions'][i,t,a]==(1 if alpha==best else -1)
                directions+=1
        valid=(v[i]>=0)&mask
        assert np.count_nonzero(valid)==int(st[w,d,:,:2].sum())
        strikes=v[i][valid]
        hits=np.bincount(strikes,minlength=256)
        np.testing.assert_array_equal(hits,x['hits'][i])
        h=p[w,PARAM.index('herd')]
        amount=float(B)*h*(1.-(1.-1./h)**hits)
        factor=amount[None,:].ravel()/np.maximum(hits,1)
        who=np.where(valid)[1]//64
        r=gross[i][valid]*factor[strikes]
        mark=lost[i][valid].clip(min=0.)*factor[strikes]
        for j in [0,1]:
            paid=r[who==j].sum()+(mark[who!=j].sum() if nn[j] else 0.)
            real=x['score'][w,d,j,8]
            rel=max(rel,abs(paid-real)/max(1.,abs(real)))
            assert abs(paid-real)<1.e-7
            P,M=st[w,d,j,:2].astype(int)
            L=128*(1+j);N=int(nn[2+j])
            guard=(strikes//128==j)
            assert int((x['directions'][i][valid][guard]==1).sum())==P
            assert int((x['directions'][i][valid][guard]==-1).sum())==M
            assert abs(st[w,d,j,6]-amount[128*j:128*(j+1)].sum())<1.e-10
            if cond is not None:
                z=q[i,L:L+N,5]
                a,fee,_,_=anonymous(z,(P,M),H=h,numeric=True,L=24)
                flat,f2,_,_=anonymous(np.zeros(N),(P,M),H=h,numeric=True,L=24)
                money=st[w,d,j,2:4];focal=st[w,d,j,4:6]
                ref=np.r_[a,flat,fee,f2,fee@money,f2@money,fee@focal,f2@focal]
                obs=cond[w,d,j,[0,1,2,3,4,5,8,9,10,11]]
                credit=max(credit,np.max(abs(ref-obs)/np.maximum(1.,abs(ref))))
                checked+=1
                if N:
                    prob,vals=high_word(z)
                    delta=abs(prob@vals-cond[w,d,j,12])
                    bias_error=max(bias_error,delta)
    return dict(credit=credit,cash=rel,bias=bias_error,checks=checked,directions=directions)
def norm(a,b):
    assert a.shape==b.shape
    return np.max(abs(a.astype('d')-b)/np.maximum(1.,abs(a.astype('d'))))
def audit_cj():
    start=perf_counter();n=2;off=90111
    donors,_=collect(Escape(False),n,off,'active','attached',(0,12),block=262,strict=False)
    host,gpu=Receivers(False),Receivers(True)
    ref=Escape(False)
    for s in host,gpu,ref:set_founders(s,n,off)
    checks=[];nr=0
    for t in [0,12]:
        d=donors[t]
        # Empty local test and both ends of the response range.
        if t:
            for k in range(4):
                d['n'][0,k,k]=0
                if k>=2:d['prey'][0,k,k-2]=0.
            for i,mu in enumerate([1.,-.999999989,0.,-1.]):
                nn=d['n'][1,i,2]
                d['prey'][1,i,0,:nn,5]=mu
        b=make_panel(d,off,t)
        for population,paid in product([None,d],[False,True]):
            neutral=None
            for letter in BRANCH+['zero','one']:
                q=alive_only(trial(host,t,n,0,off,d,b,population,paid,letter))
                z=alive_only(trial(gpu,t,n,0,off,d,b,population,paid,letter))
                m=independent(host,q,letter in ('F','A','C','B') and population is None and not paid)
                if paid and letter=='C':neutral=q
                if paid and letter=='S':
                    for k in neutral:np.testing.assert_array_equal(q[k],neutral[k],err_msg=k)
                maxerr=0.;total=0
                for k in q:
                    err=norm(q[k],z[k])
                    assert err<1.e-10,(k,err)
                    maxerr=max(maxerr,err)
                    total+=q[k].size
                if letter not in ('C','S'):
                    load_predators(ref,population)
                    play_prey(ref,b,letter)
                    new_key(ref,off,t,0)
                    ref.params[:,PARAM.index('learning')]=float(not paid)
                    ref.params[:,PARAM.index('bridge')]=float(letter=='B')
                    ref.feed()
                    r=copyx(ref,['pop','report','fert','weight','forage','bill','hits','encounters','victim','claim','specimens'])
                    r['directions']=q['directions'].copy()
                    for k,val in alive_only(r).items():np.testing.assert_array_equal(val,q[k],err_msg=k)
                    nr+=n
                checks.append(dict(time=t,recipients='source' if population else 'new',disabled=paid,arm=letter,
                                   maximum=maxerr,terms=total,**m))
        print(t,len(checks),perf_counter()-start,flush=True)
    assert max(v['cash'] for v in checks)<1.e-12 and max(v['credit'] for v in checks)<1.e-11
    dump(CJ/'replay.csv',checks)
    book=dict(rows=len(checks),assays_original=nr,terms=sum(v['terms'] for v in checks),posterior=sum(v['checks'] for v in checks),
              directions=sum(v['directions'] for v in checks),cpu_gpu=max(v['maximum'] for v in checks),
              cash=max(v['cash'] for v in checks),credit=max(v['credit'] for v in checks),bias=max(v['bias'] for v in checks),seconds=perf_counter()-start)
    put(CJ/'test.json',book);print(book)
if __name__=='__main__':audit_cj()
