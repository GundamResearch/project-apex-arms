"""CJ2. Paired whole-history inference, regional profiles and condition-wise contrasts."""
from anonymous_panel import *
from resident_score import linear
import pandas as pd
def pull_cj(n):
    f=ROUTE/'design.json';p=get(f);sig=sha(f)
    assert p==json.loads(json.dumps(recipe_cj()))
    pieces=[];notes=[]
    for i in range(0,n,p['width']):
        q=file_cj(i);m=get(q.with_suffix('.json'))
        assert sha(q)==m['sha'] and m['design']==sig and m['off']==i
        assert m['n']==p['width'] and m['assays']==m['n']*2*26*3*20
        assert m['checks']<1.e-9 and m['money']<1.e-10 and len(m['collector'])==4
        for u in m['collector']:assert u['diff']<1.e-9 and u['updates']==264
        notes.append(m)
        with np.load(q) as a:pieces.append({k:a[k] for k in a.files})
    out={}
    for k in pieces[0]:
        pieces_k=[x[k] for x in pieces]
        out[k]=np.mean(pieces_k,0) if '_local' in k else np.concatenate(pieces_k)
        assert np.isfinite(out[k]).all()
    return out,notes
def produce_cj(x,t,rec):
    record=[];cost=[];sites=[];a={};u={}
    for j,(p,k) in enumerate(SOURCES):
        origin=dict(exposure=t,recipient=rec,history=j,hunter=p,prey=k)
        code=f'{rec}_{t}_{j}'
        v=x[code+'_body'];b=x[code+'_account'];r=x[code+'_local'];q=x[code+'_local_account']
        assert v.shape[1:]==(len(arms(j)),2,len(BODY))
        assert r.shape[2:]==(8,len(BODY))
        np.testing.assert_allclose(v.mean(0),r.mean(2),rtol=5.e-13,atol=1.e-10)
        np.testing.assert_allclose(b.mean(0),q.mean(1),rtol=5.e-13,atol=1.e-10)
        np.testing.assert_array_equal(v[:,4,1],v[:,5,1])
        if rec=='new':
            for g,w in [('f',40),('r',30)]:
                assert np.all(v[...,BODY.index(g+'_count')]==w)
        np.testing.assert_allclose(v[:,1,:,BODY.index('actual_unique')]-b[...,0],b[...,9],atol=5.e-10)
        np.testing.assert_allclose(v[:,1,:,BODY.index('total_direct')]-b[...,3],b[...,10],atol=5.e-8)
        np.testing.assert_allclose(v[:,1,:,BODY.index('focal_direct')]-b[...,6],b[...,11],atol=5.e-8)
        for i,branch in enumerate(arms(j)):
            a[j,branch]=v[:,i]
            for idx,mind in enumerate(LEVELS):
                row=origin|dict(branch=branch,controller=mind)
                record.append(row|dict(zip(BODY,v[:,i,idx].mean(0))))
                for loc,c in enumerate(KEYS):
                    sites.append(row|dict(region=c)|dict(zip(BODY,r[i,idx,loc])))
        for idx,mind in enumerate(LEVELS):
            cost.append(origin|dict(controller=mind)|dict(zip(ACCOUNT_CJ,b[:,idx].mean(0))))
        u[j]=b
        if rec=='new' and j==0:
            np.testing.assert_allclose(x[code+'_independent'][...,2],x[code+'_independent'][...,0]-x[code+'_independent'][...,1],rtol=0.,atol=1.e-11)
    return a,u,record,cost,sites
def estimate_cj(t,rec,a,u):
    primary=[];detail=[];pair=[]
    def describe(name,model,metric,v,test=False):
        q=dict(exposure=t,recipient=rec,estimand=name,branch=model,outcome=metric)
        h=q|linear(v,1)|dict(sd0=int(np.std(v)==0.),positive=int(np.sum(v>0.)),negative=int(np.sum(v<0.)))
        detail.append(h)
        if test and t==247 and rec=='new':
            e=linear(v,12)
            active=int(e['mcse']>0 and (e['low']>0 or e['high']<0))
            primary.append(h|e|dict(resolved=active))
            pair.append(v)
    def D(v):return v[:,0]-v[:,1]
    def R(d):return (d[0]-d[1])-(d[2]-d[3])
    for i,metric in enumerate(BODY):
        show=metric in ('f_matches','f_direct')
        for branch in BRANCH:
            raw=[a[j,branch][:,:,i] for j in range(4)]
            benefit=[D(v) for v in raw]
            describe('L_reference',branch,metric,benefit[0])
            describe('L_active_link',branch,metric,benefit[0]-benefit[1])
            describe('L_paid_link',branch,metric,benefit[2]-benefit[3])
            describe('R',branch,metric,R(benefit),show and branch in ('M','A','F'))
            for ix,policy in enumerate(LEVELS):
                describe('R_level_'+policy,branch,metric,R([w[:,ix] for w in raw]))
        markers=a[0,'C'][:,:,i]-a[0,'S'][:,:,i]
        assert not markers[:,1].any()
        describe('L_markers','C-S',metric,D(markers),show)
        describe('paid_control','C-S',metric,markers[:,1],metric=='f_direct')
        describe('L_diagnostic','one-zero',metric,D(a[0,'one'][:,:,i])-D(a[0,'zero'][:,:,i]))
        describe('L_shuffle','F-B',metric,D(a[0,'F'][:,:,i])-D(a[0,'B'][:,:,i]))
    for i,k in enumerate(ACCOUNT_CJ):
        q=u[0][:,:,i]
        describe('settlement_active','A',k,q[:,0],k=='d_unique')
        describe('settlement_paid','A',k,q[:,1],k=='d_unique')
        describe('settlement_L','A',k,D(q),k=='d_unique')
        for j in range(1,4):
            describe('settlement_'+str(j)+'_L','A',k,D(u[j][:,:,i]))
    return primary,detail,pair
def score_cj(n=4096,write=True):
    if n!=4096:assert not write and n%128==0
    x,notes=pull_cj(n)
    plan=recipe_cj()
    rows=[];desc=[];points=[];site=[];cohort=[];posterior=[];mx=0.
    for t,rec in product(STAGES_CJ,RECIPIENTS):
        a,u,r,c,s=produce_cj(x,t,rec)
        v,d,p=estimate_cj(t,rec,a,u)
        rows+=v;desc+=d;points+=p;site+=s;cohort+=r;posterior+=c
        mx=max(mx,max(abs(a[j,'C'][:,1]-a[j,'S'][:,1]).max() for j in range(4)))
    assert len(rows)==12 and len(points)==12 and mx==0.
    for r in rows:print(r['estimand'],r['branch'],r['outcome'],*(round(float(r[k]),8) for k in ('estimate','low','high')),flush=True)
    y=np.stack(points,1)
    if write:
        for name,g in [('tests',rows),('estimates',desc),('regions',site),('cohorts',cohort),('posterior',posterior)]:dump(ROUTE/(name+'.csv'),g)
        np.savez_compressed(ROUTE/'paired.npz',keys=SEED+250*100000+np.arange(n),values=y)
        info=dict(histories=n,reused=4*n,new_histories=0,assays=sum(u['assays'] for u in notes),
          opportunities=sum(x['slots'] for x in notes),strikes=int(sum(sum(x['sign_counts']) for x in notes)),control=mx,
          food=max(q['checks'] for q in notes),conditional=max(q['money'] for q in notes),
          replay=max(h['diff'] for q in notes for h in q['collector']),resolved=sum(u['resolved'] for u in rows))
        assert info['assays']==n*2*26*3*20
        put(ROUTE/'audit.json',info)
        print(info,flush=True)
    return rows,desc,cohort,posterior,y
if __name__=='__main__':score_cj()
