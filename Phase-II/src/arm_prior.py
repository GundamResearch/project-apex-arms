"""PROJECT APEX · AZ. Comparative reanalysis at fixed, shared transformations.

No requirement for an R interpreter. Data and executable code of Scherer, Steell
& Upchurch (2026) are unmodified, enumerated separately in data/traits.csv.
"""
import re
import numpy as np
import pandas as pd
from functools import lru_cache
from scipy.stats import spearmanr,rankdata
from scipy.optimize import minimize_scalar
from traits_io import T,OUT,dump,put
A=OUT/'arm_prior'
P=T/'scherer_SI_File_S6.tre'
def tree_covariance(s):
    """Reader for the supplied labelled-tip Newick with unlabeled internals."""
    t=re.findall(r'[(),:;]|[^(),:;\s]+',s)
    i=0
    def parse():
        nonlocal i
        if t[i]=='(':
            i+=1
            nodes=[parse()]
            while t[i]==',':
                i+=1
                nodes.append(parse())
            assert t[i]==')'
            i+=1
            a=dict()
            for x in nodes:
                assert not set(x)&set(a)
                a.update(x)
        else:
            a={t[i]:{}}
            i+=1
        if t[i]==':':
            x=float(t[i+1])
            if x<0:raise ValueError('negative edge')
            for u in a.values():u[i]=np.sqrt(x)
            i+=2
        return a
    node=parse()
    assert t[i:]==[';']
    d=pd.DataFrame.from_dict(node,orient='index').fillna(0.)
    return d@d.T
@lru_cache(maxsize=1)
def data():
    a=pd.read_csv(T/'scherer_SI_File_S9.csv',index_col=0)
    b=pd.read_csv(T/'scherer_SI_File_S7.txt',sep='\t',index_col=0)
    cols=['tip','skull','dv','humerus','sfr','radius','meta','p1','p2','ungual','arm','mass','hd','width','fusion','bite']
    a.columns=cols+['crs']
    b.columns=cols[:1]+['specimen']+cols[1:]
    a=a.set_index('tip')
    b=b.set_index('tip').loc[a.index]
    for z in [a,b]:
        z['sum']=z[['humerus','radius','meta','p1','p2','ungual']].sum(axis=1,min_count=6)
        z['ratio']=z.skull/z.arm
        z['min_element']=z[['humerus','radius','meta','p1','p2','ungual']].min(axis=1)
    b['crs']=a.crs
    C=tree_covariance(P.read_text()).loc[a.index,a.index]
    assert np.min(np.linalg.eigvalsh(C))>0
    return a,b,C
class Fit:
    def __init__(self,C):
        self.d=1/np.sqrt(np.diag(C))
        self.ev,self.u=np.linalg.eigh(C*self.d[None,:]*self.d[:,None])
        self.P=self.u.T*self.d[None,:]
    def solve(self,X,y,lower=1e-6,fixed=None):
        X=np.asarray(X,dtype=np.float64)
        if X.ndim==1:X=X[:,None]
        n=len(X)
        X=np.column_stack([np.ones(n),X]);y=np.asarray(y,dtype=float)
        B=self.P@np.column_stack([X,y]);k=X.shape[1]
        def terms(l,full=False):
            den=1+l*(self.ev-1)
            U=B/np.sqrt(den[:,None])
            x=U[:,:k];z=U[:,k:]
            beta=np.linalg.lstsq(x,z,rcond=None)[0]
            e=z-x@beta
            rss=np.sum(e**2,axis=0)
            value=n*np.log(rss[0]/n)+np.sum(np.log(den))
            if not full:return value
            null=z-x[:,:1]@np.linalg.lstsq(x[:,:1],z,rcond=None)[0]
            r2=1-rss/np.sum(null**2,axis=0)
            V=np.linalg.inv(x.T@x)
            cov=V[-1,-1]*(e.T@e)/(n-k)
            return dict(beta=beta,stderr=np.sqrt(cov.diagonal()),cov=cov,r2=r2,lam=float(l),score=float(value),error=e)
        if fixed is None:
            res=minimize_scalar(terms,method='bounded',bounds=(lower,1.),options={'xatol':1e-10})
            l=min([lower,res.x,1.],key=terms)
        else:l=fixed
        return terms(l,True)
def replication(a,C):
    Z={'c':a.crs,'m':np.log10(a.mass),'s':np.log10(a.skull)}
    rows=[]
    for clade,indices,ref in [('S5',np.ones(len(a),bool),[.2407,.02741,.04736,.3113,.2909,.05688,.3141]),
        ('S7',~np.isin(np.arange(len(a)),np.arange(40,60)),[.3057,.08305,.1127,.3489,.3296,.1168,.3504])]:
        f=Fit(C.loc[indices,indices].values)
        for name,target in zip(['c','m','s','cm','cs','ms','cms'],ref):
            X=np.column_stack([Z[k][indices] for k in name])
            model=f.solve(X,a.sfr[indices])
            for tag,v in [('free',model),('S3_floor_if_c',f.solve(X,a.sfr[indices],lower=.877161 if name=='c' and clade=='S5' else 1e-6))]:
                r=v['r2'][0]
                rows.append(dict(table=clade,model=name,mode=tag,n=len(X),target=target,computed=r,delta=r-target,within=int(abs(r-target)<=.002),lam=v['lam']))
    return pd.DataFrame(rows)
def taxa():
    a,b,C=data()
    k=pd.DataFrame(index=a.index)
    k['all']=True
    k['exclude41to60']=~np.isin(np.arange(len(a)),np.arange(40,60))
    k['outside27to34']=~np.isin(np.arange(len(a)),np.arange(26,34))
    k['lengths']=b[['skull','mass','arm']].notna().all(axis=1)
    k['complete']=b[['skull','mass','arm','sum','dv','width','fusion','bite']].notna().all(axis=1)
    k['lengths_exclude41to60']=k['lengths']&k['exclude41to60']
    k['elements_nonnegative']=a.min_element>=0
    k['lengths_consistent']=k.lengths&(abs(b['sum']-b.arm)<=1)
    return k
def split(z,C,label,alt=False,lambdas=('ML',0.,1.)):
    f=Fit(C.loc[z.index,z.index].values)
    x=np.column_stack([np.log(z.mass),z.crs])
    h=np.log(z.skull);arm=np.log(z['sum'] if alt else z.arm)
    assert np.isfinite(arm).all()
    y=np.column_stack([h-arm,h,arm])
    rows=[]
    for l in lambdas:
        b=f.solve(x,y,fixed=None if l=='ML' else l)
        r=dict(set=label,total='sum' if alt else 'table',fit=l,lam=b['lam'],n=len(z))
        for j,key in enumerate(['ratio','skull','arm']):
            r['b_'+key]=b['beta'][-1,j]
            r['se_'+key]=b['stderr'][j]
            r['mass_'+key]=b['beta'][1,j]
        r['equality_error']=abs(r['b_ratio']-r['b_skull']+r['b_arm'])
        assert r['equality_error']<1e-10
        r['head_fraction']=r['b_skull']/r['b_ratio']
        r['arm_fraction']=-r['b_arm']/r['b_ratio']
        r['sigma_at_beta']=b['cov'][1,2]
        r['r2']=b['r2'][0]
        rows.append(r)
    return rows
def common(a,rng,B=10000):
    den=a.mass.values
    out=[]
    for name,x in [('crs',a.crs.values),('skull',a.skull.values)]:
        y=a.sfr.values
        def stat(u,v):
            a,b=[rankdata(i,axis=-1) for i in (u,v)]
            a-=a.mean(axis=-1,keepdims=True);b-=b.mean(axis=-1,keepdims=True)
            return np.sum(a*b,axis=-1)/np.sqrt(np.sum(a*a,axis=-1)*np.sum(b*b,axis=-1))
        x1,y1=[z[np.argsort(rng.random((B,len(z))),axis=1)] for z in (x,y)]
        q=stat(x1/den,y1/den)
        raw=stat(x,y);after=stat(x/den,y/den)
        out.append(dict(predictor=name,n=len(a),raw=raw,per_kg=after,perm_B=B,per_kg_null_median=np.median(q),
             per_kg_null_low=np.quantile(q,.025),per_kg_null_high=np.quantile(q,.975),at_least_as_large=int(np.sum(q>=after))))
    return out
def run():
    A.mkdir(parents=True,exist_ok=True)
    a,b,C=data()
    k=taxa()
    z=k.copy()
    for key,q in [('S7',b),('S9',a)]:
        for m in ('mass','skull','arm','sfr','sum','ratio','min_element','humerus','radius','ungual'):
            z[key+'_'+m]=q[m]
        z[key+'_rel_arm']=q.arm/867*(8462/q.mass)**(1/3)
        z[key+'_total_error']=q['sum']-q.arm
        z[key+'_ratio_error']=q['ratio']-q.sfr
    z['crs']=a.crs
    z.to_csv(A/'tips.csv')
    s=replication(a,C)
    s.to_csv(A/'replication.csv',index=False)
    summary=[]
    for label in k:
        q=(b if label in ('lengths','complete','lengths_exclude41to60','lengths_consistent') else a)[k[label]]
        summary.extend(split(q,C,label))
        if q['sum'].notna().all():summary.extend(split(q,C,label,True))
        else:summary.extend(split(q[q['sum'].notna()],C,label,True))
    dump(A/'components.csv',summary)
    repeats=[]
    for name in a.index:
        repeats+=split(a.drop(index=name),C,name,lambdas=('ML',))
    dump(A/'leave_one.csv',repeats)
    null=common(a,np.random.default_rng(1906743));dump(A/'shared_kg.csv',null)
    def numbers(z):
        q=z['sum']-z.arm;v=z.ratio-z.sfr
        return dict(n=len(z),nNegative=int((z.min_element<0).sum()),comparableTotals=int(q.notna().sum()),mismatch_1mm=int((abs(q)>1).sum()),
            comparableRatios=int(v.notna().sum()),mismatch_ratio01=int((abs(v)>.01).sum()))
    out=dict(S7=numbers(b),S9=numbers(a),sample=k.sum().to_dict(),tree_tips=len(tree_covariance(P.read_text())),
          reproduction=s[s['mode']=='free'].groupby('table').within.sum().to_dict(),replications_per_table=7,
          loo={v:[float(min(r[v] for r in repeats)),float(max(r[v] for r in repeats))] for v in ('b_arm','b_skull','arm_fraction')})
    put(A/'status.json',out)
    print(out)
if __name__=='__main__':run()