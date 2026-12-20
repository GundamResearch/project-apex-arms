"""CS2. Comparative evidence and the separate transverse-geometry calculation."""
from cranial_audit import *
from arm_prior import Fit,tree_covariance
from scipy.stats import t
from scipy.optimize import minimize_scalar
import itertools
CS=PATH/'shape'
TYR=['Tyrannosaurus_rex','Tarbosaurus_bataar','Gorgosaurus_libratus','Daspletosaurus_torosus']
TYPES=['mTemp','mQuad','mPt']
def covariance():
    raw=P4.read_text()
    tr=dict(re.findall(r'^\s*(\d+)\s+(\w+)',raw,re.M))
    C=tree_covariance(raw.split('[&R] ')[1].splitlines()[0])
    assert len(tr)==len(C)==len(set(tr.values()))==92
    assert np.linalg.eigvalsh(C).min()>0.
    return C.rename(index=tr,columns=tr)
def inputs_all():
    intact()
    a=pd.read_excel(P3).set_index('Taxon')
    b=pd.read_excel(P3,sheet_name='PCSA_DrySkull').set_index('Taxon')
    j=pd.read_excel(P9,sheet_name='BiteForce_DrySkull').set_index('Taxon')
    assert not set(a.dropna().index)&set(b.index)
    assert len(a.dropna())==39 and len(b)==20 and len(j)==19
    e=a.dropna().copy()
    direct=sum(j[k]*j['m_'+k] for k in TYPES)*.60
    alt=j.BiteForce_Anterior*j.b_Ant
    q=j.BiteForce_Posterior*j.b_Post
    discrepancy=np.maximum(abs(direct/alt-1.),abs(direct/q-1.))
    assert discrepancy.max()<1.e-12
    eq=pd.DataFrame(dict(direct_Nmm=direct,anterior_Nmm=alt,posterior_Nmm=q,relative=discrepancy))
    eq.to_csv(CS/'moments.csv')
    assert (b.loc[j.index,TYPES]-j[TYPES]).abs().max().max()<1.e-10
    zones={}
    for basis in ['in_sheet','alternate']:
        m=b.copy();k=j.copy()
        if basis=='alternate':
            m[['L_Sk','W_Sk']]=a.loc[m.index,['L_Sk','W_Sk']]
            k[['L_Sk','W_Sk']]=b.loc[k.index,['L_Sk','W_Sk']]
        k['anterior']=k.BiteForce_Anterior
        k['posterior']=k.BiteForce_Posterior
        for label,v in dict(living=e,extinct=m,combined=pd.concat([e,m]),forces=k).items():
            if basis=='alternate' and label=='living':continue
            v=v.copy();v['area']=v[TYPES].sum(axis=1);v['tyr']=v.index.isin(TYR)
            v['ratio']=v.W_Sk/v.L_Sk
            assert v.notna().all().all() and len(v)==v.index.nunique()
            zones[basis,label]=v
    return zones
def fit(d,C,y,method,scale):
    n=len(d)
    A=C.loc[d.index,d.index].to_numpy()
    X=np.log(d[['L_Sk','ratio']].to_numpy())
    Y=np.log(d[y].to_numpy())
    if scale=='isometric':
        Y-=2*X[:,0]
        X=X[:,1:]
    elif scale=='width_only':X=np.log(d.W_Sk.to_numpy())[:,None]
    fixed={'independent':0.,'no_covariance':0.,'tree':1.,'estimated':None}[method]
    if method=='independent':A=np.eye(n)
    sol=Fit(A).solve(X,Y,lower=0.,fixed=fixed)
    X=np.c_[np.ones(n),X]
    k=X.shape[1]
    lam=sol['lam']
    # A second implementation using Cholesky whitening and a grid to check interior minima.
    def score(gamma,report=False):
        L=np.linalg.cholesky(gamma*A+(1-gamma)*np.diag(A.diagonal()))
        B=np.linalg.solve(L,X)
        target=np.linalg.solve(L,Y)
        Q,R=np.linalg.qr(B,mode='reduced')
        beta=np.linalg.solve(R,Q.T@target)
        v=target-B@beta
        rss=v@v
        if not report:return n*np.log(rss/n)+2*np.log(L.diagonal()).sum()
        return beta,np.sqrt(np.linalg.inv(B.T@B)[-1,-1]*rss/(n-k))
    if fixed is None:
        optimum=score(lam)
        grid=np.linspace(0.,1.,33)
        ygrid=[score(u) for u in grid]
        if min(ygrid)<optimum-1e-7:
            i=int(np.argmin(ygrid))
            g=minimize_scalar(score,method='bounded',bounds=(grid[max(0,i-1)],grid[min(i+1,len(grid)-1)]))
            lam=min([grid[i],g.x],key=score)
            sol=Fit(A).solve(X[:,1:],Y,fixed=lam)
    beta,se=score(lam,True)
    err=max(np.max(abs(beta-sol['beta'][:,0])),abs(se-sol['stderr'][0]))
    assert err<1.e-6,err
    delta=t.ppf(.975,n-k)*se
    return dict(n=n,lambda_est=lam,intercept=beta[0],size_slope=beta[1] if scale=='free' else (2. if scale=='isometric' else ''),
       slope=beta[-1],se=se,lo=beta[-1]-delta,hi=beta[-1]+delta,code_delta=err,max_WL=d.ratio.max(),min_WL=d.ratio.min())
def compare():
    CS.mkdir(parents=True,exist_ok=True)
    C=covariance();panels=inputs_all()
    rows=[];loo=[];pred=[];frames=[]
    for (basis,sample),d in panels.items():
        frames.append(d.reset_index().assign(basis=basis,sample=sample))
        for y in (['anterior','posterior'] if sample=='forces' else ['area']+TYPES):
            if basis=='alternate' and y in TYPES:continue
            for omit in ([False,True] if d.tyr.any() else [False]):
                u=d[~d.tyr] if omit else d
                for method in ['independent','no_covariance','estimated','tree']:
                    for scale in ['isometric','free','width_only']:
                        info=dict(basis=basis,group=sample,target=y,excluded_T=int(omit),method=method,scale=scale)
                        b=fit(u,C,y,method,scale);rows.append(info|b)
                        if omit and scale=='free':
                            for ix,g in d[d.tyr].iterrows():
                                p=np.exp(b['intercept']+b['size_slope']*np.log(g.L_Sk)+b['slope']*np.log(g.ratio))
                                pred.append(info|dict(test=ix,observed=g[y],trend=p,errlog=np.log(p/g[y])))
                        if not omit and method=='estimated' and scale=='free' and y not in TYPES:
                            for tax in u.index:
                                loo.append(info|dict(left_out=tax)|fit(u.drop(tax),C,y,method,scale))
    dump(CS/'models.csv',rows);dump(CS/'leave.csv',loo);dump(CS/'tyrannosaurids.csv',pred)
    pd.concat(frames,ignore_index=True).to_csv(CS/'panels.csv',index=False)
    q=pd.DataFrame(rows)
    print(q.query("target in ('area','anterior','posterior') and scale=='free' and method=='estimated' and excluded_T==0")[[
        'basis','group','target','n','size_slope','slope','lo','hi','lambda_est']].round(3).to_string(index=False))
def ingredients(root=PATH/'book'/'reference.csv'):
    x=pd.read_csv(root)
    w=x.vertical_N*x.first_arm_cm;w/=w.sum()
    a=np.minimum(x.ratio,1.).to_numpy()**2
    return w.to_numpy(),a
def affine(b,lateral,w,y2):
    h=y2+lateral*(1.-y2)
    B=np.asarray(b)[...,None]
    return np.sum(w*B**3/(1.+(B*B-1.)*h),axis=-1)
def geometry():
    x=pd.read_csv(PATH/'book'/'reference.csv')
    w,y2=ingredients()
    assert np.argmax(x.ratio)==6 and (x.ratio>1).sum()==1
    b=np.exp(np.linspace(-.27,.25,521))
    cols=dict(log_b=np.log(b),b=b,width_blind=b*0.+1.,area=b**2)
    deriv={}
    for k,frac in [('lateral',1.),('mixed',.5),('longitudinal',0.)]:
        V=affine(b,frac,w,y2)
        # Explicitly transform 3D vectors, recalculate fibre length,
        # available contractile area and angle to the vertical.
        lengths=x.length_cm.to_numpy()
        R=np.column_stack([np.sqrt((1.-frac)*(1.-y2)),np.sqrt(y2),np.sqrt(frac*(1.-y2))])
        endpoints=lengths[:,None]*R
        P=endpoints[None,:,:]*np.column_stack([np.ones_like(b),b,b])[:,None,:]
        norm=np.linalg.norm(P,axis=-1)
        y=P[:,:,1]/norm
        ratio_area=b[:,None]**2*lengths/norm
        projected=ratio_area*y/np.sqrt(y2)
        force=projected*x.vertical_N.to_numpy()
        M=(force@x.first_arm_cm)/(x.vertical_N@x.first_arm_cm)
        err=max(abs(M-V))
        assert err<1.e-13
        deriv[k]=np.sum(w*(3.-2.*(y2+frac*(1.-y2))))
        diff=(affine(np.exp(1.e-5),frac,w,y2)-affine(np.exp(-1.e-5),frac,w,y2))/2.e-5
        assert abs(diff-deriv[k])<1.e-8
        cols[k]=V
        print(k,'derivative',deriv[k],'ends',V[0],V[-1],'err',err)
    assert max(abs(cols['lateral']-b))<1.e-13
    assert np.max(abs(cols['area']-cols['lateral'])-abs(cols['area']-cols['longitudinal']))>0.
    positive=b>1
    assert np.all(cols['longitudinal'][positive]<b[positive]**2)
    assert np.all(cols['longitudinal'][~positive]>=b[~positive]**2-1.e-12)
    pd.DataFrame(cols).to_csv(CS/'shape_factors.csv',index=False)
    put(CS/'fibres.json',dict(y2=y2.tolist(),weights=w.tolist(),exponents=deriv,clip_group=x.muscle.iloc[6],
       clip_ratio=x.ratio.iloc[6],convention='Retain the S1 vertical force, clamp only cosine in the shape derivative.'))
if __name__=='__main__':
    compare();geometry()