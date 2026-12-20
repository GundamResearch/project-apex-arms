"""BY2. Descriptive comparison of directions in distinct length coordinates."""
from length_space import *
from traits_io import get
from itertools import product

def share(q,beta,factor=1.):
    if factor==1.:e=1.-beta*.5;f=1.+beta*.5
    else:
        e,f=np.expm1(np.log(factor)*np.array([1-beta*.5,1+beta*.5]))
    return q*f/(q*f+(1.-q)*e)
def critical(q,a):
    u=a*(1.-q);v=(1.-a)*q
    return 2*(u-v)/(u+v)
def cross(d,C,selected,modelrow):
    r=modelrow;mode=r['mode'];level=r['lam']
    x=d.loc[selected];A=C.loc[x.index,x.index].to_numpy()
    if mode=='iid':A=np.eye(len(x))
    B=level*A+(1-level)*np.diag(np.diag(A))
    G=np.linalg.inv(B)
    X=np.c_[np.ones(len(x)),np.log(x.mass)]
    P0=G-G@X@np.linalg.solve(X.T@G@X,X.T@G)
    Y=np.column_stack([np.log(x.geomean),x.logratio])
    m=Y.T@P0@Y
    white=np.linalg.solve(np.linalg.cholesky(B),np.c_[Y,X])
    res=white[:,:2]-white[:,2:]@np.linalg.lstsq(white[:,2:],white[:,:2],rcond=None)[0]
    assert abs(r['slope']-m[0,1]/m[0,0])<1.e-9
    assert np.max(abs(res.T@res-m))<1.e-8
    H=np.array([[.5,.5],[-1,1]])
    for sh,sr in product([0.,.01,.025,.05,.10,.20],repeat=2):
        D=H@np.diag(np.square([sh,sr]))@H.T
        assert abs(D[0,1]-(sr*sr-sh*sh)/2)<1.e-16
        Z=m-np.trace(P0)*D
        v=np.linalg.eigvalsh(Z).min()
        yield dict(group=r['group'],mode=mode,n=len(x),sH=sh,sR=sr,smallest_eigenvalue=v,
                   corrected=Z[0,1]/Z[0,0] if v>0 else np.nan,original=r['slope'])
def run():
    d,C=parse()
    base=pd.read_csv(BY/'scales.csv')
    tips=d.dropna(subset=['q','mass'])
    starts=base[base.stage=='start'].drop_duplicates(subset='q').set_index('scale').q.to_dict()
    fits=pd.read_csv(BY/'slopes.csv').query("term=='geomean'").to_dict('records')
    slopes=[]
    for r in fits:
        for v in ('slope','lo','hi'):slopes.append((r['group'],r['mode'],v,r[v]))
    slopes.append(('posthoc','comparator','slope',1.))
    cases=[]
    for qkey,q in starts.items():
        for rec in get(BY.parent/'proof.json')['records']:
            if rec['metric']!='alpha':continue
            a=float(rec['target']);b=critical(q,a)
            assert abs(share(q,b)-a)<1.e-13
            for group,mode,point,slope in slopes:
                for f in (1.,1.05,1.10,1.25):
                    ach=share(q,slope,f)
                    cases.append(dict(scale=qkey,q0=q,threshold=a,critical_beta=b,envelope=rec['name'],
                       excursion=float(rec['r']),group=group,mode=mode,point=point,beta=slope,
                       factor=f,addition_share=ach,excluded=ach<a))
    errors=[]
    for r in fits:
        if r['group']=='all':sel=tips.index
        elif r['group']=='unmarked':sel=tips[~tips.mark].index
        elif r['group']=='gt1t':sel=tips[tips.mass>1000].index
        else:continue
        errors.extend(cross(d,C,sel,r))
    a=pd.DataFrame(cases);z=pd.DataFrame(errors)
    a.to_csv(BY/'directions.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    z.to_csv(BY/'error_sensitivity.csv',index=False)
    ref=a.query("scale=='link' and group!='posthoc'")
    q=ref.query("envelope=='basis' & excursion==1")
    print(q.groupby('factor').agg(worst=('addition_share','max'),cut=('threshold','mean'),critical=('critical_beta','mean')))
    print(q.query("group=='all' and mode=='ML'").pivot(index='point',columns='factor',values='addition_share'))
    print(ref.query("point=='slope' and factor==1").groupby(['envelope','excursion']).agg(n_out=('excluded','sum'),n=('addition_share','size')))
    z0=z.query("group=='all' and mode=='ML'")
    print(z0.pivot(index='sH',columns='sR',values='corrected').round(4))
    put(BY/'mapping.json',dict(cases=len(a),error_cells=len(z),valid=int(z.corrected.notna().sum()),
        smallest_needed=float(q.critical_beta.min()),worst_upper=float(q.addition_share.max()),
        main=float(q.query("group=='all' & mode=='ML' & point=='slope' & factor==1").addition_share.item())))
if __name__=='__main__':run()
