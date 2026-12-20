"""Checks on the labelled empirical comparison. See protocol/59b_components.md."""
from arm_prior import *
from scipy.stats import t
def fieller(r):
    # numerator = -b_arm, denominator = b_skull-b_arm
    u=-r['b_arm'];v=r['b_ratio']
    w=r['se_arm']**2
    y=w-r['sigma_at_beta']
    z=r['se_ratio']**2
    assert abs(z-(w+r['se_skull']**2-2*r['sigma_at_beta']))<1e-10
    h=t.ppf(.975,r['n']-3)**2
    a=v**2-h*z;b=2*(h*y-u*v);c=u*u-h*w
    D=b*b-4*a*c
    if D<=0:return dict(kind='all' if a<0 else 'empty',left='',right='')
    assert abs(a)>1e-19
    m,M=sorted([(-b+j*np.sqrt(D))/(2*a) for j in (-1,1)])
    return dict(kind='between' if a>0 else 'outside',left=m,right=M)
def variants(a):
    z=pd.read_csv(T/'scherer_SI_File_S8.csv',index_col=0).iloc[:83]
    assert np.all(z.index==a.index)
    h=z.iloc[:,1];f=z.iloc[:,-1];j=z.iloc[:,11]
    def scale(v):return 1+9*(v-v.min())/(v.max()-v.min())
    for label,x in [('reciprocal',1/h),('log_reciprocal',np.log10(1/h)),('direct',j),('log_direct',np.log10(j))]:
        for source,y in [('force',f),('log_force',np.log10(f))]:
            d=a.copy()
            d['crs']=d.width+d.fusion+scale(y)+scale(x)
            if label=='log_reciprocal' and source=='log_force':
                assert max(abs(d.crs-a.crs))<1e-11
            yield label,source,d
def alternative(a,b,c):
    r=[]
    for label,x in [('S9',a.crs)]+[(k,a[k]) for k in ['width','dv','hd','bite','fusion']]+[('drop_'+k,a.crs-a[k]) for k in ['width','dv','bite','fusion']]:
        d=a.copy();d.crs=x
        q=split(d,c,label,lambdas=('ML',))[0]
        r.append(dict(**q,**fieller(q)))
    for name,mode in taxa().items():
        d=b if name.startswith('lengths') or name=='complete' else a
        for q in split(d[mode],c,name):
            r.append(dict(**q,**fieller(q)))
        q=split(d[mode],pd.DataFrame(np.eye(len(a)),index=a.index,columns=a.index),name,lambdas=(0.,))[0]
        q['fit']='OLS'
        r.append(dict(**q,**fieller(q)))
    return r
def main():
    a,b,c=data()
    v=[]
    for k,j,d in variants(a):
        s=replication(d,c)
        for r in s.loc[(s['mode']=='free')&s.model.str.contains('c')].to_dict('records'):
            v.append(dict(shape=k,force=j,**r))
    dump(A/'diagnostic.csv',v)
    rows=alternative(a,b,c);dump(A/'intervals.csv',rows)
    q=rows[0];l=q['lam']
    V=c.to_numpy()*l+np.diag(np.diag(c))*(1-l)
    L=np.linalg.cholesky(V)
    X=np.column_stack([np.ones(len(a)),np.log(a.mass),a.crs])
    Y=np.array([np.log(a.skull),np.log(a.arm)]).T
    IX=np.linalg.solve(L,X);IY=np.linalg.solve(L,Y)
    Q,R=np.linalg.qr(IX)
    e=np.linalg.solve(R,Q.T@IY)
    cmp=float(np.max(np.abs(e[-1]-[q['b_skull'],q['b_arm']])))
    assert cmp<1e-11
    out=dict(direct_QR_delta=cmp,primary=q,variants_all8_matched=int((pd.DataFrame(v).groupby(['shape','force']).within.sum()==8).sum()))
    put(A/'audit.json',out)
    print(out)
if __name__=='__main__':main()