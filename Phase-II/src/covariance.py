"""Teplitsky et al. 2014, ten published avian covariance estimates.
All projections are stress axes only. No dinosaur genetic parameters.
"""
from io_apex import *
from functools import lru_cache
from scipy.linalg import eigh
from lxml import etree
from variation import reference
from mechanics import DISTAL
import pandas as pd,numpy as np,re
AV=RAW/'PMC3946496.1.xml'
ORDER=['Wing','Tarsus','Mass','Bill']
def text(t):
    return re.sub(r'\s+',' ',''.join(t.itertext())).strip().replace('−','-')
def entries(t):
    return [[text(c) for c in x] for x in t.findall('.//tr')]
@lru_cache(maxsize=1)
def matrices():
    r=etree.parse(AV,parser=etree.XMLParser(resolve_entities=False,no_network=True))
    tab={x.findtext('label'):entries(x) for x in r.findall('.//table-wrap')}
    rows=[];sets={};stats=[]
    for i in [3,4,5]:
        u=tab['Table '+str(i)]
        for j,label in enumerate(u[0][1:]):
            H=np.full([3,4,4],np.nan)
            assert u[1][1+j*3]=='posterior mode'
            for v in u[2:]:
                dims=v[0].split(':')
                a=ORDER.index(dims[0]);b=ORDER.index(dims[-1])
                h=np.array(v[1+j*3:4+j*3],float)
                H[:,a,b]=H[:,b,a]=h*.01
                rows.append(dict(table=i,group=len(sets),population=label,element=v[0],mode_100=h[0],low_100=h[1],high_100=h[2]))
            assert np.isfinite(H).all()
            G=H[0]
            vals,Q=eigh(G)
            if vals[0]<=0:raise ValueError('not positive definite')
            exp=tab['Table 6'][len(sets)+1]
            assert exp[0].replace('-',' ')==label.replace('-',' ')
            e1=float(exp[2].split(' ')[0]);f1=float(exp[1].split(' ')[0]);w=np.array(exp[3:],float)
            g=Q[:,-1]*np.sign(Q[2,-1])
            deg=np.degrees(np.arccos(np.clip(g@w/np.linalg.norm(w),-1.,1.)))
            stats.append(dict(group=len(sets),population=label,min_eigenvalue=vals[0],first=vals[-1]*100,reported_first=e1,
                  explained=vals[-1]/vals.sum()*100,reported_explained=f1,angle_deg=deg,
                  **dict(zip(['loading_'+v for v in ORDER],g))))
            sets[label]=G
    assert len(sets)==10
    return sets,pd.DataFrame(rows),pd.DataFrame(stats)
def proxies(distal=DISTAL):
    """Length proxies are intentionally non-homologous sensitivity cases.
    Identity is the reference independent-coordinate comparison.
    """
    sd=reference()[0]
    names={'diagonal':np.diag(sd**2)}
    for i,M in enumerate(matrices()[0].values()):
        # Raw sequence: mass, bill length, tarsus length. Small relative variation
        # is used as the first-order approximation to log variation.
        idx=[2,3,1]
        A=M[np.ix_(idx,idx)]
        T=np.array([[1,0,0],[-1/3,1,0],[-1/3-distal,0,1]])
        B=T@A@T.T
        def corr(z):
            d=np.sqrt(np.diag(z))
            return z/np.outer(d,d)*np.outer(sd,sd)
        names[f'absolute_{i}']=B
        names[f'residual_{i}']=corr(B)
        names[f'rawcorr_{i}']=corr(A)
    for G in names.values():np.linalg.cholesky(G)
    return names
def run():
    folder=OUT/'observations';folder.mkdir(exist_ok=True,parents=True)
    G,rows,eigen=matrices()
    rows.to_csv(folder/'bird_table.csv',index=False)
    eigen.to_csv(folder/'bird_gmax.csv',index=False)
    a=[]
    for label,g in proxies().items():
        sd=np.sqrt(np.diag(g))
        d=g/np.outer(sd,sd)
        a.append(dict(method=label,**dict(zip(['sd_x','sd_h','sd_z'],sd)),xh=d[0,1],xz=d[0,2],hz=d[1,2],
                    dhead=g[0,1]/g[0,0],dleg=g[0,2]/g[0,0],**dict(zip(['Gxx','Gxh','Gxz','Ghh','Ghz','Gzz'],g[np.triu_indices(3)]))))
    dump(folder/'bird_projections.csv',a)
    print(eigen[['population','first','reported_first','explained','reported_explained','angle_deg']].round(4).to_string(index=False))
    put(folder/'bird_gmax.json',dict(entries=len(rows),populations=len(G),min=float(eigen.min_eigenvalue.min()),
        median_angular_difference=float(eigen.angle_deg.median()),max_angle=float(eigen.angle_deg.max()),
        median_error_fraction_pt=float((eigen.explained-eigen.reported_explained).abs().median())))
if __name__=='__main__':run()