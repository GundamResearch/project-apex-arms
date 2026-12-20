"""Histological clock sensitivity. Re-evaluate published summaries and cross-fit raw series.
See protocol/04_growth.md. No split is a blind validation and no true ages are observed.
"""
from io_apex import *
import openpyxl,zipfile
from lxml import etree as ET
from scipy.optimize import least_squares,brentq
import numpy as np,pandas as pd
from functools import lru_cache
BETA=2.754
ALPHA=-.683
ORDER=['A','NoM','NoX','NoXM']
DEST=OUT/'observations'
def mass(circ):
    return 10.**(BETA*np.log10(circ)+ALPHA-3.)
def curve(t,a,b,c):
    u=np.exp(np.clip(b**2*(np.asarray(t)-c),-70.,35.))
    return -a*np.expm1(-u)
def when(radius,a,b,c,clamp=True):
    x=np.asanyarray(radius)/a
    if not clamp and np.any((x<=0)|(x>=1)):raise ValueError('outside')
    return c+np.log(-np.log1p(-np.clip(x,1.e-9,1-1.e-9)))/b**2
def size_fraction(t,variant='A'):
    par=params()[variant]
    return (curve(t,*par)/par[0])**BETA
def clock(frac,variant='A'):
    par=params()[variant]
    return when(par[0]*np.power(frac,1./BETA),*par)
@lru_cache(maxsize=1)
def params_offsets():
    tab={}
    for fileid in [29,30]:
        with zipfile.ZipFile(RAW/f'peerj-14-20469-s0{fileid}.docx') as f:
            t=ET.fromstring(f.read('word/document.xml'))
        for tr in t.xpath('//*[local-name()="tr"]'):
            z=[''.join(e.itertext()).strip() for e in tr.xpath('./*[local-name()="tc"]')]
            if z[0]=='Variant':continue
            if z[0]:
                assert z[0] in ORDER and 'Extreme Value 3' in z[1]
                tab[z[0]]=row={}
            row[z[2].replace('UNNM','USNM')]=float(z[3].replace(',',''))
    return tab
@lru_cache(maxsize=1)
def params():
    return {v:tuple(row[key] for key in ('a','b','c')) for v,row in params_offsets().items()}
def target_table(i):
    t=ET.parse(str(RAW/'PMC12811967.1.xml'))
    return [[''.join(k.itertext()).replace(',','').strip() for k in tr] for tr in t.findall('.//table-wrap')[i-1].findall('.//tr')]
def republished():
    tab=target_table(6)
    z=target_table(4)
    assert tab[0][2:]==['Variant '+v for v in ORDER]
    table4=[]
    for i in [3,4,5]:
        for j,name in enumerate(('Trex1 A','Trex1 NoXM','Trex2 A','Trex2 NoXM')):
            c=float(z[i][j-4]);m=float(z[i+4][j-4]);q=mass(c)
            table4.append(dict(dataset=name,level=z[i][1 if i==3 else 0],circ_mm=c,kg_reported=m,kg_predicted=q,ratio=q/m))
    u=brentq(lambda z:z-1-(BETA-1)*z/np.expm1(z),1.,10.)
    def rates(t,a,b,c):
        r=np.exp(b**2*(t-c))
        C=curve(t,a,b,c)
        slope=b**2*a*r*np.exp(-r)
        return slope,slope*mass(C)*BETA/C,slope*100/C,BETA*slope*100/C
    out=[]
    for k,v in enumerate(ORDER):
        a,b,c=params()[v]
        tm=c+np.log(u)/b**2
        for i,(point,t) in enumerate(zip(['mm','kg','pct_circ','pct_kg'],[c,tm,0.,0.])):
            q=rates(t,a,b,c)[i]
            pr=float(tab[2*i+1][k+2].strip('%'))
            age=float(tab[2*i+2][k+2])
            out.append(dict(variant=v,metric=point,a=a,b=b,c=c,kg_asymptote=mass(a),max_printed=pr,max_recalculated=q,ratio=q/pr,age_printed=age,age_recalculated=t,age_error=t-age))
    return pd.DataFrame(out),pd.DataFrame(table4)
def get_long():
    tab=params_offsets()
    with (RAW/'peerj-14-20469-s025.xlsx').open('rb') as h:
        wb=openpyxl.load_workbook(h,data_only=True)
    rows=[]
    for name in list(tab['A'])[3:]:
        for j,row in enumerate(wb[name].values):
            note,k,r,c=row[:4]
            if not isinstance(k,(float,int)):continue
            keepM=isinstance(r,(float,int))
            keepX='XPL' not in (note or '')
            rows.append(dict(specimen=name,row=j+1,note=note or '',number=int(k),y=c,A=True,NoM=keepM,NoX=keepX,NoXM=(keepX and keepM),NoX_alt=(keepX or 'Multiplet' in note)))
    x=pd.DataFrame(rows)
    for v in [*ORDER,'NoX_alt']:
        x['t_'+v]=np.where(x[v],x.groupby('specimen',sort=False)[v].cumsum()-1,np.nan)
    return x
def fit(x,v,loss='linear'):
    a=x[x[v]&x.y.notna()].reset_index(drop=True)
    grp,spec=pd.factorize(a.specimen,sort=False)
    ref=np.argmin([a[a.specimen==s].y.iloc[0] for s in spec])
    # Recenter the model, letting offsets move freely about a single reference.
    t=a['t_'+v].values
    y=a.y.values
    def fun(theta,detail=False):
        starts=np.insert(theta[3:],ref,0.)
        p=curve(t+starts[grp],*theta[:3])
        if detail:return dict(zip(spec,starts))
        return np.log(p/y)
    def jac(theta):
        a,b,c=theta[:3]
        shift=t+np.insert(theta[3:],ref,0.)[grp]-c
        u=np.exp(np.clip(b**2*shift,-70.,35.))
        k=u/np.expm1(np.minimum(680.,u))
        jp=np.column_stack([np.full(len(t),1/a),k*2*b*shift,-k*b**2])
        part=np.eye(len(spec))[grp]*((k*b**2)[:,None])
        return np.column_stack([jp,np.delete(part,ref,axis=1)])
    # Use data-only starting values for held-out models. The transformation
    # fixes time origin, so the specific nominal reference does not constrain fitted rates.
    first=np.array([a[a.specimen==s].y.iloc[0] for s in spec])
    seed=when(first,560.,.32,19.)
    starts=[np.r_[560.,.32,19.-seed[ref],np.delete(seed-seed[ref],ref)]]
    starts.append(np.r_[630.,.27,23.,np.delete(np.zeros(len(spec)),ref)])
    bounds=(np.r_[300.,.10,-70.,np.full(len(spec)-1,-110.)],np.r_[1800.,.75,100.,np.full(len(spec)-1,110.)])
    def solve(init):
        return least_squares(fun,init,jac=jac,loss=loss,f_scale=.04,bounds=bounds,ftol=1.e-12,gtol=1.e-12,xtol=1.e-12)
    alt=[solve(y0) for y0 in starts]
    res=min(alt,key=lambda r:r.cost)
    if not res.success:raise ValueError('nonconvergence')
    e=fun(res.x)
    return res.x[:3],dict(free_estimates=len(res.x),n=len(a),rms_log=float(np.mean(e**2)**.5),max_abs_log=float(abs(e).max()),fit_bound=bool(res.active_mask.any()),max_start_cost_gap=float(abs(alt[0].cost-alt[-1].cost))),fun(res.x,True)
def cv(x):
    results=[];rows=[];shifts=[]
    for v in ORDER+['NoX_alt']:
        for loss in ('linear','soft_l1'):
            for test in [None,*x.specimen.unique()]:
                train=x if test==None else x[x.specimen!=test]
                abc,info,offsets=fit(train,v,loss)
                results.append(dict(variant=v,loss=loss,test=test or 'refit',a=abc[0],b=abc[1],c=abc[2],**info))
                if test==None:
                    for s,o in offsets.items():shifts.append(dict(variant=v,specimen=s,loss=loss,reanalysis=o,published=params_offsets()[v.split('_')[0]][s]))
                    continue
                # Simple trend control. Demean within each training specimen.
                other=train[train[v]&train.y.notna()].copy()
                other['logy']=np.log(other.y)
                ll=other[['logy','t_'+v]]-other.groupby('specimen')[['logy','t_'+v]].transform('mean')
                slope=ll.logy@ll['t_'+v]/(ll['t_'+v]@ll['t_'+v])
                hold=x[(x.specimen==test)&x.NoXM&x.y.notna()]
                for method,j in [('first',0),('mid',(len(hold)-1)//2)]:
                    a,b=hold.iloc[j],hold.iloc[-1]
                    t0=when(a.y,*abc)
                    lag=b['t_'+v]-a['t_'+v]
                    q=curve(t0+lag,*abc)
                    rows.append(dict(variant=v,specimen=test,loss=loss,origin=method,first=a.number,last=b.number,lag=lag,origin_mm=a.y,obs=b.y,pred=q,error=np.log(q/b.y),log_linear=np.log(a.y/b.y)+lag*slope,no_change=np.log(a.y/b.y),unsupported_start=bool(a.y>=abc[0]),unsupported_end=bool(b.y>=abc[0])))
    return pd.DataFrame(rows),pd.DataFrame(results),pd.DataFrame(shifts)
def run():
    r,b=republished()
    x=get_long()
    cvrows,fits,offsets=cv(x)
    t=target_table(5)
    ns=[152,127,130,105]
    assert [int(t[i][3]) for i in [5,9,13]]==[105,127,130]
    audit=[]
    for name,n in zip(ORDER+['NoX_alt'],ns+[130]):
        u=x[x[name]]
        audit.append(dict(variant=name,table5=n,marks=len(u),measured=len(u.dropna(subset='y')),missing=int(u.y.isna().sum()),series=int(u.specimen.nunique())))
    s=cvrows.groupby(['loss','origin','variant'],sort=False)
    cvsum=s[['error','log_linear','no_change']].agg(lambda t:float(t.abs().median())).join(s[['unsupported_start','unsupported_end']].sum()).reset_index()
    time=np.arange(0,51,.1)
    curves=pd.concat([pd.DataFrame(dict(variant=v,relative_time=time,circ_mm=curve(time,*abc),mass_fraction=size_fraction(time,v),kg=mass(curve(time,*abc)))) for v,abc in params().items()])
    for name,df in {'table6':r,'table4':b,'audit':pd.DataFrame(audit),'curves':curves,'marks':x,'fits':fits,'cv':cvrows,'summary':cvsum,'offsets':offsets}.items():
        DEST.mkdir(parents=True,exist_ok=True)
        df.to_csv(DEST/('growth_'+name+'.csv'),index=False)
    ans={'max_rel_rate_error':float(abs(r.ratio-1).max()),'max_t_error':float(r.age_error.abs().max()),'max_mass_error_table4':float(abs(b.ratio-1).max()),'marks':audit,'origins_bad':int(cvrows.unsupported_start.sum()),'clock':{k:[float(clock(f,k)) for f in [.10,.5,.95]] for k in ORDER}}
    print(ans)
    print(cvsum.iloc[:5].to_string(index=False))
    put(DEST/'growth.json',ans)
if __name__=='__main__':run()
