"""BY1. Measurement-scale sensitivity. Never identify skeletal length with link length."""
from traits_io import T,ROOT,OUT,dump,put,sha
from arm_prior import data,Fit
import numpy as np,pandas as pd
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from scipy.stats import t
from functools import lru_cache
import openpyxl
from transfer_shape import Shift,P,Q,arm,geom

BY=OUT/'object'/'allocation'/'comparative'
LINKS=BY.parent/'boundary'/'aperture'/'thresholds.csv'
RECS=ROOT/'data'/'forelimb_records.csv'
def parse():
    a,b,C=data()
    table=openpyxl.load_workbook(T/'scherer_SI_File_S1.xlsx',data_only=True).worksheets[0]
    raw=[]
    for row,r in enumerate(table.iter_rows(min_row=4,max_row=86,values_only=True),4):
        tip=r[2].strip().replace('Deinochierus','Deinocheirus')
        sm=b.loc[tip]
        rec=dict(tip=tip,source_row=row,spelling=r[2],clade=r[0].strip(),family=r[1].strip(),
                 catalogue_S1=r[3],catalogue_S7=sm.specimen,skull=sm.skull,
                 spec_text_match=str(r[3]).strip()==str(sm.specimen).strip())
        rec['mark']=any('*' in str(x) for x in r[6:8])
        for index,name in [(6,'humerus'),(7,'radius'),(18,'mass')]:
            item=str(r[index]).strip('* ')
            num=np.nan if item in ('?','None') else float(item)
            assert num==sm[name] or np.isnan(num) and np.isnan(sm[name])
            rec[name]=num
        raw.append(rec)
    d=pd.DataFrame(raw).set_index('tip').loc[b.index]
    assert d.index.is_unique and len(d)==83
    d['q']=d.radius/(d.radius+d.humerus)
    d['logratio']=np.log(d.radius/d.humerus)
    d['geomean']=(d.radius*d.humerus)**.5
    return d,C
def mesh_dims(step):
    b=Shift(step=step);ans={}
    for j,key in enumerate(['R_humerus','R_radius']):
        v,f,c,g=arm.bones()[j]
        q=b.bone(j,v[c==g.index(key)])*1000
        z=q[ConvexHull(q).vertices]
        k=geom()[j+1];k=k/np.linalg.norm(k)
        proj=np.ptp(z@k);d=pdist(z).max()
        assert d>=proj-1.e-9 and d>0.
        ans[key]=[d,proj]
    return np.array(list(ans.values())).T
def measurements(ref,step):
    dia,proj=mesh_dims(step)
    ans={'link':np.array([P-step,Q+step]),'mesh_diameter':dia,'mesh_projection':proj}
    for key,base in ref.items():
        ans[key+'_relative']=base*Shift(step=step).lengths[:2]
        ans[key+'_absolute']=base+np.array([-step,step])
    return [(key,H,R,R/(R+H)) for key,(H,R) in ans.items()]
def convert(d):
    alt=pd.read_csv(RECS).iloc[0]
    ref=dict(S1=d.loc['Tyrannosaurus',['humerus','radius']].to_numpy('d'),
             CS=np.array([alt.humerus_mm,alt.radius_mm]))
    tests=pd.read_csv(LINKS)
    tests=tests.query("range0==1.5 and spacer_mm==18 and kg in [60,80] and tissue_mm==0").to_dict('records')
    assert len(tests)==4
    rows=[(0,'start',0.)]+[(i['kg'],'bound_'+str(i['wrist']),i['rejected_below']) for i in tests]+[(60,'witness',37.27),(80,'witness',10.94)]
    tips=d.dropna(subset=['q']).copy()
    stages={'all':np.ones(len(tips),bool),'gt1t':tips.mass>1000,'gt3t':tips.mass>3000,
            'tyrannosaurid':tips.family=='TYRANNOSAURIDAE'}
    obs=[];groups=[];brackets=[]
    for kg,stage,step in rows:
        count=measurements(ref,step)
        for key,H,R,q in count:
            desc=dict(kg=kg,stage=stage,step_mm=step,scale=key,q=q)
            obs.append(desc|dict(humerus=H,radius=R))
            for panel,ids in stages.items():
                for marked in [1,0]:
                    sub=tips[ids&(marked|~tips.mark)]
                    x=sub.q>=q
                    groups.append(desc|dict(set=panel,keep_marked=marked,n=len(x),gte=int(x.sum()),
                        tips_above='|'.join(sub.index[x])))
        low,hi=min(q for *_,q in count),max(q for *_,q in count)
        for name,sub in tips.iterrows():
            brackets.append(dict(kg=kg,stage=stage,tip=name,step_mm=step,low=low,high=hi,q=sub.q,
                                 category='below_all' if sub.q<low else 'above_all' if sub.q>=hi else 'sensitive'))
    return tuple(pd.DataFrame(m) for m in (obs,groups,brackets))
def model(q,C,mode='ML',term='mass'):
    n=len(q);A=C.loc[q.index,q.index].to_numpy()
    x=np.log(q.mass.to_numpy())
    if term!='mass':x=np.c_[x,np.log(q[term].to_numpy())]
    X=np.column_stack([np.ones(n),x])
    y=np.column_stack([q.logratio,np.log(q.humerus),np.log(q.radius)])
    if mode=='iid':A=np.eye(n)
    res=Fit(A).solve(x,y,fixed={'ML':None,'iid':0.,'D':0.,'tree':1.}[mode])
    l=res['lam'];B=A*l+(1-l)*np.diag(np.diag(A))
    v=np.linalg.solve(B,X).T
    cov=np.linalg.inv(v@X)
    b=cov@v@y
    r=y-X@b
    s=(cov[-1,-1]*(r.T@np.linalg.solve(B,r))[0,0]/(n-X.shape[1]))**.5
    error=max(abs(b[-1,0]+b[-1,1]-b[-1,2]),abs(s-res['stderr'][0]),np.max(abs(b-res['beta'])))
    assert error<1.e-7
    w=t.ppf(.975,n-X.shape[1])*s
    return dict(term=term,mode=mode,n=n,lam=l,slope=b[-1,0],se=s,lo=b[-1,0]-w,hi=b[-1,0]+w,
                base=b[-1,1],distal=b[-1,2],numeric_error=error,intercept=b[0,0],mass=b[1,0])
def regress(d,C):
    q=d.dropna(subset=['q','mass']).copy()
    flags=dict(all=np.ones(len(q),bool),unmarked=~q.mark,gt1t=q.mass>1000,exclude41to60=~q.index.isin(d.index[40:60]),
               outside27to34=~q.index.isin(d.index[26:34]),exclude_large_leverage=~q.index.isin(['Megaraptor','Eotyrannus']))
    rows=[];drops=[]
    for term in ['mass','geomean','skull']:
        for label,good in flags.items():
            z=q[good].dropna(subset=[term])
            for mode in ['ML','D','tree','iid']:rows.append(dict(group=label)|model(z,C,mode,term))
        z=q.dropna(subset=[term])
        for tip in z.index:drops.append(dict(section='tip',excluded=tip)|model(z.drop(index=tip),C,term=term))
        for clade,w in z.groupby('clade'):
            if len(w)>1:drops.append(dict(section='S1_clade',excluded=clade)|model(z.drop(index=w.index),C,term=term))
    return pd.DataFrame(rows),pd.DataFrame(drops)
def run():
    BY.mkdir(exist_ok=True,parents=True)
    d,C=parse()
    d.to_csv(BY/'tips.csv')
    o,g,f=convert(d)
    for key,x in [('scales',o),('counts',g),('limits',f)]:x.to_csv(BY/(key+'.csv'),index=False)
    main,leave=regress(d,C)
    main.to_csv(BY/'slopes.csv',index=False)
    leave.to_csv(BY/'omissions.csv',index=False)
    k=leave.groupby(['term','section']).slope.agg(['min','max']).reset_index()
    put(BY/'check.json',dict(source_sha=sha(RECS),table_sha=sha(T/'scherer_SI_File_S1.xlsx'),rows=len(d),
        pairs=int(d.q.notna().sum()),flagged=int((d.q.notna()&d.mark).sum()),
        worst_check=max(main.numeric_error.max(),leave.numeric_error.max()),deletions=k.to_dict('records')))
    print(o.query("stage in ['start','witness']").round(4).to_string(index=False))
    print(g.query("stage=='witness' and keep_marked==1").pivot(index=['kg','scale'],columns='set',values='gte'))
    print(main[main.group.isin(['all','unmarked','gt1t']) & main['mode'].isin(['ML','iid'])].round(4).to_string(index=False))
    print(k)
if __name__=='__main__':run()
