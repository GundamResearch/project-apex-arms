"""CO1 descriptive analyses. No threshold is interpreted as an anatomical limit."""
from io_apex import *
import pandas as pd
import numpy as np
CO=OUT/'object/allocation/axis_choice/apposition'
SAVE=CO/'spacing/decision'
def traces(which):
    source=CO/(which+'.csv.gz')
    assert get(CO/(which+'.json'))['sha256']==sha(source)
    a=pd.read_csv(source).merge(pd.read_csv(CO/(which+'.csv')),on='pose',validate='many_to_one')
    assert a.groupby('pose').size().eq(24).all()
    assert a.gap.notna().all() and ((a.p20<=a.p40)&(a.p40<=a.p60)&(a.p60<=a.overlap+1e-12)).all()
    return a
ID=['emit','normal','face','radius']
METRICS=['overlap','angle','gap','A20','A40','A60','p20','p40','p60']
def path_report(a,key,path):
    a=a.sort_values(key+['frame'])
    g=a.groupby(key,sort=True)
    labels=g.size();assert labels.eq(121).all() and g.frame.first().eq(0).all() and g.frame.last().eq(120).all()
    t=g[METRICS]
    start=t.first()
    q=pd.concat([start.add_suffix('_start'),t.min().add_suffix('_min'),t.max().add_suffix('_max'),
        t.last().add_suffix('_end'),(t.last()-start).add_suffix('_change'),g.rot.last().rename('end_deg')],axis=1)
    q.to_csv(path)
    return q.reset_index()
def approach():
    a=traces('approach');assert a.hits_bone.eq(0).all()
    q=path_report(a,['task','mass','tilted']+ID,CO/'path.csv')
    key=['task','mass']+ID
    a=q.set_index(key+['tilted'])
    c=a.xs(1,level=-1)-a.xs(0,level=-1)
    c.to_csv(CO/'matched.csv')
    print('min positive A40 over all poses',q.A40_min.min(),flush=True)
def drift():
    a=traces('drift');key=['task','x','y','z']+ID
    q=a[a.task!='neutral'].set_index(key+['tilted'])
    x=q.xs(1,level=-1);y=q.xs(0,level=-1)
    valid=x.hits_bone.eq(0)&y.hits_bone.eq(0)
    d=x.loc[valid,METRICS]-y.loc[valid,METRICS]
    g=d.groupby(level=['task']+ID)
    pd.concat([g.size().rename('pairs'),g.mean().add_suffix('_mean'),g.min().add_suffix('_min'),g.max().add_suffix('_max'),
               (d>0).astype(int).groupby(level=['task']+ID).sum().add_suffix('_higher')],axis=1).to_csv(CO/'translations.csv')
    print('matched translation pairs',len(d)//24,flush=True)
def cone():
    a=traces('cone')
    b=a.drop_duplicates('pose')
    b=b.assign(contact=b.hits_bone>0)
    b.groupby(['delta','rot']).agg(axes=('pose','size'),intersect=('contact','sum')).to_csv(CO/'intersections.csv')
    c=a[(a.hits_bone==0)]
    q=c.groupby(['rot']+ID)[METRICS]
    pd.concat([q.min().add_suffix('_min'),q.median().add_suffix('_median'),q.max().add_suffix('_max')],axis=1).to_csv(CO/'atlas.csv')
    print('exact 60',b[b.rot==60].contact.sum(),len(b[b.rot==60]),'through 60',b[b.rot<=60].contact.sum(),len(b[b.rot<=60]),flush=True)
def newer():
    r=pd.concat([pd.read_csv(p) for p in sorted(SAVE.glob('*_rays.csv.gz'))])
    r['rot']=r.angle_deg;r['frame']=(r.fraction*120).round().astype(int)
    y=path_report(r,['action','mirror']+ID,CO/'conditioned.csv')
    print('action records',len(y),len(r),flush=True)
if __name__=='__main__':
    approach();drift();cone();newer()
